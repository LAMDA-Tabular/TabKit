"""Install the QK and ICL kernels on supported inference models."""

from contextlib import ExitStack
from functools import lru_cache
from types import MethodType

import torch
import torch.nn.functional as F
from triton.errors import TritonError

from ....nn._backends import suspend_operator_recording
from ....nn.layernorm import LayerNorm
from ....nn.rmsnorm import HAS_FUSED_RMS_NORM
from ....nn.ssmax import QASSMaxMLP, _logn
from ....nn.swiglu import packed_swiglu, silu_mul, try_silu_mul
from ..layers.blocks import MultiheadAttentionBlock, SwiGLU
from ..layers.norms import QKRMSNorm
from ._fast_attnres import fast_encoder_forward, fast_encoder_forward_with_cache, write_slot
from ._fast_cell import can_fuse_rope, fused_norm, make_rope_norm


@lru_cache(maxsize=None)
@suspend_operator_recording()
@torch.no_grad()
def _qk_selftest(device, dtype):
    generator = torch.Generator(device=device).manual_seed(0)
    norm = QKRMSNorm(16).to(device)
    # A few hundred elements can miss fp16 rounding boundaries even if the
    # reduction order is wrong. Probe enough real-valued gains on the new path.
    if HAS_FUSED_RMS_NORM:
        norm.weight.copy_(torch.randn(16, device=device, generator=generator))
    shape = (2, 257, 8, 16) if HAS_FUSED_RMS_NORM else (2, 3, 8, 16)
    x = torch.randn(shape, device=device, generator=generator)
    x = (x * 0.5).to(dtype)
    try:
        return torch.equal(norm(x), fused_norm(norm, x))
    except (TritonError, RuntimeError):
        return False


@lru_cache(maxsize=None)
@suspend_operator_recording()
@torch.no_grad()
def _encoder_selftest(device, width):
    """Check the selected ATen reduction order before installing the encoder."""
    rng = torch.Generator(device=device).manual_seed(103)
    rows = 137
    with torch.cuda.device(device), torch.autocast("cuda", enabled=False):
        x = torch.randn(rows, width, dtype=torch.float32, device=device, generator=rng)
        weight = torch.randn(width, device=device, dtype=x.dtype, generator=rng)
        scales = x.new_empty(rows)
        scores = torch.empty_like(scales)
        try:
            write_slot[(rows,)](x, torch.empty_like(x), scales, 1, 1e-6, 0, width,
                                weight, scores, 1, True, N=width // 128, INV=1 / width)
            native_scales = torch.rsqrt(x.square().mean(-1) + 1e-6)
            native_scores = ((x * native_scales[:, None]) * weight).sum(-1)
            if not torch.equal(scales, native_scales) or not torch.equal(scores, native_scores):
                return False
            if HAS_FUSED_RMS_NORM:
                norm = LayerNorm(width, device=device, dtype=x.dtype)
                norm.weight.copy_(weight)
                norm.bias.copy_(x[0])
                reference = norm(x)
                norm.layernorm_backend = "auto"
                if not torch.equal(norm(x), reference):
                    return False
                for gate in (x, x.half()):
                    up = gate.flip((-1,))
                    fused = try_silu_mul(gate, up)
                    if fused is None or not torch.equal(fused, F.silu(gate) * up):
                        return False
        except (TritonError, RuntimeError):
            return False
    return True


def _pack_projection_pair(first, second, versions, placement, dtype):
    """Pack immutable inference weights once for the active GEMM precision."""
    return torch.cat((first, second), dim=0).to(dtype=dtype)


def _packed_projections(module, dtype):
    gate, up = module.w_gate, module.w_up
    params = (gate.weight, up.weight, gate.bias, up.bias)
    if any(p is None or p.is_inference() or p.dtype == torch.float64 for p in params):
        return None

    def pair(a, b):
        # load_state_dict, parameter replacement and device/dtype moves can
        # each invalidate the packed copy during the lifetime of a shared model.
        return module._pack_gate_up(a, b, (a._version, b._version), (a.device, a.dtype), dtype)

    return pair(gate.weight, up.weight), pair(gate.bias, up.bias)


def _swiglu_forward(self, x):
    projections = None
    if (
        hasattr(self, "_pack_gate_up") and not self.training and not torch.is_grad_enabled()
        and x.is_cuda and x.numel() and x.dtype in (torch.float16, torch.bfloat16, torch.float32)
    ):
        dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else self.w_gate.weight.dtype
        projections = _packed_projections(self, dtype)
    if projections is None:
        out = silu_mul(self.w_gate(x), self.w_up(x), backend="auto")
    else:
        out = packed_swiglu(F.linear(x, *projections), gate_first=True, backend="auto", round_silu=True)
    return self.w_down(self.dropout(out))


def _supports_fused_qk(row):
    from ..layers.interleaved_rows import InterleavedRowInteraction

    if not isinstance(row, InterleavedRowInteraction):
        return False
    rope = row.rope
    if rope is None:
        return True
    # Suppress eager RoPE only when both Q and K rotate every channel.
    return (
        can_fuse_rope(rope)
        and all(
            isinstance(norm, QKRMSNorm) and norm.head_dim == 2 * rope.freqs.numel()
            for block in row.row_blocks for norm in (block.attn.q_norm, block.attn.k_norm)
        )
    )


def install(model, *, use_amp: bool, allow_kv_cache: bool = False, unpadded_columns: bool = False) -> bool:
    """Select kernels for the current fit, including shared networks reused across fits.

    Row RoPE and Q/K normalization can fuse with or without AMP. Only AMP
    enables the half-precision column and feedforward shortcuts.
    """
    encoder = model.icl_predictor.tf_icl
    blocks = getattr(encoder, "blocks", ())
    if not blocks or not hasattr(encoder, "attn_res_block_size"):
        return False
    width = blocks[0].norm1.normalized_shape[0]
    if width not in (256, 512):
        return False
    device = blocks[0].norm1.weight.device
    config = (bool(use_amp), bool(allow_kv_cache), unpadded_columns, device.type, device.index)

    if hasattr(model, "_fastpath_restore"):
        if getattr(model, "_fastpath_config", None) == config:
            return True
        uninstall(model)

    if torch.is_grad_enabled() or device.type != "cuda":
        return False
    if not _encoder_selftest(device, width):
        return False

    row = model.row_interactor
    dtype = torch.float16 if use_amp else torch.float32
    fuse_qk = _supports_fused_qk(row) and _qk_selftest(device, dtype)
    if use_amp and not fuse_qk and not allow_kv_cache:
        return False

    with ExitStack() as changes:
        def replace(module, name, value):
            if name in vars(module):
                changes.callback(setattr, module, name, vars(module)[name])
            else:
                changes.callback(delattr, module, name)
            setattr(module, name, value)

        row_norms = set()
        if fuse_qk:
            rope = row.rope
            if rope is not None:
                row_norms = {
                    module for block in row.row_blocks for module in block.modules()
                    if isinstance(module, QKRMSNorm)
                }
                rope_forward = make_rope_norm(rope, {})
                # Keep the RoPE module registered so state_dict still includes its weights.
                replace(row, "_use_fused_rope", True)
            if use_amp:
                replace(row, "recompute", False)
            for module in row.modules():
                if isinstance(module, QKRMSNorm) and (use_amp or module in row_norms):
                    forward = rope_forward if module in row_norms else fused_norm
                    replace(module, "forward", MethodType(forward, module))
            if use_amp and not allow_kv_cache:
                for block in row.col_blocks:
                    replace(block, "forward", block.forward_unpadded)
                    replace(block, "share_kv_projection", True)
        if (use_amp and fuse_qk) or allow_kv_cache:
            cached_logn = lru_cache(maxsize=64)(_logn)
            for module in model.modules():
                if isinstance(module, QASSMaxMLP):
                    replace(module, "_logn", cached_logn)

        replace(encoder, "forward", MethodType(fast_encoder_forward, encoder))
        if allow_kv_cache and hasattr(type(encoder), "forward_with_cache"):
            replace(encoder, "forward_with_cache",
                    MethodType(fast_encoder_forward_with_cache, encoder))
        if HAS_FUSED_RMS_NORM:
            if allow_kv_cache:
                replace(model.row_interactor, "_shared_query_tokens", True)
                if unpadded_columns:
                    for block in row.col_blocks:
                        replace(block, "unpadded_replay", True)
            # The checkpoints use LayerNorm before attention and MLP, and
            # head-wise RMSNorm on the projected Q/K inside ICL attention.
            for block in model.modules():
                if isinstance(block, MultiheadAttentionBlock):
                    # Only ordinary pre-norm cell blocks feed both results straight
                    # into projections. The ICL AttnResBlock subclass keeps FP32.
                    cast = use_amp and type(block) is MultiheadAttentionBlock and block.norm_first
                    for norm in (block.norm1, block.norm2):
                        if isinstance(norm, LayerNorm):
                            replace(norm, "layernorm_backend", "auto")
                            if cast:
                                replace(norm, "autocast_output", True)
                elif isinstance(block, SwiGLU):
                    if allow_kv_cache:
                        replace(block, "_pack_gate_up", lru_cache(maxsize=2)(_pack_projection_pair))
                        _packed_projections(block, torch.float16 if use_amp else block.w_gate.weight.dtype)
                    replace(block, "forward", MethodType(_swiglu_forward, block))
            if use_amp and fuse_qk:
                for norm in encoder.modules():
                    if isinstance(norm, QKRMSNorm):
                        replace(norm, "forward", MethodType(fused_norm, norm))
        model._fastpath_config = config
        model._fastpath_restore = changes.pop_all()
    return True


def uninstall(model) -> None:
    """Restore the eager path and release this model's device-local caches."""
    restore = getattr(model, "_fastpath_restore", None)
    if restore is not None:
        del model._fastpath_restore
        if hasattr(model, "_fastpath_config"):
            del model._fastpath_config
        restore.close()

# Adapted from Prior Labs TabPFN e1a3550 for TabKit. See LICENSE and NOTICE.
"""Torch SDPA dispatch for the distribution, row and ICL attention layers."""

from __future__ import annotations

import functools
from contextlib import nullcontext

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from ...modeling_outputs import collecting_readout, record_attention_heads
from ...nn.attention import (
    FP8Execution,
    attend_heads,
    attend_table,
    record_attention_call,
    record_attention_rejection,
    record_kv_read,
)


def scaled_dot_product_attention(
    q, k, v, backends=None, *, quantized_kv=None, dispatch=None, query_scale=None, readout_module=None
):
    entry = quantized_kv
    dynamic_q = False
    requested = None
    reason = "missing_support_scale"
    if dispatch is not None and isinstance(dispatch[0], FP8Execution):
        policy, site, chunk_size = dispatch
        rows = entry.key.size(1) if entry is not None else k.size(1)
        if query_scale is None:
            reason = policy.uncalibrated_rejection(q, rows)
            dynamic_q = reason is None
            if not dynamic_q:
                dispatch = ("fp8", site, chunk_size)
    if dispatch is not None and dispatch[0] == "fp8" and query_scale is None:
        # Keep the release GQA, CPU and quantized-cache handling on fallback.
        _, site, chunk_size = dispatch
        record_attention_rejection(site, "fp8", "sdpa", reason)
        requested = "fp8"
        dispatch = ("native", site, chunk_size)
    if dispatch is not None and (
        dynamic_q or query_scale is not None
        or (entry is not None and dispatch[0] not in ("native", "sdpa", "chunked_sdpa"))
    ):
        if (
            readout_module is not None and not torch.compiler.is_compiling()
            and collecting_readout(readout_module)
        ):
            raise NotImplementedError("TabPFN attention readout requires SDPA execution")
        backend, site, chunk_size = dispatch
        if entry is not None:
            k, v = entry.projections()
        return attend_table(
            backend,
            q,
            k,
            v,
            site=site,
            chunk_size=chunk_size,
            query_scale=query_scale,
            batch_limit=max(1, 65_535 // q.size(-2)),
        )

    if entry is None:
        return _torch_sdpa(q, k, v, backends, dispatch=dispatch, requested=requested, readout_module=readout_module)
    if dispatch is not None:
        backend, site, _ = dispatch
        mode = "dequantized" if entry.projection_types is not None else "folded_scales"
        record_kv_read(site, "sdpa" if backend == "native" else backend, entry.storage_format, mode)
    if entry.projection_types is not None:
        dense = entry.dequantize(q.dtype)
        return _torch_sdpa(
            q, dense.key, dense.value, backends, dispatch=dispatch, requested=requested, readout_module=readout_module
        )
    # The release floating kernels fold scales into Q and the output under GQA.

    def query_heads(scale):
        scale = scale.to(q.dtype)
        if scale.ndim and 1 < scale.size(-2) < q.size(-2):
            scale = scale.repeat_interleave(q.size(-2) // scale.size(-2), dim=-2)
        return scale

    return _torch_sdpa(
        q * query_heads(entry.key_scale),
        entry.key.to(q.dtype),
        entry.value.to(q.dtype),
        backends,
        dispatch=dispatch, requested=requested, readout_module=readout_module,
    ) * query_heads(entry.value_scale)


@functools.cache
def gqa_is_supported(device: torch.device, dtype: torch.dtype) -> bool:
    """Use native GQA on CPU and on CUDA devices with efficient half-precision kernels."""
    if device.type == "cpu":
        return True
    if device.type == "cuda":
        return (
            dtype in {torch.float16, torch.bfloat16}
            # We need compute capability >= 8.0 for efficient GQA
            and torch.cuda.get_device_capability(device)[0] >= 8
        )
    return False


# MATH is the reference implementation. Keeping it as a final fallback
# avoids "No available kernel" errors on GPUs where none of the fast
# backends are eligible — e.g. FlashAttention requires sm80+, so on a
# Turing card (sm75, T4) all three faster backends bail and SDPA crashes
# without this entry.
_SDPA_BACKENDS = [
    SDPBackend.FLASH_ATTENTION,
    SDPBackend.EFFICIENT_ATTENTION,
    SDPBackend.CUDNN_ATTENTION,
    SDPBackend.MATH,
]


# A FlashAttention backward fails with "CUDA error: an illegal memory access was
# encountered" once
# ``batch * heads * round_up(seq_q, 128) * max(head_dim, 32) > 2**31``.
# The forward is fine at the same shapes, and the memory-efficient backend is
# fine at all of them. Note that the kernel pads internally, so we round to
# query_block and min_head_dim sizes.
_FLASH_BACKWARD_MAX_ELEMENTS = 2**31
_FLASH_QUERY_BLOCK = 128
_FLASH_MIN_HEAD_DIM = 32


def _flash_backward_num_iterations(
    q_BHSD: torch.Tensor,
    num_q_heads: int,
    backends: list[SDPBackend],
) -> int:
    """Batch chunks needed to keep each call inside FlashAttention's index range.

    Returns 1 when FlashAttention cannot be selected, or when a single batch
    entry already exceeds the range and chunking the batch therefore cannot help.
    """
    if SDPBackend.FLASH_ATTENTION not in backends:
        return 1
    block = _FLASH_QUERY_BLOCK
    padded_seq = ((q_BHSD.shape[-2] + block - 1) // block) * block
    padded_head_dim = max(q_BHSD.shape[-1], _FLASH_MIN_HEAD_DIM)
    elements_per_batch_entry = num_q_heads * padded_seq * padded_head_dim
    max_sub_batch = _FLASH_BACKWARD_MAX_ELEMENTS // elements_per_batch_entry
    if max_sub_batch < 1:
        return 1
    return (q_BHSD.shape[0] + max_sub_batch - 1) // max_sub_batch


def _torch_sdpa(
    q_BSHD: torch.Tensor,
    k_BSJD: torch.Tensor | None,
    v_BSJD: torch.Tensor | None,
    _backends_override: list[SDPBackend] | None = None,
    *,
    dispatch=None,
    requested=None,
    readout_module=None,
) -> torch.Tensor:
    """The standard path: torch SDPA, hardened for tabpfn's shapes.

    A more robust version of torch.nn.functional.scaled_dot_product_attention:
    enables GQA where needed, and works around the
    CUDA maximum grid size for very large ``batch * heads`` (pytorch #142228)
    and FlashAttention's 32-bit backward indexing
    (see ``_flash_backward_num_iterations``) by chunking the batch.
    """
    msg = "SDPA expects (B, S, H, D); got tensor of shape"
    assert q_BSHD.dim() == 4, f"{msg} q:{tuple(q_BSHD.shape)}"
    assert k_BSJD is not None
    assert v_BSJD is not None
    assert k_BSJD.dim() == 4, f"{msg} k:{tuple(k_BSJD.shape)}"
    assert v_BSJD.dim() == 4, f"{msg} v:{tuple(v_BSJD.shape)}"

    q_BHSD = q_BSHD.permute(0, 2, 1, 3)
    k_BJSD = k_BSJD.permute(0, 2, 1, 3)
    v_BJSD = v_BSJD.permute(0, 2, 1, 3)
    num_q_heads = q_BHSD.shape[-3]
    num_kv_heads = k_BJSD.shape[-3]

    native = dispatch is None or dispatch[0] == "native"
    use_sdpa = native or dispatch[0] in ("sdpa", "chunked_sdpa")
    # Read the final Q and K after learned scaling and cache conversion,
    # before any backend-specific repetition of grouped heads.
    if readout_module is not None:
        record_attention_heads(
            readout_module, q_BHSD, k_BJSD, backend="native" if native else dispatch[0]
        )
    # A registered kernel handles its own GQA. Only torch paths need the
    # device/export workaround that copies grouped K/V into full head width.
    if num_q_heads == num_kv_heads or not use_sdpa:
        keys = k_BJSD
        values = v_BJSD
        enable_gqa = {}
    # The TorchScript ONNX exporter cannot convert enable_gqa, so exports copy K/V.
    # This check stays out of the cached gqa_is_supported, since it changes per call.
    elif not torch.onnx.is_in_onnx_export() and gqa_is_supported(
        q_BHSD.device, q_BHSD.dtype
    ):
        keys = k_BJSD
        values = v_BJSD
        enable_gqa = {"enable_gqa": True}
    else:
        repeat = num_q_heads // num_kv_heads
        keys = k_BJSD.repeat_interleave(repeat, dim=-3)
        values = v_BJSD.repeat_interleave(repeat, dim=-3)
        enable_gqa = {}

    backends = _backends_override if _backends_override is not None else _SDPA_BACKENDS

    num_parallel_calls = q_BHSD.shape[:2].numel()
    if torch.compiler.is_compiling():
        torch._check(num_parallel_calls >= 1)  # These checks help torch.compile.
        torch._check(q_BHSD.shape[0] >= 1)
    max_batch = max(1, 65_535 // num_q_heads)
    num_iterations = (q_BHSD.shape[0] + max_batch - 1) // max_batch
    needs_sdpa_backward = torch.is_grad_enabled() and any(
        tensor.requires_grad for tensor in (q_BHSD, keys, values)
    )

    if needs_sdpa_backward:
        num_iterations = max(
            num_iterations,
            _flash_backward_num_iterations(q_BHSD, num_q_heads, backends),
        )
    sub_batch = (q_BHSD.shape[0] + num_iterations - 1) // num_iterations

    # SDPA takes the permuted views; only the last dim must be contiguous. MPS SDPA
    # returns wrong values for permuted inputs on older torch (pytorch#181133), and
    # ROCm runs long sequences faster on contiguous inputs, so both copy.
    copy_inputs = q_BHSD.device.type == "mps" or torch.version.hip is not None

    def batch_slice(t: torch.Tensor, i: int) -> torch.Tensor:
        sliced = t[i * sub_batch : (i + 1) * sub_batch]
        return sliced.contiguous() if copy_inputs else sliced

    with sdpa_kernel(backends=backends) if use_sdpa else nullcontext():
        outputs = []
        for i in range(num_iterations):
            q, k, v = (
                batch_slice(q_BHSD, i),
                batch_slice(keys, i),
                batch_slice(values, i),
            )
            if native:
                out = torch.nn.functional.scaled_dot_product_attention(
                    q, k, v, **enable_gqa
                )
                if dispatch is not None:
                    record_attention_call(dispatch[1], "sdpa", requested=requested, q=q, k=k, v=v)
            else:
                backend, site, chunk_size = dispatch
                out = attend_heads(backend, q, k, v, site=site, chunk_size=chunk_size)
            outputs.append(out)
    output_BHSD = outputs[0] if len(outputs) == 1 else torch.cat(outputs)
    return output_BHSD.permute(0, 2, 1, 3)

"""Lattice projection packing and opt-in overrides for shared inference operators."""

import os
from types import MethodType

import torch
import torch.nn.functional as F

from ....nn.layernorm import LayerNorm, try_layer_norm
from ....nn.rmsnorm import HAS_FUSED_RMS_NORM, rms_norm
from ....nn.swiglu import packed_swiglu, silu_mul, try_silu_mul


def _disabled() -> bool:
    return os.environ.get("LATTICE_FUSED", "0").lower() in ("0", "off", "false", "disabled", "")


def _enabled(kind: str) -> bool:
    value = os.environ.get("LATTICE_FUSED", "0").lower()
    if value in ("0", "off", "false", "disabled", ""):
        return False
    if value in ("1", "on", "true", "yes", "all"):
        return True
    return kind in {item.strip() for item in value.split(",")}


def _dims(dim: int) -> bool:
    return 16 <= dim <= 4096 and dim & (dim - 1) == 0


def fused_layer_norm(x, weight, bias, eps: float):
    if _disabled():
        return None
    return try_layer_norm(x, weight, bias, eps, half_output=True)


def fused_rms_norm(x, weight, eps: float):
    if (_disabled() or weight is None or not x.is_cuda or x.dtype != torch.float16
            or not x.numel() or not _dims(x.size(-1)) or weight.device != x.device):
        return None
    return rms_norm(x, weight, eps, output_dtype=x.dtype, backend="auto")


def fused_swiglu(gate, up):
    if not HAS_FUSED_RMS_NORM and (
        _disabled() or gate.dtype != torch.float16 or not gate.ndim or not _dims(gate.size(-1))
    ):
        return None
    return try_silu_mul(gate, up, native=HAS_FUSED_RMS_NORM)


def fused_layer_norm_forward(self, x):
    out = fused_layer_norm(x, self.weight, self.bias, self.eps)
    if out is not None:
        return out
    return F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)


def fused_rms_norm_forward(self, x):
    eps = torch.finfo(torch.float32).eps if self.eps is None else self.eps
    out = fused_rms_norm(x, self.weight, eps)
    if out is not None:
        return out
    return F.rms_norm(
        x.float(),
        (self.head_dim,),
        self.weight.float(),
        eps,
    ).to(x.dtype)


def pack_projection_pair(first, second, versions, placement, dtype):
    """Pack immutable inference weights once for the active GEMM precision."""
    return torch.cat((first, second), dim=0).to(dtype=dtype)


def packed_projections(module, dtype):
    gate, up = module.w_gate, module.w_up
    params = (gate.weight, up.weight, gate.bias, up.bias)
    if any(p is None or p.is_inference() or p.dtype == torch.float64 for p in params):
        return None

    def pair(a, b):
        # load_state_dict, parameter replacement and device/dtype moves can
        # each invalidate the packed copy during the lifetime of a shared model.
        return module._pack_gate_up(a, b, (a._version, b._version), (a.device, a.dtype), dtype)

    return pair(gate.weight, up.weight), pair(gate.bias, up.bias)


def packed_swiglu_forward(self, x):
    if self.training or torch.is_grad_enabled() or not x.is_cuda or not x.numel():
        return fused_swiglu_forward(self, x)
    if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return fused_swiglu_forward(self, x)
    dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else self.w_gate.weight.dtype
    projections = packed_projections(self, dtype)
    if projections is None:
        return fused_swiglu_forward(self, x)
    projected = F.linear(x, *projections)
    out = packed_swiglu(projected, gate_first=True, backend="auto", round_silu=True)
    return self.w_down(self.dropout(out))


def fused_swiglu_forward(self, x):
    gate = self.w_gate(x)
    up = self.w_up(x)
    out = fused_swiglu(gate, up)
    if out is None:
        out = silu_mul(gate, up)
    return self.w_down(self.dropout(out))


def install_fused(model, encoder, row_norms, replace) -> bool:
    """Patch supported modules with the fused kernels.

    ``row_norms`` are the row QK norms already handled by the RoPE/QK fastpath;
    they are left untouched so the bit-exact RoPE kernel keeps its path.
    """
    from ..layers.blocks import SwiGLU
    from ..layers.norms import QKRMSNorm

    if _disabled():
        return False
    device = next(model.parameters()).device
    if device.type != "cuda":
        return False

    norm_modules = []
    use_ln = _enabled("ln")
    use_swiglu = not HAS_FUSED_RMS_NORM and _enabled("swiglu")
    use_rms = _enabled("rms")
    for module in model.modules():
        if isinstance(module, torch.nn.LayerNorm) and use_ln:
            if HAS_FUSED_RMS_NORM and isinstance(module, LayerNorm):
                continue  # The shared normalization backend also fuses the residual.
            replace(module, "forward", MethodType(fused_layer_norm_forward, module))
            norm_modules.append(module)
        elif isinstance(module, SwiGLU) and use_swiglu:
            replace(module, "forward", MethodType(fused_swiglu_forward, module))
            norm_modules.append(module)
    for module in encoder.modules():
        if isinstance(module, QKRMSNorm) and module not in row_norms and use_rms:
            replace(module, "forward", MethodType(fused_rms_norm_forward, module))
            norm_modules.append(module)
    return bool(norm_modules)

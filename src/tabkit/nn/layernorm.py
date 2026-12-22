"""Last-axis LayerNorm with a state-dict-compatible PyTorch fallback."""

from functools import cache

import torch
from torch import nn
from torch.nn import functional as F

from ..kernels.triton import can_fuse
from ._backends import aligned_residual, observe


@cache
def _kernel():
    try:
        from ..kernels.triton.layernorm import layer_norm
    except ImportError:
        return None
    return layer_norm


def try_layer_norm(x, weight, bias, eps, *, half_output=False, update=None):
    """Return a fused result or None. Explicit half output is for FP16 residual paths."""
    if not can_fuse(x) or weight is None or not x.ndim or not x.numel():
        return None
    if update is not None and (half_output or not aligned_residual(x, update)):
        return None
    dim = x.size(-1)
    if half_output:
        if (
            x.dtype != torch.float16 or not x.is_contiguous() or bias is None
            or not 16 <= dim <= 4096 or dim & (dim - 1)
        ):
            return None
    elif dim not in (64, 128, 256, 512, 1024) or not (
        x.dtype == torch.float32
        or (x.dtype in (torch.float16, torch.bfloat16) and torch.is_autocast_enabled("cuda"))
    ):
        return None
    if any(
        t.device != x.device or t.shape != (dim,) or not t.is_contiguous()
        or (not half_output and (t.dtype != torch.float32 or t.storage_offset() % 4))
        for t in (weight, bias) if t is not None
    ):
        return None
    kernel = _kernel()
    if kernel is None:
        return None
    x = x.contiguous()
    if x.dtype == torch.float32 and x.storage_offset() % 4:
        return None
    observe("layernorm", "triton")
    if update is not None:
        residual = torch.empty_like(x, dtype=torch.promote_types(x.dtype, update.dtype))
        normalized = kernel(x, weight, bias, float(eps), update=update, residual=residual)
        observe("add_layernorm", "triton")
        return residual, normalized
    return kernel(x, weight, bias, float(eps), half_output=half_output)


def layer_norm(x, normalized_shape, weight=None, bias=None, eps=1e-5, *, backend="torch"):
    """Match F.layer_norm, with optional inference-only CUDA acceleration."""
    if isinstance(normalized_shape, int):
        normalized_shape = (normalized_shape,)
    if backend in ("auto", "triton"):
        if x.ndim and tuple(normalized_shape) == (x.size(-1),):
            result = try_layer_norm(x, weight, bias, eps)
            if result is not None:
                return result
        if backend == "triton":
            raise RuntimeError(
                "Triton LayerNorm requires CUDA inference, width 64/128/256/512/1024, FP32 affine "
                "parameters and FP32 input or CUDA autocast"
            )
    elif backend != "torch":
        raise ValueError(f"Unknown LayerNorm backend {backend!r}")
    observe("layernorm", "torch")
    return F.layer_norm(x, normalized_shape, weight, bias, eps)


class LayerNorm(nn.LayerNorm):
    """Identical parameters to nn.LayerNorm. By default use eager PyTorch."""

    layernorm_backend = "torch"

    def forward(self, x):
        return layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps,
                          backend=self.layernorm_backend)

"""Last-axis LayerNorm with a state-dict-compatible PyTorch fallback."""

from functools import cache

import torch
from torch import nn
from torch.nn import functional as F

from ..kernels.triton import can_fuse, is_feature_grid
from ._backends import aligned_residual, has_forward_hooks, observe


@cache
def _kernel():
    try:
        from ..kernels.triton.layernorm import layer_norm
    except ImportError:
        return None
    return layer_norm


def try_layer_norm(x, weight, bias, eps, *, update=None, autocast_output=False):
    """Optionally store projection inputs in the autocast dtype after FP32 normalization."""
    if not can_fuse(x) or weight is None or not x.ndim or not x.numel():
        return None
    if update is not None and not aligned_residual(x, update):
        return None
    dim = x.size(-1)
    if dim not in (64, 128, 256, 512, 1024) or not (
        x.dtype == torch.float32
        or (x.dtype in (torch.float16, torch.bfloat16) and torch.is_autocast_enabled("cuda"))
    ):
        return None
    if any(
        t.device != x.device or t.shape != (dim,) or not t.is_contiguous()
        or t.dtype != torch.float32 or t.storage_offset() % 4
        for t in (weight, bias) if t is not None
    ):
        return None
    kernel = _kernel()
    if kernel is None:
        return None
    unaligned = x.dtype == torch.float32 and x.storage_offset() % 4 != 0
    if x.is_contiguous():
        if unaligned:
            return None
    elif unaligned or not is_feature_grid(x):
        x = x.contiguous()
    observe("layernorm", "triton")
    dtype = torch.float32
    if autocast_output and torch.is_autocast_enabled("cuda"):
        dtype = torch.get_autocast_dtype("cuda")
    if update is not None:
        residual = torch.empty_like(x, dtype=torch.promote_types(x.dtype, update.dtype))
        normalized = kernel(x, weight, bias, float(eps), update=update, residual=residual, output_dtype=dtype)
        observe("add_layernorm", "triton")
        return residual, normalized
    return kernel(x, weight, bias, float(eps), output_dtype=dtype)


def layer_norm(x, normalized_shape, weight=None, bias=None, eps=1e-5, *, backend="torch", autocast_output=False):
    """Only opt into a fused output cast when every consumer is an autocast projection."""
    if isinstance(normalized_shape, int):
        normalized_shape = (normalized_shape,)
    if backend in ("auto", "triton"):
        if x.ndim and tuple(normalized_shape) == (x.size(-1),):
            result = try_layer_norm(x, weight, bias, eps, autocast_output=autocast_output)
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
    autocast_output = False

    def forward(self, x):
        return layer_norm(
            x, self.normalized_shape, self.weight, self.bias, self.eps,
            backend=self.layernorm_backend,
            autocast_output=self.autocast_output and not self.training and not has_forward_hooks(self),
        )

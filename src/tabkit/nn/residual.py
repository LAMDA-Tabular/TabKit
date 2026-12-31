"""Residual updates that also return the normalized input to the next projection."""

import torch

from ._backends import aligned_residual, has_forward_hooks, observe
from .layernorm import LayerNorm, try_layer_norm
from .rmsnorm import (
    AutocastRMSNorm, _can_use_triton, _triton_kernels, folded_rms_norm, inference_autocast_dtype, rms_norm,
)


def _disjoint_rows(x):
    """Prove that writes to a sliced grid cannot race, including across batches."""
    span = x.size(-1)
    for stride, size in sorted(zip(x.stride()[:-1], x.shape[:-1])):
        if size > 1:
            if stride < span:
                return False
            span += (size - 1) * stride
    return True


def _try_rms(x, update, weight, eps, dtype, inplace):
    if not aligned_residual(x, update, allow_grid=True) or not _can_use_triton(x, weight, None):
        return None
    if inplace and (
        x.untyped_storage().data_ptr() == update.untyped_storage().data_ptr()
        or (not x.is_contiguous() and not _disjoint_rows(x))
    ):
        return None
    residual = x if inplace else x.new_empty(x.shape, dtype=torch.promote_types(x.dtype, update.dtype))
    normalized = _triton_kernels().rmsnorm_cast(
        x, weight, torch.finfo(torch.float32).eps if eps is None else eps,
        output_dtype=dtype, rope=None, update=update, residual=residual,
    )
    if inplace:
        torch.autograd.graph.increment_version(x)
    observe("rmsnorm", "triton")
    observe("add_rmsnorm", "triton")
    return residual, normalized


def try_add_autocast_rms_norm(x, update, norm, *, inplace, backend=None):
    """Fuse plain RMSNorm only when the caller opts into an autocast projection input."""
    if backend is None:
        if type(norm) is not AutocastRMSNorm:
            return None
        backend = norm.rmsnorm_backend
    elif type(norm) is not torch.nn.RMSNorm:
        return None
    if (
        backend not in ("auto", "triton")
        or torch.compiler.is_compiling() or has_forward_hooks(norm)
    ):
        return None
    dtype = inference_autocast_dtype(x)
    if dtype is None or norm.normalized_shape != x.shape[-1:]:
        return None
    return _try_rms(x, update, norm.weight, norm.eps, dtype, inplace)


def add_folded_rms_norm_(x, update, eps, *, backend="torch"):
    """Update a private FP32 residual and normalize into the projection dtype."""
    if (
        backend == "auto" and x.dtype == torch.float32 and aligned_residual(x, update)
        and x.size(-1) in (256, 512, 1024) and _can_use_triton(x, None, None)
        and x.untyped_storage().data_ptr() != update.untyped_storage().data_ptr()
    ):
        normalized = torch.empty_like(update)
        eps = torch.finfo(x.dtype).eps if eps is None else float(eps)
        _triton_kernels().folded(x, normalized, eps, update=update)
        torch.autograd.graph.increment_version(x)
        observe("rmsnorm", "triton")
        observe("add_rmsnorm", "triton")
        return x, normalized
    x.add_(update)
    return x, folded_rms_norm(x, eps, output_dtype=update.dtype, backend=backend)


def add_rms_norm(x, update, weight=None, eps=None, *, backend="torch", inplace=False):
    """Return (residual, RMSNorm(residual)). Only overwrite private inference buffers."""
    if backend in ("auto", "triton") and x.dtype == torch.float32:
        result = _try_rms(x, update, weight, eps, x.dtype, inplace)
        if result is not None:
            return result
    residual = x.add_(update) if inplace else x + update
    return residual, rms_norm(residual, weight, eps, backend=backend)


def add_rms_norm_layer(x, update, norm, *, enabled=True):
    """Combine an FP32 residual and its next RMSNorm, including folded gains."""
    if (
        enabled and x.dtype == torch.float32 and x.is_cuda and isinstance(norm, torch.nn.RMSNorm)
        and getattr(norm, "rmsnorm_backend", None) in ("auto", "triton")
        and not torch.compiler.is_compiling() and not has_forward_hooks(norm)
        and norm.normalized_shape == x.shape[-1:]
    ):
        result = _try_rms(x, update, norm.weight, norm.eps, x.dtype, False)
        if result is not None:
            return result
    residual = x + update
    return residual, norm(residual)


def add_layer_norm(x, update, norm):
    """Return (residual, norm(residual)), preserving custom layers and hooks."""
    if (
        type(norm) is LayerNorm and norm.layernorm_backend in ("auto", "triton")
        and norm.normalized_shape == x.shape[-1:]
        and not torch.compiler.is_compiling() and not has_forward_hooks(norm)
    ):
        result = try_layer_norm(
            x, norm.weight, norm.bias, norm.eps, update=update,
            autocast_output=norm.autocast_output and not norm.training,
        )
        if result is not None:
            return result
    residual = x + update
    return residual, norm(residual)

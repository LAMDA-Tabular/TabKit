"""Last-axis RMSNorm backends for native tabular models."""

from contextlib import contextmanager
from functools import lru_cache

import torch
from torch import nn
from torch.nn import functional as F

from ..kernels.triton import can_fuse, is_feature_grid
from ._backends import can_inline_forward, configure_operators, observe, record_operator_backends
from .rotary import apply_rotary, rotary_tables

# ATen uses a different per-head reduction when the fused operator is present.
HAS_FUSED_RMS_NORM = torch.version.cuda is not None and hasattr(torch.ops.aten, "_fused_rms_norm")

_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_MIN_GRID_ELEMENTS = 16 * 1024 * 1024  # 64 MiB of FP32 features


def large_norm_batch(x):
    """Heuristic for layers with a cheap native path. Count independent vectors, not table rows."""
    return x.numel() >= 32_768 * x.size(-1)


@contextmanager
def record_rmsnorm_backends():
    with record_operator_backends() as observed:
        yield observed["rmsnorm"]


def _torch_norm(x, weight, eps, *, output_dtype, rope):
    if rope is not None:
        x = apply_rotary(x, rope)
    if output_dtype is None:
        return F.rms_norm(x, (x.size(-1),), weight, eps)
    if x.dtype in (torch.float16, torch.bfloat16):
        x = x.float()
        if weight is not None:
            weight = weight.float()
    return F.rms_norm(x, (x.size(-1),), weight, eps).to(output_dtype)


@lru_cache(maxsize=1)
def _triton_kernels():
    try:
        from ..kernels.triton import rmsnorm
    except ImportError:
        return None
    return rmsnorm


def try_unit_rms_(packed, *, keys_only=False):
    """Normalize private [..., heads, D] or [..., 2, heads, D] projections in place.

    This convention clamps mean squares to FP32 epsilon before the square root.
    In a packed K/V projection, leave all value heads untouched.
    """
    if (
        not can_fuse(packed) or packed.dtype != torch.float16
        or not packed.is_contiguous() or not packed.numel() or packed.ndim < 2
        or packed.size(-1) not in (8, 16, 32, 64, 128)
        or (keys_only and (packed.ndim < 3 or packed.size(-3) != 2))
    ):
        return False
    try:
        from ..kernels.triton.head_normalization import normalize_packed_heads_
    except ImportError:
        return False
    normalize_packed_heads_(packed, keys_only=keys_only)
    observe("packed_k_norm" if keys_only else "unit_rms", "triton")
    return True


def try_head_rms_norm(
    x, weight, eps, *, rope=None, sequence_dim=-2, interleaved=False,
    fp32_rotation=False, output_dtype=None, norm_first=False, _inplace=False,
):
    """Read strided projected heads directly, including K views of packed K/V."""
    output_dtype = x.dtype if output_dtype is None else output_dtype
    if (
        not can_fuse(x) or x.dtype not in _DTYPES or output_dtype not in _DTYPES
        or (_inplace and x.dtype != output_dtype)
        or not 1 <= x.ndim <= 5
        or x.size(-1) not in ((16, 32, 64, 128) if HAS_FUSED_RMS_NORM else (16,))
        or (weight is not None and (
            weight.device != x.device or weight.shape != (x.size(-1),)
            or not weight.is_contiguous() or weight.dtype not in _DTYPES
        ))
        # The strided kernel uses 32-bit offsets.
        or not 0 < x.numel() < 2**31
        or x.untyped_storage().nbytes() // x.element_size() >= 2**31
    ):
        return None
    if rope is not None and (
        sequence_dim not in (-2, -3) or x.ndim < -sequence_dim or len(rope) != 2 or any(
            t.device != x.device or t.dtype not in (output_dtype if norm_first else x.dtype, torch.float32)
            or not t.is_contiguous() or t.shape != (x.size(sequence_dim), x.size(-1) // 2)
            for t in rope
        ) or rope[0].dtype != rope[1].dtype
    ):
        return None
    kernels = _triton_kernels()
    if kernels is None:
        return None
    if eps is None:
        eps = torch.finfo(torch.float32).eps
    result = kernels.head_norm(
        x, weight, eps, rope=rope, vectorized=HAS_FUSED_RMS_NORM,
        sequence_dim=sequence_dim, interleaved=interleaved,
        fp32_rotation=fp32_rotation, output_dtype=output_dtype, norm_first=norm_first,
        inplace=_inplace,
    )
    observe("rmsnorm", "triton")
    if rope is not None:
        observe("rotary", "triton")
        observe("rmsnorm_rotary" if norm_first else "rotary_rmsnorm", "triton")
    return result


@lru_cache(maxsize=32)
def _autocast_output_dtype(device, dtype, weight_dtype, amp_dtype):
    # PyTorch 2.12 added rms_norm to the CUDA autocast fp32 list. Match the
    # installed torch policy once per dtype combination without synchronizing the GPU.
    probe = torch.ones(4, device=device, dtype=dtype)
    weight = None if weight_dtype is None else probe.to(weight_dtype)
    with torch.autocast("cuda", dtype=amp_dtype):
        return F.rms_norm(probe, (4,), weight, 1e-6).dtype


def rmsnorm_output_dtype(x, weight):
    """Follow the installed PyTorch's CUDA autocast policy for native RMSNorm."""
    if x.is_cuda and x.dtype != torch.float32 and torch.is_autocast_enabled("cuda"):
        return _autocast_output_dtype(
            x.device, x.dtype, None if weight is None else weight.dtype, torch.get_autocast_dtype("cuda")
        )
    return x.dtype


def _can_use_triton(x, weight, rope):
    if not can_fuse(x) or not x.ndim:
        return False
    width = x.size(-1)
    return (
        x.dtype in _DTYPES
        and 4 <= width <= 4096
        and width & (width - 1) == 0
        and (
            weight is None
            or (
                weight.device == x.device
                and weight.dtype in _DTYPES
                and weight.shape == (width,)
            )
        )
        and (
            rope is None
            or (
                x.ndim >= 3
                and len(rope) == 2
                and all(
                    t.device == x.device
                    and t.dtype == x.dtype
                    and t.shape == (x.size(-3), width // 2)
                    for t in rope
                )
            )
        )
        and _triton_kernels() is not None
    )


_CUSTOM = {}


def register_rmsnorm_backend(name, function):
    """Register fn(x, weight, eps, *, output_dtype, rope) for last-axis normalization."""
    if (
        not isinstance(name, str)
        or not name.strip()
        or name in rmsnorm_backends()
        or not callable(function)
    ):
        raise ValueError(f"Invalid or already registered RMSNorm backend: {name!r}")
    _CUSTOM[name] = function


def rmsnorm_backends():
    return ("torch", "triton", "auto", *sorted(_CUSTOM))


def try_grid_rms_norm(x, norm, *, prefix=None):
    """Normalize a large FP32 grid, optionally packing an already normalized token prefix.

    For plain PyTorch modules in an opted-in inference path. Leave small grids,
    observed modules and custom forwards to the caller's original implementation.
    """
    if (
        not x.is_cuda or x.dtype != torch.float32 or x.numel() < _MIN_GRID_ELEMENTS
        or not is_feature_grid(x) or x.size(-1) not in (128, 256, 512, 1024)
        or (prefix is None and x.is_contiguous())
        or not can_inline_forward(norm, nn.RMSNorm)
        or norm.normalized_shape != x.shape[-1:] or norm.eps is None
        or (norm.weight is not None and (
            norm.weight.dtype != x.dtype or norm.weight.is_neg() or not norm.weight.is_contiguous()
        ))
        or not _can_use_triton(x, norm.weight, None)
    ):
        return None
    if prefix is not None and (
        prefix.shape[:-2] != x.shape[:-2] or prefix.shape[-1] != x.shape[-1]
        or prefix.dtype != x.dtype or prefix.device != x.device
    ):
        return None
    result = _triton_kernels().rmsnorm_cast(
        x, norm.weight, norm.eps, output_dtype=x.dtype, rope=None, prefix=prefix,
    )
    observe("rmsnorm", "triton")
    return result


def rms_norm(
    x, weight=None, eps=None, *, backend="torch", output_dtype=None, rope=None
):
    """Normalize the last axis. None as output dtype requests PyTorch's native behavior."""
    if backend in ("auto", "triton"):
        if output_dtype is not None and x.ndim >= 3 and not x.is_contiguous():
            # Packed Q/K views can be normalized directly, with or without RoPE.
            result = try_head_rms_norm(
                x, weight, eps, rope=rope, sequence_dim=-3, output_dtype=output_dtype,
            )
            if result is not None:
                return result
        if _can_use_triton(x, weight, rope):
            backend = "triton"
        elif backend == "auto":
            backend = "torch"
        else:
            raise RuntimeError(
                f"Triton RMSNorm cannot run on {x.device} with shape {tuple(x.shape)}, "
                f"{x.dtype}, grad_enabled={torch.is_grad_enabled()}. "
                "It requires Triton and eager NVIDIA GPU inference (compute capability 8.0+) with FP16/BF16/FP32 "
                "and a power-of-two last dimension from 4 to 4096."
            )
    if backend == "torch":
        fn = _torch_norm
    elif backend == "triton":
        fn = _triton_kernels().rmsnorm_cast
        if output_dtype is None:
            output_dtype = rmsnorm_output_dtype(x, weight)
        # Context-only Kumo passes have no query rows. A zero-sized launch is invalid.
        if x.numel() == 0:
            return torch.empty_like(x, dtype=output_dtype)
        if eps is None:
            eps = torch.finfo(torch.float32).eps
    else:
        fn = _CUSTOM[backend]
    result = fn(x, weight, eps, output_dtype=output_dtype, rope=rope)
    observe("rmsnorm", backend)
    if rope is not None and backend == "triton":
        observe("rotary", "triton")
        observe("rotary_rmsnorm", "triton")
    return result


def rotary_rms_norm(
    x, tables, weight=None, eps=None, *, sequence_dim=-3, interleaved=False,
    fp32_rotation=False, output_dtype=None, backend="torch", rotary_backend=None, norm_first=False,
):
    """Apply RoPE and per-head RMSNorm in the order specified by the checkpoint.

    Use axis -3 for [..., tokens, heads, width] and -2 for [..., heads, tokens, width].
    By default the rotated head and output have the projection dtype. Set
    fp32_rotation=True to keep the intermediate in FP32. With norm_first=True
    the norm writes output_dtype before rotation. Tables have half head width.
    """
    if sequence_dim not in (-3, -2) or x.ndim < -sequence_dim:
        raise ValueError("Expected a token axis at -3 or -2")
    if norm_first and fp32_rotation:
        raise ValueError("For norm_first use output_dtype=torch.float32 to rotate in FP32")
    if rotary_backend is None:
        rotary_backend = backend if backend in ("auto", "triton") else "torch"
    output_dtype = x.dtype if output_dtype is None else output_dtype
    if backend in ("auto", "triton") and rotary_backend in ("auto", "triton"):
        if (
            not norm_first and backend == rotary_backend and sequence_dim == -3
            and not interleaved and not fp32_rotation and all(t.dtype == x.dtype for t in tables)
        ):
            # Token-major models can use the standard RMSNorm dispatch.
            return rms_norm(x, weight, eps, backend=backend, output_dtype=output_dtype, rope=tables)
        result = try_head_rms_norm(
            x, weight, eps, rope=tables, sequence_dim=sequence_dim, interleaved=interleaved,
            fp32_rotation=fp32_rotation, output_dtype=output_dtype, norm_first=norm_first,
        )
        if result is not None:
            return result
    if norm_first:
        normalized = rms_norm(x, weight, eps, backend=backend, output_dtype=output_dtype)
        return apply_rotary(
            normalized, tables, interleaved=interleaved, sequence_dim=sequence_dim, backend=rotary_backend,
        )
    rotated = apply_rotary(
        x.float() if fp32_rotation else x, tables,
        interleaved=interleaved, sequence_dim=sequence_dim, backend=rotary_backend,
    )
    return rms_norm(rotated, weight, eps, backend=backend, output_dtype=output_dtype)


class RMSNorm(nn.RMSNorm):
    """Same checkpoint parameters as nn.RMSNorm; select the backend per model."""

    rmsnorm_backend = "torch"

    def forward(self, x):
        return rms_norm(x, self.weight, self.eps, backend=self.rmsnorm_backend)


def inference_autocast_dtype(x):
    """Return the CUDA autocast output dtype used by SDM during inference."""
    if (
        x.is_cuda
        and torch.is_autocast_enabled("cuda")
        and not torch.is_grad_enabled()
        and x.dtype in _DTYPES
    ):
        return torch.get_autocast_dtype("cuda")
    return None


def try_packed_key_norm_(kv, heads, eps, *, backend, inv_freq=None, position_dtype=None):
    """Normalize only K in a fresh linear projection [..., rows, 2 * width].

    The two returned views share the projection. Never pass a stored cache or
    caller-owned input here. A failed dispatch leaves the projection untouched.
    """
    if (
        backend not in ("auto", "triton") or not can_fuse(kv)
        or inference_autocast_dtype(kv) != kv.dtype or not kv.is_contiguous()
        or not 2 <= kv.ndim <= 4 or not kv.numel()
    ):
        return None
    key, value = kv.unflatten(-1, (2, heads, -1)).unbind(-3)
    rope = None if inv_freq is None else rotary_tables(key, inv_freq, position_dtype=position_dtype)
    if try_head_rms_norm(key, None, eps, rope=rope, sequence_dim=-3, _inplace=True) is None:
        return None
    return key, value


def autocast_rms_norm(x, weight, eps, *, backend, rope=None):
    """SDM-style fusion only under CUDA inference autocast in automatic mode."""
    dtype = inference_autocast_dtype(x)
    if backend == "auto" and dtype is None:
        backend = "torch"
    return rms_norm(x, weight, eps, backend=backend, output_dtype=dtype, rope=rope)


class AutocastRMSNorm(RMSNorm):
    def forward(self, x, *, rope=None):
        return autocast_rms_norm(
            x, self.weight, self.eps, backend=self.rmsnorm_backend, rope=rope
        )


def configure_rmsnorm(network, backend):
    configure_operators(network, rmsnorm_backend=backend)


def folded_rms_norm(x, eps=None, *, output_dtype=None, out=None, backend="torch"):
    """Weight-free RMSNorm when the gain is folded into the next projection.

    A supplied output buffer belongs to the caller and must have separate storage.
    Strided 3D batches are read in place when channels are contiguous.
    """
    dtype = output_dtype or x.dtype
    acc = torch.float64 if x.dtype == torch.float64 else torch.float32
    eps = torch.finfo(acc).eps if eps is None else float(eps)
    if out is not None and (out.device != x.device or out.dtype != dtype or out.shape != x.shape):
        raise ValueError("Folded RMSNorm workspace must match shape, output dtype and device")
    width = x.size(-1)
    if backend in ("auto", "triton"):
        if (
            x.is_cuda and not torch.is_grad_enabled() and not torch.compiler.is_compiling()
            and x.numel() and x.dtype in _DTYPES and dtype in _DTYPES
            and width <= 1024 and not width & (width - 1)
            and (x.is_contiguous() or (x.ndim == 3 and x.stride(-1) == 1 and x.size(0) <= 65535))
            and (out is None or out.is_contiguous()) and _triton_kernels() is not None
        ):
            if out is None:
                out = x.new_empty(x.shape, dtype=dtype)
            observe("rmsnorm", "triton")
            return _triton_kernels().folded(x, out, eps)
        if backend == "triton":
            raise RuntimeError("Triton folded RMSNorm requires compatible CUDA inference tensors")
    elif backend != "torch":
        raise ValueError(f"Unknown folded RMSNorm backend {backend!r}")
    observe("rmsnorm", "torch")
    result = F.rms_norm(x.to(acc), (width,), None, eps).to(dtype)
    return result if out is None else out.copy_(result)

# Adapted from Inpriora (dde547d), Copyright 2026 Ant Group. See ../models/inpriora/NOTICE.
"""SwiGLU dispatch for split and packed projections, with an eager autograd path."""

from functools import cache

import torch
from torch import Tensor
from torch.nn import functional as F

from ..kernels.triton import can_fuse
from ._backends import FUSION_BACKENDS, observe


@cache
def _kernel():
    try:
        from ..kernels.triton.swiglu import swiglu
    except ImportError:
        return None
    return swiglu


def _eligible(x):
    return (
        can_fuse(x)
        and x.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and x.is_contiguous()
        and x.numel() > 0
        and _kernel() is not None
    )


def _check_fallback(backend):
    if backend == "triton":
        raise RuntimeError("Triton SwiGLU requires supported contiguous CUDA projections in inference mode")
    if backend not in FUSION_BACKENDS:
        raise ValueError(f"Unknown SwiGLU backend {backend!r}")


def try_silu_mul(gate, value, *, bf16_workspace=False):
    """Try a split projection. Only pass a private, disposable FP16 value as BF16 workspace."""
    if (
        not _eligible(gate)
        or value.device != gate.device
        or value.dtype != gate.dtype
        or value.shape != gate.shape
        or not value.is_contiguous()
    ):
        return None
    if bf16_workspace:
        if value.dtype != torch.float16:
            return None
        # Multiply in FP32 before casting to BF16 to avoid overflowing FP16.
        out = value.view(torch.bfloat16)
    else:
        out = torch.empty_like(gate)
    observe("swiglu", "triton")
    return _kernel()(gate, value, out, round_silu=not bf16_workspace)


def silu_mul(gate: Tensor, value: Tensor, *, backend="torch") -> Tensor:
    """Apply SiLU to the gate, then multiply by the separate value projection."""
    if backend != "torch":
        if backend in ("auto", "triton"):
            result = try_silu_mul(gate, value)
            if result is not None:
                return result
        _check_fallback(backend)
    observe("swiglu", "torch")
    return F.silu(gate) * value


def triton_swiglu(packed: Tensor, *, gate_first: bool, round_silu=False) -> Tensor | None:
    """Try packed projections. The fast FP32 product rounds once on store."""
    if (
        not _eligible(packed) or not packed.ndim or packed.size(-1) % 2
        or packed.size(-1) > 8192
        or (not round_silu and packed.dtype == torch.float32)
    ):
        return None
    width = packed.size(-1) // 2
    out = packed.new_empty((*packed.shape[:-1], width))
    observe("swiglu", "triton")
    return _kernel()(
        packed, packed, out, packed_width=width, gate_first=gate_first,
        round_silu=round_silu,
    )


def packed_swiglu(packed: Tensor, *, gate_first: bool, backend="torch", round_silu=False) -> Tensor:
    """Apply SwiGLU in either layout. Set round_silu for ATen-style Triton rounding."""
    if not packed.ndim or packed.size(-1) % 2:
        raise ValueError("Packed SwiGLU requires two equal-width projections")
    if backend != "torch":
        if backend in ("auto", "triton"):
            result = triton_swiglu(packed, gate_first=gate_first, round_silu=round_silu)
            if result is not None:
                return result
        _check_fallback(backend)
    first, second = packed.chunk(2, dim=-1)
    return silu_mul(first, second) if gate_first else silu_mul(second, first)

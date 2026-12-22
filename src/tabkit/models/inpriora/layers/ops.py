# Adapted from Inpriora (dde547d), Copyright 2026 Ant Group. See ../NOTICE.
# Supports the library attention dispatcher after query scaling.
"""Low-level numerical operations."""

from __future__ import annotations

import os
from contextlib import contextmanager
from typing import Iterator, Optional

import torch
from torch import Tensor

from ....compilation import compile_region
from ....modeling_outputs import record_attention_heads
from ....nn.attention import (
    DEFAULT_FP8_MIN_CONTEXT,
    attend_context_heads,
    batched_sdpa,
    record_attention_call,
)
from ....nn.kv_cache import QuantizedProjection
from ....nn.rmsnorm import rms_norm as dispatch_rms_norm
from ....nn.swiglu import packed_swiglu

#: Kernel limits: short per-row attention runs directly, and large batches are chunked.
_SMALL_ATTENTION_SEQ = 16


@compile_region
def _sdpa(query: Tensor, key: Tensor, value: Tensor) -> Tensor:
    if (
        query.shape[-2] <= _SMALL_ATTENTION_SEQ
        and key.shape[-2] <= _SMALL_ATTENTION_SEQ
    ):
        scale = query.shape[-1] ** -0.5
        scores = torch.matmul(query.float(), key.float().transpose(-2, -1)) * scale
        weights = torch.softmax(scores, dim=-1).to(value.dtype)
        return torch.matmul(weights, value)
    return batched_sdpa(query, key, value)


def triton_disabled() -> bool:
    return os.environ.get("INPRIORA_DISABLE_TRITON", "").lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def eligible_for_fusion(value):
    """Extra conditions imposed by the upstream Inpriora kernel."""
    return (
        value.is_cuda
        and value.dtype in (torch.float16, torch.bfloat16)
        and value.numel() > 0
        and value.size(-1) >= 16
        and not triton_disabled()
    )


def rms_norm(
    value: Tensor,
    weight: Optional[Tensor] = None,
    eps: float = 1e-6,
    *,
    backend="torch",
) -> Tensor:
    """Inpriora accumulates half inputs in fp32 and returns their original dtype."""
    if backend == "auto" and not eligible_for_fusion(value):
        backend = "torch"
    return dispatch_rms_norm(
        value, weight, eps, backend=backend, output_dtype=value.dtype
    )


def swiglu(packed: Tensor, *, backend="torch") -> Tensor:
    """Apply ``value * silu(gate)`` to a packed ``(..., 2H)`` tensor."""
    if backend == "auto" and triton_disabled():
        backend = "torch"
    return packed_swiglu(packed, gate_first=False, backend=backend)


def attend(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    scaling=None,
    backend="native",
    chunk_size=256,
    rmsnorm_backend="torch",
    *,
    site=None,
    readout=None,
    scale_cache=None,
    calibration_rows=0,
    fp8_min_context=DEFAULT_FP8_MIN_CONTEXT,
) -> Tensor:
    """Apply head-wise RMS normalization and scaled dot-product attention."""
    output_shape = query.shape
    query = query.reshape(-1, *output_shape[-3:])
    query = rms_norm(query, backend=rmsnorm_backend)
    if isinstance(key, QuantizedProjection):
        # Packed ICL keys were normalized before quantization at context creation.
        if backend == "native":
            backend = "sdpa"
    else:
        key = key.reshape(-1, *key.shape[-3:])
        value = value.reshape(-1, *value.shape[-3:])
        key = rms_norm(key, backend=rmsnorm_backend)
    if scaling is not None:
        query = scaling(query, key.shape[-2])
    if readout is not None:
        record_attention_heads(readout, query, key, backend=backend)
    if site is None:
        return _sdpa(query, key, value).view(output_shape)
    if backend == "native":
        if max(query.size(-2), key.size(-2)) <= _SMALL_ATTENTION_SEQ:
            record_attention_call(site, "math", q=query, k=key, v=value)
            return _sdpa(query, key, value).view(output_shape)
        backend = "sdpa"
    result = attend_context_heads(
        backend, query, key, value, site=site, chunk_size=chunk_size,
        scale_cache=scale_cache, calibration_rows=calibration_rows,
        fp8_min_context=fp8_min_context,
    )
    return result.reshape(output_shape)


@contextmanager
def ieee_matmul() -> Iterator[None]:
    """Temporarily disable TF32 matmuls for exact fp32 statistics."""
    previous = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous

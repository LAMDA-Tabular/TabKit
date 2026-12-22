# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright (c) 2026 Neuralk-AI
# SPDX-License-Identifier: Apache-2.0
# Log-length scaling adapted from Kumo-Tabular and Seldon.
"""Log-length query scaling and optional fusion with per-head normalization."""

from functools import cache

import torch
from torch import nn

from ..kernels.triton import can_fuse
from ._backends import has_forward_hooks, observe
from .rmsnorm import HAS_FUSED_RMS_NORM, inference_autocast_dtype


def scale_query(q, length, head_scale, gate=None, *, heads_first=False):
    """Apply the log gain in the query dtype before the optional learned gate."""
    log_length = q.new_full((), max(1, length), dtype=torch.float32).log().to(q.dtype)
    shape = (-1, 1, 1) if heads_first else (-1, 1)
    scaled = q * log_length * head_scale.to(q.dtype).view(shape)
    return scaled if gate is None else scaled * (1 + gate(q).tanh())


@cache
def _kernel():
    try:
        from ..kernels.triton.query import scaled_query
    except ImportError:
        return None
    return scaled_query


def _gate_parameters(gate, width):
    if type(gate) is nn.Sequential:
        if (
            len(gate) != 3 or type(gate[1]) is not nn.GELU or gate[1].approximate != "none"
            or has_forward_hooks(gate) or has_forward_hooks(gate[1])
        ):
            return None
        first, last = gate[0], gate[2]
    elif isinstance(gate, tuple) and len(gate) == 2:
        first, last = gate
    else:
        return None
    for layer, shape in ((first, (64, width)), (last, (width, 64))):
        if (
            type(layer) is not nn.Linear or has_forward_hooks(layer)
            or layer.weight.shape != shape or layer.bias is None or layer.bias.shape != (shape[0],)
        ):
            return None
    return first.weight, first.bias, last.weight, last.bias


def try_scaled_query(x, head_scale, length, *, backend, rope=None, gate=None, fp32=False):
    """RoPE, weight-free RMSNorm (eps 1e-6), log gain and optional GELU gate.

    Input and output end in [positions, heads, channels]. The key projection
    has no gain or gate and continues to use the shared head norm.
    """
    if (
        backend not in ("auto", "triton") or not can_fuse(x) or not HAS_FUSED_RMS_NORM
        or x.ndim < 3 or not x.numel() or not x.is_contiguous()
        or x.dtype not in (torch.float16, torch.bfloat16) or inference_autocast_dtype(x) != x.dtype
        or x.size(-1) not in (16, 32, 64, 128) or head_scale.shape != (x.size(-2),)
        or type(length) is not int
    ):
        return None
    if rope is not None and (len(rope) != 2 or any(
        t.shape != (x.size(-3), x.size(-1) // 2) or not t.is_contiguous()
        or t.device != x.device or t.dtype != (torch.float32 if fp32 else x.dtype) for t in rope
    )):
        return None
    params = () if gate is None else _gate_parameters(gate, x.size(-1))
    if params is None or any(
        p.device != x.device or not p.is_contiguous() or p.dtype != torch.float32
        for p in (head_scale, *params)
    ):
        return None
    kernel = _kernel()
    if kernel is None:
        return None
    result = kernel(x, head_scale, length, rope, params, fp32)
    observe("rmsnorm", "triton")
    if rope is not None:
        observe("rotary", "triton")
        observe("rotary_rmsnorm", "triton")
    observe("gated_query" if gate is not None else "scaled_query", "triton")
    return result

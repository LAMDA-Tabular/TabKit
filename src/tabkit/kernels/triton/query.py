"""Projected queries with optional rotary embedding and learned log-length gain."""

import math

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from .rmsnorm import _head_scale
from .rotary import rotate_half


@triton.jit
def _gate(q, w1, b1, w2, b2, width: tl.constexpr, dtype: tl.constexpr):
    # Mirror autocast Linear -> exact GELU -> Linear, including both round trips.
    c = tl.arange(0, width)
    j = tl.arange(0, 64)
    wi = tl.load(w1 + c[:, None] + j[None, :] * width).to(dtype)
    hidden = tl.dot(q.to(dtype), wi) + tl.load(b1 + j).to(dtype).to(tl.float32)[None, :]
    h = hidden.to(dtype).to(tl.float32)
    h = 0.5 * h * (1.0 + libdevice.erf(h * 0.7071067811865476))
    wo = tl.load(w2 + j[:, None] + c[None, :] * 64).to(dtype)
    gate = tl.dot(h.to(dtype), wo) + tl.load(b2 + c).to(dtype).to(tl.float32)[None, :]
    return libdevice.tanh(gate.to(dtype).to(tl.float32))


@triton.jit(do_not_specialize=["rows", "positions", "log_length"])
def _scaled_query(x, gain, cos, sin, w1, b1, w2, b2, out, rows, positions, log_length,
                  heads: tl.constexpr, width: tl.constexpr, fp32: tl.constexpr):
    row = tl.program_id(0).to(tl.int64) * 16 + tl.arange(0, 16)
    offset = row[:, None] * width + tl.arange(0, width)[None, :]
    mask = row[:, None] < rows
    value = tl.load(x + offset, mask, 0.).to(tl.float32)
    dtype: tl.constexpr = x.dtype.element_ty
    if cos is not None:
        value = rotate_half(value, cos, sin, row // heads % positions, 16, width,
                            tl.float32 if fp32 else dtype, True)
    q = value * _head_scale(value, 1e-6, width, True)[:, None]
    scale = tl.load(gain + row % heads).to(tl.float32)[:, None]
    if fp32:
        # EXAONE keeps the gain and query in float until the attention call.
        scale = scale * log_length
        if w1 is not None:
            scale = scale * (1.0 + _gate(q, w1, b1, w2, b2, width, dtype))
        result = q * scale
    else:
        # Kumo and Seldon round each product in the autocast dtype.
        scaled = (q.to(dtype).to(tl.float32) * log_length.to(dtype).to(tl.float32)).to(dtype)
        result = (scaled.to(tl.float32) * scale.to(dtype).to(tl.float32)).to(dtype)
        if w1 is not None:
            gate = _gate(q, w1, b1, w2, b2, width, dtype)
            factor = (1.0 + gate.to(dtype).to(tl.float32)).to(dtype)
            result = (result.to(tl.float32) * factor.to(tl.float32)).to(dtype)
    tl.store(out + offset, result, mask)


def scaled_query(x, head_scale, length, rope, gate, fp32):
    positions, heads, width = x.shape[-3:]
    rows = x.numel() // width
    out = torch.empty_like(x)
    with torch.cuda.device(x.device):
        _scaled_query[(triton.cdiv(rows, 16),)](
            x, head_scale, *(rope or (None, None)), *(gate or (None,) * 4),
            out, rows, positions, math.log(max(1, length)), heads, width, fp32,
            num_warps=1, enable_fp_fusion=False,
        )
    return out

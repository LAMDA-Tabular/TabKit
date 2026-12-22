"""CUDA LayerNorm, preserving vectorized FP32 reduction and autocast semantics."""
import torch
import triton
import triton.language as tl

from ._reductions import add_residual, four_values, peer, split_channels


@triton.jit
def _online(value, mean, variance, reciprocal: tl.constexpr):
    delta = value - mean
    mean = tl.fma(delta, reciprocal, mean)
    return mean, tl.fma(delta, value - mean, variance)


@triton.jit
def _merge(mean, variance, offset: tl.constexpr, count: tl.constexpr,
           R: tl.constexpr, groups: tl.constexpr):
    other_mean = peer(mean, offset, R, groups)
    other_variance = peer(variance, offset, R, groups)
    delta = mean - other_mean
    mean = tl.fma(0.5, other_mean, 0.5 * mean)
    variance = tl.fma(delta * delta, count * 0.5, other_variance + variance)
    return mean, variance


@triton.jit
def _layer_norm(x, w, bias, out, update, residual, rows, D: tl.constexpr, eps: tl.constexpr,
                R: tl.constexpr, HAS_BIAS: tl.constexpr):
    row = tl.program_id(0) * R + tl.arange(0, R)
    col = tl.arange(0, D)
    valid = row[:, None] < rows
    offset = row.to(tl.int64)[:, None] * D + col[None, :]
    value = tl.load(x + offset, valid, 0.).to(tl.float32)
    if update is not None:
        value = add_residual(value, update, residual, offset, valid)
    # ATen's 128 lanes each process two groups of four for width 1024.
    lanes: tl.constexpr = 128 if D == 1024 else D // 4
    if D == 1024:
        left, right = split_channels(value, R, D)
        a, b, c, d = four_values(left, R, D // 2)
    else:
        a, b, c, d = four_values(value, R, D)
    mean, variance = _online(b, a, tl.full((R, lanes), 0, tl.float32), 0.5)
    mean, variance = _online(c, mean, variance, 1.0 / 3)
    mean, variance = _online(d, mean, variance, 0.25)
    if D == 1024:
        a, b, c, d = four_values(right, R, D // 2)
        mean, variance = _online(a, mean, variance, 0.2)
        mean, variance = _online(b, mean, variance, 1.0 / 6)
        mean, variance = _online(c, mean, variance, 1.0 / 7)
        mean, variance = _online(d, mean, variance, 0.125)
    # Reduce each warp, then merge its leaders. Width 64 uses half a warp.
    active: tl.constexpr = 16 if lanes == 16 else 32
    count: tl.constexpr = D // lanes
    for i in tl.static_range(active.bit_length() - 1):
        mean, variance = _merge(mean, variance, (active // 2) >> i, count << i, R, lanes)
    for i in tl.static_range((lanes // active).bit_length() - 1):
        mean, variance = _merge(mean, variance, (lanes // 2) >> i, (active * count) << i, R, lanes)
    first = tl.arange(0, lanes)[None, :] == 0
    mean_row = tl.sum(tl.where(first, mean, 0.), 1)
    var_row = tl.sum(tl.where(first, variance, 0.), 1) / D
    norm = (value - mean_row[:, None]) * tl.rsqrt(var_row + eps)[:, None]
    gain = tl.load(w + col)[None, :]
    if HAS_BIAS:
        norm = tl.fma(gain, norm, tl.load(bias + col)[None, :])
    else:
        norm *= gain
    tl.store(out + offset, norm, valid)


@triton.jit
def _layer_norm_kernel(x, w, b, out, rows, D: tl.constexpr, eps: tl.constexpr,
                       BR: tl.constexpr):
    row = tl.program_id(0) * BR + tl.arange(0, BR)
    cols = tl.arange(0, D)
    valid = row[:, None] < rows
    offset = row[:, None].to(tl.int64) * D + cols[None, :]
    value = tl.load(x + offset, mask=valid, other=0.0).to(tl.float32)
    mean = tl.sum(value, 1) / D
    centered = value - mean[:, None]
    var = tl.sum(centered * centered, 1) / D
    scale = tl.rsqrt(var + eps)[:, None]
    value = centered * scale
    value = value * tl.load(w + cols).to(tl.float32) + tl.load(b + cols).to(tl.float32)
    tl.store(out + offset, value, mask=valid)


def layer_norm(x, weight, bias, eps, *, half_output=False, update=None, residual=None):
    dim = x.size(-1)
    rows = x.numel() // dim
    out = torch.empty_like(x, dtype=x.dtype if half_output else torch.float32)
    with torch.cuda.device(x.device):
        if half_output:
            _layer_norm_kernel[(triton.cdiv(rows, 8),)](
                x, weight, bias, out, rows, dim, eps, 8, num_warps=4 if dim <= 256 else 8,
            )
        else:
            _layer_norm[(triton.cdiv(rows, 4),)](
                x, weight, bias, out, update, residual, rows, dim, eps, 4, bias is not None,
                enable_fp_fusion=False, num_warps=4,
            )
    return out

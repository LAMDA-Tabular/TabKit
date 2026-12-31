"""CUDA LayerNorm, preserving vectorized FP32 reduction and autocast semantics."""
import torch
import triton
import triton.language as tl

from ._reductions import add_residual, four_values, grid_layout, peer, row_offsets, split_channels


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


@triton.jit(do_not_specialize=["rows", "groups", "tokens", "sb", "sg", "st"])
def _layer_norm(x, w, bias, out, update, residual, rows, groups, tokens, sb, sg, st,
                D: tl.constexpr, eps: tl.constexpr,
                R: tl.constexpr, HAS_BIAS: tl.constexpr):
    row = tl.program_id(0).to(tl.int64) * R + tl.arange(0, R)
    col = tl.arange(0, D)
    valid = row[:, None] < rows
    offset = row[:, None] * D + col[None, :]
    src = row_offsets(row, D, groups, tokens, sb, sg, st)
    value = tl.load(x + src[:, None] + col[None, :], valid, 0.).to(tl.float32)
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


def layer_norm(x, weight, bias, eps, *, update=None, residual=None, output_dtype=torch.float32):
    dim = x.size(-1)
    rows = x.numel() // dim
    # Round only on store. The reduction and residual keep their own precision.
    out = torch.empty_like(x, dtype=output_dtype, memory_format=torch.contiguous_format)
    with torch.cuda.device(x.device):
        _layer_norm[(triton.cdiv(rows, 4),)](
            x, weight, bias, out, update, residual, rows, *grid_layout(x), dim, eps, 4, bias is not None,
            enable_fp_fusion=False, num_warps=4,
        )
    return out

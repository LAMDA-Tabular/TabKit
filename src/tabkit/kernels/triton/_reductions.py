"""Four-channel lane groups and warp shuffles for ATen-style normalization."""

import triton
import triton.language as tl


def grid_layout(x, *, positions=False):
    """Keep the dense specialization free of division and stride arithmetic."""
    if x.is_contiguous():
        if not positions:
            return 1, 1, None, None, None
        strides = (None, None, None)
    else:
        strides = (0,) * (4 - x.ndim) + x.stride()[:-1]
    groups = x.size(-3) if x.ndim >= 3 else 1
    tokens = x.size(-2) if x.ndim >= 2 else 1
    return groups, tokens, *strides


@triton.jit
def row_offsets(row, width: tl.constexpr, groups, tokens, sb, sg, st):
    if st is None:
        offsets = row * width
    else:
        group = row // tokens
        offsets = (group // groups) * sb + (group % groups) * sg + (row % tokens) * st
    return offsets


@triton.jit
def add_residual(value, update, residual, offset, valid, store_offset=None):
    """Round the sum to its stored dtype before feeding the normalization."""
    branch = tl.load(update + offset, valid, 0.).to(tl.float32)
    summed = (value + branch).to(residual.dtype.element_ty)
    tl.store(residual + (offset if store_offset is None else store_offset), summed, valid)
    return summed.to(tl.float32)


@triton.jit
def four_values(x, R: tl.constexpr, D: tl.constexpr):
    even, odd = tl.split(tl.reshape(x, (R, D // 2, 2)))
    a, c = tl.split(tl.reshape(even, (R, D // 4, 2)))
    b, d = tl.split(tl.reshape(odd, (R, D // 4, 2)))
    return a, b, c, d


@triton.jit
def peer(value, offset: tl.constexpr, R: tl.constexpr, groups: tl.constexpr):
    index = tl.broadcast_to((tl.arange(0, groups) ^ offset)[None, :], (R, groups))
    return tl.gather(value, index, axis=1)


@triton.jit
def split_channels(x, rows: tl.constexpr, width: tl.constexpr):
    return tl.split(tl.permute(tl.reshape(x, (rows, 2, width // 2)), (0, 2, 1)))


@triton.jit
def lane_squares(value, rows: tl.constexpr, width: tl.constexpr):
    a, b, c, d = four_values(value, rows, width)
    return tl.fma(d, d, tl.fma(c, c, tl.fma(b, b, a * a)))


@triton.jit
def inverse_rms(value, width: tl.constexpr, eps):
    """FP32 row reduction for non-affine and fused residual normalization."""
    return tl.rsqrt(tl.sum(value * value, axis=1) / width + eps)

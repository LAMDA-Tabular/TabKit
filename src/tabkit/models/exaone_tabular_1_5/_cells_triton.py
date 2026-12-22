# Adapted from LG AI Research EXAONE-Tabular v1.5 (_cells_triton.py).
# Copyright (c) 2026 the LG AI Research. See LICENSE and NOTICE.
"""Fuse the released cell features, mixed-precision projection and label injection."""

import torch
import triton
import triton.language as tl
from triton.errors import TritonError
from triton.language.extra import libdevice


@triton.jit
def _rank(value, knots, lower, upper, count, steps, support):
    # Left insertion point, including duplicate knots and out-of-range queries.
    pos = tl.full(value.shape, 0, tl.int32)
    for i in range(steps):
        probe = pos + (1 << (steps - 1 - i))
        knot = tl.load(knots + probe - 1, probe <= count, float("inf"))
        pos = tl.where(knot < value, probe, pos)
    left = tl.maximum(pos - 1, 0)
    right = tl.minimum(pos, count - 1)
    a, b = tl.load(knots + left), tl.load(knots + right)
    lo, hi = tl.load(lower + right), tl.load(upper + right)
    base = tl.load(upper + left)
    fraction = tl.div_rn(value - a, tl.where(a == b, 1.0, b - a))
    rank = tl.where(value == b, (lo + hi) * 0.5, base + fraction * (lo - base))
    rank = tl.where(value < a, 0., tl.where(value > b, support, rank))
    return tl.div_rn(rank, support)


@triton.jit
def _project(features, weights, dim, acc):
    w = tl.load(weights + tl.arange(0, 32)[:, None] * 256 + dim[None, :])
    return tl.dot(features.to(tl.float16), w, acc)


@triton.jit(do_not_specialize=["rows", "columns", "count", "steps", "support"])
def _cells(X, FLAGS, MEAN, KNOTS, LOWER, UPPER, NUM, CAT, WEIGHTS, BIAS, LABELS, OUT,
           rows, columns, count, steps, support, BLOCK: tl.constexpr):
    # Each program handles one output feature of one member for a tile of rows.
    group = tl.program_id(1)
    batch, feature = group // columns, group % columns
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    active = row < rows
    index = batch.to(tl.int64) * rows + row
    channel = tl.arange(0, 32)
    dim = tl.arange(0, 256)
    num_sin = tl.zeros((BLOCK, 32), tl.float32)
    num_cos = tl.zeros((BLOCK, 32), tl.float32)
    cat_sin = tl.zeros((BLOCK, 32), tl.float32)
    cat_cos = tl.zeros((BLOCK, 32), tl.float32)
    tail = tl.zeros((BLOCK, 32), tl.float32)
    for p in tl.static_range(3):
        col = (feature + (1 << p)) % columns
        source = batch.to(tl.int64) * columns + col
        x = tl.load(X + index * columns + col, active, 0.)
        value = tl.where(tl.abs(x) < float("inf"), x, tl.load(MEAN + source))
        offset = source * count
        u = _rank(value, KNOTS + offset, LOWER + offset, UPPER + offset, count, steps, support)
        cat = tl.load(FLAGS + source) != 0
        freq = tl.where(cat, tl.load(CAT + p * 32 + channel), tl.load(NUM + p * 32 + channel))
        angle = value[:, None] * freq[None, :]
        sn, cs = libdevice.sin(angle), libdevice.cos(angle)
        num_sin += tl.where(cat, 0., sn)
        num_cos += tl.where(cat, 0., cs)
        cat_sin += tl.where(cat, sn, 0.)
        cat_cos += tl.where(cat, cs, 0.)
        # 24 rank harmonics, three values, three missing flags and two padding lanes.
        tail = tl.where((channel // 8 == p)[None, :], u[:, None], tail)
        tail = tl.where((channel == 24 + p)[None, :], value[:, None], tail)
        tail = tl.where((channel == 27 + p)[None, :], (x != x)[:, None].to(tl.float32), tail)
    phase = tail * ((channel % 4 + 1).to(tl.float32) * 3.141592653589793)[None, :]
    wave = tl.where((channel % 8 < 4)[None, :], libdevice.sin(phase), libdevice.cos(phase))
    tail = tl.where((channel < 24)[None, :], wave, tail)
    acc = tl.zeros((BLOCK, 256), tl.float32)
    acc = _project(num_sin, WEIGHTS, dim, acc)
    acc = _project(num_cos, WEIGHTS + 32 * 256, dim, acc)
    acc = _project(cat_sin, WEIGHTS + 64 * 256, dim, acc)
    acc = _project(cat_cos, WEIGHTS + 96 * 256, dim, acc)
    acc = _project(tail, WEIGHTS + 128 * 256, dim, acc)
    # F.linear rounds to the autocast dtype before adding FP32 support labels.
    result = (acc + tl.load(BIAS + dim)[None, :].to(tl.float32)).to(tl.float16).to(tl.float32)
    if LABELS is not None:
        label_row = batch.to(tl.int64) * support.to(tl.int64) + row
        result += tl.load(LABELS + label_row[:, None] * 256 + dim[None, :],
                          (row < support)[:, None], 0.)
    dest = (index * columns + feature)[:, None] * 256 + dim[None, :]
    tl.store(OUT + dest, result, active[:, None])


_unsupported = set()


def embed(x, flags, stats, support, weights, bias, numerical, categorical, labels):
    variant = (x.device, labels is not None)
    if variant in _unsupported:
        return None
    batch, rows, columns = x.shape
    count = stats[1].size(-1)
    block = 32
    out = x.new_empty((batch, rows, columns, 256))
    padded = torch.nn.functional.pad(weights, (0, 2)).T.half().contiguous()
    try:
        with torch.cuda.device(x.device):
            _cells[(triton.cdiv(rows, block), batch * columns)](
                x.contiguous(), flags.contiguous(), *(s.contiguous() for s in stats),
                numerical.contiguous(), categorical.contiguous(), padded, bias.half().contiguous(),
                labels.contiguous() if labels is not None else None, out,
                rows, columns, count, count.bit_length(), float(support), block,
                num_warps=4, enable_fp_fusion=False,
            )
    except TritonError:
        # An unsupported compiler target should not trigger a retry on every tile.
        _unsupported.add(variant)
        return None
    return out

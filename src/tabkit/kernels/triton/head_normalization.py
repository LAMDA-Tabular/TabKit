# Adapted from nums-ai/causilo (df37b36), Apache-2.0. See models/causilo_v1_5/NOTICE.
"""Unit-RMS normalization of packed FP16 attention heads, optionally skipping V."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from ._reductions import four_values


@triton.jit
def _sum_halves(values, heads: tl.constexpr, width: tl.constexpr):
    halves = tl.permute(tl.reshape(values, (heads, 2, width // 2)), (0, 2, 1))
    first, second = tl.split(halves)
    return first + second


@triton.jit
def _mean_squares(values, HEADS: tl.constexpr, WIDTH: tl.constexpr):
    square = values * values
    if WIDTH == 128:
        # PyTorch's vectorized input stage reduces four adjacent values per lane.
        a, b, c, d = four_values(square, HEADS, WIDTH)
        square = ((a + b) + c) + d
    elif WIDTH == 64:
        square = _sum_halves(square, HEADS, 64)
    if WIDTH >= 32:
        square = _sum_halves(square, HEADS, 32)
    if WIDTH >= 16:
        square = _sum_halves(square, HEADS, 16)
    for width in tl.static_range(3, 0, -1):
        square = _sum_halves(square, HEADS, 1 << width)
    return tl.reshape(square, (HEADS,)) * (1.0 / WIDTH)


@triton.jit(do_not_specialize=["head_count"])
def _normalize(
    PACKED, head_count, WIDTH: tl.constexpr, BLOCK_HEADS: tl.constexpr, EPS: tl.constexpr,
    KV_HEADS: tl.constexpr,
):
    # The flattened head grid can exceed two billion elements.
    heads = tl.program_id(0).to(tl.int64) * BLOCK_HEADS + tl.arange(0, BLOCK_HEADS)
    columns = tl.arange(0, WIDTH)
    # In [..., rows, 2, heads, width] each K group is followed by a V group.
    source = heads
    if KV_HEADS:
        source = heads + (heads // KV_HEADS) * KV_HEADS
    offsets = source[:, None] * WIDTH + columns[None, :]
    active = heads[:, None] < head_count
    values = tl.load(PACKED + offsets, active, other=0).to(tl.float32)
    squares = _mean_squares(values, BLOCK_HEADS, WIDTH)
    rms = tl.sqrt_rn(tl.maximum(squares, EPS, propagate_nan=tl.PropagateNan.ALL))
    tl.store(PACKED + offsets, tl.div_rn(values, rms[:, None]), active)


def normalize_packed_heads_(packed: torch.Tensor, *, keys_only=False) -> None:
    """Normalize a fresh contiguous projection in place, with a clamped RMS denominator."""
    width = packed.shape[-1]
    heads = packed.shape[-2] if keys_only else 0
    count = packed.numel() // (2 * width if keys_only else width)
    with torch.cuda.device(packed.device):
        _normalize[(triton.cdiv(count, 32),)](
            packed, count, width, 32, torch.finfo(torch.float32).eps, heads, enable_fp_fusion=False,
        )
    torch.autograd.graph.increment_version(packed)

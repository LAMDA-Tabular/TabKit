# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fused last-axis RMSNorm, adapted from NVIDIA structured-data-models 0.2.1."""

import torch
import triton
import triton.language as tl
from torch import Tensor

from . import is_feature_grid
from ._reductions import (
    add_residual, four_values, grid_layout, inverse_rms, lane_squares, peer, row_offsets, split_channels,
)
from .rotary import rotate_half, rotate_pair


@triton.jit
def _load_channel(x, cos, sin, update, offsets, dense, col, mask, position, channels: tl.constexpr):
    value = tl.load(x + offsets + col, mask, 0).to(tl.float32)
    if update is not None:
        value += tl.load(update + dense + col, mask, 0.).to(tl.float32)
    if cos is not None:
        other = tl.load(x + offsets + (col ^ (channels // 2)), mask, 0).to(tl.float32)
        value = rotate_pair(value, other, cos, sin, position, col, channels,
                            x.dtype.element_ty, True)
    return value


# Strided grid and prefix packing adapted from nums-ai/causilo (Apache-2.0).
# See models/causilo_v1_5/NOTICE.
@triton.jit(do_not_specialize=["rows", "groups", "tokens", "sb", "sg", "st"])
def _rmsnorm_cast_kernel(
    x_ptr,
    weight_ptr,
    cos_ptr,
    sin_ptr,
    out_ptr,
    update_ptr,
    residual_ptr,
    rows,
    groups,
    tokens,
    sb,
    sg,
    st,
    store_strided: tl.constexpr,
    prefix: tl.constexpr,
    channels: tl.constexpr,
    eps: tl.constexpr,
    block_rows: tl.constexpr,
) -> None:
    row = tl.program_id(0).to(tl.int64) * block_rows + tl.arange(0, block_rows)
    offsets = row_offsets(row, channels, groups, tokens, sb, sg, st)[:, None]
    dense = row[:, None] * channels
    dest = row + (row // tokens + 1) * prefix
    mask = row[:, None] < rows
    c = tl.arange(0, channels)[None, :]
    # In the rotary layout each sequence position is a group of heads.
    position = row // tokens % groups
    if channels >= 128:
        # Keep one four-channel group per lane, matching the reduction order
        # of the strided reference. Reassemble the loaded channels for output.
        group = tl.arange(0, channels // 4)[None, :] * 4
        a = _load_channel(x_ptr, cos_ptr, sin_ptr, update_ptr, offsets, dense, group, mask, position, channels)
        b = _load_channel(x_ptr, cos_ptr, sin_ptr, update_ptr, offsets, dense, group + 1, mask, position, channels)
        c2 = _load_channel(x_ptr, cos_ptr, sin_ptr, update_ptr, offsets, dense, group + 2, mask, position, channels)
        d = _load_channel(x_ptr, cos_ptr, sin_ptr, update_ptr, offsets, dense, group + 3, mask, position, channels)
        value = tl.reshape(tl.join(tl.join(a, c2), tl.join(b, d)), (block_rows, channels))
    else:
        value = tl.load(x_ptr + offsets + c, mask=mask, other=0).to(tl.float32)
        if cos_ptr is not None:
            value = rotate_half(value, cos_ptr, sin_ptr, position, block_rows, channels,
                                x_ptr.dtype.element_ty, True)
    if update_ptr is not None:
        dst = offsets if store_strided else dense
        if channels >= 128:
            value = value.to(residual_ptr.dtype.element_ty).to(tl.float32)
            tl.store(residual_ptr + dst + c, value, mask)
        else:
            value = add_residual(value, update_ptr, residual_ptr, dense + c, mask, dst + c)
    if channels == 1024:
        left, right = split_channels(value, block_rows, channels)
        total = lane_squares(left, block_rows, channels // 2)
        a, b, c2, d = four_values(right, block_rows, channels // 2)
        total = tl.fma(d, d, tl.fma(c2, c2, tl.fma(b, b, tl.fma(a, a, total))))
    else:
        total = lane_squares(value, block_rows, channels)
    if channels == 32:
        for shift in tl.static_range(2, -1, -1):
            total += peer(total, 1 << shift, block_rows, 8)
        total = tl.where(tl.arange(0, 8)[None, :] == 0, total, 0)
    variance = tl.sum(total, 1)
    value *= tl.rsqrt(variance[:, None] / channels + eps)
    if weight_ptr is not None:
        value *= tl.load(weight_ptr + c).to(tl.float32)
    tl.store(out_ptr + dest[:, None] * channels + c, value, mask=mask)


def rmsnorm_cast(
    x: Tensor,
    weight: Tensor | None,
    eps: float,
    *,
    output_dtype: torch.dtype,
    rope: tuple[Tensor, Tensor] | None,
    update=None,
    residual=None,
    prefix: Tensor | None = None,
) -> Tensor:
    # Keep one strided read. Seldon adds the grid to a dense attention output,
    # whereas Kumo writes the dense attention update back into the grid.
    if update is not None and not update.is_contiguous():
        x, update = update, x
    if not x.is_contiguous() and (rope is not None or not is_feature_grid(x)):
        x = x.contiguous()
    if weight is not None:
        weight = weight.contiguous()
    cos, sin = (None, None) if rope is None else (table.contiguous() for table in rope)
    channels = x.size(-1)
    rows = x.numel() // channels
    block_rows = 8
    grid = ((rows + block_rows - 1) // block_rows,)
    prefix_size = 0 if prefix is None else prefix.size(-2)
    if prefix is None:
        out = torch.empty_like(x, dtype=output_dtype, memory_format=torch.contiguous_format)
    else:
        out = x.new_empty((*x.shape[:-2], prefix_size + x.size(-2), channels), dtype=output_dtype)
        out[..., :prefix_size, :].copy_(prefix)
    with torch.cuda.device(x.device):
        _rmsnorm_cast_kernel[grid](
            x,
            weight,
            cos,
            sin,
            out,
            update,
            residual,
            rows,
            *grid_layout(x, positions=prefix is not None or rope is not None),
            residual is x and not x.is_contiguous(),
            prefix_size,
            channels,
            eps,
            block_rows,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return out


@triton.jit
def _head_scale(value, eps: tl.constexpr, width: tl.constexpr, vectorized: tl.constexpr):
    if vectorized:
        # Match ATen's four consecutive elements per lane, then descending shuffles.
        total = lane_squares(value, 16, width)
        for i in tl.static_range((width // 4).bit_length() - 1):
            total += peer(total, (width // 8) >> i, 16, width // 4)
        total = tl.sum(tl.where(tl.arange(0, width // 4)[None, :] == 0, total, 0.), 1)
    else:
        square = value * value
        for shift in tl.static_range(4):
            square += peer(square, 1 << shift, 16, width)
        total = tl.sum(tl.where(tl.arange(0, width)[None, :] == 0, square, 0.), 1)
    return tl.rsqrt(total / width + eps)


@triton.jit
def _head_norm(x, weight, cos, sin, out, rows, width: tl.constexpr, n1, n2, n3,
               s0, s1, s2, s3, s4: tl.constexpr, o0, o1, o2, o3, o4: tl.constexpr,
               eps: tl.constexpr, vectorized: tl.constexpr, sequence_dim: tl.constexpr,
               interleaved: tl.constexpr, fp32_rotation: tl.constexpr, norm_first: tl.constexpr):
    # Up to five dimensions. Read transposed heads directly, no contiguous copy.
    row = tl.program_id(0) * 16 + tl.arange(0, 16)
    i3 = row % n3
    i2 = row // n3 % n2
    i1 = row // (n3 * n2) % n1
    i0 = row // (n3 * n2 * n1)
    col = tl.arange(0, width)[None, :]
    valid = row[:, None] < rows
    src = (i0 * s0 + i1 * s1 + i2 * s2 + i3 * s3)[:, None] + col * s4
    value = tl.load(x + src, valid, 0.).to(tl.float32)
    if cos is not None and not norm_first:
        pos = i2 if sequence_dim == -3 else i3
        # EXAONE rotates in FP32. Other families round the rotated head back
        # to the projection dtype before normalizing it in FP32.
        dtype: tl.constexpr = tl.float32 if fp32_rotation else x.dtype.element_ty
        value = rotate_half(value, cos, sin, pos, 16, width, dtype,
                            cos.dtype.element_ty == dtype, interleaved)
    inv = _head_scale(value, eps, width, vectorized)
    value *= inv[:, None]
    if weight is not None:
        value *= tl.load(weight + col).to(tl.float32)
    if cos is not None and norm_first:
        pos = i2 if sequence_dim == -3 else i3
        # Keep the gain on the original channels and round at the norm boundary.
        norm_dtype: tl.constexpr = out.dtype.element_ty
        value = value.to(norm_dtype).to(tl.float32)
        value = rotate_half(value, cos, sin, pos, 16, width, norm_dtype,
                            cos.dtype.element_ty == norm_dtype, interleaved)
    dst = (i0 * o0 + i1 * o1 + i2 * o2 + i3 * o3)[:, None] + col * o4
    tl.store(out + dst, value, valid)


def head_norm(x, weight, eps, *, rope, vectorized, sequence_dim, interleaved, fp32_rotation,
              output_dtype, norm_first, inplace=False):
    cos, sin = (None, None) if rope is None else rope
    layout = torch.contiguous_format if vectorized or rope is not None else torch.preserve_format
    # Each program reads complete, disjoint heads before writing its result.
    out = x if inplace else torch.empty_like(x, memory_format=layout, dtype=output_dtype)
    shape = (1,) * (5 - x.ndim) + x.shape
    pad = (0,) * (5 - x.ndim)
    rows = x.numel() // x.size(-1)
    with torch.cuda.device(x.device):
        _head_norm[(triton.cdiv(rows, 16),)](
            x, weight, cos, sin, out, rows, x.size(-1), *shape[1:4],
            *pad, *x.stride(), *pad, *out.stride(), eps, vectorized,
            sequence_dim, interleaved, fp32_rotation, norm_first,
            enable_fp_fusion=False, num_warps=4,
        )
    if inplace:
        torch.autograd.graph.increment_version(x)
    return out


# Folded RMSNorm adapted from LightPFN 2.0.1 (Apache-2.0). See models/lightpfn_v2/NOTICE.
@triton.jit(do_not_specialize=["rows"])
def _folded(x, out, update, rows, eps, batch_stride, row_stride,
            width: tl.constexpr, block: tl.constexpr):
    batch = tl.program_id(1).to(tl.int64)
    row = tl.program_id(0).to(tl.int64) * block + tl.arange(0, block)
    col = tl.arange(0, width)[None, :]
    mask = row[:, None] < rows
    src = batch * batch_stride + row[:, None] * row_stride + col
    value = tl.load(x + src, mask, 0.).to(tl.float32)
    if update is not None:
        value = add_residual(value, update, x, src, mask)
    scale = inverse_rms(value, width, eps)
    dst = (batch * rows + row[:, None]) * width + col
    tl.store(out + dst, value * scale[:, None], mask)


def folded(x, out, eps, *, update=None):
    width = x.size(-1)
    if x.is_contiguous():
        batches, rows, batch_stride, row_stride = 1, x.numel() // width, 0, width
    else:
        batches, rows = x.shape[:2]
        batch_stride, row_stride = x.stride()[:2]
    block = 32 if width >= 512 else 64
    with torch.cuda.device(x.device):
        _folded[(triton.cdiv(rows, block), batches)](
            x, out, update, rows, eps, batch_stride, row_stride, width, block, num_warps=4,
        )
    return out

# SPDX-FileCopyrightText: Copyright 2026 Google LLC and NVIDIA Corporation & Affiliates.
# SPDX-License-Identifier: Apache-2.0
"""Fourier features and workspace planning for grouped tabular projections."""

from math import prod

import torch
from torch import nn

from ..batching import batch_capacity, chunk_memory_limit


def fourier_chunk_rows(
    device, rows, cells_per_row, *, frequencies, width, dtype, fixed_bytes=0, budget=None,
):
    """Budget an FP32 phase, its paired features and two projection buffers per cell."""
    if device.type != "cuda" or torch.is_grad_enabled() or torch.compiler.is_compiling():
        return max(1, rows)
    if budget is None:
        budget = chunk_memory_limit(device)
    per_cell = frequencies * (4 + 2 * dtype.itemsize) + 2 * width * dtype.itemsize
    return batch_capacity(rows, cells_per_row * per_cell, budget - fixed_bytes, balanced=True)


def project_cell_rows(project, rows, step):
    """Join independent [batch, rows, ...] projections with one output allocation in inference."""
    if rows <= step:
        return project(slice(0, rows))
    spans = (slice(start, start + step) for start in range(0, rows, step))
    if torch.is_grad_enabled() or torch.compiler.is_compiling():
        return torch.cat([project(span) for span in spans], dim=1)
    first = project(next(spans))
    output = first.new_empty((first.size(0), rows, *first.shape[2:]))
    output[:, :step].copy_(first)
    del first
    for span in spans:
        output[:, span].copy_(project(span))
    return output


def fourier_pairs(phase, *, cosine_first=False, out=None):
    """Write both harmonics into one buffer while preserving each model's channel order."""
    if torch.is_grad_enabled() or torch.compiler.is_compiling():
        pair = (phase.cos(), phase.sin()) if cosine_first else (phase.sin(), phase.cos())
        return torch.cat(pair, dim=-1)
    if out is None:
        out = phase.new_empty((*phase.shape[:-1], 2 * phase.size(-1)))
    first, second = out.chunk(2, dim=-1)
    torch.sin(phase, out=second if cosine_first else first)
    torch.cos(phase, out=first if cosine_first else second)
    return out


class FourierCellEmbedding(nn.Module):
    def __init__(self, width, group_size=3, num_frequencies=32):
        super().__init__()
        self.group_offsets = tuple(2**i - 1 for i in range(group_size))
        self.num_freq = nn.Parameter(torch.randn(group_size, num_frequencies))
        self.cat_freq = nn.Parameter(torch.randn(group_size, num_frequencies))
        self.num_lin = nn.Linear(2 * num_frequencies, width)
        self.cat_lin = nn.Linear(2 * num_frequencies, width)

    def group_indices(self, x):
        columns = torch.arange(x.size(-1), device=x.device)
        offsets = columns.new_tensor(self.group_offsets)
        return (columns[:, None] + offsets) % x.size(-1)

    def project(self, x, categorical, group, *, out=None, **kwargs):
        if out is None and not torch.is_grad_enabled():
            batch = torch.broadcast_shapes(x.shape[:-2], categorical.shape[:-1])
            dtype = (
                torch.get_autocast_dtype(x.device.type)
                if torch.is_autocast_enabled(x.device.type)
                else self.num_lin.weight.dtype
            )
            shape = (*batch, x.size(-2), group.size(0), self.num_lin.out_features)
            out = x.new_empty(shape, dtype=dtype)

        # The feature groups and projections are shared by all rows.
        kind = categorical[..., group]
        freq = torch.where(
            kind[..., None], self.cat_freq.float(), self.num_freq.float()
        )
        dtype = self.num_lin.weight.dtype if out is None else out.dtype
        weight = torch.where(
            kind[..., None, None], self.cat_lin.weight.to(dtype), self.num_lin.weight.to(dtype)
        )
        weight = weight.transpose(-3, -2).flatten(-2).mT
        bias = torch.where(kind[..., None], self.cat_lin.bias, self.num_lin.bias).sum(
            -2
        ).to(dtype)
        if torch.is_grad_enabled() or torch.compiler.is_compiling():
            return self._project_rows(x, group, freq, weight, bias, out=out, scratch=None, **kwargs)

        *batch, rows, columns, width = out.shape
        limit = fourier_chunk_rows(
            out.device, rows, prod(batch) * columns,
            frequencies=prod(freq.shape[-2:]), width=width, dtype=out.dtype,
            fixed_bytes=freq.nbytes + weight.nbytes + bias.nbytes,
        )
        # Keep rows adjacent within each column so matmul can use a view.
        groups, frequencies = freq.shape[-2:]
        scratch = out.new_empty((*batch, columns, limit, groups, 2 * frequencies))
        for start in range(0, rows, limit):
            span = slice(start, start + limit)
            self._project_rows(
                x[..., span, :], group, freq, weight, bias,
                out=out[..., span, :, :], scratch=scratch, **kwargs,
            )
        return out

    def _project_rows(self, x, group, freq, weight, bias, *, out, scratch):
        phase = x[..., group, None].float() * freq.unsqueeze(-4)
        if scratch is None:
            fourier = fourier_pairs(phase).transpose(-4, -3)
        else:
            fourier = fourier_pairs(
                phase.transpose(-4, -3), out=scratch[..., : x.size(-2), :, :],
            )
        del phase
        fourier = fourier.flatten(-2).to(weight.dtype)
        if out is not None:
            torch.matmul(fourier, weight, out=out.transpose(-3, -2))
            return out.add_(bias.unsqueeze(-3))
        return (fourier @ weight).transpose(-3, -2) + bias.unsqueeze(-3)

    def forward(self, x, categorical):
        return self.project(x, categorical, self.group_indices(x))

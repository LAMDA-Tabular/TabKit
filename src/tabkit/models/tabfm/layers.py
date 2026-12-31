# SPDX-FileCopyrightText: Copyright 2026 Google LLC and NVIDIA Corporation & Affiliates.
# SPDX-License-Identifier: Apache-2.0
"""TabFM 1.0.0 attention blocks and interleaved column/row encoder."""

import math

import torch
from torch import nn

from torch.nn import functional as F

from ...compilation import compile_region
from ...fit_offload import FitBuffer, offloading_fit
from ...modeling_outputs import record_attention_heads, record_query_features
from ...nn.attention import (
    DEFAULT_FP8_MIN_CONTEXT,
    attend_table,
    configured_group_backend,
    group_setting,
    calibrated_queries,
)
from ...nn.fourier import FourierCellEmbedding
from ...nn.kv_cache import context_projections, prepare_context_kv
from ...nn.rmsnorm import AutocastRMSNorm, RMSNorm
from ...nn.rotary import apply_rotary, reuse_rotary_tables, rotary_tables
from ...nn.transformer import PackedAttention


class TabFMNorm(AutocastRMSNorm):
    release_numerics = False

    def forward(self, x):
        if not self.release_numerics:
            return super().forward(x)
        value = x.float()
        return (
            (value * torch.rsqrt(value.square().mean(-1, keepdim=True) + self.eps))
            * self.weight.float()
        ).to(x.dtype)


def norm(width):
    return TabFMNorm(width, eps=1e-6)


class InterleavedRotary(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.inv_freq = nn.Parameter(
            100_000 ** (-torch.arange(0, width, 2).float() / width), requires_grad=False
        )

    def forward(self, x):
        freq = (
            self.inv_freq.float()
            if getattr(self, "release_numerics", False)
            else self.inv_freq
        )
        return apply_rotary(x, rotary_tables(x, freq), interleaved=True)


class SoftplusScale(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(dim))
        self.multiplier = 1.442695041 / math.sqrt(dim)

    def forward(self, query):
        return query * (self.multiplier * F.softplus(self.weight.float())).to(
            query.dtype
        )


class SwiGLU(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.up_lin = nn.Linear(width, 4 * width)
        self.gate_lin = nn.Linear(width, 4 * width)
        self.down_lin = nn.Linear(4 * width, width)

    def forward(self, x):
        return self.down_lin(F.silu(self.gate_lin(x)) * self.up_lin(x))


class Attention(PackedAttention):
    def __init__(self, width, heads, *, rotary=None):
        super().__init__(width, heads)
        dim = width // heads
        prefix = [] if rotary is None else [rotary]
        self.query_transform = nn.Sequential(*prefix, norm(dim), SoftplusScale(dim))
        self.key_transform = nn.Sequential(*prefix, norm(dim))

    def key_value(self, rows):
        width = rows.size(-1)
        if getattr(self, "release_numerics", False):
            k, v = (
                F.linear(
                    rows,
                    self.qkv_lin.weight[i : i + width],
                    self.qkv_lin.bias[i : i + width],
                ).unflatten(-1, (self.heads, -1))
                for i in (width, 2 * width)
            )
            return self.key_transform(k), v
        return super().key_value(rows)

    def forward(self, query, kv, mask, *, backend, site, chunk, query_scale=None):
        record_attention_heads(self, query, kv[0], backend=backend, mask=mask, rows_first=True, scale=1.0)
        output = attend_table(
            backend,
            query,
            *kv,
            site=site,
            chunk_size=chunk,
            scale=1.0,
            mask=mask,
            query_scale=query_scale,
        )
        return self.out_lin(output.flatten(-2))


class Block(nn.Module):
    def __init__(self, width, heads, *, rotary=None, backend="sdpa", chunk=256, site):
        super().__init__()
        self.query_norm = self.key_value_norm = norm(width)
        self.attn = Attention(width, heads, rotary=rotary)
        self.post_attn_norm = norm(width)
        self.mlp = nn.Sequential(norm(width), SwiGLU(width), norm(width))
        self.backend, self.chunk, self.site = backend, chunk, site

    @compile_region
    def projections(self, rows):
        return self.attn.key_value(self.key_value_norm(rows))

    def calibrated_queries(self, rows, support_rows, threshold):
        return calibrated_queries(
            self.backend,
            rows,
            support_rows,
            threshold,
            site=self.site,
            row_dim=-3,
            head_dim=rows.size(-1) // self.attn.heads,
            project=lambda: self.attn.query(self.query_norm(rows)),
        )

    def forward(self, x, kv, mask=None, *, out=None, projected_query=None, query_scale=None):
        batch = torch.broadcast_shapes(x.shape[:-2], kv[0].shape[:-3])
        if x.numel() == 0 or math.prod(batch) == 0:
            return x.expand(*batch, *x.shape[-2:])
        if projected_query is None:
            projected_query = self.attn.query(self.query_norm(x))
        update = self.attn(
            projected_query,
            kv,
            mask,
            backend=self.backend,
            site=self.site,
            chunk=self.chunk,
            query_scale=query_scale,
        )
        x = torch.add(x, self.post_attn_norm(update), out=out)
        del projected_query, update
        return torch.add(x, self.feed_forward(x), out=out)

    @compile_region
    def feed_forward(self, x):
        if getattr(self, "release_numerics", False) and x.numel() // x.size(-1) > 8192:
            flat = x.reshape(-1, x.size(-1))
            return torch.cat([self.mlp(part) for part in flat.split(8192)]).view_as(x)
        return self.mlp(x)


class InducedColumnBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.channels
        self.inducing_points = nn.Parameter(
            torch.empty(config.num_inducing_points, width)
        )
        nn.init.trunc_normal_(self.inducing_points, std=0.02)
        heads = config.num_embedding_col_heads
        backend = configured_group_backend(
            config, "row_embedding", native="sdpa"
        )
        self.inducing_block = Block(
            width,
            heads,
            backend=backend,
            chunk=config.attention_chunk_size,
            site="tabfm.columns.rows",
        )
        self.output_block = Block(
            width,
            heads,
            backend=backend,
            chunk=config.attention_chunk_size,
            site="tabfm.columns.inducing_points",
        )

    def projections(self, context):
        summary = self.inducing_block(
            self.inducing_points, self.inducing_block.projections(context)
        )
        return self.output_block.projections(summary)


def mlp(width, hidden, output):
    return nn.Sequential(
        nn.Linear(width, hidden), nn.GELU(approximate="tanh"), nn.Linear(hidden, output)
    )


class LabelEncoder(nn.Module):
    def __init__(self, config, width, hidden):
        super().__init__()
        if config.task == "classification":
            self.y_emb = nn.Embedding(10, width)
        else:
            self.y_mlp = mlp(1, hidden, width)

    def labels(self, y):
        if hasattr(self, "y_emb"):
            return self.y_emb(y)
        return self.y_mlp(y.unsqueeze(-1))


class RowEmbedding(LabelEncoder):
    kv_cache_format = "native"

    def __init__(self, config):
        width = config.channels
        super().__init__(config, width, hidden=6)
        self.kv_cache_format = group_setting(config.kv_cache_format, "row_embedding")
        backend = configured_group_backend(
            config, "row_embedding", native="sdpa"
        )
        self.cell_embedding = FourierCellEmbedding(
            width, config.group_size, config.num_frequencies
        )
        self.readout_token = nn.Parameter(torch.empty(config.num_readout_tokens, width))
        nn.init.trunc_normal_(self.readout_token, std=0.02)
        rotary = InterleavedRotary(width // config.num_embedding_row_heads)
        self.col_blocks, self.row_blocks = nn.ModuleList(), nn.ModuleList()
        self.col_projections, self.row_norms = nn.ModuleList(), nn.ModuleList()
        for _ in range(config.num_embedding_repeats):
            self.col_blocks.append(
                nn.ModuleList(
                    InducedColumnBlock(config)
                    for _ in range(config.num_embedding_layers)
                )
            )
            self.col_projections.append(
                nn.Sequential(nn.Linear(width, width), norm(width))
            )
            self.row_blocks.append(
                nn.ModuleList(
                    Block(
                        width,
                        config.num_embedding_row_heads,
                        rotary=rotary,
                        backend=backend,
                        chunk=config.attention_chunk_size,
                        site="tabfm.rows.features",
                    )
                    for _ in range(config.num_embedding_layers)
                )
            )
            self.row_norms.append(norm(width))

    def _fit_offloaded(self, x, y, categorical, cache):
        count, dim = self.readout_token.shape
        dtype = torch.get_autocast_dtype(x.device.type) if torch.is_autocast_enabled(x.device.type) else x.dtype
        work = FitBuffer((*x.shape[:-1], count + x.size(-1), dim), x.device, dtype)
        labels = self.labels(y).unsqueeze(-2).to(dtype)
        for rows, dest in work.rows():
            cells = self.cell_embedding(x[..., rows, :], categorical)
            dest[..., count:, :].copy_(cells + labels[..., rows, :, :])
        for i, (columns, project, blocks, norm) in enumerate(
            zip(self.col_blocks, self.col_projections, self.row_blocks, self.row_norms, strict=True)
        ):
            start = count if i == 0 else 0
            for j, col in enumerate(columns):
                name = ("column_attention", i * len(columns) + j)
                kv, cache[name] = prepare_context_kv(
                    work.column_projections(col, start), self.kv_cache_format, site=col.output_block.site
                )
                for _, dest in work.rows():
                    chunk = dest[..., start:, :]
                    cells = work.load(chunk).transpose(-2, -3)
                    chunk.copy_(col.output_block(cells, kv).transpose(-2, -3))
            final = i == len(self.row_blocks) - 1
            if final:
                result = x.new_empty((*x.shape[:-1], count, dim), dtype=dtype)
            for rows, dest in work.rows():
                cells = project(work.load(dest[..., start:, :]))
                if i == 0:
                    tokens = self.readout_token.to(cells).expand(*cells.shape[:-2], count, dim)
                    cells = torch.cat((tokens, cells), -2)
                for j, block in enumerate(blocks):
                    query = cells[..., :count, :] if final and j == len(blocks) - 1 else cells
                    cells = block(query, block.projections(cells))
                target = result[..., rows, :, :] if final else dest
                target.copy_(norm(cells))
        return result.flatten(-2)

    @reuse_rotary_tables
    def forward(self, x, y, categorical, cache):
        if cache is not None and y.size(-1) and offloading_fit():
            return self._fit_offloaded(x, y, categorical, cache)
        cells = self.cell_embedding(x, categorical)
        n = y.size(-1)
        if n:
            cells = torch.cat(
                (
                    cells[..., :n, :, :] + self.labels(y).unsqueeze(-2).to(cells.dtype),
                    cells[..., n:, :, :],
                ),
                -3,
            )
        for i, (columns, project, rows, row_norm) in enumerate(
            zip(
                self.col_blocks,
                self.col_projections,
                self.row_blocks,
                self.row_norms,
                strict=True,
            )
        ):
            columns_first = cells.transpose(-2, -3)
            for j, block in enumerate(columns):
                key = ("column_attention", i * len(columns) + j)
                kv = context_projections(
                    block,
                    columns_first,
                    n,
                    cache,
                    key,
                    storage_format=self.kv_cache_format,
                    site=block.output_block.site,
                )
                columns_first = block.output_block(columns_first, kv)
            cells = project(columns_first.transpose(-2, -3))
            if i == 0:
                record_query_features(self, cells)
                tokens = self.readout_token.to(cells.dtype).expand(
                    *cells.shape[:-2], *self.readout_token.shape
                )
                cells = torch.cat((tokens, cells), -2)
            # Subsequent column stages process both readout and feature columns.
            for j, block in enumerate(rows):
                last = i == len(self.row_blocks) - 1 and j == len(rows) - 1
                query = cells[..., : len(self.readout_token), :] if last else cells
                cells = block(query, block.projections(cells))
            cells = row_norm(cells)
        return cells.flatten(-2)


class ICLBlock(LabelEncoder):
    kv_cache_format = "native"
    fp8_min_context = DEFAULT_FP8_MIN_CONTEXT

    def __init__(self, config):
        width = config.icl_channels
        super().__init__(config, width, hidden=2 * width)
        backend = configured_group_backend(config, "icl", native="sdpa")
        self.fp8_min_context = config.fp8_min_context
        self.kv_cache_format = group_setting(config.kv_cache_format, "icl")
        self.layers = nn.ModuleList(
            Block(
                width,
                config.num_icl_heads,
                backend=backend,
                chunk=config.attention_chunk_size,
                site="tabfm.icl.rows",
            )
            for _ in range(config.num_icl_layers)
        )
        self.norm = (
            norm(width)
            if config.forward_numerics == "google"
            else RMSNorm(width, eps=1e-6)
        )
        self.head = mlp(width, 2 * width, 10 if config.task == "classification" else 1)

    def forward(self, rows, y, cache):
        n = y.size(-1)
        if n:
            rows = torch.cat(
                (rows[..., :n, :] + self.labels(y).to(rows.dtype), rows[..., n:, :]), -2
            )
        for i, block in enumerate(self.layers):
            kv = context_projections(
                block,
                rows,
                n,
                cache,
                ("row_attention", i),
                storage_format=self.kv_cache_format,
                site=block.site,
            )
            scale_key = ("query_scale", i)
            projected = None
            if n:
                projected, scale = block.calibrated_queries(
                    rows, n, self.fp8_min_context
                )
                if cache is not None and scale is not None:
                    cache[scale_key] = scale
            else:
                scale = None if cache is None else cache.get(scale_key)
            if i == len(self.layers) - 1:
                rows = rows[..., n:, :]
                if projected is not None:
                    projected = projected[..., n:, :, :]
            rows = block(rows, kv, projected_query=projected, query_scale=scale)
        return self.norm(rows)

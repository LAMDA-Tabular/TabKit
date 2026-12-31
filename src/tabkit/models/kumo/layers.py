# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# Portions derived from TabFM, Copyright 2026 Google LLC.
# SPDX-License-Identifier: Apache-2.0

"""PyTorch implementation of the Kumo-Tabular blocks, with official parameter names.

Adapted from NVIDIA structured-data-models (Apache-2.0), including the
Google/NVIDIA Fourier cell embedding. See LICENSE-Kumo.txt.
"""

from functools import partial
from math import prod

import torch
from torch import nn

from ..._projection import project_once
from ...batching import batch_capacity, chunk_memory_limit, transformer_workspace_per_token
from ...compilation import compile_region
from ...fit_offload import FitBuffer, offloading_fit
from ...modeling_outputs import capturing_support, record_query_layer, record_support_layer
from ...nn._backends import has_forward_hooks
from ...nn.attention import (
    calibrated_queries,
    configured_group_backend,
    group_setting,
)
from ...nn.fourier import FourierCellEmbedding
from ...nn.kv_cache import context_projections, map_projection, prepare_context_kv
from ...nn.residual import try_add_autocast_rms_norm
from ...nn.rmsnorm import AutocastRMSNorm
from ...nn.rotary import reuse_rotary_tables
from .attention import Attention, QueryScaling, Rotary


def _block_batch_limit(inputs, length):
    if not inputs.is_cuda or torch.is_grad_enabled() or torch.compiler.is_compiling():
        return None
    dtype = (
        torch.get_autocast_dtype("cuda")
        if torch.is_autocast_enabled("cuda")
        else inputs.dtype
    )
    peak = length * transformer_workspace_per_token(inputs.size(-1), dtype.itemsize)
    return batch_capacity(65_535, peak, chunk_memory_limit(inputs.device))


def _column_batches(shape, limit, device):
    count = prod(shape)
    for start in range(0, count, limit):
        stop = min(start + limit, count)
        span = slice(start, stop)
        index = (
            span if len(shape) == 1
            else torch.unravel_index(torch.arange(start, stop, device=device), shape)
        )
        yield span, index


class CellEmbedding(FourierCellEmbedding):
    def __init__(self, width):
        super().__init__(width)
        self.nan_lin = nn.Linear(3, width, bias=False)

    @staticmethod
    def support_mean(x, ncontext, cache):
        if cache is not None and "mean" in cache:
            return cache["mean"]
        support = x[..., :ncontext, :]
        if torch.is_grad_enabled() and support.requires_grad:
            # A fully missing column has a zero mean and no input gradient.
            # Filling it before nanmean avoids a zero denominator in backward.
            support = support.masked_fill(support.isnan().all(-2, keepdim=True), 0.0)
        mean = support.nanmean(-2, keepdim=True)
        mean = mean.masked_fill(mean.isnan(), 0.0)
        if cache is not None:
            cache["mean"] = mean
        return mean

    def forward(self, x, categorical, ncontext, cache, *, out=None):
        # Every chunk uses the same support statistics, including query-only chunks.
        mean = self.support_mean(x, ncontext, cache)
        return self.project(x, categorical, self.group_indices(x), out=out, mean=mean)

    def _project_rows(self, x, group, freq, weight, bias, *, out, scratch, mean):
        missing = x.isnan()
        x = torch.where(missing, mean, x)
        cells = super()._project_rows(x, group, freq, weight, bias, out=out, scratch=scratch)
        missing_embedding = self.nan_lin(missing[..., group].to(self.nan_lin.weight.dtype))
        if out is not None:
            return cells.add_(missing_embedding)
        return cells + missing_embedding


class AttentionBlock(nn.Module):
    """Shared attention projections and dispatch for residual and gated updates."""

    def __init__(
        self,
        width,
        heads,
        scaling=None,
        rope=None,
        backend="sdpa",
        chunk=256,
        site="kumo.icl.rows",
    ):
        super().__init__()
        self.query_norm = AutocastRMSNorm(width)
        self.key_value_norm = AutocastRMSNorm(width)
        self.site = site
        self.attn = Attention(width, heads, scaling, rope, backend, chunk, site)

    @compile_region
    def projections(self, rows):
        return self.attn.key_value(self.key_value_norm(rows))

    def query_projection(self, rows, length):
        return self.attn.scaled_query(self.query_norm(rows), length)

    def forward(
        self, rows, kv, mask=None, *, out=None, projected_query=None, query_scale=None
    ):
        if mask is not None:
            raise ValueError("Kumo uses unmasked support attention")
        # Let the residual step own the update so it can release it before the MLP.
        return self._update(rows, self._attend(rows, kv, projected_query, query_scale), out=out)

    def _attend(self, rows, kv, projected_query, query_scale):
        if projected_query is None:
            projected_query = self.query_projection(rows, kv[0].shape[-3])
        return self.attn(projected_query, kv, query_scale=query_scale)

    def _update(self, rows, update, *, out):
        raise NotImplementedError


class Block(AttentionBlock):
    def __init__(self, width, heads, scaling=None, rope=None, **kwargs):
        super().__init__(width, heads, scaling, rope, **kwargs)
        self.mlp = nn.Sequential(
            AutocastRMSNorm(width),
            nn.Linear(width, 2 * width),
            nn.GELU(),
            nn.Linear(2 * width, width),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    @compile_region
    def feed_forward(self, rows, *, normalized=False):
        if not normalized:
            return self.mlp(rows)
        # The fused residual update already applied the leading RMSNorm.
        for i in range(1, len(self.mlp)):
            rows = self.mlp[i](rows)
        return rows

    def _update(self, rows, update, *, out):
        if (
            rows.is_cuda and (out is None or out is rows) and type(self.mlp) is nn.Sequential
            and len(self.mlp) >= 2 and not has_forward_hooks(self.mlp)
        ):
            fused = try_add_autocast_rms_norm(rows, update, self.mlp[0], inplace=out is rows)
            if fused is not None:
                rows, normalized = fused
                del update
                return torch.add(rows, self.feed_forward(normalized, normalized=True), out=out)
        rows = torch.add(rows, update, out=out)
        del update
        return torch.add(rows, self.feed_forward(rows), out=out)


class ColumnBlock(nn.Module):
    def __init__(self, width, inducing_points, *, backend="sdpa", chunk=256, family="kumo"):
        super().__init__()
        self.inducing_points = nn.Parameter(torch.empty(inducing_points, width))
        nn.init.trunc_normal_(self.inducing_points, std=0.02)
        self.inducing_block = Block(
            width,
            4,
            QueryScaling(4),
            backend=backend,
            chunk=chunk,
            site=f"{family}.columns.rows",
        )
        self.output_block = Block(
            width, 4, backend=backend, chunk=chunk, site=f"{family}.columns.inducing_points"
        )

    def _induce(self, points, context):
        return self.inducing_block(points, self.inducing_block.projections(context))

    def _induce_columns(self, context):
        points = self.inducing_points
        batch = context.shape[:-2]
        count = prod(batch)
        # SDM batches the member/column axes of this entire block. The batch
        # shape also affects the CUDA attention kernel's reductions on long contexts.
        limit = _block_batch_limit(context, max(points.size(0), context.size(-2)))
        if limit is None or count <= limit:
            return self._induce(points, context)

        points = points.expand(*batch, *points.shape)
        chunks = []
        for _, index in _column_batches(batch, limit, context.device):
            # The column-major view is strided. Gather only this chunk, preserving
            # the reference's flattened order without copying the whole context.
            chunks.append(self._induce(points[index], context[index]))
        return torch.cat(chunks).reshape(*batch, *chunks[0].shape[-2:])

    def projections(self, context):
        return self.output_block.projections(self._induce_columns(context))

    def forward(self, features, kv, *, inplace):
        shape = features.shape[:-2]
        length = max(features.size(-2), kv[0].shape[-3])
        limit = _block_batch_limit(features, length) if inplace else None
        if limit is None or prod(shape) <= limit:
            return self.output_block(features, kv, out=features if inplace else None)

        # K/V is indexed by member and column, including each packed scale.
        flat_kv = tuple(map_projection(lambda t: t.flatten(0, -4), p) for p in kv)
        for span, index in _column_batches(shape, limit, features.device):
            part = features[index]
            keys = tuple(map_projection(lambda t: t[span], p) for p in flat_kv)
            self.output_block(part, keys, out=part)
            if len(shape) > 1:  # Advanced indexing gathered a copy.
                features[index] = part
        return features


class LabelEmbedding(nn.Module):
    def __init__(self, width, classification):
        super().__init__()
        if classification:
            self.y_emb = nn.Embedding(10, width)
        else:
            self.y_lin = nn.Linear(1, width, bias=False)

    def embed_labels(self, y):
        if hasattr(self, "y_emb"):
            return self.y_emb(y)
        return self.y_lin(y.unsqueeze(-1))


class RowEmbedding(LabelEmbedding):
    kv_cache_format = "native"

    def __init__(self, config):
        width = config.cell_channels
        super().__init__(width, config.task == "classification")
        self.exchange_readouts = config.exchange_readouts
        self.readout_token = nn.Parameter(torch.empty(config.num_readout_tokens, width))
        nn.init.trunc_normal_(self.readout_token, std=0.02)
        self.cell_embedding = CellEmbedding(width)
        self.kv_cache_format = group_setting(config.kv_cache_format, "row_embedding")
        backend = configured_group_backend(config, "row_embedding", native="sdpa")
        self.col_blocks = nn.ModuleList(
            ColumnBlock(
                width, config.num_inducing_points, backend=backend,
                chunk=config.attention_chunk_size, family=config.model_type,
            )
            for _ in range(config.num_embedding_layers)
        )
        rope = Rotary(width // 4)
        self.row_blocks = nn.ModuleList(
            Block(
                width,
                4,
                QueryScaling(4, width // 4),
                rope,
                backend=backend,
                chunk=config.attention_chunk_size,
                site=f"{config.model_type}.rows.features",
            )
            for _ in self.col_blocks
        )
        self.norm = AutocastRMSNorm(width)

    @staticmethod
    def _mix_rows(block, tokens, query_length, *, inplace):
        query = tokens[..., :query_length, :]
        limit = _block_batch_limit(tokens, tokens.size(-2)) if inplace else None
        if limit is None or prod(tokens.shape[:-2]) <= limit:
            return block(query, block.projections(tokens), out=query if inplace else None)

        # Rows (including each member's rows) are independent here. Keep all
        # feature tokens together and write each result back to its workspace view.
        for rows in tokens.view(-1, *tokens.shape[-2:]).split(limit):
            part = rows[..., :query_length, :]
            block(part, block.projections(rows), out=part)
        return query

    def _column_start(self, layer):
        """After the first row block, RefineICL also runs column attention on readouts."""
        return 0 if layer and self.exchange_readouts else self.readout_token.size(0)

    def _fit_offloaded(self, x, y, categorical, cache, shape, dtype):
        # The much smaller column projections and final row readouts stay on device.
        workspace = FitBuffer(shape, x.device, dtype)
        ntokens = self.readout_token.size(0)
        n = y.size(-1)
        self.cell_embedding.support_mean(x, n, cache)
        labels = self.embed_labels(y).unsqueeze(-2).to(dtype)
        for rows, dest in workspace.rows():
            tokens = torch.empty_like(dest, device=x.device)
            tokens[..., :ntokens, :].copy_(self.readout_token)
            cells = self.cell_embedding(
                x[..., rows, :], categorical, n, cache, out=tokens[..., ntokens:, :]
            )
            cells.add_(labels[..., rows, :, :])
            dest.copy_(tokens)
            del cells, tokens
        result = x.new_empty((*shape[:-2], ntokens, shape[-1]), dtype=dtype)
        for i, (col, row) in enumerate(zip(self.col_blocks, self.row_blocks, strict=True)):
            start = self._column_start(i)
            kv, cache["column_attention", i] = prepare_context_kv(
                workspace.column_projections(col, start),
                self.kv_cache_format,
                site=col.output_block.attn.sdpa.site,
            )
            last = i == len(self.col_blocks) - 1
            for rows, dest in workspace.rows():
                tokens = workspace.load(dest)
                col(tokens[..., start:, :].transpose(-2, -3), kv, inplace=True)
                mixed = self._mix_rows(row, tokens, ntokens if last else shape[-2], inplace=True)
                if last:
                    result[..., rows, :, :].copy_(mixed)
                else:
                    dest.copy_(mixed)
                del mixed, tokens
        return self.norm(result).flatten(-2)

    @reuse_rotary_tables
    def forward(self, x, y, categorical, cache=None):
        n = y.size(-1)
        ntokens, width = self.readout_token.shape
        workspace = None
        if not torch.is_grad_enabled():
            # Store readout tokens beside features so both blocks can update their views.
            batch = torch.broadcast_shapes(x.shape[:-2], categorical.shape[:-1])
            dtype = (
                torch.get_autocast_dtype(x.device.type)
                if torch.is_autocast_enabled(x.device.type)
                else self.readout_token.dtype
            )
            shape = (*batch, x.size(-2), ntokens + x.size(-1), width)
            if n and cache is not None and offloading_fit():
                return self._fit_offloaded(x, y, categorical, cache, shape, dtype)
            workspace = x.new_empty(shape, dtype=dtype)
            workspace[..., :ntokens, :].copy_(self.readout_token)
        cells = self.cell_embedding(
            x,
            categorical,
            n,
            cache,
            out=None if workspace is None else workspace[..., ntokens:, :],
        )
        if n:
            labels = self.embed_labels(y).unsqueeze(-2)
            context = cells[..., :n, :, :]
            if workspace is None:
                cells = torch.cat((context + labels, cells[..., n:, :, :]), -3)
            else:
                context.add_(labels.to(context.dtype))
        tokens = self.readout_token.expand(*cells.shape[:-2], *self.readout_token.shape)
        for i, (col, row) in enumerate(
            zip(self.col_blocks, self.row_blocks, strict=True)
        ):
            features = cells.transpose(-2, -3)
            kv = context_projections(
                col,
                features,
                n,
                cache,
                ("column_attention", i),
                storage_format=self.kv_cache_format,
                site=col.output_block.attn.sdpa.site,
            )
            cells = col(features, kv, inplace=workspace is not None).transpose(-2, -3)
            if workspace is not None:
                all_tokens = workspace
            elif self._column_start(i):
                all_tokens = torch.cat((tokens.to(cells.dtype), cells), -2)
            else:
                all_tokens = cells
            last = i == len(self.col_blocks) - 1
            query_length = ntokens if last else all_tokens.size(-2)
            result = self._mix_rows(row, all_tokens, query_length, inplace=workspace is not None)
            if last:
                tokens = result
            else:
                tokens = result[..., :ntokens, :]
                cells = result[..., self._column_start(i + 1):, :]
        return self.norm(tokens).flatten(-2)


class ICLBlock(LabelEmbedding):
    block_class = Block
    kv_cache_format = "native"

    def __init__(self, config):
        width = config.icl_channels
        super().__init__(width, config.task == "classification")
        backend = configured_group_backend(config, "icl", native="sdpa")
        heads = config.num_icl_heads
        self.query_kv_heads = config.preset.query_kv_heads
        self.fp8_min_context = config.fp8_min_context
        self.kv_cache_format = group_setting(config.kv_cache_format, "icl")
        self.layers = nn.ModuleList(
            self.block_class(
                width,
                heads,
                QueryScaling(heads),
                site=f"{config.model_type}.icl.rows",
                backend=backend,
                chunk=config.attention_chunk_size,
            )
            for _ in range(config.num_icl_layers)
        )
        self.norm = AutocastRMSNorm(width)

    def _embed_support(self, rows, y):
        return rows + self.embed_labels(y).to(rows.dtype)

    def forward(self, x, y, cache=None, *, cache_content="kv"):
        n = y.size(-1)
        if n:
            support = self._embed_support(x[..., :n, :], y)
            x = torch.cat((support, x[..., n:, :]), -2)
            n = support.size(-2)
            del support
        for i, layer in enumerate(self.layers):
            key = ("row_attention", i)
            repr_key = ("row_representation", i)
            if cache is not None and (key in cache or repr_key in cache):
                if repr_key in cache:
                    _, cached_kv = prepare_context_kv(
                        project_once(layer, cache[repr_key], layer.projections),
                        None, query_heads=self.query_kv_heads
                    )
                else:
                    cached_kv = cache[key]
                x = layer(x, cached_kv, query_scale=cache.get(("query_scale", i)))
                record_query_layer(layer, x)
                continue
            history = x[..., :n, :]
            kv = layer.projections(history)
            projected, query_scale = calibrated_queries(
                layer.attn.sdpa.backend,
                kv[0],
                n,
                self.fp8_min_context,
                site=layer.attn.sdpa.site,
                row_dim=-3,
                project=partial(layer.query_projection, x, n),
            )
            if cache is not None and query_scale is not None:
                cache[("query_scale", i)] = query_scale
            kv, query_kv = prepare_context_kv(
                kv,
                self.kv_cache_format if cache is not None and cache_content == "kv" else None,
                query_heads=self.query_kv_heads,
                site=layer.attn.sdpa.site,
            )
            if cache is not None:
                if cache_content == "repr":
                    cache[repr_key] = history
                else:
                    cache[key] = query_kv
            if projected is None:
                support_q = test_q = None
            else:
                support_q, test_q = projected.split((n, x.size(-2) - n), dim=-3)
            if i == len(self.layers) - 1:
                # Normal prefill only builds the final keys/values. Compute the
                # labeled rows of this block only for a requested observation.
                if cache is not None and capturing_support(i):
                    states = layer(history, kv, projected_query=support_q, query_scale=query_scale)
                    record_support_layer(i, states[..., :y.size(-1), :])
                x = layer(
                    x[..., n:, :],
                    query_kv,
                    projected_query=test_q,
                    query_scale=query_scale,
                )
            elif self.query_kv_heads is None or n == x.size(-2):
                x = layer(x, kv, projected_query=projected, query_scale=query_scale)
            else:
                x = torch.cat(
                    (
                        layer(
                            history,
                            kv,
                            projected_query=support_q,
                            query_scale=query_scale,
                        ),
                        layer(
                            x[..., n:, :],
                            query_kv,
                            projected_query=test_q,
                            query_scale=query_scale,
                        ),
                    ),
                    dim=-2,
                )
            # GQA calls the block separately for support and queries.
            if cache is not None and i != len(self.layers) - 1 and capturing_support(i):
                record_support_layer(i, x[..., :y.size(-1), :])
            record_query_layer(layer, x)
        return self.norm(x)

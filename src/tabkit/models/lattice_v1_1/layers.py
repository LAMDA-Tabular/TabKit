# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# Portions derived from TabFM, Copyright 2026 Google LLC.
# SPDX-License-Identifier: Apache-2.0
"""Lattice 1.1 additions to the interleaved column and row encoder."""

import math

import torch
from torch import nn

from ...modeling_outputs import record_query_layer
from ...nn._backends import fused_kernels_enabled, observe
from ...nn.attention import configured_group_backend, group_setting
from ...nn.embeddings import mixed_radix_digits
from ...nn.fourier import fourier_chunk_rows, fourier_pairs
from ...nn.kv_cache import context_projections
from ...nn.rmsnorm import AutocastRMSNorm
from ..kumo.attention import QueryScaling, Rotary
from ..kumo.layers import AttentionBlock, Block, CellEmbedding, ColumnBlock, LabelEmbedding, RowEmbedding
from ..lattice.layers.blocks import SwiGLU


class RankedCells(CellEmbedding):
    """Prepend raw values to each Fourier group and add support-relative ranks."""

    def __init__(self, width):
        super().__init__(width)
        # One raw channel precedes the sine/cosine pairs in each group.
        channels = 1 + 2 * self.num_freq.size(-1)
        self.num_lin = nn.Linear(channels, width)
        self.cat_lin = nn.Linear(channels, width)
        group = len(self.group_offsets)
        self.ecdf_lin = nn.Linear(group * 8, width, bias=False)
        self.output_norm = nn.LayerNorm(width)

    def support_mean(self, x, ncontext, cache):
        # Offloaded fitting calls this once before projecting row chunks.
        mean = super().support_mean(x, ncontext, cache)
        if cache is not None and "reference" not in cache:
            support = x[..., :ncontext, :]
            support = torch.where(support.isnan(), mean, support)
            cache["reference"] = support.float().transpose(-2, -1).contiguous().sort(-1).values
        return mean

    def forward(self, x, categorical, ncontext, cache, *, out=None):
        if cache is None:
            cache = {}
        mean = self.support_mean(x, ncontext, cache)
        group = self.group_indices(x)
        categorical = categorical[..., group]
        freq = torch.where(categorical[..., None], self.cat_freq.float(), self.num_freq.float())
        dtype = self.num_lin.weight.dtype if out is None else out.dtype
        weight = torch.where(
            categorical[..., None, None], self.cat_lin.weight.to(dtype), self.num_lin.weight.to(dtype)
        ).transpose(-3, -2).flatten(-2).mT
        bias = torch.where(categorical[..., None], self.cat_lin.bias, self.num_lin.bias).sum(-2).to(dtype)
        args = group, freq, weight, bias, mean, cache["reference"]
        if out is None or torch.compiler.is_compiling():
            return self._ranked_rows(x, *args, out=out, scratch=None)

        # Each 1.1 group has one more channel than the common Fourier workspace.
        # Write the raw value and both harmonics directly into the projection input.
        *batch, rows, columns, width = out.shape
        step = fourier_chunk_rows(
            out.device, rows, math.prod(batch) * columns,
            frequencies=math.prod(freq.shape[-2:]), width=width, dtype=out.dtype,
            fixed_bytes=freq.nbytes + weight.nbytes + bias.nbytes,
        )
        scratch = out.new_empty((*batch, columns, step, freq.size(-2), self.num_lin.in_features))
        for start in range(0, rows, step):
            span = slice(start, start + step)
            self._ranked_rows(x[..., span, :], *args, out=out[..., span, :, :], scratch=scratch)
        return out

    def _ranked_rows(self, x, group, freq, weight, bias, mean, reference, *, out, scratch):
        missing = x.isnan()
        x = torch.where(missing, mean, x)
        raw = x[..., group]
        phase = raw.unsqueeze(-1).float() * freq.unsqueeze(-4)
        if scratch is None:
            features = torch.cat((raw.unsqueeze(-1), fourier_pairs(phase)), dim=-1).transpose(-4, -3)
        else:
            features = scratch[..., :x.size(-2), :, :]
            features[..., 0] = raw.transpose(-3, -2)
            fourier_pairs(phase.transpose(-4, -3), out=features[..., 1:])
        del phase, raw
        features = features.flatten(-2).to(weight.dtype)
        if out is None:
            cells = (features @ weight).transpose(-3, -2) + bias.unsqueeze(-3)
        else:
            torch.matmul(features, weight, out=out.transpose(-3, -2))
            cells = out.add_(bias.unsqueeze(-3))
        del features
        cells = self.add_metadata(cells, x, group, reference=reference)
        offset = self.nan_lin(missing[..., group].to(self.nan_lin.weight.dtype))
        if out is None:
            return cells + offset
        return out.copy_(cells.add_(offset))

    def add_metadata(self, result, x, group, *, reference):
        values = x.float().transpose(-2, -1).clamp(reference[..., :1], reference[..., -1:])
        values = values.contiguous()
        left = torch.searchsorted(reference, values)
        right = torch.searchsorted(reference, values, right=True)
        count = left.new_full((*left.shape[:-2], 1, 1), reference.size(-1))
        rank = ((left + right) * 0.5 / count).transpose(-2, -1)

        harmonics = torch.arange(1, 5, device=x.device).float() * math.pi
        features = fourier_pairs(rank[..., group, None] * harmonics).flatten(-2)
        result += self.ecdf_lin(features.to(self.ecdf_lin.weight.dtype)).to(result.dtype)
        return self.output_norm(result).to(result.dtype)


class LatticeBlock(Block):
    def __init__(self, width, heads, scaling=None, rope=None, **options):
        # Reuse Block's residual update with a SwiGLU in place of its GELU MLP.
        AttentionBlock.__init__(self, width, heads, scaling, rope, **options)
        self.mlp = nn.Sequential(AutocastRMSNorm(width), SwiGLU(width, 2 * width, pack_gate_up=True))

    def query_projection(self, rows, length):
        # The fused gate changes BF16 rounding. Keep the checkpoint's tanh and
        # multiplication order on rows while retaining fused rotary RMSNorm.
        scaling = self.attn.sdpa.query_scaling
        if scaling is not None and scaling.gate is not None:
            query = self.attn.query(self.query_norm(rows))
            return self.attn.sdpa.scale_query(query, length)
        return super().query_projection(rows, length)


class LatticeColumn(ColumnBlock):
    def __init__(self, width, points, **options):
        nn.Module.__init__(self)
        self.inducing_points = nn.Parameter(torch.empty(points, width))
        nn.init.trunc_normal_(self.inducing_points, std=0.02)
        self.inducing_block = LatticeBlock(
            width, 4, QueryScaling(4), site="lattice_v1_1.columns.rows", **options
        )
        self.output_block = LatticeBlock(
            width, 4, site="lattice_v1_1.columns.inducing_points", **options
        )


class LatticeRows(RowEmbedding):
    """Reuse the interleaved forward, column caching and offload schedule."""

    def __init__(self, config):
        width = config.cell_channels
        LabelEmbedding.__init__(self, width, config.task == "classification")
        self.exchange_readouts = config.exchange_readouts
        self.readout_token = nn.Parameter(torch.empty(config.num_readout_tokens, width))
        nn.init.trunc_normal_(self.readout_token, std=0.02)
        self.cell_embedding = RankedCells(width)
        self.kv_cache_format = group_setting(config.kv_cache_format, "row_embedding")
        options = dict(
            backend=configured_group_backend(config, "row_embedding", native="sdpa"),
            chunk=config.attention_chunk_size,
        )
        self.col_blocks = nn.ModuleList(
            LatticeColumn(width, config.num_inducing_points, **options)
            for _ in range(config.num_embedding_layers)
        )
        rope = Rotary(width // 4)
        self.row_blocks = nn.ModuleList(
            LatticeBlock(
                width, 4, QueryScaling(4, width // 4), rope, site="lattice_v1_1.rows.features", **options
            )
            for _ in self.col_blocks
        )
        self.norm = AutocastRMSNorm(width)

    def forward(self, x, y, categorical, cache=None, *, num_classes=10):
        if hasattr(self, "y_emb"):
            # Keep support rows on the last axis for the inherited cache logic.
            if num_classes > 10:
                y = torch.stack([digit for digit, _ in mixed_radix_digits(y, num_classes, 10)])
            else:
                y = y.unsqueeze(0)
        return super().forward(x, y, categorical, cache)

    def embed_labels(self, y):
        if not hasattr(self, "y_emb"):
            return super().embed_labels(y)
        return self.y_emb(y[0]) if len(y) == 1 else self.y_emb(y).mean(0)


class BlockAttentionResidual(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.key_gain = nn.Parameter(torch.ones(width))
        self.score = nn.Linear(width, 1, bias=False)
        nn.init.zeros_(self.score.weight)

    def score_weight(self):
        return self.key_gain.float() * self.score.weight[0].float()

    def forward(self, completed, partial):
        values = torch.stack((*completed, partial), dim=-2)
        sources = values.float()
        inverse_rms = (sources.square().mean(dim=-1) + 1e-6).rsqrt()
        scores = (sources * self.score_weight()).sum(dim=-1) * inverse_rms
        return (scores.softmax(-1).unsqueeze(-1) * sources).sum(dim=-2).to(values.dtype)


def _mix(module, completed, partial):
    return module(completed, partial)


def _mixer(x):
    if (
        fused_kernels_enabled() and x.is_cuda and not torch.is_grad_enabled()
        and x.ndim == 3 and x.size(0) * x.size(1) >= 16 and x.numel() * 7 < 2**31
    ):
        try:
            from .fused import Mixer
        except ImportError:
            pass
        else:
            observe("lattice_v1_1.attn_res", "triton")
            return Mixer(x)
    observe("lattice_v1_1.attn_res", "torch")
    return _mix


class LatticeICL(LabelEmbedding):
    """Gated attention with two-layer block attention residuals."""

    def __init__(self, config):
        width = config.icl_channels
        super().__init__(width, config.task == "classification")
        self.kv_cache_format = group_setting(config.kv_cache_format, "icl")
        backend = configured_group_backend(config, "icl", native="sdpa")
        self.layers = nn.ModuleList()
        for _ in range(config.num_icl_layers):
            layer = LatticeBlock(
                width, config.num_icl_heads, QueryScaling(config.num_icl_heads),
                backend=backend, chunk=config.attention_chunk_size, site="lattice_v1_1.icl.rows",
            )
            layer.attn.gate = nn.Sequential(nn.Linear(width, width), nn.Sigmoid())
            self.layers.append(layer)
        self.attn_res_attention = nn.ModuleList(
            BlockAttentionResidual(width) for _ in self.layers[1:]
        )
        self.attn_res_ffn = nn.ModuleList(BlockAttentionResidual(width) for _ in self.layers)
        self.attn_res_output = BlockAttentionResidual(width)
        self.norm = AutocastRMSNorm(width)

    def forward(self, x, y, cache=None, *, cache_content="kv"):
        n = y.size(-1)
        if n:
            labels = self.embed_labels(y).to(x.dtype)
            x = torch.cat((x[..., :n, :] + labels, x[..., n:, :]), -2)
        mix = _mixer(x) if len(self.layers) == 12 and x.size(-1) in (256, 512) else _mix
        completed, partial = (), x
        for i, layer in enumerate(self.layers):
            if i:
                x = mix(self.attn_res_attention[i - 1], completed, partial)
            if i % 2 == 0:
                completed = (*completed, partial)
                partial = None
            kv = context_projections(
                layer, x, n, cache, ("icl", i), storage_format=self.kv_cache_format,
                site=layer.site,
            )
            if i == len(self.layers) - 1 and n:
                # The final support keys are needed even when there are no query rows.
                x = x[..., n:, :]
                completed = tuple(t[..., n:, :] for t in completed)
                partial = partial[..., n:, :]
            query = layer.query_norm(x)
            attn = layer.attn
            q = attn.scaled_query(query, kv[0].shape[-3])
            mixed = attn.sdpa(q, *kv).flatten(-2)
            update = attn.out_lin(mixed * attn.gate(query))
            partial = update if partial is None else partial + update
            del query, q, mixed, update, kv
            partial = partial + layer.mlp(mix(self.attn_res_ffn[i], completed, partial))
            record_query_layer(layer, partial)
        return self.norm(mix(self.attn_res_output, completed, partial))

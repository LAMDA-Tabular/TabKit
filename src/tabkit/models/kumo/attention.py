# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Kumo-Tabular attention projections, rotary embeddings and learned query scaling."""

import torch
from torch import nn

from ...modeling_outputs import record_attention_heads
from ...nn._backends import has_forward_hooks
from ...nn.attention import attend_table
from ...nn.query import scale_query, try_scaled_query
from ...nn.rmsnorm import AutocastRMSNorm, try_packed_key_norm_
from ...nn.rotary import apply_rotary, rotary_tables
from ...nn.transformer import PackedAttention


class Rotary(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.inv_freq = nn.Parameter(
            1 / (100_000 ** (torch.arange(0, width, 2) / width)), requires_grad=False
        )

    def tables(self, x):
        return rotary_tables(x, self.inv_freq)

    def forward(self, x):
        return apply_rotary(x, self.tables(x))


class RotaryRMSNorm(nn.Sequential):
    """Keep the checkpoint's rotary/norm slots and fuse the two on supported backends."""

    def forward(self, x):
        rotary, norm = self
        if (
            type(rotary) is Rotary and type(norm) is AutocastRMSNorm
            and norm.rmsnorm_backend in ("triton", "auto")
            and not has_forward_hooks(rotary) and not has_forward_hooks(norm)
        ):
            return norm(x, rope=rotary.tables(x))
        return super().forward(x)


class QueryScaling(nn.Module):
    length_cap = None

    def __init__(self, heads, gate_width=None):
        super().__init__()
        self.head_scale = nn.Parameter(torch.rand(heads))
        self.gate = None
        if gate_width is not None:
            self.gate = nn.Sequential(
                nn.Linear(gate_width, 64), nn.GELU(), nn.Linear(64, gate_width)
            )
            nn.init.zeros_(self.gate[-1].weight)
            nn.init.zeros_(self.gate[-1].bias)

    def forward(self, q, length):
        return scale_query(q, length, self.head_scale, self.gate)


class Attention(PackedAttention):
    def __init__(self, width, heads, scaling, rope, backend, chunk, site):
        super().__init__(width, heads)

        def head_norm():
            norm = AutocastRMSNorm(width // heads, eps=1e-6, elementwise_affine=False)
            return nn.Sequential(norm) if rope is None else RotaryRMSNorm(rope, norm)

        self.query_transform = head_norm()
        self.key_transform = head_norm()
        self.sdpa = KumoAttention(scaling, backend, chunk, site)
        nn.init.zeros_(self.out_lin.weight)
        nn.init.zeros_(self.out_lin.bias)

    @staticmethod
    def _fusable_norm(transform):
        """Only bypass the original, unobserved rotary and weight-free norm slots."""
        if type(transform) is RotaryRMSNorm:
            if len(transform) != 2 or type(transform[0]) is not Rotary or has_forward_hooks(transform[0]):
                return None
        elif type(transform) is not nn.Sequential or len(transform) != 1:
            return None
        norm = transform[-1]
        if (
            type(norm) is not AutocastRMSNorm or norm.rmsnorm_backend not in ("auto", "triton")
            or norm.eps != 1e-6 or norm.weight is not None
            or has_forward_hooks(transform) or has_forward_hooks(norm)
        ):
            return None
        return norm

    def _key_value_heads(self, kv):
        if kv.is_cuda and not torch.compiler.is_compiling() and self.sdpa.backend in ("sdpa", "chunked_sdpa"):
            transform = self.key_transform
            if (norm := self._fusable_norm(transform)) is not None:
                heads = try_packed_key_norm_(
                    kv, self.heads, norm.eps, backend=norm.rmsnorm_backend,
                    inv_freq=transform[0].inv_freq if len(transform) == 2 else None,
                )
                if heads is not None:
                    return heads
        return super()._key_value_heads(kv)

    def scaled_query(self, rows, length):
        q = self.project_query(rows)
        transform, scaling = self.query_transform, self.sdpa.query_scaling
        if isinstance(scaling, QueryScaling) and scaling.length_cap is not None:
            length = min(length, scaling.length_cap)
        if (
            q.is_cuda and not torch.is_grad_enabled() and not torch.compiler.is_compiling()
            and type(scaling) is QueryScaling and not has_forward_hooks(scaling)
            and (norm := self._fusable_norm(transform)) is not None
        ):
            tables = transform[0].tables(q) if len(transform) == 2 else None
            fused = try_scaled_query(
                q, scaling.head_scale, length, backend=norm.rmsnorm_backend, rope=tables, gate=scaling.gate,
            )
            if fused is not None:
                return fused
        return self.sdpa.scale_query(transform(q), length)

    def forward(self, query, kv, *, query_scale=None):
        attended = self.sdpa(query, *kv, query_scale=query_scale)
        return self.out_lin(attended.flatten(-2))


class KumoAttention(nn.Module):
    site = "kumo.icl.rows"

    def __init__(self, scaling, backend, chunk, site):
        super().__init__()
        self.query_scaling = scaling
        self.backend = backend
        self.chunk = chunk
        self.site = site

    def scale_query(self, q, length):
        return self.query_scaling(q, length) if self.query_scaling is not None else q

    def forward(self, q, k, v, *, query_scale=None):
        if q.numel() == 0:
            return q
        record_attention_heads(self, q, k, backend=self.backend, rows_first=True)
        return attend_table(
            self.backend,
            q,
            k,
            v,
            site=self.site,
            chunk_size=self.chunk,
            query_scale=query_scale,
        )

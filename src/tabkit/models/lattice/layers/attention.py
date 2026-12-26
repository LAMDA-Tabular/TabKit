# Adapted from TabICL v2 (https://github.com/soda-inria/tabicl).
# Copyright (c) 2025 Soda team @ Inria. BSD 3-Clause License.
# See ../NOTICE and LICENSE.
"""Lattice attention for the column, row and ICL stages."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from ...._projection import project_once, projection_enabled
from ....nn.attention import DEFAULT_FP8_MIN_CONTEXT, sdpa_with_flattened_batch
from ....nn.kv_cache import QuantizedProjection, ReplayedQueryScale, prepare_context_kv
from ....nn.multihead import attention_mask, merge_heads, project_query, split_heads
from ....nn.ssmax import create_ssmax_layer
from .norms import attach_qk_norm


class MultiheadAttention(nn.MultiheadAttention):
    """Normalize rotated Q/K heads before caching. Gate the attended values before projection."""

    backend = "native"
    site = None
    kv_cache_format = "native"
    fp8_min_context = DEFAULT_FP8_MIN_CONTEXT
    attention_chunk_size = 256

    def __init__(
        self, embed_dim, num_heads, dropout=0.0, ssmax=False, qk_norm=False, *, gated=False
    ):
        super().__init__(embed_dim, num_heads, dropout, batch_first=True)
        self.ssmax_layer = create_ssmax_layer(ssmax, num_heads, embed_dim)
        self.attn_gate = nn.Linear(embed_dim, embed_dim) if gated else None
        self.qk_norm = qk_norm
        attach_qk_norm(self, qk_norm, head_dim=self.head_dim)

    def _support_kv(self, rows, rope):
        width = self.embed_dim
        bias = None if self.in_proj_bias is None else self.in_proj_bias[width:]
        kv = F.linear(rows, self.in_proj_weight[width:], bias)
        k, v = (split_heads(t, self.num_heads) for t in kv.chunk(2, dim=-1))
        if rope is not None:
            k = rope.rotate_queries_or_keys(k)
        return (k if self.k_norm is None else self.k_norm(k)), v

    def query_heads(self, q, rope):
        q = split_heads(q, self.num_heads)
        if rope is not None:
            q = rope.rotate_queries_or_keys(q)
        return self.q_norm(q) if self.q_norm is not None else q

    def forward(
        self,
        query,
        key=None,
        value=None,
        cached_kv=None,
        key_padding_mask=None,
        attn_mask=None,
        rope=None,
        need_kv=False,
        need_weights=False,
    ):
        if need_weights and (cached_kv is not None or need_kv):
            raise ValueError("need_weights cannot be combined with cached_kv or need_kv")

        # Project the gate first to retain the release's gradient accumulation order.
        gate = self.attn_gate(query) if self.attn_gate is not None else None
        replay = cached_kv is not None and cached_kv.is_valid()
        if (
            isinstance(cached_kv, ReplayedQueryScale) and key is value and key is not None
            and not need_kv and projection_enabled()
        ):
            q = project_query(self, query)
            k, v = project_once(self, key, lambda rows: self._support_kv(rows, rope))
        elif replay:
            q = project_query(self, query)
            k, v = cached_kv.key, cached_kv.value
        else:
            if key is None or value is None or key.shape != value.shape:
                raise ValueError(
                    "Expected matching key and value tensors without a populated KV cache"
                )
            q, k, v = F._in_projection_packed(
                query, key, value, self.in_proj_weight, self.in_proj_bias
            )
            k, v = split_heads(k, self.num_heads), split_heads(v, self.num_heads)
            if rope is not None:
                k = rope.rotate_queries_or_keys(k)
            if self.k_norm is not None:
                k = self.k_norm(k)
            if need_kv:
                (k, v), _ = prepare_context_kv(
                    (k, v), self.kv_cache_format, row_dim=-2, site=self.site
                )
        q = self.query_heads(q, rope)

        rows = k.shape[-2]
        mask = attention_mask(query, self.num_heads, rows, attn_mask, key_padding_mask)
        backend = self.backend
        if backend == "native" and isinstance(k, QuantizedProjection):
            backend = "sdpa"
        result = sdpa_with_flattened_batch(
            q,
            k,
            v,
            mask,
            self.dropout if self.training else 0.0,
            ssmax_layer=self.ssmax_layer,
            readout=self,
            need_weights=need_weights,
            backend=backend,
            site=self.site,
            attention_chunk_size=self.attention_chunk_size,
            fp8_min_context=self.fp8_min_context,
            scale_cache=cached_kv,
            calibration_rows=0 if replay or isinstance(cached_kv, ReplayedQueryScale) else rows,
        )
        heads = result[0] if need_weights else result
        if gate is not None:
            heads = heads * torch.sigmoid(split_heads(gate, self.num_heads))
        output = self.out_proj(merge_heads(heads))
        if need_kv and not replay:
            return output, k, v
        if need_weights:
            return output, result[1]
        return output

# Copyright (c) 2025, Soda team @ Inria. BSD-3-Clause. See models/tabicl_v2/LICENSE-TabICL.txt.
from __future__ import annotations

from collections.abc import Callable

import torch
from torch import Tensor, nn

from ...._projection import project_once, projection_enabled
from ....nn.kv_cache import KVCacheEntry, ReplayedQueryScale, projection_input
from ....nn.layernorm import LayerNorm
from ....nn.multihead import TabMultiheadAttention, split_heads
from ....nn.residual import add_layer_norm
from ....nn.rotary import RotaryEmbedding
from ....nn.transformer import encoder_feed_forward, zero_residual_projections
from .attention import project_qkv, project_support
from .ssmax import create_ssmax_layer


class MultiheadAttention(TabMultiheadAttention):
    """TabICL's query scaling and release-specific projections."""

    site = "tabicl_v2.icl.rows"
    sdm_numerics = False

    def __init__(self, embed_dim, num_heads, dropout=0.0, ssmax=False):
        super().__init__(embed_dim, num_heads, dropout)
        self.ssmax_layer = create_ssmax_layer(ssmax, num_heads, embed_dim)

    def project_support(self, rows, rope):
        pair = project_support(rows, self.in_proj_weight, self.in_proj_bias, sdm_numerics=self.sdm_numerics)
        k, v = (split_heads(t, self.num_heads) for t in pair)
        return (k if rope is None else rope.rotate_queries_or_keys(k)), v

    def project_qkv(self, query, key, value):
        return project_qkv(
            query, key, value, self.in_proj_weight, self.in_proj_bias,
            sdm_numerics=self.sdm_numerics,
        )


class MultiheadAttentionBlock(nn.TransformerEncoderLayer):
    """Attention block supporting RoPE, scalable softmax, and KV caching."""

    attention_cls = MultiheadAttention
    norm_cls = LayerNorm

    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int,
        dropout: float = 0.0,
        activation: str | Callable = "gelu",
        norm_first: bool = True,
        bias_free_ln: bool = False,
        ssmax: bool | str = False,
        zero_init: bool = True,
    ):
        super().__init__(
            d_model,
            nhead,
            dim_feedforward,
            dropout,
            activation=activation,
            norm_first=norm_first,
            batch_first=True,
        )
        self.norm1 = self.norm_cls(d_model, bias=not bias_free_ln)
        self.norm2 = self.norm_cls(d_model, bias=not bias_free_ln)

        del self.self_attn
        self.attn = self.attention_cls(d_model, nhead, dropout, ssmax)
        if zero_init:
            self.init_weights()

    def init_weights(self):
        """Initialize projection layers to zero for stable training."""
        zero_residual_projections(self.attn.out_proj, self.linear2)

    def forward(
        self,
        q: Tensor,
        k: Tensor | None = None,
        v: Tensor | None = None,
        cached_kv: KVCacheEntry | None = None,
        key_padding_mask: Tensor | None = None,
        attn_mask: Tensor | None = None,
        train_size: int | None = None,
        rope: RotaryEmbedding | None = None,
        need_kv: bool = False,
        need_projection_input: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor] | tuple[Tensor, Tensor, Tensor]:
        if train_size is not None and (k is not None or v is not None):
            raise ValueError("Provide either train_size or explicit key/value tensors")
        replay = cached_kv is not None and cached_kv.is_valid()
        if need_projection_input and (train_size is None or need_kv or replay):
            raise ValueError("Collect projection inputs only when encoding support without KV")

        query = self.norm1(q) if self.norm_first else q
        if replay:
            key = value = None
        elif train_size is not None:
            key = value = query[..., :train_size, :]
        elif isinstance(cached_kv, ReplayedQueryScale) and k is v and k is not None:
            def support_input(rows):
                if self.norm_first and not cached_kv.rows_normalized:
                    rows = self.norm1(rows)
                # A fitted AMP context can later run without autocast, e.g. on CPU.
                if not torch.is_autocast_enabled(rows.device.type):
                    rows = rows.to(self.attn.in_proj_weight.dtype)
                return rows

            if not need_kv and isinstance(self.attn, MultiheadAttention) and projection_enabled():
                pair = project_once(
                    self.attn, k, lambda rows: self.attn.project_support(support_input(rows), rope)
                )
                cached_kv = KVCacheEntry(*pair, query_scale=cached_kv.query_scale)
                key = value = None
            else:
                key = value = support_input(k)
        else:
            k = q if k is None else k
            v = q if v is None else v
            if self.norm_first:
                key = query if k is q else self.norm1(k)
                value = key if v is k else self.norm1(v)
            else:
                key, value = k, v

        result = self.attn(
            query,
            key,
            value,
            cached_kv=cached_kv,
            key_padding_mask=key_padding_mask,
            attn_mask=attn_mask,
            rope=rope,
            need_kv=need_kv and not replay,
        )
        # Keep only the requested support state across the feed-forward expansion.
        kv = result[1:] if isinstance(result, tuple) else None
        update = self.dropout1(result[0] if kv is not None else result)
        # Round only the stored K/V input. The residual retains its original precision.
        support = projection_input(key) if need_projection_input else None
        del result, query, key, value
        if self.norm_first:
            x, normalized = add_layer_norm(q, update, self.norm2)
            del update
            x = x + encoder_feed_forward(self, normalized)
        else:
            x = self.norm1(q + update)
            del update
            x = self.norm2(x + encoder_feed_forward(self, x))
        if kv is not None:
            return x, kv[0], kv[1]
        if support is not None:
            return x, support
        return x

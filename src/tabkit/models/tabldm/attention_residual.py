# Copyright (C) 2026 Xiaomi Corporation. SPDX-License-Identifier: Apache-2.0
# Adapted for TabKit. See LICENSE-Xiaomi.txt.
"""Depth-wise attention residuals for the row encoder and the ICL decoder."""

from collections import OrderedDict

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from ...modeling_outputs import record_support_layer
from ...nn.kv_cache import KVCacheEntry
from ...nn.rotary import RotaryEmbedding
from ...stage_batching import EncoderStages
from .._tabicl_shared.layers.blocks import (
    MultiheadAttention,
    MultiheadAttentionBlock,
)
from .._tabicl_shared.layers.inference import InferenceManager
from .._tabicl_shared.layers.kv_cache import LayerInputCache
from .._tabicl_shared.readout import TabICLReadout
from .experts import SparseMoEFeedForward


class RMSNorm(nn.Module):
    """The released network accumulates in FP32 and casts back after scaling."""

    def __init__(self, width):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))

    def forward(self, x):
        values = x.float()
        norm = torch.rsqrt(values.square().mean(-1, keepdim=True) + 1e-6)
        return ((values * norm) * self.weight.float()).to(x.dtype)


class AttentionResidualLayer(nn.Module):
    def __init__(self, width, heads, config, *, ssmax, routed):
        super().__init__()
        hidden = width * config.ff_factor
        self.attn = MultiheadAttention(width, heads, config.dropout, ssmax)
        self.attn_norm = RMSNorm(width)
        self.mlp_norm = RMSNorm(width)
        self.norm_first = config.norm_first
        self.dropout = nn.Dropout(config.dropout)
        self.moe_ffn = SparseMoEFeedForward(width, hidden, config) if routed else None
        if not routed:
            self.linear1 = nn.Linear(width, hidden)
            self.linear2 = nn.Linear(hidden, width)
            self.activation = (
                {"gelu": F.gelu, "relu": F.relu}[config.activation]
                if isinstance(config.activation, str)
                else config.activation
            )

    def forward(
        self,
        hidden,
        residual,
        train_size,
        rope,
        key_mask,
        cached_kv,
        store_cache,
        support=None,
    ):
        query = self.attn_norm(hidden) if self.norm_first else hidden
        if support is not None:
            key = value = self.attn_norm(support) if self.norm_first else support
        elif train_size is None:
            key = value = query
        else:
            # The checkpoint uses separate projections of these two strided support views.
            key, value = query[..., :train_size, :], query[..., :train_size, :]
        attention = self.attn(
            query,
            key=key,
            value=value,
            rope=rope,
            key_padding_mask=key_mask,
            cached_kv=cached_kv,
            need_kv=store_cache,
        )
        entry = None
        if store_cache:
            attention, cached_kv.key, cached_kv.value = attention
            entry = cached_kv
        partial = self.dropout(attention)
        if residual is not None:
            partial = residual + partial
        x = self.mlp_norm(partial) if self.norm_first else partial
        mlp = (
            self.moe_ffn(x)
            if self.moe_ffn is not None
            else self.linear2(self.dropout(self.activation(self.linear1(x))))
        )
        return partial + self.dropout(mlp), entry


class AttentionResidualEncoder(nn.Module):
    def __init__(self, width, heads, depth, config, *, row_encoder=False):
        super().__init__()
        self.layers = nn.ModuleList(
            AttentionResidualLayer(
                width,
                heads,
                config,
                ssmax=False if row_encoder else config.icl_ssmax,
                routed=not row_encoder and index >= depth - 8,
            )
            for index in range(depth)
        )
        self.block_size = config.block_size
        self.stride = config.attnres_stride
        self.recompute = config.recompute
        self.attn_res_projs = nn.ModuleList(
            nn.Linear(width, 1, bias=False) for _ in range(depth // self.stride)
        )
        self.attn_res_norms = nn.ModuleList(RMSNorm(width) for _ in self.attn_res_projs)
        self.rope = (
            RotaryEmbedding(
                width // heads,
                theta=config.row_rope_base,
                interleaved=config.row_rope_interleaved,
            )
            if row_encoder
            else None
        )

    def forward(
        self,
        src,
        train_size=None,
        key_padding_mask=None,
        *,
        cache=None,
        store_cache=False,
    ):
        blocks = [src]
        partial = src
        for step, layer in enumerate(self.layers, start=1):
            hidden = partial
            if step % self.stride == 0:
                index = step // self.stride - 1
                values = torch.stack([*blocks, partial])
                scores = (
                    self.attn_res_norms[index](values)
                    * self.attn_res_projs[index].weight.squeeze(0)
                ).sum(dim=-1)
                hidden = (scores.softmax(dim=0).unsqueeze(-1) * values).sum(dim=0)
            if self.block_size > 0 and step % self.block_size == 0:
                blocks.append(partial)
                partial = None
            layer_repr = isinstance(cache, LayerInputCache)
            cached = support = None
            if store_cache:
                cached = KVCacheEntry()
            elif layer_repr:
                support, cached = cache.replay(step - 1)
            elif cache is not None:
                cached = cache.kv[step - 1]
            args = (
                hidden,
                partial,
                train_size,
                self.rope,
                key_padding_mask,
                cached,
                store_cache and not layer_repr,
                support,
            )
            if self.recompute and self.training and cache is None:
                partial, entry = checkpoint(layer, *args, use_reentrant=False)
            else:
                partial, entry = layer(*args)
            if store_cache and layer_repr:
                cache.store(step - 1, hidden[..., :train_size, :], cached.query_scale)
            elif store_cache:
                cache.kv[step - 1] = entry
            if store_cache:
                record_support_layer(step - 1, partial)
        return partial

    def forward_with_cache(
        self, src, icl_cache, train_size=None, use_cache=False, store_cache=True
    ):
        if use_cache == store_cache or (store_cache and train_size is None):
            raise ValueError(
                "Choose one cache operation and supply the support length when building KV"
            )
        return self(src, train_size, cache=icl_cache, store_cache=store_cache)


class TabLDMRowEncoder(nn.Module):
    """Pool a row's cell embeddings into its concatenated CLS tokens."""

    def __init__(self, config):
        super().__init__()
        width = config.embed_dim
        self.num_cls = config.row_num_cls
        self.cls_tokens = nn.Parameter(torch.empty(self.num_cls, width))
        nn.init.trunc_normal_(self.cls_tokens, std=0.02)
        self.encoder_prefix = AttentionResidualEncoder(
            width, config.row_nhead, config.row_num_blocks - 1, config, row_encoder=True
        )
        self.final_block = MultiheadAttentionBlock(
            width,
            config.row_nhead,
            width * config.ff_factor,
            dropout=config.dropout,
            activation=config.activation,
            norm_first=config.norm_first,
            bias_free_ln=True,
        )
        self.final_block.norm1 = RMSNorm(width)
        self.final_block.norm2 = RMSNorm(width)
        self.rope = self.encoder_prefix.rope
        self.out_ln = RMSNorm(width) if config.norm_first else nn.Identity()
        self.inference_mgr = InferenceManager(
            enc_name="tf_row", out_dim=width * self.num_cls, out_no_seq=True
        )

    def _aggregate(self, embeddings, key_mask=None):
        hidden = self.encoder_prefix(embeddings, key_padding_mask=key_mask)
        cls = self.final_block(
            q=hidden[..., : self.num_cls, :],
            k=hidden,
            v=hidden,
            key_padding_mask=key_mask,
            rope=self.rope,
        )
        return self.out_ln(cls).flatten(-2)

    def forward(self, embeddings, d=None, mgr_config=None):
        x = embeddings.clone()
        x[:, :, : self.num_cls] = self.cls_tokens
        if self.training:
            mask = (
                None
                if d is None
                else torch.arange(x.size(2), device=x.device)[None, None, :]
                >= (d + self.num_cls)[:, None, None]
            )
            return self._aggregate(x, mask)
        settings = EncoderStages().ROW_CONFIG if mgr_config is None else mgr_config
        self.inference_mgr.configure(**settings)
        return self.inference_mgr(self._aggregate, inputs=OrderedDict(embeddings=x))


class TabLDMICLDecoder(TabICLReadout):
    """Use the common task decoder with the Xiaomi residual stack and RMSNorm."""

    def __init__(self, config):
        width = config.embed_dim * config.row_num_cls
        outputs = config.max_classes or config.num_quantiles
        super().__init__(
            encoder=AttentionResidualEncoder(
                width, config.icl_nhead, config.icl_num_blocks, config
            ),
            max_classes=config.max_classes,
            out_dim=outputs,
            d_model=width,
            norm=RMSNorm(width) if config.norm_first else None,
            inference_mgr=InferenceManager(enc_name="tf_icl", out_dim=outputs),
            inference_config=EncoderStages,
        )

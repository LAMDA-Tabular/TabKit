# Copyright (c) 2025, Soda team @ Inria. BSD-3-Clause. See ../models/tabicl_v2/LICENSE-TabICL.txt.
"""Column attention over sets of rows, independent of the family's attention kernel."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from .kv_cache import KVCache, KVCacheEntry


class InducedSelfAttentionBlock(nn.Module):
    """Summarize the support rows with learned vectors, then update every row."""

    share_kv_projection = False

    def __init__(
        self,
        attention_block: type[nn.Module],
        d_model: int,
        nhead: int,
        dim_feedforward: int,
        num_inds: int = 16,
        *,
        skip_value: float = -100.0,
        ssmax: bool | str | None = None,
        **block_options,
    ):
        super().__init__()
        if d_model % nhead:
            raise ValueError(
                f"d_model ({d_model}) must be divisible by nhead ({nhead})"
            )

        # Only the support reduction scales attention with the sequence length.
        shape = (d_model, nhead, dim_feedforward)
        scale = {} if ssmax is None else {"ssmax": ssmax}
        self.multihead_attn1 = attention_block(*shape, **block_options, **scale)
        self.multihead_attn2 = attention_block(*shape, **block_options)
        self.ind_vectors = nn.Parameter(torch.empty(num_inds, d_model))
        nn.init.trunc_normal_(self.ind_vectors, std=0.02)
        self.skip_value = skip_value

    def _summarize(self, src: Tensor, train_size: int | None) -> Tensor:
        vectors = self.ind_vectors.expand(*src.shape[:-2], -1, -1)
        if train_size is None:
            return self.multihead_attn1(vectors, src, src)
        # Identical objects allow one pre-norm and a packed KV projection.
        # Preserve separate projections for training and families that rely on their rounding.
        support = src[..., :train_size, :]
        shared = self.share_kv_projection and not self.training and not torch.is_grad_enabled()
        return self.multihead_attn1(vectors, support, support if shared else src[..., :train_size, :])

    def forward_unpadded(self, src: Tensor, train_size: int | None = None) -> Tensor:
        """Run induced attention without checking for padded columns on the host."""
        summary = self._summarize(src, train_size)
        return self.multihead_attn2(src, summary, summary)

    def forward(self, src: Tensor, train_size: int | None = None) -> Tensor:
        skip = (src == self.skip_value).all(dim=(-2, -1))
        if not skip.any():
            return self.forward_unpadded(src, train_size)
        out = torch.full_like(src, self.skip_value)
        if not skip.all():
            out[~skip] = self.forward_unpadded(src[~skip], train_size)
        return out


class CachedInducedSelfAttentionBlock(InducedSelfAttentionBlock):
    """Cache the projected summary without changing the column batch layout."""

    def forward_with_cache(
        self,
        src: Tensor,
        col_cache: KVCache,
        block_idx: int,
        train_size: int | None = None,
        use_cache: bool = False,
        store_cache: bool = True,
    ) -> Tensor:
        validate_cache_usage(train_size, use_cache, store_cache)
        skip = (src == self.skip_value).all(dim=(-2, -1))
        entry = col_cache.kv.get(block_idx) if use_cache else None
        if entry is not None and entry.is_valid():
            # Keep the mask on device. Reading skip.all() per layer stalls CUDA replay.
            out = self.multihead_attn2(src, cached_kv=entry)
        elif skip.all():
            return torch.full_like(src, self.skip_value)
        elif use_cache:
            raise KeyError(f"Missing column attention cache for block {block_idx}")
        else:
            summary = self._summarize(src, train_size)
            out, key, value = self.multihead_attn2(src, summary, summary, need_kv=True)
            col_cache.kv[block_idx] = KVCacheEntry(key=key, value=value)
        return out.masked_fill_(skip[..., None, None], self.skip_value)


def validate_cache_usage(
    train_size: int | None, use_cache: bool, store_cache: bool
) -> None:
    if use_cache == store_cache:
        raise ValueError("Exactly one of use_cache or store_cache must be True")
    if store_cache and train_size is None:
        raise ValueError("train_size must be provided when store_cache=True")


class SetTransformer(nn.Module):
    """Stack induced attention blocks with a family-specific attention implementation."""

    block_type = InducedSelfAttentionBlock

    def __init__(
        self,
        attention_block: type[nn.Module],
        num_blocks: int,
        *,
        recompute: bool = False,
        **options,
    ):
        super().__init__()
        self.blocks = nn.ModuleList(
            self.block_type(attention_block, **options) for _ in range(num_blocks)
        )
        self.recompute = recompute

    def forward(self, src: Tensor, train_size: int | None = None) -> Tensor:
        for block in self.blocks:
            if self.recompute:
                src = checkpoint(block, src, train_size=train_size, use_reentrant=False)
            else:
                src = block(src, train_size)
        return src


class CachedSetTransformer(SetTransformer):
    """With a cache, a support prefix builds summaries and a query-only batch reads them."""

    block_type = CachedInducedSelfAttentionBlock

    def forward(
        self,
        src: Tensor,
        train_size: int | None = None,
        *,
        col_cache: KVCache | None = None,
    ) -> Tensor:
        if col_cache is None:
            return super().forward(src, train_size)
        for index, block in enumerate(self.blocks):
            src = block.forward_with_cache(
                src,
                col_cache,
                index,
                train_size,
                use_cache=train_size is None,
                store_cache=train_size is not None,
            )
        return src

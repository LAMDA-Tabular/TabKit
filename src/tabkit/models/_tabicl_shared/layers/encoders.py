# Copyright (c) 2025, Soda team @ Inria. BSD-3-Clause. See models/tabicl_v2/LICENSE-TabICL.txt.
from __future__ import annotations

from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from ....modeling_outputs import record_support_layer
from ....nn.kv_cache import KVCache, KVCacheEntry, LayerInputCache
from ....nn.rotary import RotaryEmbedding
from ....nn.set_transformer import validate_cache_usage
from .blocks import MultiheadAttentionBlock


class Encoder(nn.Module):
    """Stack of multihead attention blocks."""

    block_cls = MultiheadAttentionBlock
    contiguous_rope = False

    def __init__(
        self,
        num_blocks: int,
        d_model: int,
        nhead: int,
        dim_feedforward: int,
        dropout: float = 0.0,
        activation: str = "gelu",
        norm_first: bool = True,
        bias_free_ln: bool = False,
        use_rope: bool = False,
        rope_base: int = 100000,
        rope_interleaved: bool = True,
        ssmax: bool | str = False,
        zero_init: bool = True,
        recompute: bool = False,
    ):
        super().__init__()

        if d_model % nhead != 0:
            raise ValueError(
                f"d_model ({d_model}) must be divisible by nhead ({nhead})"
            )

        self.blocks = nn.ModuleList(
            [
                self.block_cls(
                    d_model=d_model,
                    nhead=nhead,
                    dim_feedforward=dim_feedforward,
                    dropout=dropout,
                    activation=activation,
                    norm_first=norm_first,
                    bias_free_ln=bias_free_ln,
                    ssmax=ssmax,
                    zero_init=zero_init,
                )
                for _ in range(num_blocks)
            ]
        )

        self.rope = (
            RotaryEmbedding(
                dim=d_model // nhead,
                theta=rope_base,
                interleaved=rope_interleaved,
                contiguous_output=self.contiguous_rope,
            )
            if use_rope
            else None
        )
        self.recompute = recompute

    def forward(self, src: Tensor, train_size: int | None = None) -> Tensor:
        """Process input through the stacked blocks."""
        out = src
        for block in self.blocks:
            if self.recompute:
                out = checkpoint(
                    block,
                    out,
                    train_size=train_size,
                    rope=self.rope,
                    use_reentrant=False,
                )
            else:
                out = block(q=out, train_size=train_size, rope=self.rope)

        return out

    def forward_with_cache(
        self,
        src: Tensor,
        icl_cache: KVCache,
        train_size: int | None = None,
        use_cache: bool = False,
        store_cache: bool = True,
    ) -> Tensor:
        """Process input through the stacked blocks with KV caching support."""

        validate_cache_usage(train_size, use_cache, store_cache)
        out = src
        for layer_idx, block in enumerate(self.blocks):
            if isinstance(icl_cache, LayerInputCache):
                if use_cache:
                    support, scale = icl_cache.replay(layer_idx)
                    out = block(
                        q=out, k=support, v=support, rope=self.rope, cached_kv=scale
                    )
                else:
                    scale = KVCacheEntry()
                    out, support = block(
                        q=out, train_size=train_size, rope=self.rope, cached_kv=scale,
                        need_projection_input=True,
                    )
                    icl_cache.store(
                        layer_idx, support, scale.query_scale, normalized=block.norm_first,
                    )
                    record_support_layer(layer_idx, out)
                continue
            if use_cache:
                # When using cache, src is already test-only data; no train_size needed
                out = block(q=out, rope=self.rope, cached_kv=icl_cache.kv[layer_idx])
            else:
                # Compute K/V for training data and store in cache
                entry = KVCacheEntry()
                out, entry.key, entry.value = block(
                    q=out,
                    train_size=train_size,
                    rope=self.rope,
                    need_kv=True,
                    cached_kv=entry,
                )
                icl_cache.kv[layer_idx] = entry
                record_support_layer(layer_idx, out)

        return out

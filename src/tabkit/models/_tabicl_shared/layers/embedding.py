# Copyright (c) 2025, Soda team @ Inria. BSD-3-Clause. See models/tabicl_v2/LICENSE-TabICL.txt.
from __future__ import annotations

from collections.abc import Callable
from typing import Literal

from ....nn.embeddings import ColumnInputLinear
from ....nn.layernorm import LayerNorm
from ....nn.set_transformer import CachedSetTransformer
from ....stage_batching import EncoderStages
from ..columns import ColumnStage
from .blocks import MultiheadAttentionBlock
from .inference import InferenceManager


class ColEmbedding(ColumnStage):
    """Distribution-aware column-wise embedding."""

    projection_cls = ColumnInputLinear
    attention_block = MultiheadAttentionBlock
    norm_cls = LayerNorm
    manager_cls = InferenceManager
    config_cls = EncoderStages

    def __init__(
        self,
        embed_dim: int,
        num_blocks: int,
        nhead: int,
        dim_feedforward: int,
        num_inds: int,
        dropout: float = 0.0,
        activation: str | Callable = "gelu",
        norm_first: bool = True,
        bias_free_ln: bool = False,
        affine: bool = True,
        feature_group: bool | Literal["same", "valid"] = False,
        feature_group_size: int = 3,
        target_aware: bool = False,
        max_classes: int = 10,
        reserve_cls_tokens: int = 4,
        ssmax: bool | str = False,
        zero_init: bool = True,
        mixed_radix_ensemble: bool = True,
        recompute: bool = False,
    ) -> None:
        projection = self.projection_cls(
            feature_group_size if feature_group else 1, embed_dim
        )
        encoder = CachedSetTransformer(
            self.attention_block,
            num_blocks=num_blocks,
            d_model=embed_dim,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            num_inds=num_inds,
            dropout=dropout,
            activation=activation,
            norm_first=norm_first,
            bias_free_ln=bias_free_ln,
            ssmax=ssmax,
            zero_init=zero_init,
            recompute=recompute,
        )
        super().__init__(
            embed_dim,
            cell_projection=projection,
            column_encoder=encoder,
            norm_first=norm_first,
            bias_free_ln=bias_free_ln,
            affine=affine,
            feature_group=feature_group,
            feature_group_size=feature_group_size,
            target_aware=target_aware,
            max_classes=max_classes,
            reserve_cls_tokens=reserve_cls_tokens,
            mixed_radix_ensemble=mixed_radix_ensemble,
        )

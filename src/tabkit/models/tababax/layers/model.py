# This file is based on TabICL v2 and has been modified by TabAbax.
# https://github.com/soda-inria/tabicl
#
# Original copyright:
# Copyright (c) 2025, Soda team @ Inria
#
# TabAbax modifications:
# Copyright (c) 2026 TabAbax
#
# The original TabICL-derived portions remain under BSD-3-Clause.
# See NOTICE and LICENSES/BSD-3-Clause.txt.

"""In-context table model.

Derived from TabICL (https://github.com/soda-inria/tabicl), Copyright (c) 2025,
Soda team @ Inria, BSD-3-Clause. See NOTICE. The class and cache names differ.
The architecture and these parameter descriptions are theirs.
"""

from __future__ import annotations

from typing import Literal, Optional, Union

from torch import nn

from ....postprocessing import QuantileToDistribution
from ..._tabicl_shared.network import TabICLNetworkBase
from ..._tabicl_shared.readout import TabICLReadout
from .embedding import ColEmbedding, ColInteraction
from ....stage_batching import EncoderStages, StageRunner
from .interaction import RowInteraction
from .kv_cache import TabAbaxCache
from .layers import Encoder


class TabAbax(TabICLNetworkBase):
    """Encode Fourier cells with two column and row passes before the ICL decoder."""

    cache_class = TabAbaxCache
    cache_modes = ("kv", "repr")

    def __init__(
        self,
        max_classes: int = 10,
        num_quantiles: int = 999,
        embed_dim: int = 128,
        col_num_blocks: int = 3,
        col_nhead: int = 8,
        col_num_inds: int = 128,
        col_affine: bool = False,
        col_feature_group: Union[bool, Literal["same", "valid"]] = "same",
        col_feature_group_size: int = 3,
        col_target_aware: bool = True,
        col_ssmax: Union[
            bool,
            Literal[
                "none",
                "ssmax",
                "ssmax-mlp",
                "ssmax-mlp-elementwise",
                "qassmax-mlp",
                "qassmax-mlp-elementwise",
            ],
        ] = "qassmax-mlp-elementwise",
        row_num_blocks: int = 3,
        row_nhead: int = 8,
        row_num_cls: int = 4,
        row_rope_base: float = 100000,
        row_rope_interleaved: bool = True,
        icl_num_blocks: int = 12,
        icl_nhead: int = 8,
        icl_ssmax: Union[
            bool,
            Literal[
                "none",
                "ssmax",
                "ssmax-mlp",
                "ssmax-mlp-elementwise",
                "qassmax-mlp",
                "qassmax-mlp-elementwise",
            ],
        ] = "qassmax-mlp-elementwise",
        ff_factor: int = 2,
        dropout: float = 0.0,
        activation: str | callable = "gelu",
        norm_first: bool = True,
        bias_free_ln: bool = False,
        zero_init: bool = True,
        recompute: bool = False,
    ):
        super().__init__()
        icl_dim = embed_dim * row_num_cls  # CLS tokens are concatenated for ICL

        # Determine task type
        if max_classes == 0:  # Regression
            if num_quantiles <= 0:
                raise ValueError(
                    "For regression (max_classes=0), num_quantiles must be greater than 0."
                )
            out_dim = num_quantiles
            self.quantile_dist = QuantileToDistribution(num_quantiles=num_quantiles)
        else:  # Classification
            out_dim = max_classes

        self.max_classes = max_classes
        self.num_quantiles = num_quantiles
        self.embed_dim = embed_dim
        self.col_num_blocks = col_num_blocks
        self.col_nhead = col_nhead
        self.col_num_inds = col_num_inds
        self.col_affine = col_affine
        self.col_feature_group = col_feature_group
        self.col_feature_group_size = col_feature_group_size
        self.col_target_aware = col_target_aware
        self.col_ssmax = col_ssmax
        self.row_num_blocks = row_num_blocks
        self.row_nhead = row_nhead
        self.row_num_cls = row_num_cls
        self.row_rope_base = row_rope_base
        self.row_rope_interleaved = row_rope_interleaved
        self.icl_num_blocks = icl_num_blocks
        self.icl_nhead = icl_nhead
        self.icl_ssmax = icl_ssmax
        self.ff_factor = ff_factor
        self.dropout = dropout
        self.activation = activation
        self.norm_first = norm_first
        self.bias_free_ln = bias_free_ln
        self.zero_init = zero_init

        self.col_embedder = ColEmbedding(
            embed_dim=embed_dim,
            num_blocks=col_num_blocks,
            nhead=col_nhead,
            num_inds=col_num_inds,
            dim_feedforward=embed_dim * ff_factor,
            dropout=dropout,
            activation=activation,
            norm_first=norm_first,
            bias_free_ln=bias_free_ln,
            affine=col_affine,
            feature_group=col_feature_group,
            feature_group_size=col_feature_group_size,
            target_aware=col_target_aware,
            max_classes=max_classes,
            reserve_cls_tokens=row_num_cls,
            ssmax=col_ssmax,
            zero_init=zero_init,
            recompute=recompute,
        )

        # First row-interaction stage:
        # inject CLS tokens and keep the complete token sequence.
        self.row_interactor = RowInteraction(
            embed_dim=embed_dim,
            num_blocks=row_num_blocks,
            nhead=row_nhead,
            dim_feedforward=embed_dim * ff_factor,
            num_cls=row_num_cls,
            rope_base=row_rope_base,
            rope_interleaved=row_rope_interleaved,
            dropout=dropout,
            activation=activation,
            norm_first=norm_first,
            bias_free_ln=bias_free_ln,
            zero_init=zero_init,
            recompute=recompute,
            output_full_sequence=True,
            inject_cls_tokens=True,
        )

        # Second column-interaction stage:
        # process the existing CLS + feature embeddings.
        self.col_interactor_2 = ColInteraction(
            embed_dim=embed_dim,
            num_blocks=col_num_blocks,
            nhead=col_nhead,
            num_inds=col_num_inds,
            dim_feedforward=embed_dim * ff_factor,
            dropout=dropout,
            activation=activation,
            norm_first=norm_first,
            bias_free_ln=bias_free_ln,
            ssmax=col_ssmax,
            zero_init=zero_init,
            recompute=recompute,
        )

        # Second row-interaction stage:
        # preserve the existing CLS tokens and output CLS representations only.
        self.row_interactor_2 = RowInteraction(
            embed_dim=embed_dim,
            num_blocks=row_num_blocks,
            nhead=row_nhead,
            dim_feedforward=embed_dim * ff_factor,
            num_cls=row_num_cls,
            rope_base=row_rope_base,
            rope_interleaved=row_rope_interleaved,
            dropout=dropout,
            activation=activation,
            norm_first=norm_first,
            bias_free_ln=bias_free_ln,
            zero_init=zero_init,
            recompute=recompute,
            output_full_sequence=False,
            inject_cls_tokens=False,
        )

        icl = Encoder(
            d_model=icl_dim,
            num_blocks=icl_num_blocks,
            nhead=icl_nhead,
            dim_feedforward=icl_dim * ff_factor,
            dropout=dropout,
            activation=activation,
            norm_first=norm_first,
            bias_free_ln=bias_free_ln,
            ssmax=icl_ssmax,
            zero_init=zero_init,
            recompute=recompute,
        )

        self.icl_predictor = TabICLReadout(
            encoder=icl,
            max_classes=max_classes,
            out_dim=out_dim,
            d_model=icl_dim,
            norm=nn.LayerNorm(icl_dim, bias=not bias_free_ln) if norm_first else None,
            inference_mgr=StageRunner(enc_name="tf_icl", out_dim=out_dim),
            inference_config=EncoderStages,
        )

        # KV cache for efficient inference
        self._cache: Optional[TabAbaxCache] = None

    def _column_state(self, cache):
        return cache.col_cache, cache.second_col_cache

    def encode_rows(
        self,
        X,
        y_train,
        config,
        *,
        d=None,
        embed_with_test=False,
        feature_shuffles=None,
        column_cache=None,
        store_cache=False,
    ):
        """Alternate column and row interactions, preserving the release cache layout."""
        first_cache, second_cache = (None, None) if column_cache is None else column_cache
        col_config = config.COL_CONFIG if config is not None else None
        row_config = config.ROW_CONFIG if config is not None else None
        train_size = y_train.size(1) if y_train is not None else None
        cells = self.col_embedder(
            X,
            y_train=y_train,
            d=d,
            embed_with_test=embed_with_test,
            feature_shuffles=feature_shuffles,
            mgr_config=col_config,
            col_cache=first_cache,
        )
        cells = self.row_interactor(cells, d=d, mgr_config=row_config)
        cells = self.col_interactor_2(
            cells,
            train_size=None if embed_with_test and column_cache is None else train_size,
            col_cache=second_cache,
            mgr_config=col_config,
        )
        return self.row_interactor_2(cells, d=d, mgr_config=row_config)

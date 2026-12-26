# Copyright (c) 2025, Soda team @ Inria. BSD-3-Clause. See models/tabicl_v2/LICENSE-TabICL.txt.
"""The shared column, row and labeled-row forward, with optional context caching."""

from __future__ import annotations

from dataclasses import fields

import torch
from torch import nn

from ...nn.layernorm import LayerNorm
from ...postprocessing import QuantileToDistribution, quantile_statistics
from ...stage_batching import EncoderStages
from .configuration import TabICLArchitecture
from .layers.kv_cache import LayerInputCache, TabICLCache


class TabICLNetworkBase(nn.Module):
    """Shared forward for column-row-ICL networks.

    Each family builds its own row encoder, ICL stack and distribution decoder.
    Per-member calls use the same ordered stages for joint and cached prediction.
    """

    # Resolve the default implementations lazily inside each stage builder.
    column_encoder_class = None
    row_encoder_class = None
    icl_predictor_class = None
    cache_class = TabICLCache
    inference_config_class = EncoderStages
    cache_contents = ("kv", "repr", "layer_repr")
    supports_cache_only = False

    def _column_state(self, cache):
        return cache.col_cache

    def _icl_settings(self, rows, config):
        return config.ICL_CONFIG if config is not None else None

    def _icl_cache(self, cache, rows):
        return cache

    def query_embeddings(self, x, y, config, **column_options):
        if y.size(1) > x.size(1):
            raise ValueError("Number of support rows exceeds total rows")
        rows = self.encode_rows(x, y, config, **column_options)
        hidden = self.icl_predictor.encode_labeled_rows(rows, y)
        return hidden[:, y.size(1) :]

    def forward(
        self,
        X,
        y_train,
        d=None,
        embed_with_test=False,
        feature_shuffles=None,
        return_logits=True,
        softmax_temperature=0.9,
        inference_config=None,
        **column_options,
    ):
        """Encode the joint table, then decode the unlabeled suffix."""
        if y_train.size(1) > X.size(1):
            raise ValueError("Number of support rows exceeds total rows")
        if (
            self.training
            and d is not None
            and len(d.unique()) == 1
            and d[0] == X.size(-1)
        ):
            d = None
        config = (
            None if self.training else inference_config or self.inference_config_class()
        )
        rows = self.encode_rows(
            X,
            y_train,
            config,
            d=d if self.training else None,
            feature_shuffles=None if self.training else feature_shuffles,
            embed_with_test=embed_with_test,
            **column_options,
        )
        return self.icl_predictor(
            rows,
            y_train=y_train,
            return_logits=return_logits,
            softmax_temperature=softmax_temperature,
            mgr_config=self._icl_settings(rows, config),
        )

    def encode_support(self, support, labels, *, cache_content="kv", inference_config=None, **column_options):
        """Return a complete cache owned by the caller, including column statistics."""
        if cache_content not in self.cache_contents:
            raise ValueError(f"Expected one of {self.cache_contents}, got {cache_content!r}")
        if support.size(1) != labels.size(1):
            raise ValueError("Every support row needs a label")
        config = inference_config or self.inference_config_class()
        cache = self.cache_class(
            train_shape=support.shape,
            num_classes=len(labels[0].unique()) if self.max_classes else 0,
            icl_cache=LayerInputCache() if cache_content == "layer_repr" else None,
        )
        rows = self.encode_rows(
            support, labels, config, column_cache=self._column_state(cache),
            store_cache=True, **column_options,
        )
        if cache_content == "repr":
            cache.row_repr = self.icl_predictor.prepare_repr_cache(rows, labels)
        else:
            self.icl_predictor.forward_with_cache(
                rows, icl_cache=cache.icl_cache, y_train=labels, num_classes=cache.num_classes,
                store_cache=True, cache_only=self.supports_cache_only,
                mgr_config=self._icl_settings(rows, config),
            )
        return cache

    def decode_query(
        self, query, state, *, return_logits=True, softmax_temperature=0.9,
        inference_config=None, **column_options,
    ):
        """Read one support state without retaining it on the frozen network."""
        if state is None or state.is_empty():
            raise ValueError("Pass a populated state from encode_support")
        config = inference_config or self.inference_config_class()
        rows = self.encode_rows(
            query, None, config, column_cache=self._column_state(state),
            store_cache=False, **column_options,
        )
        options = dict(
            num_classes=state.num_classes, return_logits=return_logits,
            softmax_temperature=softmax_temperature, mgr_config=self._icl_settings(rows, config),
        )
        if state.row_repr is not None:
            support = state.row_repr.to(rows.device)
            return self.icl_predictor.forward_with_repr_cache(
                torch.cat((support, rows), dim=1), train_size=support.size(1), **options
            )
        return self.icl_predictor.forward_with_cache(
            rows, icl_cache=self._icl_cache(state.icl_cache, rows),
            use_cache=True, store_cache=False, **options,
        )

    def predict_stats(
        self,
        X,
        y_train,
        output_type="mean",
        alphas=None,
        embed_with_test=False,
        inference_config=None,
        **column_options,
    ):
        if self.max_classes:
            raise ValueError("predict_stats requires a regression head")
        scores = self(
            X,
            y_train,
            embed_with_test=embed_with_test,
            inference_config=inference_config,
            **column_options,
        )
        return quantile_statistics(self.quantile_dist(scores), output_type, alphas)

    def decode_statistics(self, query, state, *, output_type="mean", alphas=None, **options):
        if self.max_classes:
            raise ValueError("decode_statistics requires a regression head")
        scores = self.decode_query(query, state, **options)
        return quantile_statistics(self.quantile_dist(scores), output_type, alphas)


class TabICLNetwork(TabICLNetworkBase):
    """Encode columns, pool cells into row tokens, then predict from labeled support rows.

    Inputs are [batch, rows, features], with support rows preceding query rows.
    The backbone and task heads share the column, row and ICL encoders.
    """

    def __init__(self, config: TabICLArchitecture):
        super().__init__()
        # Published dimensions are also read on fitted networks and by batch planners.
        for field in fields(config):
            setattr(self, field.name, getattr(config, field.name))

        if config.max_classes == 0:
            if config.num_quantiles <= 0:
                raise ValueError(
                    "For regression (max_classes=0), num_quantiles must be greater than 0."
                )
            self.quantile_dist = QuantileToDistribution(num_quantiles=config.num_quantiles)

        self.col_embedder = self.build_column_encoder(config)
        self.row_interactor = self.build_row_encoder(config)
        self.icl_predictor = self.build_icl_predictor(config)

    @staticmethod
    def block_options(config):
        return dict(
            dropout=config.dropout,
            activation=config.activation,
            norm_first=config.norm_first,
            bias_free_ln=config.bias_free_ln,
            zero_init=config.zero_init,
            recompute=config.recompute,
        )

    def column_options(self, config):
        return dict(
            embed_dim=config.embed_dim,
            num_blocks=config.col_num_blocks,
            nhead=config.col_nhead,
            num_inds=config.col_num_inds,
            dim_feedforward=config.embed_dim * config.ff_factor,
            affine=config.col_affine,
            feature_group=config.col_feature_group,
            feature_group_size=config.col_feature_group_size,
            target_aware=config.col_target_aware,
            max_classes=config.max_classes,
            reserve_cls_tokens=config.row_num_cls,
            ssmax=config.col_ssmax,
            **self.block_options(config),
        )

    def build_column_encoder(self, config):
        from .layers.embedding import ColEmbedding

        return (self.column_encoder_class or ColEmbedding)(**self.column_options(config))

    def build_row_encoder(self, config):
        from .layers.interaction import RowInteraction

        return (self.row_encoder_class or RowInteraction)(
            embed_dim=config.embed_dim,
            num_blocks=config.row_num_blocks,
            nhead=config.row_nhead,
            dim_feedforward=config.embed_dim * config.ff_factor,
            num_cls=config.row_num_cls,
            rope_base=config.row_rope_base,
            rope_interleaved=config.row_rope_interleaved,
            **self.block_options(config),
        )

    def build_icl_predictor(self, config):
        from .layers.encoders import Encoder
        from .layers.inference import InferenceManager
        from .readout import TabICLReadout

        icl_dim = config.embed_dim * config.row_num_cls
        out_dim = config.max_classes or config.num_quantiles
        icl = Encoder(
            d_model=icl_dim,
            num_blocks=config.icl_num_blocks,
            nhead=config.icl_nhead,
            dim_feedforward=icl_dim * config.ff_factor,
            ssmax=config.icl_ssmax,
            **self.block_options(config),
        )
        return (self.icl_predictor_class or TabICLReadout)(
            encoder=icl,
            max_classes=config.max_classes,
            out_dim=out_dim,
            d_model=icl_dim,
            norm=LayerNorm(icl_dim, bias=not config.bias_free_ln)
            if config.norm_first
            else None,
            inference_mgr=InferenceManager(enc_name="tf_icl", out_dim=out_dim),
            inference_config=EncoderStages,
        )

    def attention_blocks(self):
        """Column, row and ICL blocks in order for per-stage backend configuration."""
        return (
            self.col_embedder.tf_col.blocks,
            self.row_interactor.tf_row.blocks,
            self.icl_predictor.tf_icl.blocks,
        )

    def encode_rows(
        self,
        X,
        y_train,
        config,
        *,
        d=None,
        feature_shuffles=None,
        embed_with_test=False,
        column_cache=None,
        store_cache=False,
    ):
        """Map cells to row tokens for both the backbone and the task decoder."""
        column_config = config.COL_CONFIG if config is not None else None
        cells = self.col_embedder(
            X,
            y_train=y_train,
            d=d,
            embed_with_test=embed_with_test,
            feature_shuffles=feature_shuffles,
            mgr_config=column_config,
            col_cache=column_cache,
            # The training readout accepts one-hot IDs within its fixed width.
            # Standalone column encoders can still use mixed-radix embeddings.
            fixed_class_width=self.training,
        )
        return self.row_interactor(
            cells, d=d, mgr_config=config.ROW_CONFIG if config is not None else None
        )

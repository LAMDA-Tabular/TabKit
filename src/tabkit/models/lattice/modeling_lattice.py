# Adapted from TabICL v2 (https://github.com/soda-inria/tabicl).
# Copyright (c) 2025 Soda team @ Inria. BSD 3-Clause License.
# See NOTICE and layers/LICENSE.

"""Native Fourier cell embedding, interleaved column/row encoder and AttnRes task heads."""

from __future__ import annotations

import torch
from torch import nn

from ...modeling_outputs import FeatureSite
from ...modeling_utils import OptionalCacheMixin, TabModel
from ...nn.attention import configure_attention_layer, group_setting
from ...nn.rotary import RotaryEmbedding, reuse_rotary_tables
from ...postprocessing import QuantileToDistribution
from .._quantile_icl import QuantileSupportMixin
from .._tabicl_shared.network import TabICLNetworkBase
from .._tabicl_shared import TABICL_COMPONENTS
from .configuration_lattice import (
    LatticeArchitecture,
    LatticeConfig,
    check_implementation,
)
from .layers.inference_config import InferenceConfig, stage_config_on_device
from .layers.kv_cache import LatticeCache, cache_on_device


class LatticeNetwork(TabICLNetworkBase):
    """Fourier cells → alternating column/row blocks → AttnRes ICL task decoder."""

    cache_class = LatticeCache
    inference_config_class = InferenceConfig
    supports_cache_only = True

    def __init__(self, config: LatticeArchitecture):
        from .._tabicl_shared.readout import TabICLReadout
        from .layers.attn_res_encoder import AttnResEncoder
        from .layers.blocks import (
            InducedSelfAttentionBlock,
            MultiheadAttention,
            MultiheadAttentionBlock,
        )
        from .layers.embedding import ColEmbedding
        from .layers.fourier import HybridFourierFeatureEmbedding
        from .layers.gated_attention import GatedMultiheadAttention
        from .layers.inference import InferenceManager
        from .layers.interleaved_rows import InterleavedRowInteraction

        super().__init__()
        if config.col_num_blocks != config.row_num_blocks:
            raise ValueError("Lattice interleaves one row block per column block")
        if config.max_classes == 0 and config.num_quantiles < 1:
            raise ValueError("Regression requires at least one quantile")

        # These dimensions are also read by the official member/VRAM scheduler.
        self.max_classes, self.num_quantiles = config.max_classes, config.num_quantiles
        self.col_feature_group = config.col_feature_group
        self.col_feature_group_size = config.col_feature_group_size
        self.col_num_blocks, self.col_num_inds = (
            config.col_num_blocks,
            config.col_num_inds,
        )
        self.icl_num_blocks, self.row_num_cls = (
            config.icl_num_blocks,
            config.row_num_cls,
        )
        self.embed_dim = width = config.embed_dim
        self.icl_nhead = config.icl_nhead
        block = dict(
            dropout=config.dropout,
            activation=config.activation,
            norm_first=config.norm_first,
            bias_free_ln=config.bias_free_ln,
            zero_init=config.zero_init,
            ffn_impl=config.ffn_impl,
            sandwich_post_norm=config.sandwich_post_norm,
            qk_norm=config.qk_norm,
        )
        ecdf = (
            config.ecdf_rank_metadata
            or config.fourier_embedding_style == "typed_sum_ecdf_ln"
        )
        fourier = HybridFourierFeatureEmbedding(
            in_features=config.col_feature_group_size
            if config.col_feature_group
            else 1,
            out_features=width,
            num_frequencies=config.fourier_num_frequencies,
            sigma=config.fourier_sigma,
            include_raw=config.fourier_include_raw,
            separate_categorical=config.fourier_separate_categorical,
            ecdf_rank_metadata=ecdf,
            embedding_style=config.fourier_embedding_style,
        )
        # Column attention runs inside the alternating row/column stack.
        self.col_embedder = (self.column_encoder_class or ColEmbedding)(
            embed_dim=width,
            norm_first=config.norm_first,
            bias_free_ln=config.bias_free_ln,
            cell_projection=fourier,
            ecdf_rank_metadata=ecdf,
            affine=config.col_affine,
            feature_group=config.col_feature_group,
            feature_group_size=config.col_feature_group_size,
            target_aware=config.col_target_aware,
            max_classes=config.max_classes,
            reserve_cls_tokens=config.row_num_cls,
        )
        col_layers = nn.ModuleList(
            InducedSelfAttentionBlock(
                MultiheadAttentionBlock,
                d_model=width,
                nhead=config.col_nhead,
                dim_feedforward=width * config.ff_factor,
                num_inds=config.col_num_inds,
                ssmax=config.col_ssmax,
                **block,
            )
            for _ in range(config.col_num_blocks)
        )
        row_layers = nn.ModuleList(
            MultiheadAttentionBlock(
                d_model=width,
                nhead=config.row_nhead,
                dim_feedforward=width * config.ff_factor,
                **block,
            )
            for _ in range(config.row_num_blocks)
        )
        cls_tokens = nn.Parameter(torch.empty(config.row_num_cls, width))
        nn.init.trunc_normal_(cls_tokens, std=0.02)
        self.row_interactor = (self.row_encoder_class or InterleavedRowInteraction)(
            col_blocks=col_layers,
            row_blocks=row_layers,
            cls_tokens=cls_tokens,
            out_ln=nn.LayerNorm(width, bias=not config.bias_free_ln)
            if config.norm_first
            else nn.Identity(),
            rope=RotaryEmbedding(
                dim=width // config.row_nhead,
                theta=config.row_rope_base,
                interleaved=config.row_rope_interleaved,
                contiguous_output=True,
            ),
            embed_dim=width,
            num_cls=config.row_num_cls,
            recompute=config.recompute,
        )
        icl_width = width * config.row_num_cls
        icl = AttnResEncoder(
            num_blocks=config.icl_num_blocks,
            d_model=icl_width,
            nhead=config.icl_nhead,
            dim_feedforward=icl_width * config.ff_factor,
            ssmax=config.icl_ssmax,
            recompute=config.recompute,
            attn_res_block_size=config.attn_res_block_size,
            attn_res_softmax=config.attn_res_softmax,
            attention_cls=GatedMultiheadAttention
            if config.icl_gated_attn
            else MultiheadAttention,
            **block,
        )
        out_dim = config.max_classes or config.num_quantiles
        self.icl_predictor = (self.icl_predictor_class or TabICLReadout)(
            inference_mgr=InferenceManager(enc_name="tf_icl", out_dim=out_dim),
            inference_config=InferenceConfig,
            encoder=icl,
            max_classes=config.max_classes,
            out_dim=out_dim,
            d_model=icl_width,
            norm=nn.LayerNorm(icl_width, bias=not config.bias_free_ln)
            if config.norm_first
            else None,
        )
        if config.max_classes == 0:
            self.quantile_dist = QuantileToDistribution(
                num_quantiles=config.num_quantiles
            )

    @reuse_rotary_tables
    def encode_rows(
        self,
        X,
        y_train,
        config,
        *,
        d=None,
        cat_mask=None,
        feature_shuffles=None,
        embed_with_test=False,
        column_cache=None,
        store_cache=False,
    ):
        """Stream offloaded cell tiles through the same row and column blocks."""
        train_size = None if embed_with_test or y_train is None else y_train.size(1)
        if config is None:
            cells = self.col_embedder(X, y_train, d=d, cat_mask=cat_mask)
            return self.row_interactor(cells, d=d, train_size=train_size)

        if column_cache is not None and not store_cache:
            column_cache = cache_on_device(column_cache, X.device)
        cells = self.col_embedder(
            X,
            y_train,
            cat_mask=cat_mask,
            col_cache=column_cache,
            feature_shuffles=feature_shuffles,
            mgr_config=stage_config_on_device(config.COL_CONFIG, X.device),
        )
        if column_cache is None:
            return self.row_interactor(cells, train_size=train_size, mgr_config=config.ROW_CONFIG)
        return self.row_interactor.forward_with_cache(
            cells,
            column_cache,
            train_size=train_size,
            use_cache=not store_cache,
            mgr_config=config.ROW_CONFIG,
            store_cache=store_cache,
        )

    def _icl_settings(self, rows, config):
        return stage_config_on_device(config.ICL_CONFIG, rows.device) if config is not None else None

    def _icl_cache(self, cache, rows):
        return cache_on_device(cache, rows.device)


class LatticeBackbone(TabModel):
    component_paths = TABICL_COMPONENTS
    supports_input_grad = True
    config_class = LatticeConfig
    network_class = LatticeNetwork
    uses_categorical_mask = True

    def __init__(self, config):
        super().__init__(config)
        self.network = self.network_class(LatticeArchitecture(**config.architecture))
        backend = group_setting(config.attention_backend, "icl")
        fmt = group_setting(config.kv_cache_format, "icl")
        if config.architecture["icl_gated_attn"]:
            for block in self.network.icl_predictor.tf_icl.blocks:
                configure_attention_layer(block.attn, config)
        elif backend != "native" or fmt != "native":
            raise ValueError(
                "The configurable Lattice ICL path requires gated attention"
            )

    @classmethod
    def from_native_checkpoint(cls, path, *, size="default", **options):
        raw = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        check_implementation(raw.get("model_impl"))
        architecture = {
            k: v for k, v in raw["config"].items() if not k.endswith("_table_encoder")
        }
        expected = {"default": (3, 4), "tiny": (2, 2)}
        if (
            architecture["col_num_blocks"],
            architecture["row_num_cls"],
        ) != expected.get(size):
            raise ValueError(
                f"Checkpoint architecture does not match Lattice size {size!r}"
            )
        task = "classification" if architecture["max_classes"] else "regression"
        options.setdefault("task", getattr(cls, "task", task))
        config = cls.config_class(size=size, architecture=architecture, **options)
        return cls._from_network_state(config, raw["state_dict"], assign=True)

    def forward(self, x, y_context, categorical_mask=None):
        from .processing_lattice import stage_config

        stage = stage_config(x.device, (y_context.size(1), x.size(-1)))
        return self.network.query_embeddings(x, y_context, stage, cat_mask=categorical_mask)


class _LatticeHead(QuantileSupportMixin, OptionalCacheMixin, LatticeBackbone):
    supports_member_scores = True
    can_capture_support = True
    default_cache_content = "auto"

    @staticmethod
    def _support_stages(device, shape):
        from .processing_lattice import stage_config

        return stage_config(device, shape)

    tensor_query_requires = {"preprocessing": {"backend": "torch"}}
    row_embedding_site = ("network.icl_predictor.decoder", 0)
    feature_embedding_site = FeatureSite("network.col_embedder", prefix_tokens=True)
    icl_layer_path = "network.icl_predictor.tf_icl.blocks"
    attention_readouts = {"last_icl": icl_layer_path + ".-1.attn"}
    explicit_query_layers = True
    classification_output = "logits"
    class_capacity = 10
    regression_output = "quantiles"
    supports_member_cache = True

    def forward(self, x, y_context, categorical_mask=None):
        from .processing_lattice import stage_config

        return self.network(
            x,
            y_context,
            cat_mask=categorical_mask,
            inference_config=stage_config(x.device, (y_context.size(1), x.size(-1))),
        )

    @staticmethod
    def fitted_support_options(options, *, borrowed):
        if borrowed and options.get("recipe", "official") == "official":
            return {**options, "recipe": "official", "reuse_network": True}
        return options

    def prepare_context(
        self, x, y, *, categorical_columns=None, cache=True, recipe=None, **options
    ):
        from .processing_lattice import prepare_table_context

        return prepare_table_context(
            self, x, y, categorical_columns, cached=cache, recipe=recipe, **options
        )


class LatticeForTabClassification(_LatticeHead):
    task = "classification"


class LatticeForTabRegression(_LatticeHead):
    task = "regression"
    supports_distribution = True

# Adapted from Prior Labs TabPFN e1a3550. See LICENSE and NOTICE.
# Copyright (c) Prior Labs GmbH 2026.
"""TabPFN-3 network, query embeddings and pretrained task heads."""

from __future__ import annotations

from functools import partial

import torch
from torch import nn

from ...batching import MemberBatchBudget
from ...modeling_outputs import FeatureSite
from ...nn.readout import MLPReadout
from .._tabpfn_shared.encoding import _spline_based_regression_borders, embed_targets
from .._tabpfn_shared.layers import (
    ManyClassDecoder,
    SoftmaxScalingMLP,
    TrainableOrthogonalEmbedding,
)
from .._tabpfn_shared.modeling import TabPFNTaskMixin, TabPFNV3Base
from .._tabpfn_shared.row_encoder import ColumnAggregator, FeatureDistributionEmbedder
from .._tabpfn_shared.runtime import TorchStandardScaler
from .._tabpfn_shared.v3_backbone import TabPFNV3Forward
from .configuration_tabpfn_v3 import TabPFNV3Architecture, TabPFNV3Config
from .inference import release_recipe
from .layers import (
    CrossAttentionBlock,
    ICLTransformerBlock,
    TransformerBlock,
    _DtypeMatchingRMSNorm,
)
from .row_encoder import TabPFNV3RowEncoder


class TabPFNV3Network(TabPFNV3Forward, TabPFNV3RowEncoder):
    """TabPFN-3 encodes cells, aggregates features into rows and attends to the labeled context.

    Pipeline:
    1. Preprocessing: standard scaling + NaN encoding
    2. Feature grouping: circular shifts applied before embedding
    3. Cell embedding: feature_group_size scalar values → embed_dim
    4. Target-aware column embedding: add y_encoder(y_train) to train rows
    5. Feature distribution embedder: InducedSelfAttentionBlock x dist_embed_num_blocks
    6. Feature aggregator with feature interaction: transformer with aggregation tokens
    7. ICL transformer: y_encoder + standard attention (train-keys only) + decoder
    """

    def __init__(
        self,
        *,
        config: TabPFNV3Architecture,
        task_type: str,
        n_out: int = 1,
        device: torch.device | str | None = None,
        dtype: torch.dtype | str | None = None,
    ):
        super().__init__()
        self.config = config
        self.ff_factor = config.ff_factor
        self.icl_emsize = config.embed_dim * config.feat_agg_num_cls_tokens
        self.max_num_classes = config.max_num_classes
        self.n_out = n_out
        self.task_type: str = task_type
        self.feature_group_size = config.feature_group_size
        self.use_nan_indicators = config.use_nan_indicators
        kw = {"device": device, "dtype": dtype}

        norm_factory = partial(
            _DtypeMatchingRMSNorm,
            elementwise_affine=config.layernorm_elementwise_affine,
            device=device,
            dtype=dtype,
        )

        # ---- Cell embedding (ordinal: grouped raw values → E) ----
        in_features = config.feature_group_size
        if self.use_nan_indicators:
            in_features *= 2
        self.x_embed = nn.Linear(in_features, config.embed_dim, **kw)

        # ---- Target-aware col embedding ----
        if task_type == "multiclass":
            self.col_y_encoder = TrainableOrthogonalEmbedding(
                config.max_num_classes,
                config.embed_dim,
            )
        else:
            self.col_y_encoder = nn.Linear(1, config.embed_dim, **kw)

        self.feature_distribution_embedder = FeatureDistributionEmbedder(
            config, CrossAttentionBlock, norm_factory, **kw
        )
        self.column_aggregator = ColumnAggregator(
            config, TransformerBlock, norm_factory, use_rope=config.use_rope, **kw
        )

        # ---- ICL target encoder ----
        if task_type == "multiclass":
            self.icl_y_encoder: nn.Module = TrainableOrthogonalEmbedding(
                config.max_num_classes,
                self.icl_emsize,
            )
        else:
            self.icl_y_encoder = nn.Linear(1, self.icl_emsize, **kw)

        # ---- ICL transformer ----
        self.icl_blocks = nn.ModuleList(
            ICLTransformerBlock(
                emsize=self.icl_emsize,
                nhead=config.icl_num_heads,
                dim_feedforward=self.icl_emsize * config.ff_factor,
                norm_factory=norm_factory,
                num_kv_heads=config.icl_num_kv_heads,
                num_kv_heads_test=config.icl_num_kv_heads_test,
                softmax_scaling_layer=SoftmaxScalingMLP(
                    num_heads=config.icl_num_heads,
                    head_dim=self.icl_emsize // config.icl_num_heads,
                    n_hidden=config.softmax_scaling_mlp_hidden_dim,
                ),
                **kw,
            )
            for _ in range(config.nlayers)
        )

        # ---- Output norm + decoder ----
        self.output_norm = norm_factory(self.icl_emsize)
        if task_type == "multiclass":
            decoder_softmax_scaling = (
                SoftmaxScalingMLP(
                    num_heads=config.decoder_num_heads,
                    head_dim=config.decoder_head_dim,
                    n_hidden=config.softmax_scaling_mlp_hidden_dim,
                )
                if config.decoder_use_softmax_scaling
                else None
            )
            self.many_class_decoder = ManyClassDecoder(
                max_num_classes=config.max_num_classes,
                input_size=self.icl_emsize,
                head_dim=config.decoder_head_dim,
                num_heads=config.decoder_num_heads,
                softmax_scaling_layer=decoder_softmax_scaling,
            )
        else:
            self.output_projection = MLPReadout(
                self.icl_emsize, n_out, hidden=self.icl_emsize * config.ff_factor, **kw
            )

        self.register_buffer(
            "regression_borders",
            _spline_based_regression_borders(config.num_buckets),
        )
        self.standard_scaler = TorchStandardScaler()
        self.emsize = config.embed_dim
        self.inference_chunk_cells = config.inference_chunk_cells
        self.member_batch_budget = MemberBatchBudget(
            rows=config.max_batched_estimator_rows,
            cells=config.max_batched_estimator_cells,
        )
        self.inference_col_chunk_size = config.inference_col_chunk_size

    def _resolve_task(self, task_type):
        if task_type is not None and task_type != self.task_type:
            raise ValueError("Wrong task for this TabPFN-3 network")
        return self.task_type

    def _class_count(self, y):
        highest = int(y.max())
        if not self.training and highest >= self.n_out:
            raise ValueError(
                "Target is out of range. Make sure to use an ordinal encoded target. "
                f"Expected target values between 0 and {self.n_out - 1}, "
                f"but got values greater than {self.n_out - 1}."
            )
        return highest + 1

    def _embed_icl_y(self, labels, task_type):
        return embed_targets(self.icl_y_encoder, labels, task_type)

    def decode(self, table, task_type, cache):
        if task_type == "regression":
            return self.output_projection(table.query).transpose(0, 1), None
        keys = table.decoder_keys(cache, self.many_class_decoder.project_keys)
        scores = self.many_class_decoder(
            keys, table.query, table.labels, num_present_classes=table.num_classes
        )
        return scores, keys


class TabPFNV3Backbone(TabPFNV3Base):
    component_paths = {
        "column_encoder": "network.feature_distribution_embedder",
        "row_encoder": "network.column_aggregator",
        "head": {
            "classification": "network.many_class_decoder",
            "regression": "network.output_projection",
        },
    }
    feature_embedding_site = FeatureSite("network.feature_distribution_embedder")
    config_class = TabPFNV3Config

    @property
    def release_member_class(self):
        from .processing_tabpfn_v3 import TabPFNV3Member

        return TabPFNV3Member

    def build_network(self, arch):
        return TabPFNV3Network(
            config=arch,
            task_type=self.task_type,
            n_out=arch.max_num_classes if arch.is_classification else arch.num_buckets,
        )

    @classmethod
    def from_native_checkpoint(cls, path, **options):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        if checkpoint.get("architecture_name") != "tabpfn_v3":
            raise ValueError("Expected a TabPFN-3 checkpoint")
        arch = checkpoint["config"]
        task = "classification" if arch["max_num_classes"] >= 2 else "regression"
        requested = options.pop("task", getattr(cls, "task", task))
        if requested != task:
            raise ValueError(f"Expected {requested} weights, got a {task} checkpoint")
        recipe = release_recipe(checkpoint["inference_config"], task)
        count = recipe["N_ESTIMATORS"]
        options.setdefault("num_estimators", 8 if count == "auto" else count)
        config = cls.config_class(
            task=task, architecture=arch, inference_config=recipe, **options
        )
        weights = {
            k: v
            for k, v in checkpoint["state_dict"].items()
            if not k.startswith("criterion.")
        }
        return cls._from_network_state(config, weights, assign=True)


class TabPFNV3ForTabClassification(TabPFNTaskMixin, TabPFNV3Backbone):
    task = "classification"
    class_capacity = TabPFNV3Architecture.max_num_classes
    attention_readouts = {
        **TabPFNV3Base.attention_readouts,
        "decoder": "network.many_class_decoder",
    }


class TabPFNV3ForTabRegression(TabPFNTaskMixin, TabPFNV3Backbone):
    task = "regression"
    supports_distribution = True

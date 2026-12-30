"""Causilo 1.5 interleaved column/row network and ECDF-conditioned prediction."""

from contextlib import nullcontext

import torch
from torch import Tensor, nn

from ...modeling_outputs import FeatureSite
from ...modeling_utils import _track_input_grad
from ...nn._backends import fused_kernels
from .._causilo_shared.modeling import CausiloTaskHead
from .configuration_causilo_v1_5 import CausiloV15Config
from .execution.precision import supports_bf16
from .execution.runner import ModelRunner
from .nn.cache import BlockCache
from .nn.column import ColumnBlock
from .nn.ecdf import WeightedECDF
from .nn.embeddings import FeatureEmbedding
from .nn.frequency import FrequencyWeights
from .nn.layers.feedforward import FeedForward
from .nn.model_config import ROW_LATENTS, ModelConfig
from .nn.prediction import PredictionBlock
from .nn.row import RowBlock
from .processing_causilo_v1_5 import CausiloV15Context


class CausiloV15Network(nn.Module):
    """Register paired column and row layers, followed by query prediction."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.feature_embedding = FeatureEmbedding(config)
        self.columns = ColumnBlock(config)
        self.row = RowBlock(config)
        self.prediction = PredictionBlock(config)

    def encode_rows(
        self,
        features: Tensor,
        targets: Tensor | None,
        *,
        stages: ModelRunner,
        context: Tensor | WeightedECDF | None = None,
        cache: BlockCache | None = None,
        weights: FrequencyWeights | None = None,
    ) -> Tensor:
        """Interleave column updates and row refinement before pooling the final tokens."""
        context_rows = targets.shape[-1] if targets is not None else None
        # A cached query uses FP32 ECDF features even inside a mixed-precision replay.
        with torch.autocast(stages.device.type, enabled=False) if cache is not None else nullcontext():
            features = stages.feature_embedding(features, targets, context=context, weights=weights)
        latents = None
        last = self.config.column_depth - 1
        for index in range(last + 1):
            features = stages.columns(
                features, index, context_rows, cache=cache, weights=weights,
            )
            updated = stages.row.refine(features, latents, index)
            if index != last:
                latents, features = updated.split((ROW_LATENTS, features.shape[-2]), dim=-2)
                # Keep the latent prefix without retaining the full grid through the next row layer.
                latents = latents.contiguous()
                del updated
        del features, latents
        return stages.row.pool(updated)

    def forward(self, x, y_context):
        """Decode query rows against the labeled prefix of a single table batch."""
        runner = ModelRunner(self, next(self.parameters()).device)
        return runner.predict(x.float(), y_context.float(), num_classes=self.config.max_classes)


def _refresh_projections(head, incompatible_keys=None):
    """Rebuild derived buffers after moving or replacing the network weights."""
    bf16 = supports_bf16(head.device)
    for layer in head.network.modules():
        if isinstance(layer, FeedForward):
            if not bf16:
                layer._output_weight_bf16 = layer._output_bias_bf16 = None
            elif not layer.has_current_bf16_output():
                layer.prepare_bf16_output()


class CausiloV15Backbone(CausiloTaskHead):
    component_paths = {
        "column_encoder": "network.columns",
        "row_encoder": "network.row",
        "icl_predictor": "network.prediction",
        "head": "network.prediction.head",
    }
    row_embedding_site = ("network.prediction.head", 0)
    feature_embedding_site = FeatureSite("network.columns.layers.-1", columns_first=True)
    icl_layer_path = "network.prediction.layers"
    attention_readouts = {"last_icl": icl_layer_path + ".-1.attention"}
    classification_output = "logits"
    class_capacity = 10
    regression_output = "quantiles"
    version = "1.5"
    config_class = CausiloV15Config
    table_type = CausiloV15Context

    def __init__(self, config):
        super().__init__(config)
        classes = 10 if config.task == "classification" else 0
        dimensions = ModelConfig(**(config.network or {"max_classes": classes}))
        if dimensions.max_classes != classes:
            raise ValueError(
                "Causilo 1.5 task is inconsistent with its prediction head"
            )
        self.network = CausiloV15Network(dimensions)
        self._configure_prediction_attention()
        self.register_load_state_dict_post_hook(_refresh_projections)

    def _apply(self, fn, recurse=True):
        model = super()._apply(fn, recurse)
        _refresh_projections(self)
        return model

    def train(self, mode=True):
        if self.training and not mode:
            _refresh_projections(self)
        return super().train(mode)

    def encode_support(self, support, labels, *, cache_content="auto"):
        with fused_kernels(self.config.fused_backend):
            return ModelRunner(self.network, self.device).build_cache(
                support.float(), labels.float(), num_classes=self.network.config.max_classes,
                cache_content=self._cache_content(cache_content),
            )

    def decode_query(self, query, state):
        with fused_kernels(self.config.fused_backend):
            return ModelRunner(self.network, self.device).predict_cached(query.float(), state)

    def forward(self, x, y_context):
        # Direct PyTorch calls can bypass forward_tables.
        with fused_kernels(self.config.fused_backend), _track_input_grad() if self.training else nullcontext():
            return self.network(x, y_context)


class CausiloV15ForTabClassification(CausiloV15Backbone):
    task = "classification"


class CausiloV15ForTabRegression(CausiloV15Backbone):
    task = "regression"

"""Causilo 1.0 column, row and prediction transformer."""

from ...modeling_outputs import FeatureSite
from .._causilo_shared.modeling import CausiloTaskHead
from .configuration_causilo import CausiloConfig
from .execution.runner import ModelRunner
from .model import Model, ModelConfig
from .processing_causilo import CausiloContext


class CausiloBackbone(CausiloTaskHead):
    component_paths = {
        "column_encoder": "network.columns",
        "row_encoder": "network.row",
        "icl_predictor": "network.prediction",
        "head": "network.head",
    }
    feature_embedding_site = FeatureSite("network.feature_embedding", grouped=True)

    row_embedding_site = ("network.head", 0)
    icl_layer_path = "network.prediction.layers"
    attention_readouts = {"last_icl": icl_layer_path + ".-1.attention"}
    explicit_query_layers = True
    version = "1.0"
    config_class = CausiloConfig
    table_type = CausiloContext

    def __init__(self, config):
        super().__init__(config)
        architecture = config.network or dict(
            task=config.task,
            width=128,
            expansion=2,
            group_size=3,
            frequencies=16,
            column_latents=128,
            column_heads=4,
            column_depths=(3, 3),
            row_heads=8,
            row_latents=4,
            row_depths=(3, 3),
            prediction_heads=4,
            prediction_depth=12,
            outputs=10 if config.task == "classification" else 999,
        )
        if architecture["task"] != config.task:
            raise ValueError("Causilo network task and configuration disagree")
        self.network = Model(ModelConfig(**architecture))
        self._configure_prediction_attention()

    def encode_support(self, support, labels, *, cache_content="auto"):
        return ModelRunner(self.network).build_cache(
            support.float(), labels.float(), cache_content=self._cache_content(cache_content)
        )

    def decode_query(self, query, state):
        return ModelRunner(self.network).predict_cached(query.float(), state)

    def forward(self, x, y_context):
        return ModelRunner(self.network).predict(x.float(), y_context.float())


class CausiloForTabClassification(CausiloBackbone):
    task = "classification"
    classification_output = "logits"


class CausiloForTabRegression(CausiloBackbone):
    task = "regression"
    regression_output = "quantiles"

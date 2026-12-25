"""TabAbax two-pass column and row encoding with a shared fitted-table recipe."""

import torch

from ...modeling_outputs import FeatureSite
from ...context import PreparedContext
from ...stage_batching import EncoderStages
from .._quantile_icl import QuantileSupportMixin
from .._released_table import ReleasedTabBackbone
from .._tabicl_shared import TABICL_COMPONENTS
from .configuration_tababax import TabAbaxConfig


class TabAbaxBackbone(QuantileSupportMixin, ReleasedTabBackbone):
    component_paths = TABICL_COMPONENTS
    default_cache_mode = "kv"

    def _cache_mode(self, requested):
        # The two-pass encoder supports a single row representation, not per-layer inputs.
        return "kv" if requested == "auto" else requested

    tensor_query_requires = {}
    feature_embedding_site = FeatureSite("network.col_embedder", prefix_tokens=True)
    row_embedding_site = ("network.icl_predictor.decoder", 0)
    icl_layer_path = "network.icl_predictor.tf_icl.blocks"
    attention_readouts = {"last_icl": icl_layer_path + ".-1.attn"}

    config_class = TabAbaxConfig
    supports_member_cache = True

    @staticmethod
    def read_checkpoint(path):
        state = torch.load(path, map_location="cpu", weights_only=True)
        return state["config"], state["state_dict"]

    @staticmethod
    def build_network(config):
        from .layers.model import TabAbax

        values = {"max_classes": 0} if config.task == "regression" else {}
        values.update(config.network)
        network = TabAbax(**values)
        if (network.max_classes == 0) != (config.task == "regression"):
            raise ValueError("TabAbax weights and requested task disagree")
        return network

    def forward(self, x, y):
        config = EncoderStages.for_table(x.device, (y.size(-1), x.size(-1)))
        return self.network(x, y, inference_config=config)

    def _prepare_table(self, x, y, categorical_columns, *, cache, recipe=None, **options):
        from .processing_tababax import TabAbaxContext

        if recipe not in (None, "official"):
            raise ValueError(f"Unknown TabAbax recipe {recipe!r}")
        state = TabAbaxContext(self, x, y, categorical_columns, cache=cache, **options)
        return PreparedContext(state, kind=state.kind, rows=len(x), owner=self)

    def prepare_support(self, x, y, *, categorical_columns=None, **options):
        return self._prepare_table(x, y, categorical_columns, cache=False, **options)

    def prepare_context(self, x, y, *, categorical_columns=None, **options):
        return self._prepare_table(x, y, categorical_columns, cache=True, **options)


class TabAbaxForTabClassification(TabAbaxBackbone):
    task = "classification"
    classification_output = "logits"


class TabAbaxForTabRegression(TabAbaxBackbone):
    task = "regression"
    regression_output = "quantiles"

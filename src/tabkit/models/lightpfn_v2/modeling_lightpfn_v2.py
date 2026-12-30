"""Task heads for the LightPFN 2 hub-and-spoke release."""

from ...nn.attention import ICLRowAttention
from .._lightpfn_shared.modeling import LightPFNFamilyBackbone
from . import processing_lightpfn_v2
from .checkpoint import weights
from .layers.network import LightPFN
from .configuration_lightpfn_v2 import NETWORK_DEFAULTS, LightPFNV2Config


class LightPFNV2Backbone(LightPFNFamilyBackbone):
    config_class = LightPFNV2Config
    table_processing = processing_lightpfn_v2

    @staticmethod
    def build_network(config):
        values = NETWORK_DEFAULTS.copy()
        values.update(config.network)
        values.setdefault(
            "head", "quantiles" if config.task == "regression" else "classification"
        )
        if (values["head"] == "classification") != (config.task == "classification"):
            raise ValueError("LightPFN-2 checkpoint and requested task disagree")
        model = LightPFN(weights.config(values))
        model.fused_backend = config.fused_backend
        policy = ICLRowAttention.from_config(config)
        if policy.dispatch is not None:
            if model.icl.mode not in ("hybrid_ha", "dense", "anchor"):
                raise ValueError("LightPFN-2 attention selection requires softmax ICL blocks")
            model.icl.row_attention = policy
        return model


class LightPFNV2ForTabClassification(LightPFNV2Backbone):
    attention_readouts = {"decoder": "network.decoder"}
    row_embedding_site = ("network.decoder", 2)
    classification_output = "logits"
    class_capacity = 10
    task = "classification"


class LightPFNV2ForTabRegression(LightPFNV2Backbone):
    row_embedding_site = ("network.reg.head", 0)
    regression_output = "quantiles"
    task = "regression"

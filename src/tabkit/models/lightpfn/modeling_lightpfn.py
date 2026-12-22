"""LightPFN column and row encoders, ICL context and task readouts."""

from ...nn._backends import configure_operators
from ...nn.attention import ICLRowAttention
from .._lightpfn_shared.modeling import LightPFNFamilyBackbone
from . import processing_lightpfn
from .checkpoint import weights
from .layers.network import LightPFN
from .configuration_lightpfn import LightPFNConfig


class LightPFNBackbone(LightPFNFamilyBackbone):
    config_class = LightPFNConfig
    table_processing = processing_lightpfn
    # Build a missing half-precision view lazily after restore.
    restore_fp16 = False

    @staticmethod
    def build_network(config):
        values = (
            {"head": "quantiles"}
            if not config.network and config.task == "regression"
            else {}
        )
        values.update(config.network)
        network = LightPFN(weights.config(values))
        configure_operators(network, config)
        attention = ICLRowAttention.from_config(config)
        network.icl.kv_cache_dtype = attention.storage
        for block in network.icl.blocks:
            block.attn.dispatch_heads = attention.dispatch
        if (network.reg is not None) != (config.task == "regression"):
            raise ValueError("LightPFN weights and requested task disagree")
        return network


class LightPFNForTabClassification(LightPFNBackbone):
    attention_readouts = {"decoder": "network.decoder"}
    row_embedding_site = ("network.decoder", 2)
    classification_output = "logits"
    class_capacity = 10
    task = "classification"


class LightPFNForTabRegression(LightPFNBackbone):
    row_embedding_site = ("network.reg.head", 0)
    regression_output = "quantiles"
    task = "regression"

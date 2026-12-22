"""Dual-stream column encoding, attention-residual row pooling and sparse MoE ICL."""

import torch

from .._tabicl_shared.modeling import TabICLFamilyBackbone, TabICLTaskHeadMixin
from .._tabicl_shared.network import TabICLNetwork
from .attention_residual import TabLDMICLDecoder, TabLDMRowEncoder
from .columns import DualStreamColumns
from .configuration_tabldm import TabLDMConfig
from .processing_tabldm import TabLDMContext


class TabLDMNetwork(TabICLNetwork):
    def build_column_encoder(self, config):
        return DualStreamColumns(
            global_dilation=config.global_dilation,
            global_max_span=config.global_max_span,
            **self.column_options(config),
        )

    def build_row_encoder(self, config):
        return TabLDMRowEncoder(config)

    def build_icl_predictor(self, config):
        return TabLDMICLDecoder(config)

    def attention_blocks(self):
        rows = self.row_interactor
        return (
            self.col_embedder.tf_col.blocks,
            (*rows.encoder_prefix.layers, rows.final_block),
            self.icl_predictor.tf_icl.layers,
        )


class TabLDMBackbone(TabICLFamilyBackbone):
    config_class = TabLDMConfig
    network_class = TabLDMNetwork
    icl_layer_path = "network.icl_predictor.tf_icl.layers"
    attention_readouts = {"last_icl": icl_layer_path + ".-1.attn"}

    @classmethod
    def from_native_checkpoint(cls, path, **options):
        # The published .ckpt also holds optimizer tensors. Map them lazily and load only the network.
        raw = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        training_options = {
            "moe_router_z_loss_coef",
            "moe_load_balance_loss_coef",
            "moe_router_jitter",
            "moe_expert_init_noise",
            "moe_bias_lr",
            "moe_expert_init",
            "moe_routed_linear2_scale",
            "moe_init_from_dense",
        }
        architecture = {
            k: v for k, v in raw["config"].items() if k not in training_options
        }
        task = getattr(
            cls,
            "task",
            "classification" if architecture["max_classes"] else "regression",
        )
        config = cls.config_class(task=task, architecture=architecture, **options)
        return cls._from_network_state(config, raw["state_dict"])


class TabLDMForTabClassification(TabICLTaskHeadMixin, TabLDMBackbone):
    task = "classification"
    context_class = TabLDMContext


class TabLDMForTabRegression(TabICLTaskHeadMixin, TabLDMBackbone):
    task = "regression"
    context_class = TabLDMContext
    supports_distribution = True

    def prepare_context(self, *args, feat_shuffle_method="random", **kwargs):
        return super().prepare_context(
            *args, feat_shuffle_method=feat_shuffle_method, **kwargs
        )

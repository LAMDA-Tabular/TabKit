"""Native RefineICL-2, following the released non-Thinking architecture.

See LICENSE-RefineICL-2.txt for the upstream terms. The table recipe, column
attention and grouped-query cache follow the shared Kumo implementation.
"""

from math import sqrt

import torch
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F

from ...modeling_outputs import FeatureSite
from ...nn.rmsnorm import AutocastRMSNorm
from ..kumo.layers import AttentionBlock, ICLBlock
from ..kumo.modeling_kumo import KumoHeadMixin, KumoBackbone, KumoNetwork
from .configuration_refineicl_v2 import RefineICLV2Config


class GatedAttentionBlock(AttentionBlock):
    """Use the normalized attention update as the value of a gated residual."""

    def __init__(self, width, heads, scaling, **kwargs):
        super().__init__(width, heads, scaling, **kwargs)
        self.gate_norm = AutocastRMSNorm(width)
        self.gate = nn.Linear(width, width)
        self.update_norm = AutocastRMSNorm(width)
        self.update_out = nn.Linear(width, width)
        # Only the final projection starts at zero, so its gradient can flow.
        nn.init.kaiming_uniform_(self.attn.out_lin.weight, a=sqrt(5))
        nn.init.zeros_(self.update_out.weight)
        nn.init.zeros_(self.update_out.bias)

    def _update(self, rows, update, *, out):
        gate = F.silu(self.gate(self.gate_norm(rows)))
        correction = self.update_out(self.update_norm(update) * gate)
        return torch.add(rows, correction, out=out)


class RegisterICLBlock(ICLBlock):
    block_class = GatedAttentionBlock

    def __init__(self, config):
        super().__init__(config)
        self.task_registers = nn.Parameter(torch.empty(config.num_task_registers, config.icl_channels))
        nn.init.trunc_normal_(self.task_registers, std=0.02)

    def _embed_support(self, rows, y):
        # Registers follow labeled rows. They update with full-head support
        # attention and enter the query KV cache exactly once, during fit.
        support = super()._embed_support(rows, y)
        registers = self.task_registers.to(rows.dtype).expand(*rows.shape[:-2], -1, -1)
        return torch.cat((support, registers), dim=-2)


class RefineICLV2Network(KumoNetwork):
    icl_predictor_class = RegisterICLBlock


class RefineICLV2Backbone(KumoBackbone):
    config_class = RefineICLV2Config
    network_class = RefineICLV2Network


class _RefineICLV2Head(KumoHeadMixin, RefineICLV2Backbone):
    icl_suffix_tokens = RefineICLV2Config.num_task_registers
    feature_embedding_site = FeatureSite(
        "network.row_embedding.col_blocks.-1", columns_first=True, prefix_tokens=True
    )

    @classmethod
    def from_native_checkpoint(cls, path, **options):
        weights = load_file(path, device="cpu")
        version = weights.pop("row_embedding.readout_exchange_version", None)
        if version is None or version.item() != 1:
            raise ValueError("Expected a RefineICL-2 checkpoint with readout exchange v1")
        if ("icl_block.y_emb.weight" in weights) != (cls.task == "classification"):
            raise ValueError(f"Expected a RefineICL-2 {cls.task} checkpoint")
        config = cls.config_class(task=cls.task, **options)
        return cls._from_network_state(config, cls._network_state(weights), assign=True)


class RefineICLV2ForTabClassification(_RefineICLV2Head):
    task = "classification"


class RefineICLV2ForTabRegression(_RefineICLV2Head):
    task = "regression"
    supports_distribution = True

"""Small research model that learns a gate on Kumo's encoded row features."""

from dataclasses import dataclass

from torch import nn

import tabkit as tk
from tabkit.models.kumo.layers import RowEmbedding
from tabkit.models.kumo.modeling_kumo import KumoNetwork


@dataclass(frozen=True, kw_only=True)
class GatedKumoConfig(tk.KumoConfig):
    model_type = "gated_kumo"
    cell_channels: int = 32
    icl_channels: int = 128
    num_embedding_layers: int = 1
    num_icl_layers: int = 2
    num_icl_heads: int = 4


class GatedRows(RowEmbedding):
    def __init__(self, config):
        super().__init__(config)
        width = config.cell_channels * config.num_readout_tokens
        self.gate = nn.Linear(width, width)

    def forward(self, x, y, categorical, cache=None):
        rows = super().forward(x, y, categorical, cache)
        return rows * self.gate(rows).sigmoid()


class GatedNetwork(KumoNetwork):
    row_encoder_class = GatedRows


class GatedClassifier(tk.KumoForTabClassification):
    config_class = GatedKumoConfig
    network_class = GatedNetwork


class GatedRegressor(tk.KumoForTabRegression):
    config_class = GatedKumoConfig
    network_class = GatedNetwork


def register():
    tk.register_family(
        base="Kumo-Small",
        catalog_name="GatedKumo",
        classification=GatedClassifier,
        regression=GatedRegressor,
        profile={"num_estimators": 2},
    )

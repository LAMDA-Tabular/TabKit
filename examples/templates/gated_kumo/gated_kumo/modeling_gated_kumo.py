"""Small research model that learns a gate on Kumo's encoded row features."""

from torch import nn

import tabkit as tk
from tabkit.models.kumo.layers import RowEmbedding
from tabkit.models.kumo.modeling_kumo import KumoNetwork

from .configuration_gated_kumo import GatedKumoConfig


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

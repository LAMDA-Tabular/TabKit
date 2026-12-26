"""Train a shared cell encoder and use row similarities to retrieve labels."""

import torch
from torch import nn

import tabkit as tk

from .configuration_similarity import SimilarityConfig


class SimilarityModel(tk.CachedNumericalICLModel):
    config_class = SimilarityConfig
    supports_input_grad = True

    def __init__(self, config):
        super().__init__(config)
        self.encoder = nn.Sequential(
            nn.Linear(1, config.cell_dim),
            nn.Tanh(),
            nn.Linear(config.cell_dim, config.cell_dim),
        )
        self.scale = nn.Parameter(torch.ones(()))

    def _embed(self, x):
        # [batch, rows, columns] -> [batch, rows, columns * cell_dim].
        # The same cell encoder accepts any number of columns.
        return self.encoder(x.unsqueeze(-1)).flatten(-2)

    def encode_support(self, x, y):
        if self.task == "classification":
            values = nn.functional.one_hot(y.long(), self.config.max_classes)
        else:
            values = y.unsqueeze(-1)
        return self._embed(x) * self.scale, values.to(x)

    def decode_query(self, query, state):
        keys, values = state
        affinity = self._embed(query) @ keys.transpose(-1, -2)
        affinity = affinity / keys.size(-1) ** 0.5
        weights = affinity.softmax(-1)
        scores = weights @ values
        return scores if self.task == "classification" else scores.squeeze(-1)

"""A small Kumo variant for offline training."""

from dataclasses import dataclass

import tabkit as tk


@dataclass(frozen=True, kw_only=True)
class GatedKumoConfig(tk.KumoConfig):
    model_type = "gated_kumo"
    cell_channels: int = 32
    icl_channels: int = 128
    num_embedding_layers: int = 1
    num_icl_layers: int = 2
    num_icl_heads: int = 4

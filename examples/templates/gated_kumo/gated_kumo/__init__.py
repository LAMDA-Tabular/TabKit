"""Register an encoder variant using Kumo's table and cache settings."""

import tabkit as tk

from .configuration_gated_kumo import GatedKumoConfig
from .modeling_gated_kumo import GatedClassifier, GatedRegressor

__all__ = ["GatedKumoConfig", "GatedClassifier", "GatedRegressor", "register"]


def register():
    tk.register_family(
        base="Kumo-Small",
        catalog_name="GatedKumo",
        classification=GatedClassifier,
        regression=GatedRegressor,
        profile={"num_estimators": 2},
    )

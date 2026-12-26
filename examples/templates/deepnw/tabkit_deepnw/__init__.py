"""A trainable family outside the built-in model catalog."""

import tabkit as tk

from .configuration_deepnw import DeepNWConfig
from .modeling_deepnw import DeepNWModel

__all__ = ["DeepNWConfig", "DeepNWModel", "register"]


def register(*, cell_dim=None):
    tk.register_family(
        catalog_name="DeepNW",
        config_defaults={} if cell_dim is None else {"cell_dim": cell_dim},
        classification=DeepNWModel,
        regression=DeepNWModel,
        checkpoint={
            "classification": "classification/model.safetensors",
            "regression": "regression/model.safetensors",
        },
        profile={"num_estimators": 2},
    )

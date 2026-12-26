"""A trainable family outside the built-in model catalog."""

import tabkit as tk

from .configuration_similarity import SimilarityConfig
from .modeling_similarity import SimilarityModel

__all__ = ["SimilarityConfig", "SimilarityModel", "register"]


def register(*, cell_dim=None):
    tk.register_family(
        catalog_name="Similarity",
        config_defaults={} if cell_dim is None else {"cell_dim": cell_dim},
        classification=SimilarityModel,
        regression=SimilarityModel,
        checkpoint={
            "classification": "classification/model.safetensors",
            "regression": "regression/model.safetensors",
        },
        profile={"num_estimators": 2},
    )

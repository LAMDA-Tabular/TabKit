"""Configuration for TabDPT 1.3."""

from dataclasses import dataclass

from .._tabdpt_shared.configuration import TabDPTFamilyConfig


NETWORK_DEFAULTS = {
    "model": {
        "max_num_classes": 10,
        "regression_bin_count": 16,
        "regression_bin_min": -4.0,
        "regression_bin_max": 4.0,
        "nhead": 4,
        "emsize": 32,
        "ff_dim": 64,
        "nlayers": 2,
        "max_num_features": 8,
        "min_eval_context": 16,
        "max_eval_context": 256,
        "y_encoder_dim": 8,
        "n_thinking_rows": 2,
    },
    "training": {"dropout": 0.0},
}


@dataclass(frozen=True, kw_only=True)
class TabDPTV13Config(TabDPTFamilyConfig):
    model_type = "tabdpt_v1_3"
    context_reduction: str = "subsample"

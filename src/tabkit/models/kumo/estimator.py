"""Fitted-table interface to the three native NVIDIA Kumo-Tabular sizes."""

from ...estimator import NativeTabEstimator


class KumoTabularModel(NativeTabEstimator):
    model_name = "Kumo-Tabular"
    config_keys = ("max_features", "feature_shuffle", "max_context")
    extra = "kumo"
    supports_distribution = True
    size = "large"


class KumoMediumModel(KumoTabularModel):
    model_name = "Kumo-Tabular-Medium"
    size = "medium"


class KumoSmallModel(KumoTabularModel):
    model_name = "Kumo-Tabular-Small"
    size = "small"

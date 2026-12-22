"""Fitted-table interface to the three native NVIDIA Kumo-Tabular sizes."""

from ...estimator import NativeTabEstimator


class KumoTabularModel(NativeTabEstimator):
    model_name = "Kumo-Large"
    config_keys = ("max_features", "feature_shuffle", "max_context")
    extra = "kumo"
    supports_distribution = True
    size = "large"


class KumoMediumModel(KumoTabularModel):
    model_name = "Kumo-Medium"
    size = "medium"


class KumoSmallModel(KumoTabularModel):
    model_name = "Kumo-Small"
    size = "small"
    extra = "kumo-small"

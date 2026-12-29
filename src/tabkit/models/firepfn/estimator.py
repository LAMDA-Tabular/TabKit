"""Fitted FirePFN table estimators."""

from ...estimator import NativeTabEstimator


class FirePFNModel(NativeTabEstimator):
    model_name = "FirePFN"
    config_keys = ("max_features",)
    extra = "firepfn"
    supports_distribution = True

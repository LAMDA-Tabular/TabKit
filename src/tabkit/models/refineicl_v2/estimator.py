"""Table interface to the frozen RefineICL-2 model."""

from ...estimator import NativeTabEstimator


class RefineICLV2Model(NativeTabEstimator):
    model_name = "RefineICLV2"
    config_keys = ("max_features", "feature_shuffle", "max_context")
    extra = "refineicl"
    supports_distribution = True

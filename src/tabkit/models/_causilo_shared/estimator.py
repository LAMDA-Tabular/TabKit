"""Table options common to both Causilo releases."""

from ...estimator import NativeTabEstimator


class CausiloEstimator(NativeTabEstimator):
    extra = "causilo"
    supports_distribution = True
    context_keys = ("retain_preprocessing", "max_context")

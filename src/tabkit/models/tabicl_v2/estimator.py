"""Table estimator using TabICLv2's release ensemble."""

from ...estimator import NativeTabEstimator


class TabICLV2Model(NativeTabEstimator):
    model_name = "TabICLv2"
    supports_distribution = True
    context_keys = (
        "norm_methods",
        "feat_shuffle_method",
        "class_shuffle_method",
        "outlier_threshold",
    )
    extra = "tabicl"

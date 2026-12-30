"""Catalog estimator for TabDPT 1.3."""

from .._tabdpt_shared.table import NativeTabDPTEstimator


class TabDPTV13Model(NativeTabDPTEstimator):
    model_name = "TabDPT-1.3"
    supports_distribution = True

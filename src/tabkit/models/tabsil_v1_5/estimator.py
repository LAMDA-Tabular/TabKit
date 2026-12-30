from ...estimator import NativeTabEstimator


class TabSilV15Model(NativeTabEstimator):
    model_name = "TabSil-1.5"
    extra = "tabsil"
    supports_distribution = True
    config_keys = ("max_features_per_member", "member_kinds", "max_context")

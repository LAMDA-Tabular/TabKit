from ...estimator import NativeTabEstimator


class TabICLModel(NativeTabEstimator):
    model_name = "TabICL"
    extra = "tabicl"
    tasks = ("classification",)
    context_keys = (
        "use_amp",
        "use_fa3",
        "inference_config",
        "norm_methods",
        "use_temp_offload",
    )

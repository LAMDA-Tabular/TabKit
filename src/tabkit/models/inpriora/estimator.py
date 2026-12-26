from ...estimator import NativeTabEstimator


class InprioraModel(NativeTabEstimator):
    model_name = "Inpriora"
    supports_distribution = True
    extra = "inpriora"
    context_keys = (
        "norm_methods",
        "feature_shuffle",
        "class_shuffle",
        "outlier_threshold",
        "target_transforms",
    )

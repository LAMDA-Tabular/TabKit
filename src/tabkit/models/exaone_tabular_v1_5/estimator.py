from ...estimator import NativeTabEstimator


class EXAONETabularV15Model(NativeTabEstimator):
    model_name = "EXAONE-Tabular-1.5"
    extra = "exaone-tabular"
    config_keys = ("max_context", "max_features")

from ...estimator import NativeTabEstimator


class FTFMModel(NativeTabEstimator):
    model_name = "FTFM"
    extra = "ftfm"
    tasks = ("classification",)

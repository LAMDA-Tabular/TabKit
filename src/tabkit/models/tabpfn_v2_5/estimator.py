from .._tabpfn_shared.estimator import NativeTabPFNEstimator


class TabPFNV25Model(NativeTabPFNEstimator):
    model_name = "RealTabPFN-2.5"
    version = "v2.5"
    extra = "tabpfn-v2"
    config_keys = ("inference_precision",)

from .._tabpfn_shared.estimator import NativeTabPFNEstimator


class TabPFNV26Model(NativeTabPFNEstimator):
    model_name = "TabPFN-2.6"
    version = "v2.6"
    extra = "tabpfn-v2"
    config_keys = ("inference_precision",)

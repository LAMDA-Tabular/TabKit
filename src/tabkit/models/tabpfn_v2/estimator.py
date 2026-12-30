from .._tabpfn_shared.estimator import NativeTabPFNEstimator


class TabPFNV2Model(NativeTabPFNEstimator):
    model_name = "TabPFNv2"
    version = "v2"
    extra = "tabpfn-v2"
    config_keys = ("inference_precision",)

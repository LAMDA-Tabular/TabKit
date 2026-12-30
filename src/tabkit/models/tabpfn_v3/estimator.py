from .._tabpfn_shared.estimator import NativeTabPFNEstimator


class TabPFNV3Model(NativeTabPFNEstimator):
    model_name = "TabPFN-3"
    version = "v3"
    extra = "tabpfn-v3"

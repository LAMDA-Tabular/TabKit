from ...estimator import NativeTabEstimator


class LimiXV2Model(NativeTabEstimator):
    model_name = "LimiX-2-1016"
    extra = "limix-v2"
    context_keys = ("preprocess_num_jobs",)

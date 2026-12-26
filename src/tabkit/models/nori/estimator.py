from ...estimator import NativeTabEstimator
from .configs import resolve_members


class NoriModel(NativeTabEstimator):
    model_name = "Nori"
    extra = "nori"
    tasks = ("regression",)
    supports_distribution = True
    size = "6m"
    config_keys = ("inference_members", "memory_policy", "augmentations")

    @classmethod
    def _normalize_options(cls, options):
        options = super()._normalize_options(options)
        if "inference_config" in options:
            raise ValueError("Use inference_members for the Nori member list or JSON file")
        if options.get("inference_members") is not None:
            options["inference_members"], options["num_estimators"] = resolve_members(
                options["inference_members"], options.get("num_estimators")
            )
        return options


class Nori30MModel(NoriModel):
    model_name = "Nori-30M"
    size = "30m"

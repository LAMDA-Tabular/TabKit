"""Scikit-learn style entry point for the native Seldon network."""

from ...estimator import NativeTabEstimator
from .inference import REVISIONS


class SeldonModel(NativeTabEstimator):
    model_name = "Seldon"
    name = "seldon"
    revision = REVISIONS[name]
    extra = "seldon"
    config_keys = (
        "clip_margin",
        "amp",
        "cudnn_attention",
        "max_context_size",
        "recipe",
    )
    context_keys = ("max_cache_gb",)
    supports_distribution = True
    requirements = ("Authorized Hugging Face checkpoint or local weights",)


class SeldonMiniModel(SeldonModel):
    model_name = "Seldon-Mini"
    name = "seldon-mini"
    revision = REVISIONS[name]

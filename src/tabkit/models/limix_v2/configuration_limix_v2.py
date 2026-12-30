"""Dimensions of the LimiX-2-1016 sample/feature transformer."""

import json
from dataclasses import dataclass
from importlib import resources

from ...configuration import QueryRowLimitMixin, NativeViewConfig


def recipe_config(task):
    prefix = {"classification": "cls", "regression": "reg"}[task]
    return json.loads(
        resources.files(f"{__package__}.official_recipe")
        .joinpath(f"{prefix}_recipe.json")
        .read_text()
    )


@dataclass(frozen=True, kw_only=True)
class LimiXV2Config(QueryRowLimitMixin, NativeViewConfig):
    architecture_fields = (
        "width", "heads", "layers", "ffn_width", "target_tokens", "max_classes", "bins",
    )
    model_type = "limix_v2"
    transform_names = (
        "identity", "robust", "power", "rank_gaussian", "kdi_uni", "kdi_norm",
        "quantile_norm_5", "quantile_norm_10", "quantile_norm_all_data",
        "quantile_uniform_5", "quantile_uniform_10", "quantile_uniform_all_data",
    )
    postprocessing_defaults = {"temperature": 0.9, "average_logits": False}
    width: int = 256
    heads: int = 8
    layers: int = 24
    ffn_width: int = 684
    target_tokens: int = 4
    max_classes: int = 10
    bins: int = 5000
    member_batch_size: int = 1
    rmsnorm_backend: str = "torch"

    def member_recipe(self):
        recipe = recipe_config(self.task)
        pipelines = recipe["pipelines"][: self.num_estimators]
        if cycle := self.member_transforms:
            aliases = {"identity": None, "rank_gaussian": "quantile_norm_all_data"}
            for i, pipeline in enumerate(pipelines):
                method = cycle[i % len(cycle)]
                pipeline["RebalanceFeatureDistribution"]["worker_tags"] = [
                    aliases.get(method, method)
                ]
        return {**recipe, "pipelines": pipelines}

    def processing_defaults(self, context):
        if self.preprocessing is not None or context.get("recipe") == "common":
            return {}
        recipe = self.member_recipe()
        members = recipe["pipelines"]
        return {
            "transform_option": "member_transforms",
            "features": {
                "input_encoding": recipe["feature_encoder_mode"],
                "pipelines": members,
                "transforms": self.member_transforms or tuple(
                    m["RebalanceFeatureDistribution"]["worker_tags"][0] or "identity"
                    for m in members
                ),
            }
        }

    def __post_init__(self):
        super().__post_init__()
        if (
            min(
                self.width,
                self.heads,
                self.layers,
                self.ffn_width,
                self.target_tokens,
                self.member_batch_size,
            )
            < 1
        ):
            raise ValueError("LimiX-2 dimensions must be positive")
        if (
            self.width % self.heads
            or self.width % 4
            or min(self.max_classes, self.bins) < 2
        ):
            raise ValueError(
                "Incompatible LimiX-2 head, embedding or decoder dimensions"
            )
        if self.attention_backend != "native":
            raise ValueError("LimiX-2 uses PyTorch scaled dot-product attention")

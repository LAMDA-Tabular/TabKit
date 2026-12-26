"""Public model and inference configuration for Seldon task heads."""

from dataclasses import dataclass, field
from math import isfinite
from typing import ClassVar

from ...configuration import QueryRowLimitMixin, MemberSamplingMixin, MemberwiseConfig
from ...nn.attention import FP8ICLConfigMixin
from ...preprocessing.context import DEFAULT_MEMBER_ROWS
from .inference import REVISIONS


@dataclass(frozen=True, kw_only=True)
class SeldonConfig(QueryRowLimitMixin, FP8ICLConfigMixin, MemberSamplingMixin, MemberwiseConfig):
    member_choices = {
        "class_shuffle": {"shift": True, "none": False},
        "feature_shuffle": {"latin": "latin", "random": "random", "none": None},
    }
    member_fields = {
        "context_sampling": "config.context_sampling",
        "outlier_threshold": "config.recipe.clip_sigma",
        "transforms": "config.recipe.transforms",
        "feature_shuffle": "config.recipe.feature_shuffle",
        "class_shuffle": "config.recipe.class_shift",
    }
    model_type: ClassVar[str] = "seldon"
    rmsnorm_backend: str = "torch"
    size: str = "seldon"
    architecture: dict = field(default_factory=dict)
    member_batch_size: int | str | None = "auto"
    attention_chunk_size: int = 8192
    max_query_rows: int = 8192
    max_context_size: int = DEFAULT_MEMBER_ROWS
    max_cache_gb: float | None = 8.0
    clip_margin: float | None = 0.1
    amp: bool = True
    cudnn_attention: bool = False
    recipe: dict = field(default_factory=lambda: {"half_shuffle": True})

    def output_defaults(self):
        from .recipe import SeldonRecipe

        return SeldonRecipe(**self.recipe).output_defaults()

    def processing_defaults(self, context):
        from dataclasses import asdict
        from .recipe import SeldonRecipe

        recipe = SeldonRecipe(**self.recipe)
        return {
            "transform_option": "preprocessing.transforms"
            if self.preprocessing
            else "recipe.transforms",
            "family_recipe": asdict(recipe),
            "features": asdict(self.preprocessing)
            if self.preprocessing
            else {
                "transforms": recipe.transforms,
                "outlier_threshold": recipe.clip_sigma,
                "max_features": recipe.max_features,
                "feature_shuffle": recipe.feature_shuffle,
            },
        }

    def __post_init__(self):
        super().__post_init__()
        if (
            self.size not in REVISIONS
            or type(self.max_context_size) is not int
            or self.max_context_size < 1
            or type(self.num_estimators) is not int
            or self.num_estimators < 1
        ):
            raise ValueError("Invalid Seldon size, context size or ensemble count")
        batch = self.member_batch_size
        if batch not in (None, "auto") and (type(batch) is not int or batch < 1):
            raise ValueError("Invalid member_batch_size")
        if any(
            value is not None and (not isfinite(value) or value < 0)
            for value in (self.max_cache_gb, self.clip_margin)
        ):
            raise ValueError("Cache budget and clipping margin must be non-negative")

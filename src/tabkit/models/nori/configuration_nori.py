"""Configuration shared by the Nori 6M and 30M regressors."""

from dataclasses import dataclass
from typing import ClassVar

from ...configuration import QueryRowLimitMixin, TabProcessingConfig


@dataclass(frozen=True, kw_only=True)
class NoriConfig(QueryRowLimitMixin, TabProcessingConfig):
    model_type: ClassVar[str] = "nori"
    task: str = "regression"
    size: str = "6m"
    num_estimators: int = 8
    member_batch_size: int = 1
    architecture: dict | None = None
    stored_inference: dict | None = None
    inference_members: list | None = None
    memory_policy: str | dict | None = None
    augmentations: tuple[str, ...] = ("yj",)
    yj_skew_threshold: float = 10.0
    quantile_collapse: str = "mean"
    recipe_seed: int = 0

    def processing_defaults(self, context):
        if self.preprocessing is not None:
            return {}
        return {
            "features": {
                "input_encoding": "category_codes",
                "members": self.inference_members
                or self.stored_inference
                or "checkpoint",
            },
            "member_target": {
                "augmentations": self.augmentations,
                "yj_skew_threshold": self.yj_skew_threshold,
            },
            "quantile_collapse": self.quantile_collapse,
        }

    def __post_init__(self):
        super().__post_init__()
        if self.task != "regression" or self.size not in ("6m", "30m"):
            raise ValueError("Expected Nori 6M or 30M regression")
        if self.attention_backend != "native":
            raise ValueError("Nori provides its own attention dispatch")
        if self.architecture is not None:
            expected = {"6m": (128, 16), "30m": (224, 28)}[self.size]
            actual = (self.architecture.get("embed_dim"), self.architecture.get("nlayers"))
            if actual != expected:
                raise ValueError(f"Nori {self.size} requires architecture {expected}, got {actual}")

"""Model configuration stored alongside converted weights."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, fields
from typing import Any, Dict, Optional

from ...configuration import MemberwiseConfig
from ...nn.attention import FP8ICLConfigMixin


DEFAULT_TARGETS = (None,) * 4 + ("safepower",) * 2 + ("rankgauss",) * 2


@dataclass(frozen=True)
class InprioraArchitecture:
    """Architecture and task configuration for :class:`InprioraModel`."""

    format_version: int = 1
    architecture: str = "v1"
    model_type: str = "classifier"

    embed_dim: int = 128
    column_blocks: int = 2
    column_heads: int = 8
    column_inducing_points: int = 128
    row_blocks: int = 3
    row_heads: int = 8
    row_cls_tokens: int = 4
    icl_blocks: int = 24
    icl_heads: int = 8
    ff_factor: float = 4.0

    native_classes: Optional[int] = None
    regression_buckets: Optional[int] = None

    column_gain_limit: float = 4.0
    icl_gain_limit: float = 6.7415
    gain_reference_log_n: float = 7.761488250497735
    rank_channel: bool = True

    @property
    def is_classifier(self) -> bool:
        return self.model_type == "classifier"

    @property
    def hidden_width(self) -> int:
        width = self.embed_dim * self.ff_factor
        return int(round(width))

    @property
    def icl_dim(self) -> int:
        return self.embed_dim * self.row_cls_tokens

    @property
    def icl_feedforward(self) -> int:
        return self.hidden_width * self.row_cls_tokens

    def validate(self) -> None:
        """Raise ``ValueError`` when the configuration is inconsistent."""
        if self.format_version != 1:
            raise ValueError(f"Unsupported format_version {self.format_version!r}.")
        if self.architecture != "v1":
            raise ValueError(
                f"Unsupported architecture {self.architecture!r}; expected 'v1'."
            )
        if self.model_type not in ("classifier", "regressor"):
            raise ValueError(f"Unsupported model_type {self.model_type!r}.")

        positive_ints = (
            self.embed_dim,
            self.column_blocks,
            self.column_heads,
            self.column_inducing_points,
            self.row_blocks,
            self.row_heads,
            self.row_cls_tokens,
            self.icl_blocks,
            self.icl_heads,
        )
        if any(value <= 0 for value in positive_ints):
            raise ValueError("Model dimensions and block counts must be positive.")

        width = self.embed_dim * self.ff_factor
        if not math.isfinite(width) or width <= 0 or not float(width).is_integer():
            raise ValueError("ff_factor must produce a positive integral hidden width.")
        if self.embed_dim % self.column_heads:
            raise ValueError("embed_dim must be divisible by column_heads.")
        if self.icl_dim % self.icl_heads:
            raise ValueError("icl_dim must be divisible by icl_heads.")

        if self.is_classifier:
            if not self.native_classes or self.native_classes <= 0:
                raise ValueError("Classifier checkpoints require native_classes > 0.")
            if self.regression_buckets not in (None, 0):
                raise ValueError(
                    "Classifier checkpoints must not define regression_buckets."
                )
        else:
            if not self.regression_buckets or self.regression_buckets < 2:
                raise ValueError(
                    "Regression checkpoints require regression_buckets >= 2."
                )
            if self.native_classes not in (None, 0):
                raise ValueError(
                    "Regression checkpoints must not define native_classes."
                )

        for limit in (self.column_gain_limit, self.icl_gain_limit):
            if not math.isfinite(limit) or limit <= 2:
                raise ValueError(
                    "Attention gain limits must be finite and greater than 2."
                )
        if (
            not math.isfinite(self.gain_reference_log_n)
            or self.gain_reference_log_n <= 0
        ):
            raise ValueError("gain_reference_log_n must be positive and finite.")

    @classmethod
    def from_dict(cls, values: Dict[str, Any]) -> "InprioraArchitecture":
        """Build a configuration from a mapping, ignoring unknown keys."""
        known = {field.name for field in fields(cls)}
        config = cls(**{key: value for key, value in values.items() if key in known})
        config.validate()
        return config

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-serializable mapping."""
        return asdict(self)


@dataclass(frozen=True, kw_only=True)
class InprioraConfig(FP8ICLConfigMixin, MemberwiseConfig):
    @classmethod
    def members_with_preprocessing(cls):
        return (*super().members_with_preprocessing(), "target_transforms")

    member_fields = {
        "outlier_threshold": "context.outlier_threshold",
        "transforms": "context.norm_methods",
        "target_transforms": "context.target_transforms",
        "feature_shuffle": "context.feature_shuffle",
        "class_shuffle": "context.class_shuffle",
    }
    model_type = "inpriora"
    cache_traversal: str = "member_first"
    rmsnorm_backend: str = "torch"
    layernorm_backend: str = "torch"
    swiglu_backend: str = "torch"
    architecture: dict = field(default_factory=dict)
    member_batch_size: int | None = 8

    def processing_defaults(self, context):
        classification = self.task == "classification"
        return {
            "features": None if self.preprocessing else {
                "transforms": context.get("norm_methods") or (("none", "power") if classification else ("none",)),
                "feature_shuffle": context.get("feature_shuffle", "latin"),
                "outlier_threshold": context.get("outlier_threshold", 4.0),
            },
            "member_target": context.get("class_shuffle", "shift") if classification
            else context.get("target_transforms", DEFAULT_TARGETS),
            "output": {"temperature": context.get("temperature", 1.0),
                       "average_logits": context.get("average_logits", True)},
        }

    def __post_init__(self):
        super().__post_init__()
        if self.member_batch_size is not None and self.member_batch_size < 1:
            raise ValueError("member_batch_size must be positive or None")
        classification = self.task == "classification"
        kind = "classifier" if classification else "regressor"
        defaults = (
            {"native_classes": 10} if classification else {"regression_buckets": 5000}
        )
        architecture = InprioraArchitecture.from_dict(
            {"model_type": kind, **defaults, **self.architecture}
        )
        if architecture.model_type != kind:
            raise ValueError("Inpriora checkpoint and task disagree")
        object.__setattr__(self, "architecture", architecture.to_dict())

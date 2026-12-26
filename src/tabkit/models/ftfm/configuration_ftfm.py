"""Configuration for the released FTFM-1 classifier."""

from dataclasses import dataclass
from typing import ClassVar

from ...configuration import QueryRowLimitMixin, TabProcessingConfig
from ...nn.attention import FP8ICLConfigMixin


@dataclass(frozen=True, kw_only=True)
class FTFMConfig(QueryRowLimitMixin, FP8ICLConfigMixin, TabProcessingConfig):
    architecture_fields = (
        "dim", "num_heads", "num_layers", "feature_group_size", "max_classes",
    )
    model_type: ClassVar[str] = "ftfm"
    num_estimators: int = 8
    seed: int = 42
    dim: int = 512
    num_heads: int = 8
    num_layers: int = 16
    feature_group_size: int = 3
    max_classes: int = 10
    outlier_threshold: float = 4.0
    block_ffn: int = 2
    latent_ffn: int = 2
    head_ffn: int = 2

    def processing_defaults(self, context):
        if self.preprocessing is not None:
            return {}
        return {
            "features": {
                "transforms": ("none", "power"),
                "input_encoding": "ordinal",
                "outlier_threshold": self.outlier_threshold,
            },
            "member_target": "class_permutation",
        }

    def __post_init__(self):
        super().__post_init__()
        if self.task != "classification":
            raise ValueError("FTFM-1 supports classification only")
        if self.dim < 1 or self.num_heads < 1 or self.dim % self.num_heads:
            raise ValueError("FTFM dimensions must divide evenly across attention heads")
        if min(self.num_layers, self.max_classes) < 2:
            raise ValueError("FTFM requires at least two layers and classes")
        if min(self.feature_group_size, self.block_ffn, self.latent_ffn, self.head_ffn) < 1:
            raise ValueError("FTFM group size and FFN expansions must be positive")
        if not 0 < self.outlier_threshold < float("inf"):
            raise ValueError("FTFM outlier threshold must be finite and positive")
        if self.seed < 0:
            raise ValueError("FTFM requires a nonnegative seed")

    @classmethod
    def from_release(cls, model, **options):
        """Read the architecture fields from the published checkpoint config."""
        switches = {
            "feature_norm": "robust",
            "label_column": False,
            "label_add": True,
            "label_in_blocks": True,
            "equivariant_head": True,
        }
        if model.get("mode", "auto") not in ("auto", "classification") or any(
            model.get(key) != value for key, value in switches.items()
        ):
            raise ValueError("Expected the released FTFM-1 classifier architecture")
        architecture = {
            name: model[name]
            for name in (
                "dim", "num_heads", "num_layers", "feature_group_size", "max_classes",
                "outlier_threshold", "block_ffn", "latent_ffn", "head_ffn",
            )
        }
        return cls(**architecture, **options)

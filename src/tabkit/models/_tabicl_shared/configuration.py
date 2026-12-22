from collections.abc import Callable
from dataclasses import dataclass, field

from ...configuration import CacheTraversalMixin, TabProcessingConfig
from ...nn.attention import FP8ICLConfigMixin, ROW_ICL_ATTENTION_GROUPS


@dataclass(frozen=True)
class TabICLArchitecture:
    """Network dimensions and layer options stored in published checkpoints."""

    max_classes: int = 10
    num_quantiles: int = 999
    embed_dim: int = 128
    col_num_blocks: int = 3
    col_nhead: int = 8
    col_num_inds: int = 128
    col_affine: bool = False
    col_feature_group: str | bool = "same"
    col_feature_group_size: int = 3
    col_target_aware: bool = True
    col_ssmax: str | bool = "qassmax-mlp-elementwise"
    row_num_blocks: int = 3
    row_nhead: int = 8
    row_num_cls: int = 4
    row_rope_base: float = 100000
    row_rope_interleaved: bool = True
    icl_num_blocks: int = 12
    icl_nhead: int = 8
    icl_ssmax: str | bool = "qassmax-mlp-elementwise"
    ff_factor: int = 2
    dropout: float = 0.0
    activation: str | Callable = "gelu"
    norm_first: bool = True
    bias_free_ln: bool = False
    zero_init: bool = True
    recompute: bool = False


@dataclass(frozen=True, kw_only=True)
class TabICLFamilyConfig(CacheTraversalMixin, FP8ICLConfigMixin, TabProcessingConfig):
    attention_groups = ROW_ICL_ATTENTION_GROUPS
    member_fields = {
        "outlier_threshold": "context.outlier_threshold",
        "transforms": "context.norm_methods",
        "feature_shuffle": "context.feat_shuffle_method",
        "class_shuffle": "context.class_shuffle_method",
    }
    architecture_class = TabICLArchitecture
    postprocessing_defaults = {"temperature": 0.9}
    estimator_batch_size: int | None = 8
    forward_numerics: str = "tabicl"
    layernorm_backend: str = "torch"
    rotary_backend: str = "torch"
    architecture: dict = field(default_factory=dict)

    def processing_defaults(self, context):
        return {
            "features": None
            if self.preprocessing
            else {
                "transforms": context.get("norm_methods") or ("none", "power"),
                "feature_shuffle": context.get("feat_shuffle_method", "latin"),
                "outlier_threshold": context.get("outlier_threshold", 4.0),
            },
            "member_target": context.get("class_shuffle_method", "shift")
            if self.task == "classification"
            else "standard",
            "output": {
                "temperature": context.get("softmax_temperature", 0.9),
                "average_logits": context.get("average_logits", True),
            },
        }

    def __post_init__(self):
        super().__post_init__()
        if self.forward_numerics not in ("sdm", "tabicl"):
            raise ValueError("forward_numerics must be 'sdm' or 'tabicl'")
        if self.estimator_batch_size is not None and self.estimator_batch_size < 1:
            raise ValueError("estimator_batch_size must be positive or None")
        classes = self.architecture.get(
            "max_classes", 0 if self.task == "regression" else 10
        )
        if (self.task == "regression" and classes != 0) or (
            self.task == "classification" and classes < 2
        ):
            raise ValueError("TabICL architecture and task disagree")
        object.__setattr__(
            self, "architecture", {**self.architecture, "max_classes": classes}
        )

    def network_config(self):
        return self.architecture_class(**self.architecture)

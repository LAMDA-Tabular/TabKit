from dataclasses import dataclass
from math import isfinite

from ...configuration import MemberwiseConfig
from ...nn.attention import (
    ROW_ICL_ATTENTION_GROUPS,
    FP8ICLConfigMixin,
)


@dataclass(frozen=True, kw_only=True)
class TabFMConfig(FP8ICLConfigMixin, MemberwiseConfig):
    """Google TabFM 1.0.0. Classification and point regression use separate weights."""
    architecture_fields = (
        "channels", "num_embedding_layers", "num_embedding_repeats", "num_embedding_col_heads",
        "num_embedding_row_heads", "group_size", "num_frequencies", "num_inducing_points",
        "num_readout_tokens", "num_icl_layers", "num_icl_heads",
    )

    model_type = "tabfm"
    member_fields = {
        "transforms": "config.view_methods",
        "feature_shuffle": "config.feature_shuffle",
        "outlier_threshold": "config.clip_sigma",
    }
    view_methods: tuple[str, ...] = ()
    feature_shuffle: str = "random"
    clip_sigma: float = 4.0
    postprocessing_defaults = {"temperature": 0.9}
    kv_cache_requires = {"forward_numerics": "sdm"}
    attention_groups = ROW_ICL_ATTENTION_GROUPS
    max_classes = 10
    forward_numerics: str = "sdm"
    channels: int = 256
    num_embedding_layers: int = 3
    num_embedding_repeats: int = 2
    num_embedding_col_heads: int = 4
    num_embedding_row_heads: int = 8
    group_size: int = 3
    num_frequencies: int = 32
    num_inducing_points: int = 256
    num_readout_tokens: int = 8
    num_icl_layers: int = 24
    num_icl_heads: int = 8
    member_batch_size: int = 1
    rmsnorm_backend: str = "torch"

    def processing_defaults(self, context):
        google = self.forward_numerics == "google"
        features = (
            vars(self.preprocessing).copy() if self.preprocessing is not None
            else {
                "transforms": self.view_methods
                or (("none", "power") if google else ("identity", "power")),
                "outlier_threshold": self.clip_sigma,
                "backend": "sklearn" if google else "torch",
            }
        )
        return {
            "transform_option": "preprocessing.transforms"
            if self.preprocessing
            else "view_methods",
            "features": {
                **features,
                "drop_constant": True,
                "feature_shuffle": self.feature_shuffle,
            },
            "member_target": "class_shift" if self.task == "classification" else "standardize",
        }

    @property
    def icl_channels(self):
        return self.channels * self.num_readout_tokens

    def __post_init__(self):
        super().__post_init__()
        if self.feature_shuffle not in ("random", "latin", "none"):
            raise ValueError("Expected random, latin or none for feature shuffling")
        if not isfinite(self.clip_sigma) or self.clip_sigma <= 0:
            raise ValueError("clip_sigma must be positive and finite")
        if isinstance(self.view_methods, list):
            object.__setattr__(self, "view_methods", tuple(self.view_methods))
        if self.view_methods and self.preprocessing is not None:
            raise ValueError("Set the TabFM transform schedule only once")
        if self.view_methods:
            from ...preprocessing.transforms import resolve_array_transforms
            from ...processing_config import PreprocessingConfig

            google = self.forward_numerics == "google"
            policy = None if google else PreprocessingConfig()
            methods, _, _ = resolve_array_transforms(self.view_methods, policy, self.clip_sigma)
            if google and set(methods) - {"none", "power", "robust", "quantile", "quantile_rtdl"}:
                raise ValueError(
                    "Unknown native TabFM transform. Use explicit preprocessing for custom views."
                )
            object.__setattr__(self, "view_methods", methods)
        if self.forward_numerics not in ("sdm", "google"):
            raise ValueError("Expected SDM or Google TabFM forward numerics")
        for name in (
            "channels",
            "num_embedding_layers",
            "num_embedding_repeats",
            "num_embedding_col_heads",
            "num_embedding_row_heads",
            "group_size",
            "num_frequencies",
            "num_inducing_points",
            "num_readout_tokens",
            "num_icl_layers",
            "num_icl_heads",
            "member_batch_size",
        ):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if (
            self.channels % self.num_embedding_col_heads
            or self.channels % (2 * self.num_embedding_row_heads)
            or self.icl_channels % self.num_icl_heads
        ):
            raise ValueError(
                "Attention widths must divide into heads; row rotary heads need even width"
            )

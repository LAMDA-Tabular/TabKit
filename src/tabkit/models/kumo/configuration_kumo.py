from dataclasses import asdict, dataclass

from ...configuration import MemberSamplingMixin, MemberwiseConfig
from ...nn.attention import ROW_ICL_ATTENTION_GROUPS, FP8ICLConfigMixin
from ...preprocessing.context import DEFAULT_MEMBER_ROWS, validate_context_limit
from ...processing_config import PreprocessingConfig

DEFAULT_MAX_FEATURES = 500
REGRESSION_OUTPUT = {"trim_fraction": 0.2, "quantile_tails": "error"}


@dataclass(frozen=True)
class _Preset:
    cell_channels: int
    icl_channels: int
    num_embedding_layers: int
    num_icl_layers: int
    num_inducing_points: int
    num_icl_heads: int
    query_kv_heads: int | None


# NVIDIA Kumo-Tabular v1.0.1 checkpoints share the table recipe and parameter names.
_PRESETS = {
    "small": _Preset(128, 512, 4, 12, 128, 8, None),
    "medium": _Preset(256, 512, 6, 24, 256, 8, 2),
    "large": _Preset(256, 1024, 6, 24, 256, 16, 2),
}


@dataclass(frozen=True, kw_only=True)
class KumoConfig(FP8ICLConfigMixin, MemberSamplingMixin, MemberwiseConfig):
    architecture_fields = (
        "size", "readout", "cell_channels", "icl_channels", "num_embedding_layers",
        "num_icl_layers", "num_icl_heads", "num_readout_tokens",
    )
    member_fields = {
        "context_sampling": "config.context_sampling",
        "outlier_threshold": "preprocessing.outlier_threshold",
        "transforms": "preprocessing.transforms",
        "feature_shuffle": "config.feature_shuffle",
    }
    attention_groups = ROW_ICL_ATTENTION_GROUPS
    model_type = "kumo"
    num_task_registers = 0
    exchange_readouts = False
    rmsnorm_backend: str = "torch"
    size: str = "small"
    member_batch_size: int = 1
    readout: str = "concat"
    cell_channels: int | None = None
    icl_channels: int | None = None
    num_embedding_layers: int | None = None
    num_icl_layers: int | None = None
    num_icl_heads: int | None = None
    num_readout_tokens: int = 4

    max_context: int = DEFAULT_MEMBER_ROWS
    max_features: int = DEFAULT_MAX_FEATURES
    feature_shuffle: str = "latin"

    def output_defaults(self):
        return REGRESSION_OUTPUT if self.task == "regression" else {}

    def processing_defaults(self, context):
        return {
            "transform_option": "preprocessing.transforms",
            "features": {
                **asdict(self.preprocessing or PreprocessingConfig()),
                "feature_shuffle": self.feature_shuffle,
                "max_features": self.max_features,
            },
            "member_target": "class_shift"
            if self.task == "classification"
            else "standardize_and_flip",
        }

    @property
    def num_inducing_points(self):
        return self.preset.num_inducing_points

    @property
    def preset(self):
        return _PRESETS[self.size]

    def __post_init__(self):
        super().__post_init__()
        if self.max_context is None or validate_context_limit(self.max_context) > DEFAULT_MEMBER_ROWS:
            raise ValueError(f"Kumo max_context must be between 1 and {DEFAULT_MEMBER_ROWS:,}")
        if type(self.max_features) is not int or self.max_features < 1:
            raise ValueError("max_features must be positive")
        if self.feature_shuffle not in ("latin", "random", "none"):
            raise ValueError("feature_shuffle must be latin, random or none")
        if type(self.member_batch_size) is not int or self.member_batch_size < 1:
            raise ValueError("member_batch_size must be a positive integer")
        if self.size not in _PRESETS:
            raise ValueError(
                f"Unknown Kumo size {self.size!r}, expected one of {tuple(_PRESETS)}"
            )
        for name in (
            "cell_channels",
            "icl_channels",
            "num_embedding_layers",
            "num_icl_layers",
            "num_icl_heads",
        ):
            if getattr(self, name) is None:
                object.__setattr__(self, name, getattr(self.preset, name))
        if (
            min(self.num_embedding_layers, self.num_icl_layers, self.num_readout_tokens)
            < 1
        ):
            raise ValueError("Kumo layer and token counts must be positive")
        if type(self.num_icl_heads) is not int or self.num_icl_heads < 1:
            raise ValueError("num_icl_heads must be a positive integer")
        kv_heads = self.preset.query_kv_heads
        if kv_heads is not None and self.num_icl_heads % kv_heads:
            raise ValueError(f"num_icl_heads must be divisible by {kv_heads} for {self.size}")
        if (
            min(self.cell_channels, self.icl_channels) <= 0
            or self.cell_channels % 8
            or self.icl_channels % self.num_icl_heads
        ):
            raise ValueError(
                f"Kumo cell width must be divisible by 8 and ICL width by {self.num_icl_heads}"
            )
        if self.readout not in {"concat", "gated"}:
            raise ValueError(f"Unknown Kumo row readout: {self.readout}")


def checkpoint_size(weights):
    cell = weights["row_embedding.readout_token"].size(-1)
    icl = weights["icl_block.norm.weight"].numel()
    for size, shape in _PRESETS.items():
        if (cell, icl) == (shape.cell_channels, shape.icl_channels):
            return size
    raise ValueError(f"Unrecognized Kumo checkpoint widths: cell={cell}, icl={icl}")

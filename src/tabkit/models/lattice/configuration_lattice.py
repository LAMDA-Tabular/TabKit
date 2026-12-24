"""Configuration of the released interleaved Lattice architecture."""

from dataclasses import dataclass, field

from ...configuration import CacheTraversalMixin, TabProcessingConfig
from ...nn.attention import FP8ICLConfigMixin
from ...processing_config import PreprocessingConfig

MODEL_IMPL = "lattice_fourier_hybrid_attn-res-interleave"


@dataclass(frozen=True, kw_only=True)
class LatticeArchitecture:
    """Dimensions and switches encoded in the publisher's checkpoint."""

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
    ffn_impl: str = "mlp"
    sandwich_post_norm: bool = False
    qk_norm: bool = False
    dropout: float = 0.0
    activation: str = "gelu"
    norm_first: bool = True
    bias_free_ln: bool = False
    zero_init: bool = True
    recompute: bool = False
    fourier_num_frequencies: int = 32
    fourier_sigma: float = 1.0
    fourier_include_raw: bool = True
    fourier_separate_categorical: bool = True
    ecdf_rank_metadata: bool = False
    fourier_embedding_style: str = "hybrid"
    attn_res_block_size: int = 2
    attn_res_softmax: bool = True
    icl_gated_attn: bool = False


def check_implementation(name):
    if name != MODEL_IMPL:
        raise ValueError(f"Unsupported Lattice checkpoint implementation {name!r}")


def lattice_views(classification, overrides=None):
    """Release view schedules shared by the encoder and the public recipe."""
    settings = {
        "transforms": ("none", "power", "robust", "rank") if classification
        else ("none", "power", "rank", "rank") * 2,
        "max_features": 500 if classification else 1000,
        "onehot_width": 300 if classification else 0,
        "count_card": 10 if classification else 50,
        "max_missing_indicators": 50 if classification else 0,
    }
    if overrides:
        unknown = overrides.keys() - settings.keys()
        if unknown:
            raise ValueError(f"Unknown Lattice views: {sorted(unknown)}")
        settings.update(overrides)
        methods = settings["transforms"]
        if not isinstance(methods, (list, tuple)) or not methods or any(
            name not in LatticeConfig.transform_names for name in methods
        ):
            raise ValueError("Invalid Lattice transform schedule")
        for key, value in settings.items():
            if key != "transforms" and (type(value) is not int or value < int(key == "max_features")):
                raise ValueError(f"Invalid Lattice {key}")
    return settings


@dataclass(frozen=True, kw_only=True)
class LatticeConfig(CacheTraversalMixin, FP8ICLConfigMixin, TabProcessingConfig):
    transform_names = ("none", "identity", "power", "robust", "rank", "rank_gaussian")
    member_choices = {"class_shuffle": {k: k for k in ("shift", "random", "none")}}
    member_fields = {
        "outlier_threshold": "context.outlier_threshold",
        "transforms": "config.lattice_views.transforms",
        "feature_shuffle": "context.feat_shuffle_method",
        "class_shuffle": "context.class_shuffle_method",
    }
    model_type = "lattice"
    postprocessing_defaults = {"temperature": 1.0, "trim_fraction": 0.2, "quantile_tails": "error"}
    size: str = "default"
    fused_backend: str = "torch"
    architecture: dict = field(default_factory=dict)
    estimator_batch_size: int = 8
    lattice_views: dict = field(default_factory=dict)

    def processing_defaults(self, context):
        if context.get("recipe") != "official":
            return {}
        if context.get("preprocessing") == "legacy":
            return {"features": {"transforms": context.get("norm_methods") or ("none", "power")}}
        features = lattice_views(self.task == "classification", self.lattice_views)
        return {
            "transform_option": "lattice_views.transforms",
            "member_target": context.get("class_shuffle_method", "shift")
            if self.task == "classification" else "standard",
            "features": {
                **features,
                "feature_shuffle": context.get("feat_shuffle_method", "latin"),
                "outlier_threshold": context.get(
                    "outlier_threshold", 4.0 if self.task == "classification" else 3.0
                ),
            },
        }

    @classmethod
    def estimator_processing_options(cls, options):
        # Estimators also accept the publisher's named preprocessing modes.
        if isinstance(options.get("preprocessing"), str):
            options = {k: v for k, v in options.items() if k != "preprocessing"}
        return super().estimator_processing_options(options)

    def __post_init__(self):
        super().__post_init__()
        lattice_views(self.task == "classification", self.lattice_views)
        if self.size not in ("default", "tiny") or self.estimator_batch_size < 1:
            raise ValueError(
                "Expected a default or tiny Lattice and a positive member batch size"
            )
        if self.preprocessing is None:
            object.__setattr__(
                self, "preprocessing", PreprocessingConfig(repeat_short_ensemble=True)
            )
        regression = self.task == "regression"
        depth, tokens = (2, 2) if self.size == "tiny" else (3, 4)
        architecture = {
            "max_classes": 0 if regression else 10,
            "col_num_blocks": depth,
            "row_num_blocks": depth,
            "row_num_cls": tokens,
            "row_rope_interleaved": False,
            "ffn_impl": "swiglu",
            "qk_norm": True,
            "bias_free_ln": regression,
            "zero_init": False,
            "fourier_embedding_style": "typed_sum_ecdf_ln",
            "attn_res_block_size": 1,
            "icl_gated_attn": True,
            **self.architecture,
        }
        if (architecture["max_classes"] == 0) != regression:
            raise ValueError("Lattice checkpoint and requested task disagree")
        object.__setattr__(self, "architecture", architecture)

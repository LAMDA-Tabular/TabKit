"""Network sizes and inference settings for Lattice 1.1."""

from dataclasses import dataclass

from ...configuration import TabProcessingConfig
from ...nn.attention import ICLRowConfigMixin, ROW_ICL_ATTENTION_GROUPS

NATIVE_CLASSES = 10


@dataclass(frozen=True, kw_only=True)
class LatticeV11Config(ICLRowConfigMixin, TabProcessingConfig):
    model_type = "lattice_v1_1"
    architecture_fields = ("size", "cell_channels", "num_icl_layers", "num_inducing_points")
    attention_groups = ROW_ICL_ATTENTION_GROUPS
    cell_channels: int = 128
    num_readout_tokens = 4
    num_inducing_points: int = 128
    num_icl_heads = 8
    num_icl_layers: int = 12
    readout = "concat"
    exchange_readouts = False

    size: str = "small"
    num_estimators: int | None = None
    member_batch_size: int = 8
    rmsnorm_backend: str = "torch"
    swiglu_backend: str = "torch"
    fused_backend: str = "torch"

    @property
    def icl_channels(self):
        return self.cell_channels * (2 if self.size == "tiny" else 4)

    @property
    def num_embedding_layers(self):
        return 2 if self.size == "tiny" else 4

    @property
    def max_features(self):
        return 500 if self.task == "classification" else 1000

    def processing_defaults(self, context):
        if self.preprocessing is not None:
            return {}
        target = "standardize_and_flip"
        if self.task == "classification":
            target = {
                "default": "class_shift",
                "nonzero_seed": {"3-10": "latin_square", "11-100": "permutation"},
            }
        return {
            "features": {
                "transforms": (("standardize", "signed_cube_root") * 4)[:self.num_estimators],
                "max_features": self.max_features,
            },
            "member_target": target,
        }

    def __post_init__(self):
        if self.num_estimators is None:
            object.__setattr__(self, "num_estimators", 4 if self.size == "tiny" else 8)
        super().__post_init__()
        if self.size not in ("small", "tiny"):
            raise ValueError("Lattice 1.1 requires size='small' or 'tiny'")
        if self.cell_channels < 8 or self.cell_channels % 8 or self.num_inducing_points < 1:
            raise ValueError("Use a multiple of eight cell channels and positive inducing count")
        if self.num_icl_layers < 2 or self.num_icl_layers % 2:
            raise ValueError("Lattice 1.1 requires complete two-layer ICL blocks")
        if self.member_batch_size < 1 or not 1 <= self.num_estimators <= 8:
            raise ValueError("Lattice 1.1 supports 1 to 8 members and positive member_batch_size")

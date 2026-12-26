"""Architecture configuration for the Orion-MSP v1.5 classifier."""

from dataclasses import dataclass, field

from ...configuration import ShiftedMemberConfig


DEFAULT_TRANSFORMS = ("none", "power", "quantile")


@dataclass(frozen=True)
class OrionMSPArchitecture:
    max_classes: int = 10
    embed_dim: int = 128
    col_num_blocks: int = 3
    col_nhead: int = 4
    col_num_inds: int = 128
    feature_pos_emb: str | None = "subspace"
    row_num_blocks: int = 9
    row_nhead: int = 8
    row_num_cls: int = 4
    row_rope_base: float = 100000
    features_per_group: int = 2
    icl_num_blocks: int = 12
    icl_nhead: int = 4
    ff_factor: int = 2
    dropout: float = 0.0
    activation: str = "gelu"
    norm_first: bool = True
    row_num_global: int = 4
    row_scales: tuple[int, ...] = (1,)
    row_window: int = 500
    row_num_random: int = 2
    row_group_mode: str = "pma"
    scale_combine_method: str = "enhanced_attention"
    perc_num_latents: int = 0
    perc_layers: int = 2
    num_memory_heads: int = 4
    use_memory_gating: bool = True
    num_thinking_tokens: int = 4

    def __post_init__(self):
        object.__setattr__(self, "row_scales", tuple(self.row_scales))


@dataclass(frozen=True, kw_only=True)
class OrionMSPConfig(ShiftedMemberConfig):
    model_type = "orionmsp"
    default_transforms = DEFAULT_TRANSFORMS
    postprocessing_defaults = {"temperature": 0.85}
    architecture: dict = field(default_factory=dict)
    num_estimators: int = 64
    seed: int = 42
    member_batch_size: int | None = 4
    use_amp: bool = True

    def __post_init__(self):
        super().__post_init__()
        if self.task != "classification":
            raise ValueError("Orion-MSP v1.5 supports classification")
        if self.member_batch_size is not None and self.member_batch_size < 1:
            raise ValueError("member_batch_size must be positive or None")
        self.network_config()

    def network_config(self):
        return OrionMSPArchitecture(**self.architecture)

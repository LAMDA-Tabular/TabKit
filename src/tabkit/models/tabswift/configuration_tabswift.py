"""Architecture fields from the shared TabSwift classification/regression checkpoint."""

from dataclasses import dataclass, field

from ...configuration import ShiftedMemberConfig
from ...nn.attention import FP8ICLConfigMixin


@dataclass(frozen=True)
class TabSwiftArchitecture:
    max_classes: int = 10
    max_dim: int = 100
    proj_dim: int = 100
    embed_dim: int = 192
    row_num_cls: int = 1
    icl_num_blocks: int = 24
    icl_nhead: int = 4
    ff_factor: int = 2
    dropout: float = 0.0
    activation: str = "gelu"
    norm_first: bool = True
    register_tokens: int = 64
    use_headwise_gate: bool = False
    use_elementwise_gate: bool = True

    def __post_init__(self):
        width = self.embed_dim * self.row_num_cls
        if (
            self.max_classes < 2
            or self.max_dim != self.proj_dim
            or min(
                width, self.max_dim, self.icl_num_blocks, self.icl_nhead, self.ff_factor
            )
            < 1
            or width % self.icl_nhead
            or self.register_tokens < 0
            or (self.use_headwise_gate and self.use_elementwise_gate)
        ):
            raise ValueError("Invalid TabSwift architecture")


# These checkpoint fields belong to the unused TabICL column/row encoders.
_UNUSED_FIELDS = {
    "col_num_blocks",
    "col_nhead",
    "col_num_inds",
    "row_num_blocks",
    "row_nhead",
    "row_rope_base",
}


@dataclass(frozen=True, kw_only=True)
class TabSwiftConfig(FP8ICLConfigMixin, ShiftedMemberConfig):
    model_type = "tabswift"
    postprocessing_defaults = {"temperature": 0.9}
    architecture: dict = field(default_factory=dict)
    member_batch_size: int | None = 16
    use_amp: bool = True

    def __post_init__(self):
        super().__post_init__()
        if self.member_batch_size is not None and self.member_batch_size < 1:
            raise ValueError("member_batch_size must be positive or None")
        self.network_config()

    def network_config(self):
        return TabSwiftArchitecture(
            **{
                key: value
                for key, value in self.architecture.items()
                if key not in _UNUSED_FIELDS
            }
        )

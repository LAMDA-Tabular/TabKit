from dataclasses import dataclass

from ...configuration import NativeViewConfig, ReleasedNetworkConfig
from ...nn.attention import FP8ICLConfigMixin


@dataclass(frozen=True, kw_only=True)
class CausiloEnsembleConfig(FP8ICLConfigMixin, ReleasedNetworkConfig, NativeViewConfig):
    num_estimators: int = 8
    member_batch_size: int = 1

    def __post_init__(self):
        super().__post_init__()
        if self.member_batch_size < 1:
            raise ValueError("member_batch_size must be positive")

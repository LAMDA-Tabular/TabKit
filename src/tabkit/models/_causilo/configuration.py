from dataclasses import dataclass

from ...configuration import NativeViewConfig, ReleasedNetworkConfig
from ...nn.attention import FP8ICLConfigMixin


@dataclass(frozen=True, kw_only=True)
class CausiloEnsembleConfig(FP8ICLConfigMixin, ReleasedNetworkConfig, NativeViewConfig):
    num_estimators: int = 8
    estimator_batch_size: int = 1

    def __post_init__(self):
        super().__post_init__()
        if self.estimator_batch_size < 1:
            raise ValueError("estimator_batch_size must be positive")

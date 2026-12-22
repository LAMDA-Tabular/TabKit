"""Network and ensemble defaults for LightPFN."""

from dataclasses import dataclass

from ...configuration import CacheTraversalMixin, ReleasedNetworkConfig
from ...nn.attention import FP8ICLConfigMixin


@dataclass(frozen=True, kw_only=True)
class LightPFNConfig(CacheTraversalMixin, FP8ICLConfigMixin, ReleasedNetworkConfig):
    model_type = "lightpfn"
    postprocessing_defaults = {"average_logits": False}
    max_classes = 10
    num_estimators: int | None = None
    estimator_batch_size: int | None = None
    seed: int = 0
    rmsnorm_backend: str = "torch"
    layernorm_backend: str = "torch"
    rotary_backend: str = "torch"

    def processing_defaults(self, context):
        if self.preprocessing is not None:
            return {}
        return {
            "features": {
                "categorical": "auto",
                "max_context": context.get(
                    "max_context", 20_000 if self.task == "classification" else 50_000
                ),
                "feature_shuffle": self.task == "classification"
                and self.num_estimators > 1,
            },
            "member_target": "label_slot_permutation"
            if self.task == "classification"
            else {"log_skew": context.get("log_skew", 2.0), "fallback": "sign_flip"},
        }

    def __post_init__(self):
        if self.num_estimators is None:
            object.__setattr__(
                self, "num_estimators", 2 if self.task == "regression" else 4
            )
        super().__post_init__()

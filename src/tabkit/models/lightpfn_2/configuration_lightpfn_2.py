"""Network and ensemble defaults for LightPFN2."""

from dataclasses import dataclass

from ...configuration import CacheTraversalMixin, ReleasedNetworkConfig
from ...nn.attention import FP8ICLConfigMixin


MAX_FEATURES = 500

NETWORK_DEFAULTS = dict(
    col_dim=128,
    col_blocks=3,
    row_blocks=4,
    icl_blocks=12,
    n_thinking=32,
    row_mode="summary",
    row_refine=True,
    row_refine_rounds=4,
    icl_drop_blocks=1,
    cat_adapter=True,
    icl_mode="hybrid_ha",
    icl_n_latents=2048,
    icl_anchor_rotate=True,
    icl_hybrid_layers=(5,),
)


@dataclass(frozen=True, kw_only=True)
class LightPFN2Config(CacheTraversalMixin, FP8ICLConfigMixin, ReleasedNetworkConfig):
    model_type = "lightpfn_2"
    num_estimators: int = 8
    fused_backend: str = "torch"
    estimator_batch_size: int | None = None
    seed: int = 0

    def processing_defaults(self, context):
        if self.preprocessing is not None:
            return {}
        return {
            "features": {
                "max_features": context.get("max_features", MAX_FEATURES),
                "feature_shuffle": self.num_estimators > 1,
                "categorical": "auto",
                "max_context": context.get("max_context", "auto"),
            },
            "member_target": context.get("multiclass", "decomp")
            if self.task == "classification"
            else {"log_skew": context.get("log_skew", 1.0), "fallback": "sign_flip"},
        }

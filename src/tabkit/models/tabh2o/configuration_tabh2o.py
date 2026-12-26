"""Network and ensemble defaults for TabH2O."""

from dataclasses import dataclass

from ...configuration import QueryRowLimitMixin, ReleasedNetworkConfig
from ...nn.attention import FP8ICLConfigMixin


V11_ARCHITECTURE = {
    "max_classes": 10,
    "num_quantiles": 999,
    "embed_dim": 128,
    "ff_factor": 2,
    "col_num_blocks": 3,
    "col_nhead": 8,
    "col_num_inds": 128,
    "col_feature_group_size": 3,
    "row_num_blocks": 3,
    "row_nhead": 8,
    "row_num_cls": 4,
    "icl_num_blocks": 12,
    "icl_nhead": 4,
}


@dataclass(frozen=True, kw_only=True)
class TabH2OConfig(QueryRowLimitMixin, FP8ICLConfigMixin, ReleasedNetworkConfig):
    model_type = "tabh2o"
    member_fields = {"transforms": "config.norm_methods"}
    norm_methods: tuple[str, ...] = ("none", "power")
    num_estimators: int = 8
    member_batch_size: int = 1

    def __post_init__(self):
        super().__post_init__()
        methods = tuple("none" if m == "identity" else m for m in self.norm_methods)
        if not methods or set(methods) - {"none", "power"}:
            raise ValueError("TabH2O native transforms must be none or power")
        object.__setattr__(self, "norm_methods", methods)

    def processing_defaults(self, context):
        if self.preprocessing is not None:
            return {}
        from .features import OUTLIER_THRESHOLD

        return {
            "transform_option": "norm_methods",
            "features": {
                "transforms": self.norm_methods,
                "outlier_threshold": OUTLIER_THRESHOLD,
                "sign_flips": True,
                "input_encoding": "ordinal",
            }
        }

    @property
    def max_classes(self):
        return self.network.get("max_classes", V11_ARCHITECTURE["max_classes"])

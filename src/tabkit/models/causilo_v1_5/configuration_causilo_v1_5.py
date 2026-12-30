from dataclasses import dataclass
from typing import ClassVar

from ...configuration import CacheTraversalMixin, MemberSamplingMixin
from .._causilo_shared.configuration import CausiloEnsembleConfig


@dataclass(frozen=True, kw_only=True)
class CausiloV15Config(CacheTraversalMixin, MemberSamplingMixin, CausiloEnsembleConfig):
    member_fields = {**CausiloEnsembleConfig.member_fields, "context_sampling": "config.context_sampling"}
    transform_names = ("standard", "robust", "rank2gaussian")
    model_type: ClassVar[str] = "causilo_v1_5"
    postprocessing_defaults = {"trim_fraction": 0.25}
    num_estimators: int | None = None
    fused_backend: str = "torch"

    def processing_defaults(self, context):
        if self.preprocessing is not None:
            return {}
        from .data.ensemble import feature_view_order

        order = feature_view_order(self.num_estimators, self.num_estimators)
        return {
            "transform_option": "member_transforms",
            "features": {
                "transforms": self.member_transforms or tuple(self.transform_names[i] for i in order),
                "balanced_signs": True,
            },
            "member_target": "class_permutation" if self.task == "classification" else "balanced_signs",
        }

    def __post_init__(self):
        if self.num_estimators is None:
            object.__setattr__(
                self, "num_estimators", 4 if self.task == "classification" else 8
            )
        super().__post_init__()

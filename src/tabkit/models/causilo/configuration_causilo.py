from dataclasses import dataclass
from typing import ClassVar

from .._causilo_shared.configuration import CausiloEnsembleConfig
from .data.ensemble import METHOD_ORDER


@dataclass(frozen=True, kw_only=True)
class CausiloConfig(CausiloEnsembleConfig):
    transform_names = METHOD_ORDER
    model_type: ClassVar[str] = "causilo"

    def processing_defaults(self, context):
        if self.preprocessing is not None:
            return {}
        return {
            "transform_option": "member_transforms",
            "features": {
                "transforms": self.member_transforms or (("none",) if self.num_estimators == 1 else METHOD_ORDER),
                "feature_shuffle": "affine" if self.num_estimators > 1 else "none",
            },
            "member_target": "class_permutation"
            if self.task == "classification"
            else "standard",
        }

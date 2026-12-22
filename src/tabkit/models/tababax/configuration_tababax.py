"""Network and ensemble defaults for TabAbax."""

from dataclasses import dataclass

from ...configuration import CacheTraversalMixin, ReleasedNetworkConfig


@dataclass(frozen=True, kw_only=True)
class TabAbaxConfig(CacheTraversalMixin, ReleasedNetworkConfig):
    model_type = "tababax"
    member_fields = {
        "outlier_threshold": "context.outlier_threshold",
        "transforms": "context.norm_methods",
        "feature_shuffle": "context.feat_shuffle_method",
    }
    postprocessing_defaults = {"temperature": 0.9}
    num_estimators: int = 8
    estimator_batch_size: int = 1

    def processing_defaults(self, context):
        if self.preprocessing is not None:
            return {}
        return {
            "features": {
                "transforms": context.get("norm_methods") or ("none", "power"),
                "feature_shuffle": context.get("feat_shuffle_method", "latin"),
                "outlier_threshold": context.get("outlier_threshold", 4.0),
            }
        }

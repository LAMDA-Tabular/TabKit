"""Common table and attention settings for TabDPT releases."""

from dataclasses import dataclass

from ...configuration import QueryRowLimitMixin, ReleasedNetworkConfig
from ...nn.attention import FP8ICLConfigMixin


@dataclass(frozen=True, kw_only=True)
class TabDPTFamilyConfig(QueryRowLimitMixin, FP8ICLConfigMixin, ReleasedNetworkConfig):
    num_estimators: int = 8
    member_batch_size: int = 1
    seed: int = 0
    context_size: int | None = None
    temperature: float = 1.0
    clip_sigma: float = 8.0

    def processing_defaults(self, context):
        if self.preprocessing is not None:
            return {}
        return {
            "features": {
                "input_encoding": "category_codes",
                "clip_sigma": context.get("clip_sigma", self.clip_sigma),
                "context_size": context.get("context_size", self.context_size),
                "context_reduction": context.get("context_reduction", "retrieval"),
            }
        }

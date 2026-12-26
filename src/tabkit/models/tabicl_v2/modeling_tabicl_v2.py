"""TabICLv2 uses grouped, target-aware columns and classification or quantile heads."""

from .._tabicl_shared.modeling import TabICLFamilyBackbone, TabICLTaskHeadMixin
from .._tabicl_shared.network import (
    TabICLNetwork as TabICLV2Network,
)
from .configuration_tabicl_v2 import TabICLV2Config
from .processing_tabicl_v2 import TabICLV2Context


class TabICLV2Backbone(TabICLFamilyBackbone):
    """Encode target-aware columns, pool cells into rows and attend to labeled rows."""

    config_class = TabICLV2Config
    network_class = TabICLV2Network
    default_cache_content = "auto"


class TabICLV2ForTabClassification(TabICLTaskHeadMixin, TabICLV2Backbone):
    task = "classification"
    context_class = TabICLV2Context


class TabICLV2ForTabRegression(TabICLTaskHeadMixin, TabICLV2Backbone):
    task = "regression"
    context_class = TabICLV2Context
    supports_distribution = True


__all__ = [
    "TabICLV2Backbone",
    "TabICLV2ForTabClassification",
    "TabICLV2ForTabRegression",
    "TabICLV2Network",
]

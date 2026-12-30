"""Local RealTabPFN-2.5 network and checkpoint-backed prediction heads."""

from ..tabpfn_v2.modeling_tabpfn_v2 import TabPFNV2Backbone, _TabPFNV2Head
from . import network
from .configuration_tabpfn_v2_5 import TabPFNV25Config


class TabPFNV25Backbone(TabPFNV2Backbone):
    architecture_module = network
    config_class = TabPFNV25Config


class TabPFNV25ForTabClassification(_TabPFNV2Head, TabPFNV25Backbone):
    task = "classification"


class TabPFNV25ForTabRegression(_TabPFNV2Head, TabPFNV25Backbone):
    task = "regression"
    supports_distribution = True

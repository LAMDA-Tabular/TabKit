"""Local TabPFN-2.6 network and checkpoint-backed prediction heads."""

from ..tabpfn_v2.modeling_tabpfn_v2 import TabPFNV2Backbone, _TabPFNV2Head
from . import network
from .configuration_tabpfn_v2_6 import TabPFNV26Config


class TabPFNV26Backbone(TabPFNV2Backbone):
    architecture_module = network
    config_class = TabPFNV26Config


class TabPFNV26ForTabClassification(_TabPFNV2Head, TabPFNV26Backbone):
    task = "classification"


class TabPFNV26ForTabRegression(_TabPFNV2Head, TabPFNV26Backbone):
    task = "regression"
    supports_distribution = True

"""Native TabDPT-1.3 network from the corresponding Apache-licensed release."""

from torch import nn

from .._tabdpt_shared.checkpoint import read_checkpoint
from .._tabdpt_shared.modeling import StackedTabDPTBackbone
from .._tabdpt_shared.v2_layers import StackedTabDPTNetwork, scalar_encoders
from .configuration_tabdpt_v1_3 import NETWORK_DEFAULTS, TabDPTV13Config


class TabDPTV13Network(StackedTabDPTNetwork):
    def _init_target_encoders(self, width):
        self.cls_y_encoders = nn.ModuleList(
            nn.Embedding(self.n_out, width) for _ in range(self.nlayers)
        )
        self.reg_y_encoders = scalar_encoders(self.nlayers, width, hidden=width)

    def _targets(self, y, is_cls, x):
        if is_cls:
            return y.long().clamp(min=0, max=self.n_out - 1), self.cls_y_encoders
        return y.unsqueeze(-1), self.reg_y_encoders


class TabDPTV13Backbone(StackedTabDPTBackbone):
    config_class = TabDPTV13Config
    supports_distribution = True

    @staticmethod
    def read_checkpoint(path):
        return read_checkpoint(path, "tabdpt1_3.safetensors", NETWORK_DEFAULTS)

    @staticmethod
    def build_network(config):
        return TabDPTV13Network(config, NETWORK_DEFAULTS)

    def table_backend(self, **options):
        from .recipe import make_recipe

        return make_recipe(self.config, self.network, **options)


class TabDPTV13ForTabClassification(TabDPTV13Backbone):
    task = "classification"


class TabDPTV13ForTabRegression(TabDPTV13Backbone):
    task = "regression"

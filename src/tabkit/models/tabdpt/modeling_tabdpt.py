"""Native TabDPT v1.1 network and checkpoint-backed prediction heads.

The network and table recipe are vendored from tabdpt==1.1.14 (Apache-2.0).
See the shared NOTICE for the source and local changes.
"""

from .._tabdpt_shared.checkpoint import read_checkpoint
from .._tabdpt_shared.modeling import TabDPTFamilyBackbone
from .._tabdpt_shared.utils import pad_x
from .configuration_tabdpt import NETWORK_DEFAULTS, TabDPTConfig

FILENAME = "tabdpt1_1.safetensors"


class TabDPTBackbone(TabDPTFamilyBackbone):
    config_class = TabDPTConfig
    supports_distribution = False

    @staticmethod
    def read_checkpoint(path):
        return read_checkpoint(path, FILENAME, NETWORK_DEFAULTS)

    @staticmethod
    def build_network(config):
        from .network import TabDPTModel

        values = config.network or {}
        cfg = values.get("cfg", NETWORK_DEFAULTS)
        model, training = cfg["model"], cfg["training"]
        return TabDPTModel(
            dropout=training["dropout"],
            n_out=model["max_num_classes"],
            nhead=model["nhead"],
            nhid=model["emsize"] * model["nhid_factor"],
            ninp=model["emsize"],
            nlayers=model["nlayers"],
            num_features=model["max_num_features"],
            use_flash=False,
            clip_sigma=config.clip_sigma,
        )

    def forward(self, x, y_context, *, store=None, kv=None):
        task = "cls" if self.config.task == "classification" else "reg"
        x = pad_x(x, self.network.num_features)
        values = None if y_context is None else y_context.to(x).reshape(*y_context.shape[:2], 1)
        return self.network(x, values, task=task, store=store, kv=kv).transpose(0, 1)

    def table_backend(self, **options):
        from .recipe import Classifier, Regressor

        cls = Classifier if self.config.task == "classification" else Regressor
        return cls(self.config, self.network, **options)


class TabDPTForTabClassification(TabDPTBackbone):
    task = "classification"


class TabDPTForTabRegression(TabDPTBackbone):
    task = "regression"
    regression_output = "mean"

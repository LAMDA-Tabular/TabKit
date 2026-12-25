"""Multitask backbone and supervised task heads for TabSil 1.5."""

import json
from contextlib import nullcontext
from pathlib import Path

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from ...modeling_outputs import FeatureSite
from ...context import PreparedContext
from ...modeling_utils import SupportSetPredictionMixin, TabModel
from ...nn._backends import configure_operators
from ...nn.attention import ICLRowAttention
from .._table_views import with_table_views
from .configuration_tabsil_1_5 import NetworkConfig, TabSil15Config
from .network import TabSilNetwork
from .processing_tabsil_1_5 import TabSilTable


class TabSil15Backbone(SupportSetPredictionMixin, TabModel):
    component_paths = {
        "feature_encoder": "network.cell_encoder",
        "column_encoder": "network.column_blocks",
        "row_encoder": "network.row_blocks",
        "head": "network.heads",
    }
    tensor_query_requires = {}
    supports_input_grad = True
    feature_embedding_site = FeatureSite("network.cell_encoder")

    row_embedding_site = ("network.icl_norm", None)
    icl_layer_path = "network.icl_layers"
    attention_readouts = {"last_icl": icl_layer_path + ".-1.attention"}
    explicit_query_layers = True
    config_class = TabSil15Config
    supports_distribution = True
    supports_member_cache = True

    def __init__(self, config):
        super().__init__(config)
        self.network = TabSilNetwork(NetworkConfig(**config.network))
        configure_operators(self.network, config)
        self.attention = ICLRowAttention.from_config(config, native="sdpa")
        self.register_buffer("borders", torch.linspace(-5, 5, 5001))

    @property
    def device(self):
        return self.borders.device

    @classmethod
    def from_native_checkpoint(cls, path, **options):
        from safetensors.torch import load_file

        path = Path(path)
        if path.is_dir():
            path = path / "model.safetensors"
        record = json.loads(path.with_name("config.json").read_text())
        if (
            record.get("model_type") != "column_row_transformer"
            or record.get("task") != "multitask"
        ):
            raise ValueError("Expected a TabSil multitask checkpoint")
        recipe = record.get("inference", {})
        if (
            tuple(recipe.get("member_kinds", cls.config_class.member_kinds))
            != cls.config_class.member_kinds
        ):
            raise ValueError("TabSil release and checkpoint recipe do not match")
        task = options.pop("task", getattr(cls, "task", "classification"))
        config = cls.config_class(task=task, network=record["model"], **options)
        state = load_file(str(path))
        borders = state.pop("borders")
        model = cls._from_network_state(config, state, assign=True)
        if borders.shape != model.borders.shape or not (borders.diff() > 0).all():
            raise ValueError("Invalid TabSil regression borders")
        model.borders = borders
        return model

    def forward(self, x, y_context=None, *, n_classes=None, cache=None, store=False):
        """Use joint rows for ordinary episodes, or replay a refit cache on test rows."""
        if cache is None:
            n_train = y_context.size(1)
            if self.config.task == "classification" and n_classes is None:
                n_classes = int(y_context.max()) + 1
        else:
            n_train = cache["stats"]["sorted"].size(-1)
        # Follow the release kernel selection for small attention matrices.
        kernels = nullcontext()
        if x.is_cuda and x.size(0) * x.size(1) * n_train < 1 << 31:
            kernels = sdpa_kernel(
                [
                    SDPBackend.FLASH_ATTENTION,
                    SDPBackend.EFFICIENT_ATTENTION,
                    SDPBackend.MATH,
                ]
            )
        with kernels:
            return self.network(
                x.float(),
                y_context,
                self.config.task,
                self.attention,
                n_classes=n_classes,
                cache=cache,
                store=store,
            )

    def encode_support(self, support, labels, *, n_classes=None):
        return self(support, labels, n_classes=n_classes, store=True)

    def decode_query(self, query, state):
        return self(query, cache=state)

    def _prepare(self, x, y, categorical_columns, cache, stream_from_cpu):
        with torch.no_grad():
            table = TabSilTable(self, x, y, categorical_columns, cache, stream_from_cpu)
        return PreparedContext(
            table, kind="kv" if cache else "support", rows=len(x), owner=self
        )

    @with_table_views
    def prepare_context(self, x, y, *, categorical_columns=None, stream_from_cpu=False):
        return self._prepare(x, y, categorical_columns, True, stream_from_cpu)

    @with_table_views
    def prepare_support(self, x, y, *, categorical_columns=None):
        return self._prepare(x, y, categorical_columns, False, False)


class TabSil15ForTabClassification(TabSil15Backbone):
    attention_readouts = {**TabSil15Backbone.attention_readouts, "decoder": "network.heads.classification"}
    task = "classification"
    classification_output = "logits"


class TabSil15ForTabRegression(TabSil15Backbone):
    task = "regression"
    regression_output = "quantiles"

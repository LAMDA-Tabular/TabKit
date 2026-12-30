"""TabH2O unified task heads based on the Apache-2.0 h2ofm 0.43.1 release."""

import json
from dataclasses import asdict

import numpy as np
import torch
from safetensors.torch import load_file
from torch import nn

from ...context import PreparedContext, icl_cache_content
from ...modeling_outputs import FeatureSite
from ...nn.attention import ICLRowAttention
from .._released_table import ReleasedTabBackbone
from .checkpoint import resolve_checkpoint
from .layers.config import TabH2OConfig as NetworkConfig
from .layers.model import TabH2OModel as Network, TabH2OReplay
from .configuration_tabh2o import V11_ARCHITECTURE, TabH2OConfig


class TabH2OBackbone(ReleasedTabBackbone):
    component_paths = {
        "column_encoder": "network.col_embedder",
        "row_encoder": "network.row_interactor",
        "icl_predictor": "network.icl_predictor",
        "head": {
            "classification": "network.icl_predictor.cls_decoder",
            "regression": "network.icl_predictor.reg_decoder",
        },
    }
    feature_embedding_site = FeatureSite("network", columns_first=True, explicit=True)
    icl_layer_path = "network.icl_predictor.tf_icl.blocks"
    attention_readouts = {"last_icl": icl_layer_path + ".-1.attn"}
    row_embedding_site = ("network.icl_predictor.ln", None)

    config_class = TabH2OConfig
    supports_member_cache = True
    supports_member_scores = True
    tensor_query_requires = {"preprocessing": {"backend": "torch"}}
    supports_tab_tensor = True

    @staticmethod
    def read_checkpoint(path):
        config, weights = resolve_checkpoint(path)
        architecture = NetworkConfig.from_dict(
            json.loads(config.read_text(encoding="utf-8"))
        )
        return asdict(architecture), load_file(weights)

    @staticmethod
    def build_network(config):
        network = Network(NetworkConfig(**(config.network or V11_ARCHITECTURE)))
        # The upstream inference constructor leaves these parameters uninitialized.
        # A new AutoModel created from configuration must also have finite weights.
        for name, parameter in network.named_parameters():
            name = name.rsplit(".", 1)[-1]
            if name in {"in_proj_weight", "ind_vectors", "cls_tokens"}:
                nn.init.xavier_uniform_(parameter)
            elif name in {"in_proj_bias", "x0_lambdas"}:
                nn.init.zeros_(parameter)
            elif name == "resid_lambdas":
                nn.init.ones_(parameter)
        network.icl_predictor.row_attention = ICLRowAttention.from_config(config)
        for block in network.icl_predictor.tf_icl.blocks:
            block.attn.dispatch_heads = network.icl_predictor.row_attention.dispatch
        return network

    def forward(self, x, y_context):
        # Input tensors are already encoded and standardized for the network.
        n_classes = (
            int(y_context.max().item()) + 1 if self.config.task == "classification" else None
        )
        return self.network(x, y_context, n_classes=n_classes, amp=False)

    def _cache_content(self, requested):
        return icl_cache_content(
            requested, self.network.config.icl_nhead,
            kv_format=self.network.icl_predictor.row_attention.storage,
        )

    def encode_support(self, support, labels, *, cache_content="auto"):
        mode = self._cache_content(cache_content)
        count = int(labels.max()) + 1 if self.task == "classification" else None
        if count is not None and count > self.network.config.max_classes:
            raise ValueError("Use forward_tables for hierarchical TabH2O classification")
        replay = TabH2OReplay(self.network, count, mode, amp=False)
        return mode, count, replay.encode_support(support, labels)

    def decode_query(self, query, state):
        mode, count, layers = state
        return TabH2OReplay(self.network, count, mode, amp=False).decode_query(query, layers)

    def table_backend(self, *, device=None, **options):
        from .processing_tabh2o import TabH2OTable

        options.setdefault("n_estimators", self.config.num_estimators)
        options.setdefault("random_state", self.config.seed)
        if self.task == "classification" and self.config.postprocessing is not None:
            options["softmax_temperature"] = self.config.postprocessing.temperature
        return TabH2OTable(self.network, options, recipe=self.config)

    def _common(
        self, x, y, categorical_columns, *, cache, stream_from_cpu=False, mode="kv"
    ):
        from .processing_tabh2o import TabH2OSupport

        if (
            self.task == "classification"
            and len(np.unique(y)) > self.config.max_classes
        ):
            return super().prepare_support(
                x, y, categorical_columns=categorical_columns
            )
        state = TabH2OSupport(self, x, y, categorical_columns)
        state.cache_content = mode
        if cache:
            state.build_cache(stream_from_cpu)
        kind = mode if cache else "support"
        return PreparedContext(state, kind=kind, rows=len(x), owner=self)

    def prepare_support(self, x, y, *, categorical_columns=None, **options):
        if self.config.preprocessing is not None:
            return self._common(x, y, categorical_columns, cache=False)
        return super().prepare_support(
            x, y, categorical_columns=categorical_columns, **options
        )

    @torch.no_grad()
    def prepare_context(
        self,
        x,
        y,
        *,
        categorical_columns=None,
        stream_from_cpu=False,
        recipe=None,
        cache_content="auto",
    ):
        mode = self._cache_content(cache_content)
        if recipe == "official" and self.config.preprocessing is None:
            from .._released_table import ReleasedMemberContext
            from .processing_tabh2o import CachedTabH2O

            fitted = self.prepare_support(x, y, categorical_columns=categorical_columns)
            if (
                self.task == "classification"
                and len(np.unique(y)) > self.config.max_classes
            ):
                return fitted
            model = fitted._state.model
            model.backend_.api = CachedTabH2O(
                self, model.backend_, stream_from_cpu, mode
            )
            state = ReleasedMemberContext(model)
            state.member_features = model.backend_.api.member_features
            return PreparedContext(state, kind=mode, rows=len(x), owner=self)
        return self._common(
            x,
            y,
            categorical_columns,
            cache=True,
            stream_from_cpu=stream_from_cpu,
            mode=mode,
        )


class TabH2OForTabClassification(TabH2OBackbone):
    task = "classification"
    classification_output = "logits"


class TabH2OForTabRegression(TabH2OBackbone):
    task = "regression"
    regression_output = "quantiles"

    @property
    def distribution_grid_limit(self):
        # This decoder accepts only levels inside the trained quantile grid.
        return self.network.config.num_quantiles

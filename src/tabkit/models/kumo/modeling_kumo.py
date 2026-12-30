"""Kumo-Tabular backbone and task heads for official tabular checkpoints."""

from pathlib import Path

import torch
from torch import nn

from ...context import PreparedContext, icl_cache_content
from ...modeling_outputs import FeatureSite
from ...modeling_utils import TabModel, categorical_mask_for
from ...nn import GatedRowReadout, MLPReadout
from ...nn._backends import configure_operators
from .._member_icl import MaskedSupportMixin, ProjectedCacheNetwork
from .configuration_kumo import KumoConfig, checkpoint_size
from .layers import ICLBlock, RowEmbedding
from .processing_kumo import KumoContext


class KumoNetwork(ProjectedCacheNetwork):
    row_encoder_class = RowEmbedding
    icl_predictor_class = ICLBlock
    head_class = MLPReadout

    def __init__(self, config):
        super().__init__()
        self.row_embedding = self.row_encoder_class(config)
        width = config.icl_channels
        input_width = config.cell_channels * config.num_readout_tokens
        if config.readout == "gated":
            self.row_project = GatedRowReadout(
                config.cell_channels, config.num_readout_tokens, width
            )
        elif input_width == width:
            self.row_project = nn.Identity()
        else:
            self.row_project = nn.Linear(input_width, width)
        self.icl_block = self.icl_predictor_class(config)
        self.head = self.head_class(width, 10 if config.task == "classification" else 999)

    def query_embeddings(self, x, y, categorical_mask, *, cache=None, cache_content="kv"):
        """Return the query-row states consumed by the task head."""
        rows = self.row_embedding(x, y, categorical_mask, cache=cache)
        return self.icl_block(
            x=self.row_project(rows), y=y, cache=cache, cache_content=cache_content
        )

    def forward(self, x, y_context, categorical_mask, *, cache=None, cache_content="kv"):
        hidden = self.query_embeddings(
            x, y_context, categorical_mask, cache=cache, cache_content=cache_content
        )
        return self.head(hidden)


class KumoBackbone(TabModel):
    component_paths = {
        "row_encoder": "network.row_embedding",
        "row_projection": "network.row_project",
        "icl_predictor": "network.icl_block",
        "head": "network.head",
    }
    supports_input_grad = True
    supports_missing_values = True
    config_class = KumoConfig
    network_class = KumoNetwork
    uses_categorical_mask = True

    def __init__(self, config):
        super().__init__(config)
        self.network = self.network_class(config)
        configure_operators(self.network, config)

    def forward(self, x, y_context, categorical_mask=None):
        """Return normalized query-row embeddings, shaped [..., query rows, icl_channels]."""
        return self.network.query_embeddings(
            x, y_context, categorical_mask_for(x, categorical_mask)
        )


class KumoHeadMixin(MaskedSupportMixin):
    supports_member_scores = True
    can_capture_support = True
    tensor_query_requires = {}
    row_embedding_site = ("network.head", 0)
    feature_embedding_site = FeatureSite(
        "network.row_embedding.col_blocks.-1", columns_first=True
    )
    icl_layer_path = "network.icl_block.layers"
    attention_readouts = {"last_icl": icl_layer_path + ".-1.attn.sdpa"}
    explicit_query_layers = True
    classification_output = "logits"
    class_capacity = 10
    regression_output = "quantiles"
    supports_member_cache = True

    def forward(self, x, y_context, categorical_mask=None):
        """Return differentiable single-member scores on already processed tensors."""
        return self.network(x, y_context, categorical_mask_for(x, categorical_mask))

    @staticmethod
    def _network_state(raw):
        # Released checkpoints place the decoder inside the ICL stack.
        return {
            k.removeprefix("icl_block.") if k.startswith("icl_block.head.") else k: v
            for k, v in raw.items()
        }

    def _cache_content(self, requested):
        return icl_cache_content(
            requested, self.config.num_icl_heads, self.config.preset.query_kv_heads,
            kv_format=self.network.icl_block.kv_cache_format,
        )

    @torch.no_grad()
    def prepare_context(
        self,
        x_context,
        y_context,
        *,
        categorical_columns=None,
        stream_from_cpu=False,
        cache_content="auto",
    ):
        state = KumoContext.create(
            self,
            x_context,
            y_context,
            categorical_columns,
            stream_from_cpu=stream_from_cpu,
        )
        state.cache_content = self._cache_content(cache_content)
        state.fit()
        return PreparedContext(
            state, kind=state.cache_content, rows=len(x_context), owner=self
        )

    @torch.no_grad()
    def predict(self, task, **options_out):
        state = KumoContext.create(
            self, task.x_context, task.y_context, task.categorical_columns
        )
        return state.predict_once(task.x_query, **options_out)


class _KumoHead(KumoHeadMixin, KumoBackbone):
    @classmethod
    def from_native_checkpoint(cls, path, *, size=None, **options):
        """Infer the released size and let KumoConfig resolve all inference defaults."""
        raw = torch.load(Path(path), map_location="cpu", weights_only=True)
        detected = checkpoint_size(raw)
        if size is not None and size != detected:
            raise ValueError(
                f"Requested Kumo size {size!r}, but the checkpoint contains {detected!r} weights"
            )
        config = cls.config_class(size=detected, task=cls.task, **options)
        return cls._from_network_state(config, cls._network_state(raw), assign=True)


class KumoForTabClassification(_KumoHead):
    task = "classification"


class KumoForTabRegression(_KumoHead):
    supports_distribution = True
    task = "regression"

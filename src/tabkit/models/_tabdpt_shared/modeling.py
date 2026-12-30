"""Common table preparation and cached inference for TabDPT generations."""

import numpy as np
import torch

from ...context import PreparedContext
from ...nn.attention import ICLRowAttention
from ...task import TabSchema
from .._released_table import ReleasedTabBackbone
from .context import TabDPTContext
from .utils import pad_x


class TabDPTFamilyBackbone(ReleasedTabBackbone):
    component_paths = {
        "row_encoder": "network.encoder",
        "head": "network.head",
    }
    supports_member_scores = True
    tensor_query_requires = {"preprocessing": {"backend": "torch"}}
    classification_output = "logits"
    regression_output = "bucket_logits"

    def output_borders(self, device):
        net = self.network
        return torch.linspace(
            net.regression_bin_min,
            net.regression_bin_max,
            net.regression_bin_count + 1,
            device=device,
        )

    row_embedding_site = ("network.head", 0)
    row_embeddings_batch_first = False
    icl_layer_path = "network.transformer_encoder"
    attention_readouts = {"last_icl": icl_layer_path + ".-1"}
    explicit_query_layers = True
    supports_member_cache = True
    supports_tab_tensor = True
    context_kind = "kv"

    @property
    def icl_prefix_tokens(self):
        return getattr(self.network, "n_thinking_rows", 0)

    def encode_support(self, support, labels):
        state = {}
        self(support, labels.to(support), store=state)
        return state

    def decode_query(self, query, state):
        return self(query, None, kv=state)

    def __init__(self, config):
        super().__init__(config)
        attention = ICLRowAttention.from_config(config, native="sdpa")
        for layer in self.network.transformer_encoder:
            layer.row_attention = attention

    def _common(self, x, y, categorical_columns, *, cache, stream_from_cpu=False):
        # The released recipe owns width reduction, large-class coding and retrieval.
        # Keep that fitted support when the current table requires one of those routes.
        _, frame = TabSchema.fit(x, categorical_columns, preserve_tensor=True)
        limit = self.config.context_size
        if (
            frame.shape[1] > self.network.num_features
            or (limit and len(frame) > limit)
            or (
                self.task == "classification" and len(np.unique(y)) > self.network.n_out
            )
        ):
            return super().prepare_support(
                x, y, categorical_columns=categorical_columns, temperature=1.0
            )
        state = TabDPTContext(self, x, y, categorical_columns)
        kind = state.build_cache(stream_from_cpu) if cache else "support"
        return PreparedContext(state, kind=kind, rows=len(frame), owner=self)

    @torch.no_grad()
    def prepare_context(
        self, x, y, *, categorical_columns=None, stream_from_cpu=False, **options
    ):
        if options.get("recipe") == "official" and self.config.preprocessing is None:
            from .ensemble import TabDPTReleaseCache

            fitted = self.prepare_support(
                x, y, categorical_columns=categorical_columns, **options
            )
            limit = options.get("context_size")
            retrieval = options.get("context_reduction", "retrieval") == "retrieval"
            if (limit and len(x) > limit and retrieval) or (
                self.task == "classification" and len(np.unique(y)) > self.network.n_out
            ):
                return fitted
            sample = x.iloc[:1] if hasattr(x, "iloc") else x[:1]
            state = TabDPTReleaseCache(fitted._state.model, sample, stream_from_cpu)
            return PreparedContext(state, kind="kv", rows=len(x), owner=self)
        return self._common(
            x, y, categorical_columns, cache=True, stream_from_cpu=stream_from_cpu
        )

    def prepare_support(self, x, y, *, categorical_columns=None, **options):
        if self.config.preprocessing is not None:
            return self._common(x, y, categorical_columns, cache=False)
        if self.task == "classification" and self.config.postprocessing is not None:
            options["temperature"] = self.config.postprocessing.temperature
        return super().prepare_support(
            x, y, categorical_columns=categorical_columns, **options
        )


class StackedTabDPTBackbone(TabDPTFamilyBackbone):
    """Turbo and 1.3 project both tasks at once in row-first order."""

    def forward(self, x, y_context, *, store=None, kv=None):
        is_cls = self.config.task == "classification"
        x = pad_x(x, self.network.num_features)
        scores = self.network(x, y_context, is_cls=is_cls, store=store, kv=kv).transpose(0, 1)
        split = self.network.n_out
        return scores[..., :split] if is_cls else scores[..., split:]

"""Native checkpoint loading and fitted context handling for TabICL generations."""

from dataclasses import replace

import torch

from ...modeling_outputs import FeatureSite
from ...context import PreparedContext, icl_cache_mode
from ...modeling_utils import SupportSetPredictionMixin, TabModel
from ...nn.attention import configure_attention_layer, group_setting
from ...nn._backends import configure_operators
from ...stage_batching import EncoderStages
from .network import TabICLNetwork
from .processing import TabICLContext


class TabICLFamilyBackbone(TabModel):
    """Each generation supplies its checkpoint configuration and shared network options."""

    network_class = TabICLNetwork
    supports_input_grad = True
    default_cache_mode = None
    icl_layer_path = "network.icl_predictor.tf_icl.blocks"
    attention_readouts = {"last_icl": icl_layer_path + ".-1.attn"}

    def __init__(self, config):
        super().__init__(config)
        self.network = self.network_class(config.network_config())
        configure_operators(self.network, config)
        self._configure_layers(*self.network.attention_blocks())

    def _configure_layers(self, column_blocks, row_blocks, icl_blocks):
        for block in column_blocks:
            configure_attention_layer(block.multihead_attn1.attn, self.config, "row_embedding", "columns.rows")
            configure_attention_layer(
                block.multihead_attn2.attn, self.config, "row_embedding", "columns.inducing_points"
            )
        for block in row_blocks:
            configure_attention_layer(block.attn, self.config, "row_embedding", "rows.features")
        for block in icl_blocks:
            configure_attention_layer(block.attn, self.config)
        self.configure_forward_numerics(self.config.forward_numerics)

    def configure_forward_numerics(self, mode):
        """Select the row RoPE and attention projections on this head's module tree."""
        if mode != self.config.forward_numerics:
            self.config = replace(self.config, forward_numerics=mode)
        for module in self.network.modules():
            if hasattr(module, "sdm_numerics"):
                module.sdm_numerics = mode == "sdm"

    @classmethod
    def from_native_checkpoint(cls, path, **options):
        raw = torch.load(path, map_location="cpu", weights_only=True)
        architecture = raw["config"]
        task = "classification" if architecture["max_classes"] else "regression"
        for name in ("fp8_query_scaling", "fp8_min_context", "kv_cache_dtype"):
            if options.get(name) is None:
                options.pop(name, None)
        options.setdefault("task", getattr(cls, "task", task))
        config = cls.config_class(architecture=architecture, **options)
        return cls._from_network_state(config, raw["state_dict"])

    def forward(self, x, y):
        """Return the query-row representations that feed the native ICL decoder."""
        cfg = EncoderStages.for_table(x.device, (y.size(-1), x.size(-1)))
        return self.network.query_embeddings(x, y, cfg)


class TabICLTaskHeadMixin(SupportSetPredictionMixin):
    tensor_query_requires = {}
    row_embedding_site = ("network.icl_predictor.decoder", 0)
    feature_embedding_site = FeatureSite("network.col_embedder", prefix_tokens=True)
    classification_output = "logits"
    class_capacity = 10
    regression_output = "quantiles"
    supports_member_cache = True
    context_class = TabICLContext

    def forward(self, x, y):
        if self.training:
            return self.network(x, y)
        return self.network(
            x, y, inference_config=EncoderStages.for_table(x.device, (y.size(-1), x.size(-1)))
        )

    def prepare_context(
        self,
        x_context,
        y_context,
        *,
        categorical_columns=None,
        stream_from_cpu=False,
        cache=True,
        cache_mode=None,
        **stage_options,
    ):
        if self.default_cache_mode is not None and cache:
            if isinstance(cache, str):
                raise ValueError("Select the ICL cache representation with cache_mode.")
            if cache_mode is None:
                cache_mode = self.default_cache_mode
        if cache and cache_mode is not None:
            cache = icl_cache_mode(
                cache_mode,
                self.config.network_config().icl_nhead,
                kv_dtype=group_setting(self.config.kv_cache_dtype, "icl"),
            )
            if cache == "repr":
                cache = "layer_repr"
        state = self.context_class.create(
            self,
            x_context,
            y_context,
            categorical_columns,
            cache=cache,
            stream_from_cpu=stream_from_cpu,
            **stage_options,
        )
        return PreparedContext(state, kind=state.kind, rows=len(x_context), owner=self)

    def prepare_support(
        self, x_context, y_context, *, categorical_columns=None, **stage_options
    ):
        """Fit the uncached validation fold's recipe once, before any timed queries."""
        return self.prepare_context(
            x_context,
            y_context,
            categorical_columns=categorical_columns,
            cache=False,
            **stage_options,
        )

    def prepare_exclusive_support(self, x_context, y_context, **options):
        """Use the network of a fold-owned head with exactly one fitted support."""
        return self.prepare_support(
            x_context, y_context, exclusive_network=True, **options
        )

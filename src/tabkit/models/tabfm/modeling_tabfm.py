"""TabFM PyTorch backbone, task heads and Google checkpoint loading."""

import torch
from safetensors.torch import load_file

from ...context import PreparedContext, icl_cache_content
from ...modeling_outputs import FeatureSite
from ...modeling_utils import TabModel, categorical_mask_for
from ...nn._backends import configure_operators
from .._member_icl import MaskedSupportMixin, ProjectedCacheNetwork
from .checkpoint import remap_ckpt
from .configuration_tabfm import TabFMConfig
from .layers import (
    Attention,
    Block,
    ICLBlock,
    InterleavedRotary,
    RowEmbedding,
    TabFMNorm,
)
from .processing_tabfm import TabFMContext


class TabFMNetwork(ProjectedCacheNetwork):
    def __init__(self, config):
        super().__init__()
        self.google_forward = config.forward_numerics == "google"
        self.row_embedding = RowEmbedding(config)
        self.icl_block = ICLBlock(config)

    def query_embeddings(self, x, y, categorical, *, cache=None):
        if self.google_forward:
            from .official_forward import release_embeddings

            return release_embeddings(self, x, y, categorical)[:, y.size(1) :]
        rows = self.row_embedding(x, y, categorical, cache)
        return self.icl_block(rows, y, cache)

    def encode_support(self, support, labels, mask, *, cache_content):
        if not self.google_forward:
            return super().encode_support(support, labels, mask, cache_content=cache_content)
        from .official_forward import release_embeddings

        state = {}
        release_embeddings(self, support, labels, mask, store=state, cache_content=cache_content)
        return state

    def decode_query(self, query, state, mask, *, cache_content):
        if not self.google_forward:
            return super().decode_query(query, state, mask, cache_content=cache_content)
        from .official_forward import release_embeddings

        hidden = release_embeddings(self, query, None, mask, cache=state, cache_content=cache_content)
        return self.icl_block.head(hidden)

    def forward(self, x, y_context, categorical_mask, *, cache=None, cache_content="kv"):
        if self.google_forward:
            from .official_forward import release_embeddings

            # The published head projects the full sequence before selecting query rows.
            return self.icl_block.head(release_embeddings(self, x, y_context, categorical_mask))[
                :, y_context.size(1) :
            ]
        hidden = self.query_embeddings(x, y_context, categorical_mask, cache=cache)
        return self.icl_block.head(hidden)


class TabFMBackbone(TabModel):
    component_paths = {
        "row_encoder": "network.row_embedding",
        "icl_predictor": "network.icl_block",
        "head": "network.icl_block.head",
    }
    supports_input_grad = True
    config_class = TabFMConfig
    uses_categorical_mask = True

    def __init__(self, config):
        super().__init__(config)
        self.network = TabFMNetwork(config)
        configure_operators(self.network, config)
        if config.forward_numerics == "google":
            for module in self.network.modules():
                if isinstance(module, (Attention, Block, InterleavedRotary, TabFMNorm)):
                    module.release_numerics = True
            self.network.to(torch.bfloat16)

    def forward(self, x, y_context, categorical_mask=None):
        """Encode the query rows of an already processed context/query table."""
        return self.network.query_embeddings(x, y_context, categorical_mask_for(x, categorical_mask))


class _TabFMHead(MaskedSupportMixin, TabFMBackbone):
    supports_member_scores = True
    tensor_query_requires = {"forward_numerics": "sdm"}
    feature_embedding_site = FeatureSite("network.row_embedding", explicit=True)
    icl_layer_path = "network.icl_block.layers"
    attention_readouts = {"last_icl": icl_layer_path + ".-1.attn"}

    row_embedding_site = ("network.icl_block.head", 0)
    classification_output = "logits"
    regression_output = "mean"
    supports_member_cache = True

    def forward(self, x, y_context, categorical_mask=None):
        return self.network(x, y_context, categorical_mask_for(x, categorical_mask))

    @classmethod
    def from_native_checkpoint(cls, path, **options):
        raw = load_file(str(path), device="cpu")
        if ("icl_predictor.y_encoder.projection.weight" in raw) != (
            cls.task == "classification"
        ):
            raise ValueError(
                f"TabFM checkpoint does not match the requested {cls.task} task"
            )
        # Both published versions use this tensor: [readout tokens, cell width].
        tokens, channels = raw["cls_tokens"].shape
        options.setdefault("channels", channels)
        options.setdefault("num_readout_tokens", tokens)
        config = cls.config_class(task=cls.task, **options)
        if config.forward_numerics == "google":
            # Match the released BF16 weights before folding the one-hot label projection.
            raw = {key: value.to(torch.bfloat16) for key, value in raw.items()}
        weights = remap_ckpt(raw, is_classifier=cls.task == "classification")
        return cls._from_network_state(config, weights, assign=True)

    @torch.no_grad()
    def prepare_support(self, x, y, *, categorical_columns=None, recipe=None):
        from .._numerical_support import prepare_family_support
        from .official import GoogleTabFMSupport
        from .processing_tabfm import TabFMRawSupport

        google = self.config.forward_numerics == "google"
        if recipe not in (None, "official" if google else "common"):
            raise ValueError("TabFM official needs Google forward numerics")
        if google:
            return prepare_family_support(
                self, x, y, categorical_columns, GoogleTabFMSupport
            )
        return PreparedContext(
            TabFMRawSupport(self, x, y, categorical_columns),
            kind="support",
            rows=len(x),
            owner=self,
        )

    def _cache_content(self, requested):
        if self.network.google_forward:
            return icl_cache_content(
                requested, self.config.num_icl_heads, kv_format=self.network.icl_block.kv_cache_format
            )
        if requested not in ("kv", "auto"):
            raise ValueError("TabFM layer representations require Google forward numerics")
        return "kv"

    @torch.no_grad()
    def prepare_context(
        self,
        x_context,
        y_context,
        *,
        categorical_columns=None,
        stream_from_cpu=False,
        recipe=None,
        cache_content=None,
    ):
        mode = self._cache_content(cache_content or "auto")
        if self.config.forward_numerics == "google":
            from .official import GoogleTabFMSupport

            fitted = self.prepare_support(
                x_context,
                y_context,
                categorical_columns=categorical_columns,
                recipe=recipe,
            )
            if isinstance(fitted._state, GoogleTabFMSupport):
                fitted._state.build_cache(stream_from_cpu, mode)
                fitted.kind = mode
            return fitted
        state = TabFMContext.create(
            self,
            x_context,
            y_context,
            categorical_columns,
            stream_from_cpu=stream_from_cpu,
        )
        state.fit()
        return PreparedContext(state, kind="kv", rows=len(x_context), owner=self)

    @torch.no_grad()
    def predict(self, task):
        if self.config.forward_numerics == "google":
            with self.prepare_support(
                task.x_context,
                task.y_context,
                categorical_columns=task.categorical_columns,
            ) as support:
                return support.predict(task.x_query)
        state = TabFMContext.create(
            self, task.x_context, task.y_context, task.categorical_columns
        )
        return state.predict_once(task.x_query)


class TabFMForTabClassification(_TabFMHead):
    task = "classification"


class TabFMForTabRegression(_TabFMHead):
    task = "regression"

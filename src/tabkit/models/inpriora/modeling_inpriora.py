# Adapted from Inpriora (dde547d), Copyright 2026 Ant Group. See NOTICE.
# Exposes row representations and takes explicit per-table caches.
"""Inpriora row encoding, refinement, ICL task heads and cached inference."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional, Union

import torch
from safetensors.torch import load_file
from torch import Tensor, nn

from ...context import PreparedContext, icl_cache_mode
from ...modeling_outputs import FeatureSite
from ...modeling_utils import SupportSetPredictionMixin, TabModel
from ...nn.attention import configure_attention_layer, group_setting
from ...nn.embeddings import InputDtypeLinear
from ...nn.readout import hierarchical_probabilities
from ...nn._backends import configure_operators
from .configuration_inpriora import InprioraArchitecture, InprioraConfig
from .layers.cache import ContextCache
from .layers.distribution import BucketDistribution, spline_borders
from .layers.scaling import BoundedQueryScaling
from .layers.stages import ColumnStage, ICLStage, RefinementStage, RowStage

_HIERARCHICAL_NODE_TEMPERATURE = 0.9


class InprioraNetwork(nn.Module):
    """Tabular foundation model for in-context classification and regression."""

    def __init__(self, config: Union[InprioraArchitecture, Dict]) -> None:
        super().__init__()
        if isinstance(config, dict):
            config = InprioraArchitecture.from_dict(config)
        config.validate()
        self.config = config
        self.model_type = config.model_type

        self.column_stage = ColumnStage(
            embed_dim=config.embed_dim,
            num_layers=config.column_blocks,
            heads=config.column_heads,
            hidden_width=config.hidden_width,
            num_inducing=config.column_inducing_points,
            max_classes=int(config.native_classes or 0),
            regression_method=None if config.is_classifier else "bar_dist",
            rank_encoding=config.rank_channel,
        )
        self.row_mixer = RowStage(
            embed_dim=config.embed_dim,
            num_layers=config.row_blocks,
            heads=config.row_heads,
            hidden_width=config.hidden_width,
            num_cls=config.row_cls_tokens,
            readout=False,
        )
        self.refinement_stage = RefinementStage(
            embed_dim=config.embed_dim,
            num_layers=config.column_blocks,
            heads=config.column_heads,
            hidden_width=config.hidden_width,
            num_inducing=config.column_inducing_points,
        )
        self.refinement_readout = RowStage(
            embed_dim=config.embed_dim,
            num_layers=config.row_blocks,
            heads=config.row_heads,
            hidden_width=config.hidden_width,
            num_cls=config.row_cls_tokens,
            readout=True,
        )

        out_dim = (
            int(config.native_classes)
            if config.is_classifier
            else int(config.regression_buckets)
        )
        self.icl_stage = ICLStage(
            model_type=config.model_type,
            out_dim=out_dim,
            width=config.icl_dim,
            num_layers=config.icl_blocks,
            heads=config.icl_heads,
            hidden_width=config.icl_feedforward,
            max_classes=int(config.native_classes or 0),
        )
        self.fusion_gate = InputDtypeLinear(2 * config.embed_dim, config.embed_dim)
        nn.init.zeros_(self.fusion_gate.weight)
        nn.init.zeros_(self.fusion_gate.bias)

        if config.is_classifier:
            self.bucket_distribution = None
        else:
            self.bucket_distribution = BucketDistribution(
                spline_borders(int(config.regression_buckets))
            )

        for module in list(self.column_stage.modules()) + list(
            self.refinement_stage.modules()
        ):
            if isinstance(module, BoundedQueryScaling):
                module.configure_gain(
                    config.column_gain_limit,
                    config.gain_reference_log_n,
                )
        for module in self.icl_stage.modules():
            if isinstance(module, BoundedQueryScaling):
                module.configure_gain(
                    config.icl_gain_limit,
                    config.gain_reference_log_n,
                )

    def _fuse(self, base: Tensor, refined_features: Tensor) -> Tensor:
        refined = self.refinement_readout.readout(refined_features).unflatten(
            -1,
            (self.config.row_cls_tokens, self.config.embed_dim),
        )
        delta = refined - base
        gate = torch.tanh(self.fusion_gate(torch.cat((base, delta), dim=-1)))
        return (refined - gate * delta).flatten(-2)

    def build_cache(
        self,
        X: Tensor,
        y: Tensor,
        mode: str = "kv",
        ranks: Optional[Tensor] = None,
    ) -> ContextCache:
        """Encode a labeled Context table into reusable cache."""
        if mode not in ("kv", "repr", "row_representation"):
            raise ValueError(f"Unsupported cache mode {mode!r}")
        context_size = y.shape[1]
        features, column_cache, frequencies = self.column_stage.encode_context(X, y, ranks)
        if column_cache is None:
            raise ValueError(
                "Caching is unavailable for datasets that require mixed-radix labels."
            )

        base, row_features = self.row_mixer.mix(features)
        refined, refiner_cache = self.refinement_stage.encode_context(row_features)
        representations = self._fuse(base, refined)
        n_classes = (
            int(torch.unique(y[0]).numel()) if self.model_type == "classifier" else 0
        )
        if mode == "kv":
            _, icl_cache = self.icl_stage.encode_context(representations, y)
            context_rows = None
        else:
            context_rows = self.icl_stage.prepare_context_rows(representations, y)
            icl_cache = None
            if mode == "repr":
                icl_cache = self.icl_stage.stack.layer_inputs(context_rows)
                context_rows = None

        return ContextCache(
            column=column_cache,
            refiner=refiner_cache,
            frequencies=frequencies,
            context_size=context_size,
            n_classes=n_classes,
            mode=mode,
            icl=icl_cache,
            context_rows=context_rows,
            context_shape=tuple(X.shape),
        )

    def _query_representations(
        self,
        X: Tensor,
        cache: ContextCache,
        ranks: Optional[Tensor],
    ) -> Tensor:
        features = self.column_stage.decode_query(
            X,
            cache.frequencies,
            cache.column,
            ranks,
        )
        base, row_features = self.row_mixer.mix(features)
        refined_features = self.refinement_stage.decode_query(
            row_features,
            cache.refiner,
        )
        return self._fuse(base, refined_features)

    def predict_query(
        self,
        X: Tensor,
        cache: ContextCache,
        ranks: Optional[Tensor] = None,
    ) -> Tensor:
        """Predict query rows from stored Context cache."""
        if cache is None or cache.is_empty():
            raise RuntimeError("No valid Context cache is available.")
        representations = self._query_representations(X, cache, ranks)

        if cache.icl is not None:
            return self.icl_stage.decode_query(
                representations,
                cache.icl,
                cache.n_classes,
            )

        full = torch.cat(
            (cache.context_rows.to(representations.device), representations),
            dim=1,
        )
        return self.icl_stage.predict_from_context_rows(
            full,
            cache.context_size,
            cache.n_classes,
        )

    def row_representations(self, X, y_train, ranks=None):
        """Encode the feature and refinement streams into one vector per row."""
        context_size = y_train.shape[1]
        features = self.column_stage(X, y_train, ranks)
        base, row_features = self.row_mixer.mix(features)
        refined_features = self.refinement_stage(row_features, context_size)
        return self._fuse(base, refined_features)

    def query_embeddings(self, x, y, ranks=None):
        """Final query embeddings before the node's classification or regression head."""
        if self.config.is_classifier and y.max() >= self.config.native_classes:
            raise ValueError(
                "Hierarchical classification has one embedding per tree node; use the classification head"
            )
        rows = self.row_representations(x, y, ranks)
        return self.icl_stage.query_hidden(rows, y)

    def forward(
        self,
        X: Tensor,
        y_train: Tensor,
        ranks: Optional[Tensor] = None,
        temperature: float = 1.0,
        n_classes: Optional[int] = None,
    ) -> Tensor:
        """Return logits for a batch of tables."""
        representations = self.row_representations(X, y_train, ranks)

        if self.model_type == "regressor":
            return self.icl_stage.predict_standard(representations, y_train)

        n_classes = int(
            n_classes if n_classes is not None else torch.unique(y_train[0]).numel()
        )
        if n_classes <= self.config.native_classes:
            return self.icl_stage.predict_standard(
                representations,
                y_train,
                n_classes=n_classes,
            )

        def predict_node(rows, labels, width):
            return self.icl_stage.predict_standard(
                rows,
                labels,
                return_probs=True,
                temperature=_HIERARCHICAL_NODE_TEMPERATURE,
                n_classes=width,
            )

        probabilities = torch.stack(
            [
                hierarchical_probabilities(
                    table,
                    labels,
                    num_classes=n_classes,
                    max_classes=self.config.native_classes,
                    predict=predict_node,
                )
                for table, labels in zip(representations, y_train, strict=True)
            ]
        )
        return temperature * torch.log(probabilities + 1e-6)


class InprioraBackbone(TabModel):
    component_paths = {
        "column_encoder": "network.column_stage",
        "row_encoder": "network.row_mixer",
        "icl_predictor": "network.icl_stage",
        "head": "network.icl_stage.head",
    }
    supports_input_grad = True
    config_class = InprioraConfig

    def __init__(self, config):
        super().__init__(config)
        self.network = InprioraNetwork(config.architecture)
        configure_operators(self.network, config)
        for layer in self.network.icl_stage.stack.layers:
            configure_attention_layer(layer, config)

    @classmethod
    def from_native_checkpoint(cls, path, **options):
        path = Path(path)
        if path.is_dir():
            path = path / "model.safetensors"
        architecture = json.loads(path.with_name("config.json").read_text())
        task = {"classifier": "classification", "regressor": "regression"}[
            architecture["model_type"]
        ]
        config = cls.config_class(task=task, architecture=architecture, **options)
        with torch.random.fork_rng(devices=[]):
            return cls._from_network_state(config, load_file(str(path)))

    def forward(self, x, y, ranks=None):
        return self.network.query_embeddings(x, y.float(), ranks)


class _InprioraHead(SupportSetPredictionMixin, InprioraBackbone):
    tensor_query_requires = {}
    row_embedding_site = ("network.icl_stage.head", 0)
    feature_embedding_site = FeatureSite("network.column_stage", grouped=True)
    icl_layer_path = "network.icl_stage.stack.layers"
    attention_readouts = {"last_icl": icl_layer_path + ".-1"}
    explicit_query_layers = True
    classification_output = "logits"
    class_capacity = 10
    regression_output = "bucket_logits"
    supports_member_cache = True

    def output_borders(self, device):
        return self.network.bucket_distribution.borders

    def forward(self, x, y, ranks=None):
        return self.network(x, y.float(), ranks=ranks)

    def _cache_mode(self, requested):
        return icl_cache_mode(
            requested, self.network.icl_stage.stack.layers[0].heads,
            kv_dtype=group_setting(self.config.kv_cache_dtype, "icl"),
        )

    def encode_support(self, support, labels, *, ranks=None, cache_mode="auto"):
        """Cache an encoded episode, optionally with precomputed column ranks."""
        # The table runner may fall back to replaying the ICL stack under memory pressure.
        mode = cache_mode if cache_mode == "row_representation" else self._cache_mode(cache_mode)
        return self.network.build_cache(support, labels.float(), mode, ranks)

    def decode_query(self, query, state, *, ranks=None):
        return self.network.predict_query(query, state, ranks)

    def prepare_context(
        self,
        x_context,
        y_context,
        *,
        categorical_columns=None,
        stream_from_cpu=False,
        cache=True,
        cache_mode="auto",
        **options,
    ):
        from .processing_inpriora import InprioraContext

        if cache:
            if isinstance(cache, str):
                if cache_mode != "auto":
                    raise ValueError("Specify only one Inpriora cache mode")
                cache_mode = cache
            cache = self._cache_mode(cache_mode)
        state = InprioraContext(
            self,
            x_context,
            y_context,
            categorical_columns,
            cache=cache,
            stream_from_cpu=stream_from_cpu,
            **options,
        )
        return PreparedContext(state, kind=state.kind, rows=len(x_context), owner=self)

    def prepare_support(self, x_context, y_context, *, categorical_columns=None):
        return self.prepare_context(
            x_context, y_context, categorical_columns=categorical_columns, cache=False
        )


class InprioraForTabClassification(_InprioraHead):
    task = "classification"


class InprioraForTabRegression(_InprioraHead):
    task = "regression"
    supports_distribution = True

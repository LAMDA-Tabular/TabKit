"""Task head, released weight validation and fitted table interfaces."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .._table_views import with_table_views
from ...context import CacheBlock, ManagedCache, PreparedContext, icl_cache_mode
from ...estimator import _features
from ...modeling_utils import SupportSetPredictionMixin, TabModel
from ...nn.attention import ICLRowAttention
from ...task import (
    DEFAULT_QUANTILES,
    ClassificationPrediction,
    RegressionPrediction,
    TabSchema,
    quantile_levels,
)


class CausiloTable(ManagedCache):
    def __init__(
        self, head, x, y, categorical_columns, cache, stream_from_cpu, *, cache_mode="auto", **options
    ):
        self.head = head
        self.kind = "support"
        if cache:
            self.kind = head._cache_mode(cache_mode)
        self.schema, frame = TabSchema.fit(x, categorical_columns, preserve_tensor=True)
        self.groups = []
        self.member_ids = []
        self.fit(_features(frame, self.schema), y, cache, stream_from_cpu, **options)
        if stream_from_cpu:
            self.move_cache(head.device)

    def query(self, x):
        return _features(self.schema.align(x, preserve_tensor=True), self.schema)

    def move_cache(self, device):
        self.groups = [group.moved(device) for group in self.groups]

    def staging_caches(self):
        return self.groups

    def cache_blocks(self):
        for group, members in zip(self.groups, self.member_ids, strict=True):
            for idx, tree in zip(members, group.resident_batches(), strict=True):
                yield CacheBlock(self.kind, tree, tuple(idx))

    @torch.inference_mode()
    def predict_point(self, x):
        if self.head.config.task == "classification":
            p = self.predict(x)
            return p.classes[p.probabilities.argmax(axis=1)]
        return (
            self.output(self.query(x), "mean", None) if len(x) else np.empty(0)
        )

    @torch.inference_mode()
    def predict(self, x, *, levels=DEFAULT_QUANTILES):
        frame = self.query(x)
        if self.head.config.task == "classification":
            probs = (
                self.output(frame, "proba", None)
                if len(frame)
                else np.empty((0, len(self.classes)))
            )
            return ClassificationPrediction(probs, self.classes.copy())
        levels = quantile_levels(levels)
        if not len(frame):
            return RegressionPrediction(np.empty(0), np.empty((0, len(levels))), levels)
        return RegressionPrediction(
            self.output(frame, "mean", None),
            self.output(frame, "quantiles", np.asarray(levels)),
            levels,
        )


class CausiloTaskHead(SupportSetPredictionMixin, TabModel):
    tensor_query_requires = {}
    supports_input_grad = True
    supports_distribution = True
    supports_member_cache = True
    manages_autocast = True

    def _cache_mode(self, requested):
        attention = self.network.prediction.layers[0].attention
        return icl_cache_mode(requested, attention.heads, kv_dtype=attention.storage)

    def _configure_prediction_attention(self):
        """Keep column, row and classifier readouts on their family kernels."""
        attention = ICLRowAttention.from_config(self.config)
        for layer in self.network.prediction.layers:
            layer.attention.storage = attention.storage
            layer.attention.pack_heads = attention.pack if attention.storage != "native" else None
            layer.attention.dispatch_heads = attention.dispatch
            layer.attention.calibrate_heads = attention.calibrate

    @property
    def device(self):
        return next(self.network.parameters()).device

    @classmethod
    def from_native_checkpoint(cls, path, **options):
        from safetensors import safe_open
        from safetensors.torch import load_file

        path = Path(path)
        if path.is_dir():
            if not (path / "model.safetensors").is_file() and hasattr(cls, "task"):
                path = path / (
                    "classifier" if cls.task == "classification" else "regressor"
                )
            path = path / "model.safetensors"
        raw = path.with_name("config.json").read_bytes()
        record = json.loads(raw)
        with safe_open(path, framework="pt", device="cpu") as f:
            meta = f.metadata()
        architecture = f"causilo-v{cls.version}"
        task = record.get("task", record["model"].get("task"))
        if (
            record.get("architecture") != architecture
            or record.get("format_version") != 1
            or record.get("config_version") != 1
            or not meta
            or meta.get("architecture") != architecture
            or meta.get("format_version") != "1"
            or task != meta.get("task")
            or meta.get("config_sha256") != hashlib.sha256(raw).hexdigest()
        ):
            raise ValueError(
                "Causilo weights do not match the architecture, task or config.json digest"
            )
        with torch.device("meta"):
            model = cls(cls.config_class(task=task, network=record["model"], **options))
        state = load_file(str(path))
        if cls.version == "1.5":
            expected = model.network.state_dict()
            state = {key: value.to(expected[key].dtype) for key, value in state.items()}
        model.network.load_state_dict(state, strict=True, assign=True)
        return model.eval()

    def _prepare(self, x, y, categorical_columns, cache, stream_from_cpu, options):
        with torch.no_grad():
            state = self.table_type(
                self, x, y, categorical_columns, cache, stream_from_cpu, **options
            )
        return PreparedContext(
            state, kind=state.kind, rows=len(x), owner=self
        )

    @with_table_views
    def prepare_context(
        self, x, y, *, categorical_columns=None, stream_from_cpu=False, **options
    ):
        return self._prepare(x, y, categorical_columns, True, stream_from_cpu, options)

    @with_table_views
    def prepare_support(self, x, y, *, categorical_columns=None, **options):
        return self._prepare(x, y, categorical_columns, False, False, options)

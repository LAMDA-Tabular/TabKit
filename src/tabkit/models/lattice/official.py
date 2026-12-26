"""The released type-aware table recipe, bound to an independently owned native context."""

import numpy as np
import torch

from ...context import CacheBlock, ManagedCache
from ...preprocessing.ensemble import member_feature_counts
from ...tab_tensor import TabTensor
from ...member_cache import MemberBatchCache
from ...task import (
    DEFAULT_QUANTILES,
    ClassificationPrediction,
    RegressionPrediction,
    TabSchema,
    quantile_levels,
)
from .official_recipe import LatticeEnsemble
from .official_recipe.cache_residency import to_pinned_cpu


class OfficialContext(ManagedCache):
    def __init__(
        self,
        head,
        x,
        y,
        categories,
        cached,
        stream_from_cpu,
        *,
        reuse_network=False,
        **options,
    ):
        self.schema, frame = TabSchema.fit(x, categories, preserve_tensor=True)
        classifier = head.task == "classification"
        if classifier and len(np.unique(y)) > head.network.max_classes:
            cached = (
                False  # The release uses hierarchical classification on these folds.
            )
        if stream_from_cpu:
            options["kv_cache_device"] = "cpu"
        self.estimator = LatticeEnsemble(
            head,
            cached=cached,
            reuse_network=reuse_network,
            categorical_indices=(
                None
                if categories is None
                else [self.schema.columns.index(c) for c in self.schema.categorical]
            ),
            **options,
        )
        self.estimator.fit(self._features(frame), y)
        self.member_features = member_feature_counts(self.estimator.ensemble_generator_)
        self.kind = (
            "support" if not cached else "repr" if cached == "layer_repr" else "kv"
        )

    def prepare_network_for_inference(self):
        self.estimator.bind_device()

    def embedding_networks(self):
        self.estimator.bind_device()
        return (self.estimator.model_,)

    def _transfer_limits(self):
        """One staging group cannot cross a fitted preprocessing view."""
        est = self.estimator
        if est.kv_cache_device != "cpu":
            return
        for cache in (est.model_kv_cache_ or {}).values():
            members = cache.train_shape[0]
            limit = (
                est.member_batch_limit
                if est.batch_size == "auto"
                else est._resolve_batch_size(members, 0)
            )
            yield cache, min(members, limit)

    @property
    def max_transfer_group_size(self):
        return max((width for _, width in self._transfer_limits()), default=None)

    @property
    def largest_staging_bytes(self):
        views = (
            cache.slice_batch(0, width).as_tensor_tree()
            for cache, width in self._transfer_limits()
        )
        return MemberBatchCache.from_host_views(views).largest_staging_bytes

    def cache_blocks(self):
        start = 0
        for name, cache in (self.estimator.model_kv_cache_ or {}).items():
            end = start + cache.train_shape[0]
            yield CacheBlock("lattice", cache, tuple(range(start, end)), name=str(name))
            start = end

    def move_with_owner(self, device):
        # The adaptive release stages restored KV on the first timed prediction.
        # A cache larger than the free-memory budget must never be promoted here.
        est = self.estimator
        if est.batch_size == "auto" and est.kv_cache_device != "cpu":
            device = "cpu"
        self.move_cache(device)

    def move_cache(self, device):
        est = self.estimator
        if est.model_kv_cache_ is not None:
            stream = (
                est.kv_cache_device == "cpu" and torch.device(device).type == "cuda"
            )
            est.model_kv_cache_ = type(est.model_kv_cache_)(
                (name, to_pinned_cpu(cache) if stream else cache.to(device))
                for name, cache in est.model_kv_cache_.items()
            )
        est.ensemble_generator_.to("cpu" if est.kv_cache_device == "cpu" else device)
        # Rebuild private workspaces lazily on the owner's next serving device.
        est.__dict__.pop("model_", None)
        est.__dict__.pop("device_", None)

    @property
    def supports_query_windows(self):
        return bool(self.estimator.model_kv_cache_)

    def _features(self, frame):
        if isinstance(frame, TabTensor):
            if frame.supports_numeric_encoding:
                # With no explicit column list, the release infers bool as
                # categorical. A declared list leaves other booleans numeric.
                return (
                    frame
                    if self.estimator.categorical_indices is None
                    else frame.with_numeric_booleans()
                )
            return frame.host_array()
        return frame.set_axis(range(frame.shape[1]), axis=1)

    def query_window_options(self, frame):
        est = self.estimator
        # The release materializes transformed member views and member outputs
        # per window. Its inner loop still runs just one query batch on the network.
        width = len(est.X_encoder_.categorical_mask_)
        configs = est.ensemble_generator_.ensemble_configs_["lattice"]
        member_widths = sum(len(permutation) for permutation, _ in configs)
        outputs = est.n_classes_ if est.classification else est.model_.num_quantiles
        # Full-window tensors are the encoded input, the float32 member views
        # and up to two copies of raw member outputs during concatenation.
        # Sorting and decoding operate on just one original query batch.
        per_row = (
            8 * (frame.shape[1] + width)
            + 4 * member_widths
            + 8 * len(configs) * outputs
        )
        return dict(bytes_per_row=per_row, device=est.device_)

    def predict(self, x, *, levels=DEFAULT_QUANTILES):
        est = self.estimator
        est.bind_device()
        frame = self.schema.align(x, preserve_tensor=True)
        if est.classification:
            probabilities = (
                self.map_query_windows(self._features(frame), est.predict_proba)
                if len(frame)
                else np.empty((0, len(est.classes_)), dtype=np.float32)
            )
            return ClassificationPrediction(probabilities, est.classes_.copy())
        levels = quantile_levels(levels)
        if not len(frame):
            return RegressionPrediction(np.empty(0), np.empty((0, len(levels))), levels)
        result = self.map_query_windows(
            self._features(frame), est.predict, levels=levels
        )
        return RegressionPrediction(result["mean"], result["quantiles"], levels)

    def predict_point(self, x):
        est = self.estimator
        est.bind_device()
        frame = self.schema.align(x, preserve_tensor=True)
        return (
            self.map_query_windows(self._features(frame), est.predict)
            if len(frame)
            else np.empty(0)
        )

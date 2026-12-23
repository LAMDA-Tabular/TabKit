"""The released type-aware table recipe, bound to an independently owned native context."""

import os
from copy import deepcopy

import numpy as np
import torch

from ...batching import request_batch_rows
from ...context import CacheBlock, ManagedCache
from ...preprocessing.ensemble import member_feature_counts
from ...tab_tensor import TabTensor
from ...frozen_weights import validation_network
from ...member_cache import MemberBatchCache
from ...task import (
    DEFAULT_QUANTILES,
    ClassificationPrediction,
    RegressionPrediction,
    TabSchema,
    quantile_levels,
)
from .configuration_lattice import MODEL_IMPL
from .layers.kv_cache import LatticeCache
from .official_recipe import LatticeClassifier, LatticeRegressor
from .official_recipe.cache_residency import to_pinned_cpu


class _BoundWeights:
    # The release patches the execution tree with device-specific kernels.
    # Keep these changes off the checkpoint template and out of saved models.
    def _load_model(self):
        network = self.owner.network
        if getattr(self, "reuse_network", False):
            self.model_ = validation_network(
                network, self, (self.fused_backend, os.environ.get("LATTICE_FUSED"))
            )
        else:
            self.model_ = deepcopy(network, {id(p): p for p in network.parameters()})
        self.model_impl_ = MODEL_IMPL
        self.model_config_ = self.owner.config.architecture

    def __getstate__(self):
        state = {
            k: v
            for k, v in vars(self).items()
            if k not in ("model_", "inference_config_", "device_")
        }
        caches = state.get("model_kv_cache_")
        if caches and self.kv_cache_device == "cpu":
            # Use the same pinned-tensor save/load path as fixed-group families.
            # The release chooses actual member slices from the query shape.
            state["model_kv_cache_"] = {
                key: MemberBatchCache.from_host_views([cache.to("cpu").as_tensor_tree()])
                for key, cache in caches.items()
            }
        elif caches and self.batch_size == "auto":
            # The first prediction chooses the serving device for adaptive KV.
            # Save a CPU snapshot while leaving the live estimator's cache in place.
            state["model_kv_cache_"] = type(caches)(
                (name, cache.to("cpu")) for name, cache in caches.items()
            )
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        for key, cache in (getattr(self, "model_kv_cache_", None) or {}).items():
            if isinstance(cache, MemberBatchCache):
                (tree,) = cache.resident_batches()
                self.model_kv_cache_[key] = LatticeCache.from_tensor_tree(tree)

    def bind_device(self):
        device = next(self.owner.parameters()).device
        if getattr(self, "device_", None) != device:
            self.device = device
            self._resolve_device()
            try:
                self._build_inference_config()
                self._load_model()
                self._maybe_install_fastpath(self.n_samples_in_)
            except Exception:
                # TabArena can continue to predict after a failed preparation.
                del self.device_
                raise


class _Classifier(_BoundWeights, LatticeClassifier):
    pass


class _Regressor(_BoundWeights, LatticeRegressor):
    pass


class OfficialContext(ManagedCache):
    def __init__(
        self, head, x, y, categories, cached, stream_from_cpu, *, reuse_network=False, **options
    ):
        self.schema, frame = TabSchema.fit(x, categories, preserve_tensor=True)
        classifier = head.task == "classification"
        if classifier and len(np.unique(y)) > head.network.max_classes:
            cached = (
                False  # The release uses hierarchical classification on these folds.
            )
        cls = _Classifier if classifier else _Regressor
        policy = head.config.postprocessing
        if classifier and policy is not None:
            options.setdefault("softmax_temperature", policy.temperature)
            options.setdefault("average_logits", policy.average_logits)
        if stream_from_cpu:
            options["kv_cache_device"] = "cpu"
        self.estimator = cls(
            n_estimators=head.config.num_estimators,
            random_state=head.config.seed,
            model_size=head.config.size,
            device=next(head.parameters()).device,
            categorical_indices=(
                None
                if categories is None
                else [self.schema.columns.index(c) for c in self.schema.categorical]
            ),
            **{
                "batch_size": "auto",
                "use_amp": True,
                "use_fa3": False,
                "preprocessing": "lattice",
                **options,
            },
        )
        self.estimator.reuse_network = reuse_network and not cached
        self.estimator.member_batch_limit = head.config.estimator_batch_size
        self.estimator.kv_cache = cached
        self.estimator.owner = head
        self.estimator.fused_backend = head.config.fused_backend
        self.estimator.member_reducer = policy.member_reducer if policy else None
        if not classifier and policy is not None:
            self.estimator.trim_fraction = policy.trim_fraction
        self.estimator.fit(self._features(frame), y)
        self.member_features = member_feature_counts(getattr(self.estimator, "ensemble_generator_", None))
        self.kind = "support" if not cached else "repr" if cached == "layer_repr" else "kv"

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
            limit = est.member_batch_limit if est.batch_size == "auto" else est._resolve_batch_size(members, 0)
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
            stream = est.kv_cache_device == "cpu" and torch.device(device).type == "cuda"
            est.model_kv_cache_ = type(est.model_kv_cache_)(
                (name, to_pinned_cpu(cache) if stream else cache.to(device))
                for name, cache in est.model_kv_cache_.items()
            )
        if hasattr(est.ensemble_generator_, "to"):
            est.ensemble_generator_.to("cpu" if est.kv_cache_device == "cpu" else device)
        # Rebuild private workspaces lazily on the owner's next serving device.
        est.__dict__.pop("model_", None)
        est.__dict__.pop("device_", None)

    @property
    def uses_query_windows(self):
        return (
            self.estimator.preprocessing_ == "lattice"
            and bool(self.estimator.model_kv_cache_)
            and self.estimator.kv_cache_device == "cpu"
        )

    def _features(self, frame):
        if isinstance(frame, TabTensor):
            if self.estimator._use_lattice_preprocessing() and frame.supports_numeric_encoding:
                # With no explicit column list, the release infers bool as
                # categorical. A declared list leaves other booleans numeric.
                return frame if self.estimator.categorical_indices is None else frame.with_numeric_booleans()
            return frame.host_array()
        return frame.set_axis(range(frame.shape[1]), axis=1)

    def _run_query(self, frame, method, **kwargs):
        frame = self._features(frame)
        limit = request_batch_rows()
        if limit is None or len(frame) <= limit:
            return method(frame, **kwargs)
        est = self.estimator
        # The release materializes transformed member views and member outputs
        # per window. Its inner loop still runs just one query batch on the network.
        width = len(est.X_encoder_.categorical_mask_)
        configs = est.ensemble_generator_.ensemble_configs_["lattice"]
        member_widths = sum(len(permutation) for permutation, _ in configs)
        outputs = est.n_classes_ if isinstance(est, _Classifier) else est.model_.num_quantiles
        # Full-window tensors are the encoded input, the float32 member views
        # and up to two copies of raw member outputs during concatenation.
        # Sorting and decoding operate on just one original query batch.
        per_row = 8 * (frame.shape[1] + width) + 4 * member_widths + 8 * len(configs) * outputs

        return self.map_query_windows(
            frame, lambda rows: method(rows, **kwargs), bytes_per_row=per_row, device=est.device_,
        )

    def predict(self, x, *, levels=DEFAULT_QUANTILES):
        est = self.estimator
        est.bind_device()
        frame = self.schema.align(x, preserve_tensor=True)
        if isinstance(est, _Classifier):
            probabilities = (
                self._run_query(frame, est.predict_proba)
                if len(frame)
                else np.empty((0, len(est.classes_)), dtype=np.float32)
            )
            return ClassificationPrediction(probabilities, est.classes_.copy())
        levels = quantile_levels(levels)
        if not len(frame):
            return RegressionPrediction(np.empty(0), np.empty((0, len(levels))), levels)
        result = self._run_query(frame, est.predict, output_type=["mean", "quantiles"], alphas=list(levels))
        return RegressionPrediction(result["mean"], result["quantiles"], levels)

    def predict_point(self, x):
        est = self.estimator
        est.bind_device()
        frame = self.schema.align(x, preserve_tensor=True)
        return self._run_query(frame, est.predict) if len(frame) else np.empty(0)

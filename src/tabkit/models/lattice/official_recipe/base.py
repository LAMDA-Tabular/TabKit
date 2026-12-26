"""Fitted Lattice views and the private execution network for one table."""

import contextlib
import os
from collections import OrderedDict
from copy import deepcopy

import numpy as np
import torch
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils.multiclass import check_classification_targets

from ....frozen_weights import validation_network
from ....member_cache import MemberBatchCache
from ..configuration_lattice import lattice_views
from ..layers.inference_config import InferenceConfig
from ..layers.kv_cache import LatticeCache
from .cache_residency import place_caches
from .lattice_preprocessing.ensemble import LatticeEncoder, LatticeEnsembleGenerator


class LatticeEnsemble:
    """Run type-aware views for both tasks using the weights owned by the TabKit head."""

    _default_test_chunk_cells = 2_000_000
    _max_batched_rows = 65_535

    def __init__(
        self,
        owner,
        *,
        cached,
        reuse_network=False,
        categorical_indices=None,
        batch_size="auto",
        kv_cache_device="auto",
        feat_shuffle_method="latin",
        class_shuffle_method="shift",
        outlier_threshold=None,
        softmax_temperature=None,
        average_logits=None,
        support_many_classes=True,
        use_amp=True,
        use_fa3=False,
        inference_config=None,
        offload_mode=None,
        memory_budget_mb=None,
        disk_offload_dir=None,
        verbose=False,
    ):
        if kv_cache_device not in ("auto", "cpu"):
            raise ValueError("kv_cache_device must be 'auto' or 'cpu'")
        self.owner = owner
        self.classification = owner.task == "classification"
        self.cache_content_ = cached
        self.reuse_network = reuse_network and not cached
        self.n_estimators = owner.config.num_estimators
        self.member_batch_limit = owner.config.member_batch_size
        self.fused_backend = owner.config.fused_backend
        self.categorical_indices = categorical_indices
        self.batch_size = batch_size
        self.kv_cache_device = kv_cache_device
        self.feat_shuffle_method = feat_shuffle_method
        self.class_shuffle_method = class_shuffle_method
        self.outlier_threshold = outlier_threshold
        if outlier_threshold is None:
            self.outlier_threshold = 4.0 if self.classification else 3.0
        self.support_many_classes = support_many_classes
        policy = owner.config.postprocessing
        self.member_reducer = policy.member_reducer if policy else None
        self.trim_fraction = policy.trim_fraction if policy else 0.2
        self.average_logits = policy.average_logits if policy else True
        if average_logits is not None:
            self.average_logits = average_logits
        self.softmax_temperature_ = policy.temperature if policy else 1.0
        if softmax_temperature is not None:
            self.softmax_temperature_ = softmax_temperature
        self.use_amp = use_amp
        self.use_fa3 = use_fa3
        self.inference_config = inference_config
        self.offload_mode = offload_mode
        self.memory_budget_mb = memory_budget_mb
        self.disk_offload_dir = disk_offload_dir
        self.verbose = verbose
        self.batching_info_ = []

    def bind_device(self):
        """Bind kernels lazily after a device move or a fitted snapshot reload."""
        device = next(self.owner.parameters()).device
        if getattr(self, "device_", None) == device:
            return
        self.device_ = device
        try:
            self._build_inference_config()
            network = self.owner.network
            if self.reuse_network:
                self.model_ = validation_network(network, self, (self.fused_backend,))
            else:
                self.model_ = deepcopy(
                    network, {id(p): p for p in network.parameters()}
                )
            self._maybe_install_fastpath()
        except Exception:
            del self.device_
            raise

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
                key: MemberBatchCache.from_host_views(
                    [cache.to("cpu").as_tensor_tree()]
                )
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

    def fit(self, X, y):
        self.n_samples_in_, self.n_features_in_ = X.shape
        self.bind_device()
        if self.classification:
            check_classification_targets(y)
            labels = LabelEncoder()
            y = labels.fit_transform(y)
            self.classes_ = labels.classes_
            self.n_classes_ = len(self.classes_)
            if (
                self.n_classes_ > self.model_.max_classes
                and not self.support_many_classes
            ):
                raise ValueError(
                    "Enable support_many_classes for hierarchical classification"
                )
        else:
            self.y_scaler_ = StandardScaler()
            y = self.y_scaler_.fit_transform(
                np.asarray(y, dtype=np.float32).reshape(-1, 1)
            ).ravel()
        views = lattice_views(self.classification, self.owner.config.lattice_views)
        self.X_encoder_ = LatticeEncoder(
            categorical_indices=self.categorical_indices,
            onehot_width=views["onehot_width"],
            count_card=views["count_card"],
            max_missing_indicators=views["max_missing_indicators"],
        )
        X = self.X_encoder_.fit_transform(X)
        self.ensemble_generator_ = LatticeEnsembleGenerator(
            views=views,
            n_estimators=self.n_estimators,
            classification=self.classification,
            categorical_mask=self.X_encoder_.categorical_mask_,
            category_route=self.X_encoder_.category_route_,
            device=self.device_,
            random_state=self.owner.config.seed,
            outlier_threshold=self.outlier_threshold,
            feat_shuffle_method=self.feat_shuffle_method,
            class_shuffle_method=self.class_shuffle_method,
            cpu_support_mean=self.fused_backend == "torch"
            or (
                self.cache_content_
                and self.batch_size == "auto"
                and self.device_.type == "cuda"
            ),
        ).fit(X, y)
        self._fit_context_cache()

    def _ensemble_data(self, X=None, mode="both"):
        self.ensemble_generator_.to(self.device_)
        return self.ensemble_generator_.iter_transform(X, mode)

    def _ensemble_cat_masks(self, key):
        masks = self.ensemble_generator_.categorical_masks_[key]
        return masks if masks.any() else None

    def predict_proba(self, X):
        from .classification_inference import predict_lattice

        self._prepare_cache()
        return predict_lattice(self, self.X_encoder_.transform(X))

    def predict(self, X, *, levels=None):
        from .regression_inference import predict_lattice

        self._prepare_cache()
        return predict_lattice(self, self.X_encoder_.transform(X), levels=levels)

    def _cat_kwargs(self, masks, start, end):
        if masks is None:
            return {}
        return {
            "cat_mask": torch.as_tensor(
                masks[start:end], dtype=torch.bool, device=self.device_
            )
        }

    def _resolve_batch_size(self, n_batches: int, n_rows: int) -> int:
        """Tables per cached forward, capped so the row total stays launchable."""
        batch_size = min(self.batch_size or n_batches, self.member_batch_limit)
        if n_rows <= 0:
            return batch_size
        return max(1, min(batch_size, self._max_batched_rows // n_rows))

    def _test_rows_per_forward(self, n_test, n_features):
        budget = os.environ.get("LATTICE_TEST_CHUNK_CELLS")
        try:
            cells = int(budget) if budget else self._default_test_chunk_cells
        except ValueError:
            cells = self._default_test_chunk_cells
        if cells <= 0 or n_features <= 0:
            return max(1, n_test)
        return max(1, min(n_test, cells // n_features))

    def _maybe_install_fastpath(self):
        """Install device kernels on the execution copy, leaving the checkpoint intact."""
        self.fastpath_enabled_ = False
        model = self.model_
        if self.fused_backend == "torch" and not hasattr(model, "_fastpath_restore"):
            return False
        try:
            from ..kernels import fastpath
        except ImportError:
            return False

        use_amp = self._use_amp_resolved
        # The interleaved row stack honors its fused RoPE flag on both paths.
        # Other cached implementations may pass their rotary embedding directly.
        kv = bool(self.cache_content_) and os.environ.get(
            "LATTICE_FASTPATH_KV", "1"
        ).lower() not in {
            "0",
            "off",
            "false",
            "disabled",
        }
        selected = (
            self.fused_backend == "auto"
            and os.environ.get("LATTICE_FASTPATH", "auto").lower()
            not in {"0", "off", "false", "disabled"}
            and self.device_.type == "cuda"
            # A cached fit has no use for the uncached encoders.
            and (kv or not self.cache_content_)
        )
        if not selected:
            fastpath.uninstall(model)
            return False

        try:
            with torch.no_grad():
                self.fastpath_enabled_ = fastpath.install(
                    model,
                    use_amp=use_amp,
                    allow_kv_cache=kv,
                    # Lattice views batch equal-width tables. The row stack
                    # removes the reserved CLS slots before replaying columns.
                    unpadded_columns=kv,
                )
        except RuntimeError:
            return False
        return self.fastpath_enabled_

    def _resolve_amp_fa3(self):
        n_samples = self.n_samples_in_
        small_data = n_samples < 1024 and self.n_features_in_ < 60
        use_amp = not small_data if self.use_amp == "auto" else bool(self.use_amp)
        override = os.environ.get("LATTICE_AMP", "").strip()
        if override in ("0", "1"):
            use_amp = override == "1"
        if self.use_fa3 == "auto":
            use_fa3 = not small_data and (not use_amp or n_samples >= 10240)
        else:
            use_fa3 = bool(self.use_fa3)
        return use_amp, use_fa3

    def _build_inference_config(self):
        use_amp, use_fa3 = self._resolve_amp_fa3()
        self._use_amp_resolved = use_amp and self.device_.type == "cuda"
        self.inference_config_ = InferenceConfig.for_table(
            self.device_,
            (self.n_samples_in_, self.n_features_in_),
            use_amp=use_amp,
            use_fa3=use_fa3,
            verbose=self.verbose,
            offload_mode=self.offload_mode,
            disk_offload_dir=self.disk_offload_dir,
            inference_config=self.inference_config,
            memory_budget_mb=self.memory_budget_mb,
        )

    def _amp_context(self):
        if self._use_amp_resolved:
            return torch.autocast("cuda", dtype=torch.float16)
        return contextlib.nullcontext()

    def _uses_adaptive_cache(self):
        return self.batch_size == "auto" or self.kv_cache_device == "cpu"

    def _fit_context_cache(self):
        from .adaptive_batching import build_cache

        self.model_kv_cache_ = None
        self._cache_residency_failed = False
        if not self.cache_content_:
            return
        build_cache(self)
        self.ensemble_generator_.release_support()
        if self._uses_adaptive_cache() and self.device_.type == "cuda":
            place_caches(self)

    def _prepare_cache(self):
        """Restore cache precision and placement inside the timed prediction."""
        if not self.model_kv_cache_:
            return
        adaptive_cuda = self._uses_adaptive_cache() and self.device_.type == "cuda"
        dtype = None if self._use_amp_resolved else torch.float32
        moved = OrderedDict()
        for method, cache in self.model_kv_cache_.items():
            device = self.device_
            if adaptive_cuda:
                device = next(cache.tensors()).device
                # Avoid a full FP32 copy beside a resident FP16 cache.
                if dtype is not None and any(
                    t.is_floating_point() and t.dtype != dtype for t in cache.tensors()
                ):
                    device = "cpu"
            moved[method] = cache.to(device, dtype=dtype)
        self.model_kv_cache_ = moved
        if adaptive_cuda:
            place_caches(self)

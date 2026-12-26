"""scikit-learn style wrapper: fit() encodes the training set once (column statistics, inducing
states, ICL key/value cache), predict_proba() only runs the test rows, in chunks.

Estimators beyond the first use a random feature order and a random class -> label-slot map;
their probabilities are averaged. Training sets larger than max_context are subsampled per
estimator with stratification, so every class (even one with a single row) stays in the context.
"""

import dataclasses
import warnings
from numbers import Integral

import numpy as np
import torch
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted, validate_data

from ....batching import request_batch_rows
from ....callbacks import grouped_members
from ....inference.threads import estimator_threads
from ..._lightpfn_shared.classification import LightPFNClassifierMixin
from ..._lightpfn_shared.device import kind, resolve_device
from ..._lightpfn_shared.layers import fuse_enabled
from ..._lightpfn_shared.precision import (
    context_isfinite,
    execution_device,
    fast_fp16,
    owned_for_move,
)
from ..._lightpfn_shared.preprocessing import (
    AUTO_MAX_LEVELS,
    categorical_mask,
    column_index,
    encode_frame as _encode_frame,
    fit_categories as _fit_categories,
    is_frame as _is_frame,
    stratified_subsample,
)

CPU_BATCH_CELLS = 0  # one estimator at a time: batching saves nothing once pieces fit the cache
GPU_BATCH_CELLS = 1 << 22
FP16_MIN_CELLS = 2048  # context rows x features of one estimator; RTX 5090 crossover 1600-3000 cells (2026-11-09)


def auto_categorical(X, max_levels=AUTO_MAX_LEVELS):
    return categorical_mask(X, max_levels, infinities_missing=False, time_as_ticks=False)


class LightPFNClassifier(LightPFNClassifierMixin, ClassifierMixin, BaseEstimator):
    """First-generation classification views bound to a TabKit task head."""

    def __init__(self, model, device="auto", n_estimators=4, max_context=20000,
                 chunk_rows=2048, n_threads=None, random_state=0, *, chunk_cells="auto", batch_cells="auto", fold=True,
                 cache_context=True, precision="auto"):
        self.model = model
        self.device = device
        self.fold = fold
        self.n_estimators = n_estimators
        self.max_context = max_context
        self.chunk_rows = chunk_rows
        self.chunk_cells = chunk_cells
        self.batch_cells = batch_cells
        self.n_threads = n_threads
        self.random_state = random_state
        self.cache_context = cache_context
        self.precision = precision

    def _validate_parameters(self):
        if self.precision not in ("auto", "fp32", "fp16"):
            raise ValueError('precision must be "auto", "fp32" or "fp16".')
        for name in ("n_estimators", "max_context", "chunk_rows"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
                raise ValueError(f"{name} must be a positive integer.")
        for name in ("chunk_cells", "batch_cells"):
            value = getattr(self, name)
            if value == "auto" or (name == "chunk_cells" and value is None):
                continue
            minimum = 1 if name == "chunk_cells" else 0
            if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
                raise ValueError(f"{name} must be 'auto' or an integer >= {minimum}." )
        if not isinstance(self.fold, bool):
            raise ValueError("fold must be a boolean.")
        if not isinstance(self.cache_context, bool):
            raise ValueError("cache_context must be a boolean.")

    def _auto(self, value, cpu, gpu):
        if value != "auto":
            return value
        return cpu if kind(self.fit_device_) == "cpu" else gpu

    def _group(self, n, m):
        """Estimators encoded together as one batch: as many as fit in batch_cells training cells
        (fewer, larger operations; the same predictions as one at a time)."""
        limit = getattr(self, "member_batch_limit", None) or self.n_estimators
        return max(1, min(limit, self.n_estimators, self._auto(self.batch_cells, CPU_BATCH_CELLS, GPU_BATCH_CELLS) // max(1, n * m)))

    # Device-resident K/V can be saved for backward by a later tensor query.
    @torch.no_grad()
    @estimator_threads("n_threads")
    def fit(self, X, y, cat="auto"):
        self._is_fitted = False
        self.n_precision_fallbacks_ = 0
        self._validate_parameters()
        auto = isinstance(cat, str) and cat == "auto"
        auto_X = X  # detect before float32 conversion can round fractional values to integers
        self.categories_ = {}
        self._frame_columns = column_index(X).copy() if _is_frame(X) else None
        if _is_frame(X):
            # categories of the training rows, in pandas order (a category dtype keeps its own order)
            self.categories_ = _fit_categories(X)
            X = _encode_frame(X, self.categories_)
        X, y = validate_data(self, X, y, dtype=np.float32, ensure_all_finite="allow-nan")
        check_classification_targets(y)
        self.is_categorical_ = np.zeros(X.shape[1], bool)
        self.is_categorical_[list(self.categories_)] = True
        if isinstance(cat, str):
            if cat != "auto":
                raise ValueError('cat must be None, "auto" or a boolean mask.')
            cat = None
        elif cat is not None:
            cat = np.asarray(cat)
            if cat.shape != (X.shape[1],) or cat.dtype != np.bool_:
                raise ValueError("cat must be a boolean mask with one entry per feature.")
        self.classes_, y = np.unique(np.asarray(y), return_inverse=True)
        if len(self.classes_) > 10:
            raise ValueError("LightPFN supports at most 10 classes (trained on 2-10 classes).")
        if self.max_context < len(self.classes_):
            raise ValueError("max_context must be at least the number of classes.")
        self._initialize_backend()
        if len(self.classes_) > self.net_.cfg.label_slots:
            raise ValueError("Number of classes exceeds the model's label slots.")
        self.cat_ = None
        adapter = getattr(self.net_.cfg, "cat_adapter", False)
        if auto and adapter:
            cat = auto_categorical(auto_X)
        if cat is None and adapter and self.is_categorical_.any():
            self.cat_ = self.is_categorical_
        elif cat is not None and cat.any():
            if adapter:
                self.cat_ = cat
            else:
                warnings.warn("cat does not enable native categorical handling without a categorical adapter; "
                              "columns are treated as numeric codes. Encode categories before fit.",
                              FutureWarning, stacklevel=2)
        random_state = self.random_state
        rng = np.random.default_rng(random_state)
        S = self.net_.cfg.label_slots
        plans = []
        for e in range(self.n_estimators):
            rows = np.arange(len(y))
            if len(rows) > self.max_context:
                rows = stratified_subsample(rng, y, self.max_context)
            feats = np.arange(X.shape[1]) if e == 0 else rng.permutation(X.shape[1])
            slots = np.arange(S) if e == 0 else rng.permutation(S)
            plans.append((rows, feats, slots, None))
        if self.cat_ is not None:
            # the row order of the categorical adapter's ordered statistics, per estimator, drawn after the
            # plans: the plain model's draws stay the same
            plans = [(rows, feats, slots, rng.permutation(len(rows))) for rows, feats, slots, _ in plans]
        self.fit_device_, self.fit_net_ = self.device_, self.net_
        if self.precision == "fp16" and kind(self.fit_device_) != "cuda":
            raise ValueError('precision="fp16" requires a CUDA/ROCm fit device.')
        self.precision_ = "fp16" if kind(self.fit_device_) == "cuda" and (
            self.precision == "fp16" or self.precision == "auto" and fast_fp16(self.fit_device_) and
            len(plans[0][0]) * X.shape[1] >= FP16_MIN_CELLS) else "fp32"
        self._fitted_precision = self.precision_
        self.members_ = []
        self._uncached_data = None
        if self.cache_context:
            self._build_members(X, y, plans)
        else:
            # Fold models need the context only once. Keep owned input arrays on the CPU;
            # predict builds and releases the encoded context, including after an error.
            self._uncached_data = (X.copy(), y.copy(), plans)
        self._is_fitted = True
        return self

    def _clear_fp16_net(self):
        self.__dict__.pop("_fp16_net", None)
        self.__dict__.pop("_fp16_source", None)

    def _encode_members_impl(self, X, y, plans):
        net = self._inference_net()
        group = self._group(len(plans[0][0]), X.shape[1])
        tdev = self._tensor_device()
        self.members_ = []
        for g in range(0, len(plans), group):
            part = plans[g : g + group]
            Xt = torch.from_numpy(np.stack([X[rows][:, feats] for rows, feats, _, _ in part])).to(tdev)
            yt = torch.from_numpy(np.stack([y[rows] for rows, _, _, _ in part])).long().to(tdev)
            st = torch.from_numpy(np.stack([slots for _, _, slots, _ in part])).long().to(tdev)
            kw = {}
            if self.cat_ is not None:
                kw["cat"] = torch.from_numpy(np.stack([self.cat_[feats] for _, feats, _, _ in part])).to(tdev)
                kw["cat_perm"] = torch.from_numpy(np.stack([order for _, _, _, order in part])).to(tdev)
            ctx = net.encode(Xt, yt, slots=st, n_classes=len(self.classes_), chunk_cells=self._chunk_cells(), **kw)
            if self.precision_ == "fp16":
                if not context_isfinite(ctx):
                    self._precision_fallback("context group")
                    with torch.autocast("cuda", enabled=False):
                        ctx = self.fit_net_.encode(Xt, yt, slots=st, n_classes=len(self.classes_),
                                                   chunk_cells=self._chunk_cells(), **kw)
                # FP32 caches allow a chunk to retry without re-encoding the training set.
                ctx = _to_device(ctx, tdev, float32=True)
            # (feature order, context): one estimator per entry as before, or (G, m) orders for a batch of G
            feats = part[0][1] if len(part) == 1 else np.stack([feats for _, feats, _, _ in part])
            self.members_.append((feats, ctx))

    @torch.inference_mode()
    @grouped_members
    @estimator_threads("n_threads")
    def predict_proba(self, X):
        check_is_fitted(self)
        if (
            _is_frame(X)
            and self._frame_columns is not None
            and not self._frame_columns.equals(column_index(X))
        ):
            # Check before ordinal encoding: integer names are not checked by sklearn,
            # and a reordered numeric column must never use another column's categories.
            raise ValueError("The feature names must match those passed during fit, in the same order.")
        if _is_frame(X) and X.shape[1] == len(self.is_categorical_):
            X = _encode_frame(X, self.categories_)
        X = validate_data(self, X, reset=False, dtype=np.float32, ensure_all_finite="allow-nan")
        if self._uncached_data is not None and self._one_pass(len(X)):
            return self._predict_one_pass(X)
        try:
            if self._uncached_data is not None:
                self._build_members(*self._uncached_data)
            return self._predict_encoded(X)
        finally:
            if self._uncached_data is not None:
                self.members_.clear()

    def _one_pass(self, n_test):
        """cache_context=False on CUDA/ROCm: encode and predict together when no piece would be chunked
        (small tables, where kernel launches dominate the time)."""
        X, _, plans = self._uncached_data
        if kind(self.fit_device_) != "cuda" or not fuse_enabled("onepass") or n_test < 1 or n_test > self.chunk_rows:
            return False
        if not hasattr(self.fit_net_, "encode_predict_logits") or getattr(self.fit_net_, "reg", None) is not None:
            return False
        group = self._group(len(plans[0][0]), X.shape[1])
        return group * (len(plans[0][0]) + n_test) * X.shape[1] <= self._chunk_cells()

    default_aggregation = "arithmetic"

    def _predict_one_pass(self, X):
        """predict_proba of an uncached fit through LightPFN.encode_predict_logits: the same estimators,
        groups and float64 averaging as _build_members + _predict_encoded, without storing the contexts."""
        Xc, y, plans = self._uncached_data
        group = self._group(len(plans[0][0]), Xc.shape[1])
        tdev = self._tensor_device()
        P = self._class_accumulator(X)
        with self._autocast():
            net = self._inference_net()
            for g in range(0, len(plans), group):
                part = plans[g : g + group]
                Xt = torch.from_numpy(np.stack([Xc[rows][:, feats] for rows, feats, _, _ in part])).to(tdev)
                yt = torch.from_numpy(np.stack([y[rows] for rows, _, _, _ in part])).long().to(tdev)
                st = torch.from_numpy(np.stack([slots for _, _, slots, _ in part])).long().to(tdev)
                Xq = torch.from_numpy(np.stack([X[:, feats] for _, feats, _, _ in part])).to(tdev)
                kw = dict(slots=st, n_classes=len(self.classes_))
                if self.cat_ is not None:
                    kw["cat"] = torch.from_numpy(np.stack([self.cat_[feats] for _, feats, _, _ in part])).to(tdev)
                    kw["cat_perm"] = torch.from_numpy(np.stack([order for _, _, _, order in part])).to(tdev)
                logits = net.encode_predict_logits(Xt, yt, Xq, **kw)
                if self.precision_ == "fp16" and not torch.isfinite(logits).all():
                    self._precision_fallback("one-pass group")
                    with torch.autocast("cuda", enabled=False):
                        logits = self.fit_net_.encode_predict_logits(Xt, yt, Xq, **kw)
                self._accumulate_logits(P, logits)
        return self._finalize_proba(P, len(plans))

    def _predict_encoded(self, X):
        with self._autocast():
            return self._predict_encoded_impl(X)

    def _predict_encoded_impl(self, X):
        net = self._inference_net()
        P = self._class_accumulator(X)
        n_members = 0
        step = request_batch_rows(self.chunk_rows)
        for feats, ctx in self.members_:
            n_members += len(np.atleast_2d(feats))
            for i in range(0, len(X), step):
                Xt = torch.from_numpy(np.stack([X[i : i + step][:, f] for f in np.atleast_2d(feats)])).to(self._tensor_device())
                logits = net.predict_logits(ctx, Xt, self._chunk_cells())
                if self.precision_ == "fp16" and not torch.isfinite(logits).all():
                    self._precision_fallback("prediction chunk")
                    with torch.autocast("cuda", enabled=False):
                        logits = self.fit_net_.predict_logits(ctx, Xt, self._chunk_cells())
                self._accumulate_logits(P, logits, slice(i, i + step))
        return self._finalize_proba(P, n_members)

    @torch.inference_mode()
    def to(self, device):
        """Move the fitted network and encoded contexts together."""
        check_is_fitted(self)
        requested = str(device).strip().lower()
        if kind(requested) not in ("cpu", "cuda"):
            raise ValueError("to() supports only 'cpu' or 'cuda[:i]'.")
        device = resolve_device(requested)
        self._clear_fp16_net()
        if execution_device(self.device_) != execution_device(device):
            same = self.net_ is self.model_
            self.model_ = owned_for_move(self.model_).to(device)
            self.net_ = self.model_ if same else owned_for_move(self.net_).to(device)
        self.members_ = [(feats, _to_device(ctx, device, float32=kind(device) == "cpu" and self.precision_ == "fp16"))
                         for feats, ctx in self.members_]
        self.precision_ = getattr(self, "_fitted_precision", self.precision_) if kind(device) == "cuda" else "fp32"
        self.device_ = self.fit_device_ = device
        self.fit_net_ = self.net_
        self._backend_key = None
        return self


def _to_device(obj, device, float32=False):
    if isinstance(obj, torch.Tensor):
        return obj.to(device=device, dtype=torch.float32 if float32 and obj.is_floating_point() else obj.dtype)
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return dataclasses.replace(obj, **{f.name: _to_device(getattr(obj, f.name), device, float32)
                                           for f in dataclasses.fields(obj) if f.init})
    if isinstance(obj, dict):
        return {k: _to_device(v, device, float32) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_to_device(v, device, float32) for v in obj)
    return obj

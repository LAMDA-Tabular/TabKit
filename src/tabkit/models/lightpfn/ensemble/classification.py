"""scikit-learn style wrapper: fit() encodes the training set once (column statistics, inducing
states, ICL key/value cache), predict_proba() only runs the test rows, in chunks.

Estimators beyond the first use a random feature order and a random class -> label-slot map;
their probabilities are averaged. Training sets larger than max_context are subsampled per
estimator with stratification, so every class (even one with a single row) stays in the context.
"""

import copy
import dataclasses
import logging
import warnings
from contextlib import nullcontext
from numbers import Integral

import numpy as np
import torch
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted, validate_data

from ....inference.threads import estimator_threads
from ....callbacks import grouped_members
from ..._lightpfn_shared.classification import LightPFNClassPooling
from ..._lightpfn_shared.preprocessing import (
    AUTO_MAX_LEVELS,
    categorical_mask,
    is_frame as _is_frame,
    column_index,
    encode_frame as _encode_frame,
    fit_categories as _fit_categories,
    stratified_subsample,
)
from ..checkpoint import weights as release_weights
from tabkit.models.lightpfn.device import kind, resolve_device
from ..._lightpfn_shared.batching import bounded_query_rows
from ..._lightpfn_shared.layers import fuse_enabled
from ..._lightpfn_shared.precision import (
    execution_device, owned_for_move,
    shared_fp16_view, shared_inference_nets, source_state,
)

# Inference pieces, in cells (rows x features, times the estimators of a batch); measured on an 8-core
# CPU and an RTX 5090 (inference section of the technical report).
CPU_CHUNK_CELLS_PER_THREAD = 1024
GPU_CHUNK_CELLS = 1 << 20
CPU_BATCH_CELLS = 0  # one estimator at a time: batching saves nothing once pieces fit the cache
GPU_BATCH_CELLS = 1 << 22
FP16_MIN_CELLS = 2048  # context rows x features of one estimator; RTX 5090 crossover 1600-3000 cells (2026-11-09)


def auto_categorical(X, max_levels=AUTO_MAX_LEVELS):
    return categorical_mask(X, max_levels, infinities_missing=False, time_as_ticks=False)


class LightPFNClassifier(LightPFNClassPooling, ClassifierMixin, BaseEstimator):
    """device: "auto" (default: CUDA/ROCm through torch, else a Vulkan GPU of any vendor, else the CPU; the
    environment variable LIGHTPFN_DEVICE can replace it), or explicitly "cuda[:i]", "vulkan[:i]", "cpu".
    On "vulkan" the network runs on lightpfn.vulkan (wgpu); a training set too large for the GPU's buffers
    falls back to the CPU with a warning when the device was chosen by "auto", and raises otherwise.
    Weights and devices are initialized on fit, so construction and sklearn clone
    perform no downloads or GPU work. Without model/checkpoint the pinned release
    is downloaded from Hugging Face. X is a numeric array or
    a pandas DataFrame; NaN is supported. In a DataFrame, columns of category, string,
    object or bool dtype become ordinal codes of the categories seen in fit, with
    missing and unseen values as NaN (categories_, is_categorical_). The model was
    trained for 2-10 classes.

    fit(cat="auto") also marks numeric columns with 2-20 distinct integer values as
    categorical, using only the fit rows. This heuristic is active only with a
    categorical adapter; cat=None preserves dtype-based DataFrame handling.

    n_estimators averages feature/label permutations; max_context bounds the
    stratified context per member. chunk_rows bounds prediction batches;
    chunk_cells/batch_cells control cache blocking and estimator batching.
    cache_context=False builds contexts only during each prediction and releases them afterwards.
    n_threads limits CPU threads during fit and prediction. seed is the original
    RNG parameter; random_state is its sklearn alias (use one of them).
    fold enables equivalent inference folding. A supplied torch model is copied
    during fit, leaving the constructor parameter and its device unchanged.
    precision="auto" uses float16 autocast on CUDA/ROCm when one member has at
    least FP16_MIN_CELLS context cells, otherwise float32. "fp32" forces the
    original path; "fp16" requires CUDA/ROCm. The retrieval decoder stays float32.
    Reduced precision can change probabilities and predicted classes. precision_
    records the fitted precision; changing precision takes effect only on refit.
    to("cpu") converts cached tensors to float32 and sets precision_="fp32".
    Non-finite groups/chunks silently retry in float32 (n_precision_fallbacks_,
    cumulative since fit, with DEBUG records on the "lightpfn" logger).
    """

    def __init__(self, model=None, checkpoint=None, device="auto", n_estimators=4, max_context=20000,
                 chunk_rows=2048, n_threads=None, seed=0, *, chunk_cells="auto", batch_cells="auto", fold=True,
                 random_state=None, repo_id=None, revision=None, cache_dir=None, local_files_only=False,
                 cache_context=True, precision="auto"):
        self.model = model
        self.checkpoint = checkpoint
        self.device = device
        self.fold = fold
        self.n_estimators = n_estimators
        self.max_context = max_context
        self.chunk_rows = chunk_rows
        self.chunk_cells = chunk_cells
        self.batch_cells = batch_cells
        self.n_threads = n_threads
        self.seed = seed
        self.random_state = random_state
        self.repo_id = repo_id
        self.revision = revision
        self.cache_dir = cache_dir
        self.local_files_only = local_files_only
        self.cache_context = cache_context
        self.precision = precision

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.allow_nan = True
        # A pretrained network is not optimized on sklearn's toy check datasets.
        tags.classifier_tags.poor_score = True
        return tags

    def _initialize_backend(self):
        state, signature = source_state(self.model)
        key = (id(self.model), self.checkpoint, self.device, self.fold, self.repo_id,
               self.revision, self.cache_dir, self.local_files_only, state)
        # a pickle without the network (AutoGluon shared weights) keeps the key but not model_ and net_
        if getattr(self, "_backend_key", None) == key and getattr(self, "net_", None) is not None:
            return
        self._clear_fp16_net()
        self.device_ = resolve_device(self.device)
        if self.precision == "fp16" and kind(self.device_) != "cuda":
            raise ValueError('precision="fp16" requires a CUDA/ROCm fit device.')
        torch_device = "cpu" if kind(self.device_) == "vulkan" else self.device_
        if self.model is not None and self.checkpoint is not None:
            raise ValueError("Provide either model or checkpoint, not both.")
        self.cpu_net_ = None
        if isinstance(self.model, torch.nn.Module) and kind(self.device_) != "vulkan":
            self.model_, self.net_ = shared_inference_nets(self.model, torch_device, self.fold, signature=signature)
            self._backend_key = key
            return
        if self.model is not None:
            self.model_ = copy.deepcopy(self.model) if isinstance(self.model, torch.nn.Module) else self.model
        elif self.checkpoint is not None:
            self.model_ = release_weights.load_model(self.checkpoint, torch_device)
        else:
            self.model_ = release_weights.load_pretrained(repo_id=self.repo_id, revision=self.revision, device=torch_device,
                                         cache_dir=self.cache_dir, local_files_only=self.local_files_only)
        if isinstance(self.model_, torch.nn.Module):
            self.model_ = self.model_.to(torch_device).eval()
        # fold=True predicts with LightPFN.folded(), the same function with fewer memory passes
        if kind(self.device_) == "vulkan":
            from tabkit.models.lightpfn.vulkan import VulkanLightPFN

            index = self.device_.partition(":")[2]
            self.net_ = VulkanLightPFN(self.model_, adapter=int(index) if index else None)
        else:
            self.net_ = self.model_.folded() if self.fold else self.model_
        self._backend_key = key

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
        if self.random_state is not None and self.seed not in (0, None):
            raise ValueError("Use random_state or seed, not both.")

    def __sklearn_is_fitted__(self):
        return getattr(self, "_is_fitted", False)

    def _auto(self, value, cpu, gpu):
        if value != "auto":
            return value
        return cpu if kind(self.fit_device_) == "cpu" else gpu

    def _chunk_cells(self):
        """Cells per piece of the cell stages: small pieces stay in the CPU cache (about 3x faster on
        wide tables), large pieces bound GPU memory. The predictions do not depend on it."""
        return self._auto(self.chunk_cells, CPU_CHUNK_CELLS_PER_THREAD * torch.get_num_threads(), GPU_CHUNK_CELLS)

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
        random_state = self.seed if self.random_state is None else self.random_state
        if isinstance(random_state, np.random.RandomState):
            random_state = random_state.randint(2**32)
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
        self._choose_backend(len(plans[0][0]), X.shape[1])
        if self.precision == "fp16" and kind(self.fit_device_) != "cuda":
            raise ValueError('precision="fp16" requires a CUDA/ROCm fit device.')
        self.precision_ = "fp16" if kind(self.fit_device_) == "cuda" and (
            self.precision == "fp16" or self.precision == "auto" and _fast_fp16(self.fit_device_) and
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

    def _build_members(self, X, y, plans):
        try:
            self._encode_members(X, y, plans)
        except MemoryError as exc:
            if kind(self.fit_device_) != "vulkan":
                raise
            # Drop partial contexts and unsubmitted work before a retry or a later fit.
            msg = str(exc)
            exc.__traceback__ = None
            self.members_.clear()
            eng = self.fit_net_.eng
            eng.ops.clear()
            eng.pending = 0.0
            eng.scratch.clear()
            eng.finish()
            self._use_cpu(msg)
            self._encode_members(X, y, plans)
        if kind(self.fit_device_) == "cuda":
            torch.cuda.synchronize(self.fit_device_)  # fit time includes the GPU work, not only its launch
        elif kind(self.fit_device_) == "vulkan":
            self.fit_net_.eng.finish()

    def _autocast(self):
        # No autocast context at all on the original fp32/CPU/Vulkan paths.
        return torch.autocast("cuda", dtype=torch.float16) if self.precision_ == "fp16" else nullcontext()

    def _clear_fp16_net(self):
        self.__dict__.pop("_fp16_net", None)
        self.__dict__.pop("_fp16_source", None)

    def __getstate__(self):
        state = super().__getstate__().copy()
        state.pop("_fp16_net", None)
        state.pop("_fp16_source", None)
        return state

    def _inference_net(self):
        """A lazy inference view: share all FP32 parameters except the Block projections.

        Casting once has the same rounding as autocast's FP32 -> FP16 cast. Keep the original
        network for retries and device moves. Direct eval-time weight mutation requires refit
        with a fresh model (as for the folded network itself). The view is cached per source
        network (_FP16_VIEWS): classifiers sharing one folded network share one view; a device
        move or a replaced parameter rebuilds it, an in-place weight edit does not.
        """
        net = self.fit_net_
        if (self.precision_ != "fp16" or kind(self.fit_device_) != "cuda" or
                not getattr(net, "is_folded", False) or not fuse_enabled("halfw")):
            return net
        if getattr(self, "_fp16_source", None) is not net:
            half = shared_fp16_view(net)
            self._fp16_net, self._fp16_source = half, net
        return self._fp16_net

    def _precision_fallback(self, block):
        self.n_precision_fallbacks_ += 1
        logging.getLogger("lightpfn").debug("Non-finite fp16 %s; retrying in fp32", block)

    def _encode_members(self, X, y, plans):
        with self._autocast():
            self._encode_members_impl(X, y, plans)

    def _encode_members_impl(self, X, y, plans):
        net = self._inference_net()
        group = self._group(len(plans[0][0]), X.shape[1])
        if kind(self.fit_device_) == "vulkan":
            group = min(group, self.fit_net_.train_capacity(len(plans[0][0]), X.shape[1]))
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
                if not _context_isfinite(ctx):
                    self._precision_fallback("context group")
                    with torch.autocast("cuda", enabled=False):
                        ctx = self.fit_net_.encode(Xt, yt, slots=st, n_classes=len(self.classes_),
                                                   chunk_cells=self._chunk_cells(), **kw)
                # FP32 caches allow a chunk to retry without re-encoding the training set.
                ctx = _to_device(ctx, tdev, float32=True)
            # (feature order, context): one estimator per entry as before, or (G, m) orders for a batch of G
            feats = part[0][1] if len(part) == 1 else np.stack([feats for _, feats, _, _ in part])
            self.members_.append((feats, ctx))

    def _choose_backend(self, n, m):
        """The network and device of this fit: the classifier's, or the CPU when a Vulkan device chosen by
        "auto" cannot hold one estimator's caches and scratch buffers."""
        self.fit_device_, self.fit_net_ = self.device_, self.net_
        if kind(self.device_) == "vulkan" and self.net_.train_capacity(n, m) < 1:
            self._use_cpu(f"{n} x {m} training cells exceed a Vulkan cache/scratch buffer limit; "
                          "lower max_context or use device='cpu'")

    def _use_cpu(self, msg):
        if not resolve_device_was_auto(self.device):
            raise MemoryError(msg)
        warnings.warn(msg + ": running this fit on the CPU", RuntimeWarning, stacklevel=3)
        if self.cpu_net_ is None:
            self.cpu_net_ = self.model_.folded() if self.fold else self.model_
        self.fit_device_, self.fit_net_ = "cpu", self.cpu_net_

    def _tensor_device(self):
        return "cpu" if kind(self.fit_device_) == "vulkan" else self.fit_device_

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
        step = bounded_query_rows(self.chunk_rows)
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

    def predict(self, X):
        probabilities = self.predict_proba(X)
        return self.classes_[probabilities.argmax(1)]

    @torch.inference_mode()
    def to(self, device):
        """Move a fitted classifier (network and encoded training contexts) to a PyTorch device, "cpu" or
        "cuda[:i]", and return it. The constructor's device parameter is unchanged; the next fit
        resolves it again. A classifier on the Vulkan backend cannot be moved: refit it instead."""
        check_is_fitted(self)
        requested = str(device).strip().lower()
        if kind(self.device_) == "vulkan" or kind(requested) == "vulkan":
            raise ValueError("Vulkan contexts live in GPU buffers; refit with the device you need.")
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


def _fast_fp16(device):
    """auto uses fp16 only where tensor cores / packed fp16 make it fast: NVIDIA compute capability 7.0+
    (and the P100, 6.0) or any ROCm GPU (gfx9+, all with packed fp16). Explicit precision="fp16" skips this."""
    if torch.version.hip is not None:
        return True
    major, minor = torch.cuda.get_device_capability(torch.device(device))
    return major >= 7 or (major, minor) == (6, 0)


def _floating_tensors(obj, path=()):
    if isinstance(obj, torch.Tensor) and obj.is_floating_point():
        yield path, obj
    elif dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        for f in dataclasses.fields(obj):
            yield from _floating_tensors(getattr(obj, f.name), path + (f.name,))
    elif isinstance(obj, dict):
        for key, value in obj.items():
            yield from _floating_tensors(value, path + (key,))
    elif isinstance(obj, (list, tuple)):
        for i, value in enumerate(obj):
            yield from _floating_tensors(value, path + (i,))


def _context_isfinite(ctx):
    checks = []
    activations = {}
    for path, tensor in _floating_tensors(ctx):
        # These two metadata arrays deliberately use +inf for missing values/padding.
        # Neither is an activation produced by autocast.
        if path == ("stats", "sorted"):
            padding = torch.arange(tensor.shape[-1], device=tensor.device) >= ctx.stats["cnt"][..., None]
            valid = torch.isfinite(tensor) | (padding & torch.isposinf(tensor))
        elif path == ("extra", "cat_table", "keys"):
            valid = torch.isfinite(tensor) | torch.isposinf(tensor)
        elif tensor.device.type == "cuda":
            if tensor.numel():
                activations.setdefault((tensor.device, tensor.dtype), []).append(tensor)
            continue
        else:
            valid = torch.isfinite(tensor)
        checks.append(valid.all())
    if activations:
        # The infinity norm is finite exactly when every activation is finite.
        # Multi-tensor reductions avoid three kernel launches per cache tensor;
        # float64 regression target units keep their dtype throughout the check.
        norms = [norm for group in activations.values() for norm in torch._foreach_norm(group, float("inf"))]
        checks.append(torch.isfinite(torch.stack(norms)).all())
    # Only the final boolean crosses to the host, once per estimator group.
    return bool(torch.stack(checks).all()) if checks else True


def resolve_device_was_auto(device):
    return device is None or str(device).strip().lower() == "auto"

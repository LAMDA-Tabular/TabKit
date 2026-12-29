"""Fit the checkpoint ensemble and evaluate the library's frozen networks."""

import os

import numpy as np
import torch
from joblib import Parallel, delayed
from sklearn.pipeline import make_pipeline

from ....batching import cuda_available_bytes, query_windows, request_batch_rows, run_with_oom_backoff
from ....callbacks import observe_members, observing_members, requesting_logits, retain_logits
from ....distributions import PredictiveDistribution
from ....inference.threads import bounded_jobs
from ....member_cache import MemberBatchCache, iter_member_batches
from ....preprocessing.ensemble import member_ranges
from ....postprocessing import bar_statistics, mean_array_members, mean_members, normalize_member_probabilities
from ....task import RegressionPrediction
from ..cache import cache_precision_options
from ..processing import _pack, _unpack
from ..runtime import PerformanceOptions
from ..scaling import SafePowerTransformer, wrap_with_safe_standard_scaler
from .members import TabEncoder
from .numerics import _generate_class_permutations
from .targets import (
    StandardizeTarget,
    transform_borders_one,
    translate_probs_across_borders,
)


class ReleaseEnsemble:
    fit_mode = "fit_preprocessors"
    member_caches = None
    cached_query_limit = None

    def __init__(
        self,
        heads,
        categorical,
        *,
        device="auto",
        random_state=0,
        n_estimators="auto",
        softmax_temperature="auto",
        average_before_softmax="auto",
        inference_precision="auto",
        ignore_pretraining_limits=False,
        fit_mode="fit_preprocessors",
        kv_cache_on_host=None,
        cache_content="kv",
        member_batch_size=1,
        memory_saving_mode="auto",
        enable_torch_compile=False,
        n_preprocessing_jobs=1,
    ):
        self.fit_mode = fit_mode
        self.member_caches = None
        if fit_mode == "fit_with_cache" and getattr(
            heads[0].config, "kv_cache_formats", ()
        ):
            self.cache_precision = heads[0].config.kv_cache_format
        elif fit_mode != "fit_preprocessors":
            raise ValueError(
                f"Unsupported TabPFN fit_mode {fit_mode!r} for this family"
            )
        self.network_config = heads[0].config.inference_config
        self.member_transforms = getattr(heads[0].config, "member_transforms", None)
        self.models_ = [head.network for head in heads]
        self.member_class = heads[0].release_member_class
        self.criterion = getattr(heads[0], "criterion", None)
        self.task = heads[0].task_type
        self.encoder = TabEncoder(self.network_config, categorical)
        self.n_estimators_ = (
            self.network_config["N_ESTIMATORS"]
            if n_estimators == "auto"
            else n_estimators
        )
        self.member_count = self.n_estimators_
        if self.member_count != "auto" and (
            not isinstance(self.member_count, int) or self.member_count < 1
        ):
            raise ValueError("n_estimators must be positive")
        self.cache_content = cache_content
        self.member_batch_size = member_batch_size
        self.kv_cache_on_host = kv_cache_on_host
        self.memory_saving_mode = memory_saving_mode
        self.enable_compile = enable_torch_compile
        self.seed = random_state
        policy = getattr(heads[0].config, "postprocessing", None)
        self.trim_fraction = policy.trim_fraction if policy is not None else 0.0
        self.member_reducer = policy.member_reducer if policy is not None else None
        self.temperature = (
            self.network_config["SOFTMAX_TEMPERATURE"]
            if softmax_temperature == "auto"
            else softmax_temperature
        )
        self.average_logits = (
            self.network_config.get("AVERAGE_BEFORE_SOFTMAX", False)
            if average_before_softmax == "auto"
            else average_before_softmax
        )
        if not (
            inference_precision in ("auto", "autocast")
            or inference_precision
            in (torch.float32, torch.float64, torch.float16, torch.bfloat16)
        ):
            raise ValueError(f"Unsupported inference_precision {inference_precision!r}")
        if self.temperature <= 0:
            raise ValueError("softmax_temperature must be positive")
        self.jobs = n_preprocessing_jobs
        self.ignore_limits = ignore_pretraining_limits
        self.precision = inference_precision
        self.to(device)

    def to(self, device):
        if device == "auto" or device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        for model in self.models_:
            dtype = self.precision if isinstance(self.precision, torch.dtype) else None
            model.to(device=self.device, dtype=dtype).eval()
        if self.member_caches is not None:
            self.member_caches = self.member_caches.moved(self.device)
        return self

    def _member_feature_schema(self):
        return self.encoder.cats, self.encoder.nonconstant

    def fit(self, x, y):
        self.member_caches = None
        self.cache_groups = []
        self.cached_query_limit = None
        config = self.network_config
        x = self.encoder.fit_transform(
            x, use_float32=getattr(self.member_class, "use_float32", None)
        )
        self.train_shape = x.shape
        if not self.ignore_limits:
            if (
                len(x) > config["MAX_NUMBER_OF_SAMPLES"]
                or x.shape[1] > config["MAX_NUMBER_OF_FEATURES"]
            ):
                raise ValueError(
                    "Table exceeds TabPFN checkpoint limits. Set ignore_pretraining_limits=True to override."
                )
            if (
                self.device.type == "cpu"
                and len(x) > config["MAX_CPU_SAMPLES"]
                and os.getenv("TABPFN_ALLOW_CPU_LARGE_DATASET", "").lower()
                not in {"1", "true"}
            ):
                raise ValueError(
                    "Large CPU table. Set ignore_pretraining_limits=True to override the checkpoint's CPU limit."
                )
        y = np.asarray(y)
        if self.member_count == "auto":
            width = min(
                v["max_features_per_estimator"] for v in config["PREPROCESS_TRANSFORMS"]
            )
            self.n_estimators_ = max(8, min(32, (x.shape[1] + width - 1) // width))
        n = self.n_estimators_
        seed = self.seed
        if isinstance(seed, np.random.RandomState):
            seed = int(seed.randint(np.iinfo(np.int32).max))
        elif seed is None or isinstance(seed, np.random.Generator):
            seed = int(np.random.default_rng(seed).integers(np.iinfo(np.int32).max))
        rng = np.random.default_rng(seed)
        # The release draws feature shifts before it draws class permutations,
        # including when the selected feature shuffle uses its own member seed.
        start = rng.integers(0, 1000)
        shifts = rng.choice(np.arange(start, start + n), size=n, replace=False)
        self.constant = None
        permutations = [None] * n
        transforms = [None] * n
        views = config["PREPROCESS_TRANSFORMS"]
        target_names = (
            config["REGRESSION_Y_PREPROCESS_TRANSFORMS"]
            if self.task == "regression"
            else [None]
        )
        pairs = [(view, target) for view in views for target in target_names]
        repeat, extra = divmod(n, len(pairs))
        assignments = [pair for pair in pairs for _ in range(repeat)] + pairs[:extra]
        # Assign the checkpoint's views and targets first. Editing a numeric rule
        # must not resample columns, categorical encoders or target transforms.
        if cycle := self.member_transforms:
            assignments = [
                ({**view, "name": cycle[i % len(cycle)]}, target)
                for i, (view, target) in enumerate(assignments)
            ]
        if self.task == "multiclass":
            self.classes_, y, self.class_counts = np.unique(
                y, return_inverse=True, return_counts=True
            )
            if len(self.classes_) > config["MAX_NUMBER_OF_CLASSES"]:
                raise ValueError("TabPFN checkpoint class limit exceeded")
            if config["CLASS_SHIFT_METHOD"] is None:
                # Members use a permutation in both label encoding and decoding.
                permutations = [np.arange(len(self.classes_))] * n
            else:
                permutations = _generate_class_permutations(
                    num_estimators=n,
                    class_shift_method=config["CLASS_SHIFT_METHOD"],
                    n_classes=len(self.classes_),
                    rng=rng,
                )
        else:
            self.center = float(y.mean())
            self.scale = float(y.std()) + StandardizeTarget.EPSILON
            if np.all(y == y[0]):
                self.constant = y[0]
                self.members = []
                return self
            for i, (_, name) in enumerate(assignments):
                if name is None or name == "none":
                    transforms[i] = make_pipeline(StandardizeTarget())
                elif name == "safepower":
                    transforms[i] = make_pipeline(
                        StandardizeTarget(),
                        wrap_with_safe_standard_scaler(
                            SafePowerTransformer(standardize=False)
                        ),
                        StandardizeTarget(),
                    )
                else:
                    raise ValueError(f"Unsupported TabPFN target transform {name!r}")
        pipeline_seed, feature_seed, _ = np.random.default_rng(seed).integers(
            0, np.iinfo(np.int64).max, 3
        )
        seeds = np.random.default_rng(pipeline_seed).integers(
            0, np.iinfo(np.int32).max, n
        )
        all_columns = np.arange(x.shape[1])
        members = [
            self.member_class(int(member_seed), all_columns, perm, target, view)
            for member_seed, perm, target, (view, _) in zip(
                seeds, permutations, transforms, assignments, strict=True
            )
        ]
        schema = self._member_feature_schema()
        widths = [
            member.prepare_input_feature_budget(x, schema, config, shift)
            for member, shift in zip(members, shifts, strict=True)
        ]
        cols = self.member_class.subsample_columns(
            widths,
            x,
            y,
            self.encoder.cats,
            self.task,
            config,
            np.random.default_rng(feature_seed),
        )
        for member, subset in zip(members, cols, strict=True):
            if subset is not None:
                member.indices = subset
        self.members = self._fit_members(members, x, y, schema, shifts)
        if self.fit_mode == "fit_with_cache":
            self._build_member_cache()
        return self

    def _build_member_cache(self):
        """Keep contiguous, equal-shape members together from prefill through replay."""
        cache = MemberBatchCache(stream_from_cpu=bool(self.kv_cache_on_host))
        self.member_features = []
        limit = self.member_batch_size
        if len(self.models_) != 1 or self.device.type == "mps" or not hasattr(self.member_class, "cache_inputs"):
            limit = 1
        budget = self.models_[0].member_batch_budget
        for run in member_ranges(self.members, None, group_key=lambda m: m.x.shape):
            rows, width = self.members[run.start].x.shape
            width += int(self.network_config.get("FINGERPRINT_FEATURE", False))
            size = min(limit, budget.member_limit(rows, width))
            while run:
                requested = min(size, len(run))
                state, actual = run_with_oom_backoff(
                    lambda count: self._encode_group(run[:count]),
                    requested, device=self.device,
                )
                if actual < requested:
                    limit = size = actual
                indices, run = run[:actual], run[actual:]
                cache.append(state)
                del state
                self.cache_groups.append(indices)
                if actual > 1:
                    cap = budget.row_limit(width) // actual
                    self.cached_query_limit = min(self.cached_query_limit or cap, cap)
        self.member_caches = cache

    @staticmethod
    def _stack_members(values):
        return values[0][:, None] if len(values) == 1 else torch.stack(values, dim=1)

    @torch.inference_mode()
    def _encode_group(self, indices):
        autocast = self.device.type == "cuda" and self.precision in ("auto", "autocast")
        model = self.models_[indices.start % len(self.models_)]
        members = self.members[indices.start:indices.stop]
        xs, ys, bounds = [], [], []
        for member in members:
            if hasattr(member, "cache_inputs"):
                x, y, stats = member.cache_inputs(self.device, self.network_config)
            else:
                x, y = member.tensors(None, self.device, self.network_config)
                stats = None
            xs.append(x)
            ys.append(y)
            bounds.append(stats)
        x = self._stack_members(xs)
        y = self._stack_members(ys)
        del xs, ys
        if isinstance(self.precision, torch.dtype):
            x = x.to(self.precision)
        with torch.autocast(self.device.type, enabled=autocast):
            cache = model.encode_support(
                x, y.to(x.dtype), self.task,
                performance_options=self._performance_options(0, autocast, len(indices)),
            )
        state = {"network": _pack(cache), "bounds": bounds, "targets": y}
        self.cache_type = type(cache)
        # Keep inputs until the whole forward succeeds so a narrower retry can rebuild it.
        for member in members:
            if hasattr(member, "cache_inputs"):
                member.x = member.y = None
            self.member_features.append(x.shape[-1])
        return state

    @torch.inference_mode()
    def _cached_scores(self, indices, state, queries, options, autocast):
        model = self.models_[indices.start % len(self.models_)]
        y = state["targets"]
        cache = _unpack(state["network"], self.cache_type)
        for query, option in zip(queries, options, strict=True):
            xs = []
            for index, bounds in zip(indices, state["bounds"], strict=True):
                member = self.members[index]
                if hasattr(member, "query_tensor"):
                    x = member.query_tensor(query, self.device, self.network_config, bounds)
                else:
                    both, _ = member.tensors(query, self.device, self.network_config)
                    x = both[len(y):]
                xs.append(x)
            x = self._stack_members(xs)
            del xs
            if isinstance(self.precision, torch.dtype):
                x = x.to(self.precision)
            with torch.autocast(self.device.type, enabled=autocast):
                logits = model.decode_query(
                    x, cache, labels=y.to(x.dtype), task_type=self.task, performance_options=option
                )
            yield self._scores(logits)

    def _cached_member_batches(self, queries, options, autocast):
        for indices, state in iter_member_batches(
            self.cache_groups, cache=self.member_caches, device=self.device
        ):
            outputs = self._cached_scores(indices, state, queries, options, autocast)
            if len(indices) == 1:
                yield self.members[indices.start], (scores[:, 0] for scores in outputs)
                continue
            # Return one sequence of query chunks per member in the original reduction order.
            per_member = zip(*(scores.unbind(1) for scores in outputs), strict=True)
            for index, batches in zip(indices, per_member, strict=True):
                yield self.members[index], iter(batches)

    def _has_cached_members(self):
        return self.member_caches is not None

    def _output_windows(self, frame, output_values_per_row):
        """Yield members in release order, with one score tensor per original query batch."""
        size = request_batch_rows(self.cached_query_limit)
        if size is None or len(frame) <= size or not self._has_cached_members():
            yield 1, ((member, (scores,)) for member, scores in self.outputs(frame))
            return
        autocast = self.device.type == "cuda" and self.precision in ("auto", "autocast")
        # Bound the encoded query tables and the unfinished ensemble reductions.
        # A window always includes at least one full forward batch.
        if self.task == "regression":
            output_values_per_row *= max(map(len, self.cache_groups), default=1)
        bytes_per_row = 8 * (len(self.encoder.modalities) + output_values_per_row)
        for window in query_windows(len(frame), size, bytes_per_row=bytes_per_row, device=self.device):
            queries = [self.encoder.transform(getattr(frame, "iloc", frame)[batch]) for batch in window]
            options = [self._performance_options(len(q), autocast) for q in queries]
            yield len(queries), self._cached_member_batches(queries, options, autocast)

    def _scores(self, logits):
        if logits.dtype in (torch.float16, torch.bfloat16):
            logits = logits.float()
        if self.task == "multiclass" and requesting_logits():
            return logits
        return logits / self.temperature

    def _fit_members(self, members, x, y, schema, shifts):
        return Parallel(n_jobs=bounded_jobs(self.jobs), prefer="threads")(
            delayed(m.fit)(
                x, y, schema, config=self.network_config, shift=shift, task=self.task
            )
            for m, shift in zip(members, shifts, strict=True)
        )

    def _performance_options(self, query_rows, autocast, members=None):
        save_memory = self.memory_saving_mode
        if save_memory == "auto":
            if members is None:
                members = max(map(len, self.cache_groups), default=1)
            train_rows, columns = self.train_shape
            cells = (train_rows + query_rows) * columns * members
            if self.device.type == "cuda":
                free = cuda_available_bytes(self.device)
                dtype = (
                    self.precision
                    if isinstance(self.precision, torch.dtype)
                    else torch.float32
                )
                element_bytes = 2 if autocast else dtype.itemsize
                save_memory = cells > 6_000_000 * (2 / element_bytes) * (free / 80e9)
            else:
                save_memory = self.device.type != "cpu" or cells > 200_000
        return PerformanceOptions(
            save_peak_memory_factor=8 if save_memory else None,
            enable_torch_compile=self.enable_compile,
            store_icl_repr=self.cache_content == "repr",
            **(
                cache_precision_options(self.cache_precision, self.device)
                if self.fit_mode == "fit_with_cache"
                else {}
            ),
        )

    @torch.inference_mode()
    def outputs(self, frame):
        query = self.encoder.transform(frame)
        i = 0
        autocast = self.device.type == "cuda" and self.precision in ("auto", "autocast")
        options = self._performance_options(len(query), autocast)
        if self._has_cached_members():
            for member, scores in self._cached_member_batches([query], [options], autocast):
                yield member, next(scores)
            return
        while i < len(self.members):
            member = self.members[i]
            model = self.models_[i % len(self.models_)]
            budget = model.member_batch_budget
            rows, columns = member.x.shape
            rows += len(query)
            count = (
                budget.member_limit(rows, columns)
                if len(self.models_) == 1
                else 1
            )
            xs, ys = [], []
            for other in self.members[i : i + count]:
                if other.x.shape != member.x.shape or other.view != member.view:
                    break
                x, y = other.tensors(query, self.device, self.network_config)
                xs.append(
                    x.to(self.precision)
                    if isinstance(self.precision, torch.dtype)
                    else x
                )
                ys.append(y.to(xs[-1].dtype))
            with torch.autocast(self.device.type, enabled=autocast):
                logits = model(
                    self._stack_members(xs),
                    self._stack_members(ys),
                    self.task,
                    performance_options=options,
                )
            for offset, output in enumerate(logits.unbind(1)):
                yield self.members[i + offset], self._scores(output)
            i += len(xs)


class ClassificationEnsemble(ReleaseEnsemble):
    def __init__(self, *args, balance_probabilities=False, **kwargs):
        self.balance_probabilities = balance_probabilities
        super().__init__(*args, **kwargs)

    def predict_proba(self, frame):
        if not len(frame):
            return np.empty((0, len(self.classes_)))
        parts = []
        output_width = len(self.members) * len(self.classes_)
        for count, members in self._output_windows(frame, output_width):
            logits = [[] for _ in range(count)]
            for member, batches in members:
                for batch, scores in zip(logits, batches, strict=True):
                    batch.append(scores[:, member.permutation])
            parts.extend(self._probabilities(torch.stack(batch)) for batch in logits)
        return parts[0] if len(parts) == 1 else np.concatenate(parts)

    def _probabilities(self, logits):
        raw = requesting_logits()
        if raw:
            retain_logits(logits)
            logits = logits / self.temperature
        if self.average_logits:
            probs = mean_members(logits, reducer=self.member_reducer, kind=None if raw else "logits").softmax(-1)
        else:
            probs = mean_members(logits.softmax(-1), reducer=self.member_reducer, kind="probabilities")
            if self.member_reducer:
                probs = normalize_member_probabilities(probs)
        if self.balance_probabilities:
            probs = probs / probs.new_tensor(self.class_counts)
        values = probs.cpu().numpy()
        return values / values.sum(1, keepdims=True)

    def predict(self, frame):
        return self.classes_[self.predict_proba(frame).argmax(1)]


class RegressionEnsemble(ReleaseEnsemble):
    def predict(self, frame):
        return self._statistics(frame, ())[:, 0]

    def predict_distribution(self, frame, levels):
        buckets = []
        stats = self._statistics(frame, levels, buckets=buckets)
        law = PredictiveDistribution.concatenate(buckets) if buckets else None
        return RegressionPrediction(stats[:, 0], stats[:, 1:], tuple(levels), law)

    def _statistics(self, frame, quantiles, *, buckets=None):
        if self.constant is not None or not len(frame):
            return np.full(
                (len(frame), 1 + len(quantiles)), self.constant or 0.0, dtype=float
            )
        borders = self.criterion.borders.to(self.device) if self.criterion is not None else self.models_[0].regression_borders
        grid = borders.detach().cpu().numpy()
        parts = []
        for count, members in self._output_windows(frame, len(grid) - 1):
            # Pool decoded member statistics only when explicitly requested.
            reduce_members = self.trim_fraction or self.member_reducer
            totals = [[] for _ in range(count)] if reduce_members else [None] * count
            observed = [[] for _ in range(count)] if not reduce_members and observing_members() else None
            for member, batches in members:
                mask, reverse, source = transform_borders_one(
                    grid,
                    member.target,
                    znorm_mean=self.center,
                    znorm_std=self.scale,
                    repair_nan_borders_after_transform=True,
                )
                source = torch.as_tensor(source, device=borders.device)
                mask = None if mask is None else torch.as_tensor(mask, device=borders.device)
                for i, logits in enumerate(batches):
                    if reverse:
                        logits = logits.flip(-1)
                    if mask is not None:
                        logits = logits.masked_fill(mask, -torch.inf)
                    probs = translate_probs_across_borders(logits, frm=source, to=borders)
                    value = probs.log() if self.average_logits else probs
                    if observed is not None:
                        observed[i].append(value.cpu())
                    if reduce_members:
                        totals[i].append(self._decode(value, borders, quantiles))
                    else:
                        totals[i] = value if totals[i] is None else totals[i] + value
            for i, total in enumerate(totals):
                if observed is not None:
                    observe_members(torch.stack(observed[i]), "log_bucket_probabilities" if self.average_logits else "bucket_probabilities")
                if reduce_members:
                    parts.append(mean_array_members(
                        total, self.trim_fraction, reducer=self.member_reducer,
                        kind="mean_and_quantiles" if quantiles else "mean", quantile_levels=quantiles,
                    ))
                else:
                    parts.append(self._decode(total / len(self.members), borders, quantiles, buckets))
        return parts[0] if len(parts) == 1 else np.concatenate(parts)

    def _decode(self, combined, borders, quantiles, buckets=None):
        logits = combined if self.average_logits else combined.log()
        # The release uses a matrix-vector product for the expectation. Row-wise
        # sums accumulate in a different order on the 5,000-bucket grid.
        width = borders.diff()
        centers = borders[:-1] + width / 2
        half = torch.distributions.HalfNormal(torch.tensor(1.0, dtype=borders.dtype))
        tail = width[[0, -1]] * (
            half.mean / half.icdf(torch.tensor(0.5, dtype=borders.dtype))
        )
        centers[0], centers[-1] = borders[1] - tail[0], borders[-2] + tail[1]
        probabilities = logits.to(centers.dtype).softmax(-1)
        mean = probabilities @ centers
        if buckets is not None:
            buckets.append(PredictiveDistribution.from_buckets(
                borders.detach().cpu().double().numpy() * self.scale + self.center,
                probabilities.detach().cpu().numpy(),
            ))
        stats = mean[:, None]
        if quantiles:
            stats = torch.cat(
                (stats, bar_statistics(logits, borders, quantiles)[:, 1:]), dim=1
            )
        return stats.cpu().numpy().astype(np.float64) * self.scale + self.center

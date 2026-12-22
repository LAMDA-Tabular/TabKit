"""Fit Inpriora's rank-aware member views and reuse their independently owned caches."""

from contextlib import nullcontext
from dataclasses import dataclass

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

from ...callbacks import observe_members, observing_members
from ...context import CacheBlock, ManagedCache
from ...distributions import PredictiveDistribution
from ...modeling_outputs import fitted_tensor_output
from ...preprocessing.ensemble import member_feature_counts
from ...tab_tensor import TabTensor, is_cuda_table
from ...member_cache import MemberBatchCache, context_groups, iter_group_queries
from ...nn.attention import group_setting
from ...postprocessing import (
    align_class_logits,
    classification_probabilities,
    mean_members,
    normalize_probabilities,
)
from ...preprocessing.sklearn import TransformToNumerical, encode_ordinal_table, fit_ordinal_table
from ...processing_config import PostprocessingConfig
from ...task import (
    DEFAULT_QUANTILES,
    ClassificationPrediction,
    RegressionPrediction,
    TabSchema,
    context_labels,
    regression_targets,
    quantile_levels,
)
from .configuration_inpriora import DEFAULT_TARGETS
from .layers.cache import LayerInputCache, StackCache
from .layers.distribution import GridProjector
from .layers.runner import InferenceRunner
from .features.encode import InputEncoder
from .features.ensemble import EnsembleBuilder
from .features.target import inverse_transform_borders, make_target_transform


@dataclass
class TargetView:
    values: np.ndarray | None
    projector: GridProjector
    cancel: np.ndarray | None


class InprioraContext(ManagedCache):
    def __init__(
        self,
        owner,
        x,
        y,
        categorical,
        *,
        cache,
        stream_from_cpu,
        norm_methods=None,
        feature_shuffle="latin",
        class_shuffle="shift",
        outlier_threshold=4.0,
        temperature=1.0,
        average_logits=True,
        many_class=True,
        target_transforms=DEFAULT_TARGETS,
        amp=True,
        verbose=False,
    ):
        if cache not in (True, False, "kv", "repr"):
            raise ValueError("cache must be True, False, 'kv', or 'repr'")
        self.owner, self.amp = owner, amp
        self.schema, frame = TabSchema.fit_array(x, categorical, preserve_mixed=True)
        cfg = owner.config
        self.quantized_kv = group_setting(cfg.kv_cache_dtype, "icl") != "native"
        if self.quantized_kv and cache == "repr":
            raise ValueError("ICL KV quantization requires cache='kv'")
        self.policy = cfg.postprocessing or PostprocessingConfig(
            temperature=temperature, average_logits=average_logits
        )
        self.classes = self.constant = None
        self.caches = {}
        self.targets = {}
        self.kind = "support"
        if owner.task == "classification":
            self.classes, y = np.unique(
                context_labels(y, len(frame)), return_inverse=True
            )
            if len(self.classes) > owner.network.config.native_classes:
                if not many_class:
                    raise ValueError(
                        "Class count exceeds the checkpoint's native limit"
                    )
                cache = False
        else:
            y = regression_targets(y, len(frame)).astype(np.float32)
            if np.all(y == y[0]):
                self.constant = y[0]
                return
            self.scaler = StandardScaler()
            y = self.scaler.fit_transform(y[:, None]).ravel()
        preprocessing = cfg.preprocessing
        self.encoder = (
            TransformToNumerical(verbose)
            if preprocessing and preprocessing.input_encoding == "ordinal"
            else InputEncoder(verbose)
        )
        self.encoder, values = fit_ordinal_table(self.encoder, self._input(frame), self.schema)
        self.ensemble = EnsembleBuilder(
            self.classes is not None,
            cfg.num_estimators,
            norm_methods,
            feature_shuffle,
            class_shuffle,
            outlier_threshold,
            cfg.seed,
            self._transform_device(),
            preprocessing=preprocessing,
        ).fit(values, y)
        self.ensemble.X_ = None  # Fitted rank references and transformed rows suffice.
        self.member_features = member_feature_counts(self.ensemble)
        if self.classes is None:
            self._fit_targets(y, target_transforms)
        if cache:
            mode = "kv" if cache is True else cache
            modes = set()
            for method, (features, labels, *ranks) in self._views(
                None, "train"
            ).items():
                groups = MemberBatchCache(stream_from_cpu=stream_from_cpu)
                self.caches[method] = groups
                labels = self._labels(method, labels)
                self._build_groups(groups, features, labels, ranks, mode, modes)
            self.kind = next(iter(modes)) if len(modes) == 1 else "context_states"
            self.ensemble.y_ = self.ensemble.train_rank_ = None
            for pipeline in self.ensemble.preprocessors_.values():
                pipeline.X_transformed_ = None
            for group in self.targets.values():
                for view in group:
                    view.values = None

    @property
    def device(self):
        return next(self.owner.parameters()).device

    def _transform_device(self):
        return str(self.device) if self.device.type == "cuda" else None

    def _input(self, frame):
        # The TabArena wrapper treats infinite numerical cells as missing.
        if isinstance(frame, TabTensor):
            return frame.finite_or_missing()
        if isinstance(frame, np.ndarray):
            infinite = np.isinf(frame)
            return np.where(infinite, np.nan, frame) if infinite.any() else frame
        numeric = frame.select_dtypes(include="number")
        if (
            numeric.shape[1]
            and np.isinf(numeric.to_numpy(dtype=float, na_value=np.nan)).any()
        ):
            frame = frame.copy()
            frame[numeric.columns] = numeric.replace([np.inf, -np.inf], np.nan)
        return frame

    def _views(self, values, mode):
        return self.ensemble.transform(
            values, mode=mode, return_ranks=self.owner.network.config.rank_channel
        )

    def _fit_targets(self, y, methods):
        if not methods:
            raise ValueError("target_transforms must contain at least one entry")
        borders = self.owner.network.bucket_distribution.borders.detach().cpu()
        fitted = {}
        for method, configs in self.ensemble.ensemble_configs_.items():
            full, extra = divmod(len(configs), len(methods))
            names = [name for name in methods for _ in range(full)] + list(
                methods[:extra]
            )
            group = []
            for name in names:
                if name not in fitted:
                    transform = make_target_transform(name)
                    values, grid, cancel = y, borders.numpy(), None
                    if transform is not None:
                        values = transform.fit_transform(y[:, None]).ravel()
                        grid, cancel = inverse_transform_borders(grid, transform)
                    fitted[name] = TargetView(
                        values, GridProjector(torch.as_tensor(grid), borders), cancel
                    )
                group.append(fitted[name])
            self.targets[method] = group

    def _labels(self, method, encoded):
        return (
            np.stack([v.values for v in self.targets[method]])
            if self.classes is None
            else encoded
        )

    def _tensor(self, values):
        return torch.as_tensor(values, dtype=torch.float32, device=self.device)

    def _build_groups(self, groups, features, labels, ranks, mode, modes):
        runner = InferenceRunner(self.device, self.amp)
        size = self.owner.config.estimator_batch_size or len(features)
        start = 0
        while start < len(features):
            part = slice(start, start + size)
            try:
                with runner.context():
                    cache = self.owner.network.build_cache(
                        self._tensor(features[part]),
                        self._tensor(labels[part]),
                        mode,
                        self._tensor(ranks[0][part]) if ranks else None,
                    )
                if groups.stream_from_cpu and isinstance(cache.icl, StackCache):
                    cache.icl = cache.icl.for_host_offload()
                groups.append(cache)
                del cache
            except torch.OutOfMemoryError:
                if size > 1:
                    size = max(1, size // 2)
                elif mode == "kv" and not self.quantized_kv:
                    mode = "repr"
                elif mode == "repr":
                    # Last resort: store one embedding and replay the full ICL stack.
                    mode = "row_representation"
                else:
                    raise
                continue
            modes.add(mode)
            width = min(size, len(features) - start)
            self.max_query_group_size = max(self.max_query_group_size or 0, width)
            start += size

    def staging_caches(self):
        return self.caches.values()

    def cache_blocks(self):
        offset = 0
        for method, group in self.caches.items():
            for cache in group.resident_batches():
                count = cache.context_shape[0]
                members = tuple(range(offset, offset + count))
                for component, stack in (
                    ("column_attention", cache.column),
                    ("refiner_attention", cache.refiner),
                    ("row_attention", cache.icl),
                ):
                    if isinstance(stack, LayerInputCache):
                        for layer, entry in stack.kv.items():
                            yield CacheBlock("row_representation", entry, members, layer, method)
                    elif stack is not None:
                        for layer in range(len(stack)):
                            yield CacheBlock(
                                component, stack[layer], members, layer, method
                            )
                yield CacheBlock("frequencies", cache.frequencies, members, name=method)
                if cache.context_rows is not None:
                    yield CacheBlock(
                        "row_representation", cache.context_rows, members, name=method
                    )
                offset += count

    def move_cache(self, device):
        self.caches = {
            name: groups.moved(device) for name, groups in self.caches.items()
        }
        # Preprocessing follows the model's execution device, independently of KV residency.
        if hasattr(self, "ensemble"):
            target = self._transform_device()
            self.ensemble.yeojohnson_device = target
            for pipeline in self.ensemble.preprocessors_.values():
                if hasattr(pipeline, "yeojohnson_device"):
                    pipeline.yeojohnson_device = target
        for group in self.targets.values():
            for view in group:
                if not view.projector.identity:
                    view.projector._cache.clear()

    def _outputs(self, batches, *, sum_buckets):
        """Replay each staged cache across the query batches before advancing it."""
        runner = InferenceRunner(self.device, self.amp)
        for method in batches[0]:
            groups = context_groups(
                self.caches[method].iter_on(self.device) if self.caches else None,
                support_members=len(batches[0][method][0]) if not self.caches else None,
            )
            for group, cache, index, batch in iter_group_queries(groups, batches):
                for members, logits in self._group_outputs(
                    batch[method], method, cache, group.start, len(group), runner, sum_buckets
                ):
                    yield index, method, members, logits
                del cache

    def _group_outputs(self, view, method, cache, offset, count, runner, sum_buckets):
        network = self.owner.network
        features, *args = view
        labels = None if cache is not None else self._labels(method, args.pop(0))
        ranks = args[0] if args else None
        size = min(self.owner.config.estimator_batch_size or count, count)
        start = 0
        while start < count:
            stop = min(count, start + size)
            members = slice(offset + start, offset + stop)
            try:
                x = self._tensor(features[members])
                rank = None if ranks is None else self._tensor(ranks[members])
                with runner.context():
                    if cache is None:
                        logits = network(
                            x,
                            self._tensor(labels[members]),
                            ranks=rank,
                            temperature=self.policy.temperature,
                        )
                        if sum_buckets:
                            logits = self._bucket_sum(logits, method, members)
                    else:
                        subset = cache.slice_batch(start, stop)
                        if (
                            self.device.type == "cpu"
                            and subset.column.keys.dtype != torch.float32
                        ):
                            subset = subset.to(self.device, torch.float32)

                        def block(a, b):
                            output = network.predict_query(
                                x[:, a:b],
                                subset,
                                None if rank is None else rank[:, a:b],
                            )
                            if sum_buckets:
                                return self._bucket_sum(output, method, members)
                            return output

                        logits = runner.run_row_blocks(block, x.shape[1])
            except torch.OutOfMemoryError:
                if size == 1:
                    raise
                size = max(1, size // 2)
                continue
            yield members, logits.float()
            start = stop

    def _aligned(self, outputs):
        for method, members, logits in outputs:
            patterns = self.ensemble.class_shuffles_[method][members]
            yield align_class_logits(logits, patterns).double()

    def _projected(self, logits, method, members):
        for raw, target in zip(logits, self.targets[method][members], strict=True):
            raw = raw.float() / self.policy.temperature
            if target.cancel is not None:
                raw = raw.masked_fill(
                    torch.as_tensor(target.cancel, device=raw.device), -torch.inf
                )
            yield target.projector.project(raw)

    def _bucket_sum(self, logits, method, members):
        # Reduce each query block before retaining it. The release has 5,000
        # buckets per row per member. Only the shared-grid sum survives replay.
        probabilities = self._projected(logits, method, members)
        total = next(probabilities)
        for member in probabilities:
            total = total + member if total.requires_grad else total.add_(member)
        return total.unsqueeze(0)

    def _query_views(self, frame, *, tensor):
        part = self._input(frame)
        values = encode_ordinal_table(self.encoder, part, self.schema, tensor=tensor)
        return self._views(values, "test" if self.caches else "both")

    def predict_tensor(self, x):
        if not self.caches:
            raise NotImplementedError("Inpriora tensor queries require a fixed, nonconstant cached fit")
        frame = self.schema.tensor_query(x)
        views = self._query_views(frame, tensor=True)
        outputs = self._outputs(
            [views],
            sum_buckets=(
                self.classes is None
                and self.owner.config.postprocessing is None
                and not observing_members()
            ),
        )
        scores = self._decode(
            ((method, members, logits) for _, method, members, logits in outputs),
            (), point_only=True, tensor=True,
        )
        return fitted_tensor_output(scores, self.classes)

    def predict_point(self, x):
        return self.predict(x, point_only=True)

    def predict_point_batched(self, x, *, query_batch_size):
        return self.predict(x, point_only=True, query_batch_size=query_batch_size)

    @torch.no_grad()
    def predict(
        self, x, *, levels=DEFAULT_QUANTILES, point_only=False, query_batch_size=None
    ):
        frame = self.schema.align_array(x, preserve_mixed=True, keep_device=bool(self.caches))
        rows = len(frame)
        if self.classes is None:
            levels = quantile_levels(levels)
        if not rows or self.constant is not None:
            if self.classes is not None:
                return ClassificationPrediction(
                    np.empty((0, len(self.classes))), self.classes.copy()
                )
            fill = 0 if self.constant is None else self.constant
            if point_only:
                return np.full(rows, fill)
            return RegressionPrediction(
                np.full(rows, fill), np.full((rows, len(levels)), fill), levels
            )

        size = (
            self.owner.config.query_batch_size
            if query_batch_size is None
            else query_batch_size
        )
        if size is not None and (type(size) is not int or size < 1):
            raise ValueError("query_batch_size must be a positive integer")
        size = rows if size is None else size
        sum_buckets = self.classes is None and self.owner.config.postprocessing is None and not observing_members()
        member_first = bool(self.caches) and self.owner.config.cache_traversal == "member_first"
        row_bytes = 0
        if rows > size and member_first:
            # Bound the window on the query device. Tensor views can carry
            # float64 features plus float32 ranks. Host arrays use float32.
            members = self.ensemble.n_estimators_actual
            feature_bytes = 12 if is_cuda_table(frame) else 8
            width = (
                len(self.classes)
                if self.classes is not None
                else self.owner.network.config.regression_buckets
            )
            row_bytes = feature_bytes * members * frame.shape[1] + 4 * width * (
                1 if sum_buckets else members
            )
        # Keep regression feature processing and target decoding in their release
        # precision. The network enters its own autocast scope per forward.
        execution = (
            torch.autocast(self.device.type, enabled=False)
            if self.classes is None
            else nullcontext()
        )
        with execution:
            return self.predict_windows(
                rows,
                size,
                lambda window: self._predict_window(
                    frame, window, levels, point_only, sum_buckets
                ),
                bytes_per_row=row_bytes,
                device=self.device if is_cuda_table(frame) else None,
                member_first=member_first,
            )

    def _predict_window(self, frame, window, levels, point_only, sum_buckets):
        tensor = bool(self.caches) and is_cuda_table(frame)
        rows = getattr(frame, "iloc", frame)
        batches = [self._query_views(rows[batch], tensor=tensor) for batch in window]
        outputs = self._outputs(batches, sum_buckets=sum_buckets)
        if len(batches) == 1:
            yield self._decode(
                ((method, members, logits) for _, method, members, logits in outputs),
                levels,
                point_only,
            )
            return

        # Keep intermediate scores alongside the bounded query window.
        storage = self.device if tensor else "cpu"
        if sum_buckets:
            sums = [None] * len(batches)
            for index, _, _, logits in outputs:
                if sums[index] is None:
                    sums[index] = logits[0].to(storage, copy=True)
                else:
                    sums[index].add_(logits[0].to(storage))
            for total in sums:
                yield self._decode_sum(total.to(self.device), levels, point_only)
            return

        # Decode one original query batch at a time.
        scores = [[] for _ in batches]
        for index, method, members, logits in outputs:
            scores[index].append((method, members, logits.to(storage)))
        for group in scores:
            outputs_on_device = (
                (method, members, logits.to(self.device))
                for method, members, logits in group
            )
            yield self._decode(outputs_on_device, levels, point_only)

    def _decode(self, outputs, levels, point_only, *, tensor=False):
        if self.classes is not None:
            probs = classification_probabilities(
                self._aligned(outputs), self.policy
            ).clamp_min(1e-12)
            values = normalize_probabilities(probs)
            return values if tensor else ClassificationPrediction(values.cpu().numpy(), self.classes.copy())
        dist = self.owner.network.bucket_distribution
        if self.owner.config.postprocessing is not None:
            # A common quantile policy pools member quantiles in original target units.
            grid = torch.arange(1, dist.num_buckets + 1, device=self.device) / (
                dist.num_buckets + 1
            )
            quantiles = (
                dist.quantile(p.clamp_min(1e-30).log(), grid)[None]
                for method, members, logits in outputs
                for p in self._projected(logits, method, members)
            )
            pooled = mean_members(
                quantiles,
                self.policy.trim_fraction,
                reducer=self.policy.member_reducer,
                kind="standardized_quantiles",
            )
            pooled = pooled * float(self.scaler.scale_[0]) + float(self.scaler.mean_[0])
            if point_only:
                point = pooled.mean(-1)
                return point if tensor else point.cpu().numpy()
            return RegressionPrediction.from_quantile_grid(
                pooled, levels, tails=self.policy.quantile_tails
            )
        total = None
        captured = [] if observing_members() else None
        for method, members, group in outputs:
            if captured is not None:
                # Match the normal order of summation within and across staged groups.
                values = list(self._projected(group, method, members))
                captured.extend(values if tensor else (v.cpu() for v in values))
                contribution = values[0].clone()
                for value in values[1:]:
                    contribution.add_(value)
            else:
                contribution = group[0]
            total = contribution.clone() if total is None else total.add_(contribution)
        if captured is not None:
            observe_members(torch.stack(captured), "bucket_probabilities")
        return self._decode_sum(total, levels, point_only, tensor=tensor)

    def _decode_sum(self, total, levels, point_only, *, tensor=False):
        dist = self.owner.network.bucket_distribution
        mixture = total / self.ensemble.n_estimators_actual
        if point_only:
            point = dist.mean(mixture.clamp_min(1e-30).log())
            if tensor:
                return point * float(self.scaler.scale_[0]) + float(self.scaler.mean_[0])
            return self.scaler.inverse_transform(point.cpu().numpy()[:, None]).ravel()
        logits = mixture.clamp_min(1e-30).log()
        stats = dist.summarize(logits, ["mean", "quantiles"], list(levels))

        def restore(tensor):
            a = tensor.cpu().numpy()
            return self.scaler.inverse_transform(a.reshape(-1, 1)).reshape(a.shape)

        law = PredictiveDistribution.from_buckets(
            restore(dist.borders.double()), logits.float().softmax(-1).cpu().numpy()
        )
        return RegressionPrediction(
            restore(stats["mean"]), restore(stats["quantiles"]), levels, law
        )

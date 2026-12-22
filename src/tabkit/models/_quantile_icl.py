"""Shared fitted contexts for column/row ICL networks with quantile regression heads."""

from copy import deepcopy

import numpy as np
import torch
from torch.utils._pytree import tree_map_only
from sklearn.preprocessing import StandardScaler

from ..context import CacheBlock, MemberBatchContext
from ..inference.threads import prediction_threads
from ..tab_tensor import TabTensor, is_cuda_table
from ..modeling_outputs import fitted_tensor_output
from ..prepared_query import PreparedQuery
from ..preprocessing.ensemble import member_feature_counts
from ..preprocessing.sklearn import TransformToNumerical, encode_ordinal_table, fit_ordinal_table
from ..callbacks import observe_members, observing_members, requesting_logits, retain_logits
from ..postprocessing import (
    align_class_logits,
    classification_probabilities,
    decode_class_mean,
    mean_aligned_class_scores,
)
from ..postprocessing import QuantileToDistribution, quantile_statistics, mean_members
from ..task import (
    DEFAULT_QUANTILES,
    ClassificationPrediction,
    RegressionPrediction,
    TabSchema,
    context_labels,
    regression_targets,
    quantile_levels,
)
from ..preprocessing.grouped_views import EnsembleGenerator


def stage_config(
    config_class,
    device,
    shape,
    *,
    use_amp="auto",
    use_fa3="auto",
    offload_mode="auto",
    disk_offload_dir=None,
    use_temp_offload=False,
    memory_budget_mb=None,
    verbose=False,
    inference_config=None,
):
    if inference_config is not None and not isinstance(inference_config, dict):
        return inference_config
    rows, columns = shape
    small = rows < 1024 and columns < 60
    if use_amp == "auto":
        use_amp = device.type != "cpu" and not small
    if use_fa3 == "auto":
        use_fa3 = (
            device.type == "cuda" and not small and (not use_amp or rows >= 10_240)
        )
    defaults = dict(device=device, use_amp=use_amp, use_fa3=use_fa3, verbose=verbose)
    if memory_budget_mb is not None:
        defaults["memory_budget_mb"] = memory_budget_mb
    stages = {
        name: dict(defaults) for name in ("COL_CONFIG", "ROW_CONFIG", "ICL_CONFIG")
    }
    if use_temp_offload and disk_offload_dir is None:
        from tempfile import gettempdir

        disk_offload_dir = gettempdir()  # The stage creates a unique file per spill.
    stages["COL_CONFIG"].update(offload=offload_mode, disk_offload_dir=disk_offload_dir)
    for name, options in (inference_config or {}).items():
        stages[name].update(options)
    config = config_class()
    config.update_from_dict(stages)
    return config


class QuantileICLContext(MemberBatchContext):
    """Grouped table views and quantile heads with family-specific KV and cell types."""

    keep_support_for_query_mask = False
    default_postprocessing = None

    @property
    def member_features(self):
        return member_feature_counts(self.recipe)

    def make_encoder(self):
        return TransformToNumerical()

    def recipe_options(self):
        return {}

    def cell_options(self, shuffles):
        return {}

    def __getstate__(self):
        # Per-device schedulers are derived from the owner on the serving machine.
        return {
            k: v
            for k, v in self.__dict__.items()
            if k not in ("network", "stage", "_execution_device")
        }

    @classmethod
    def create(
        cls, owner, x, y, categories, *, cache, stream_from_cpu=False, **options
    ):
        return cls(
            owner,
            x,
            y,
            categories,
            cache=cache,
            stream_from_cpu=stream_from_cpu,
            **options,
        )

    @torch.no_grad()
    def __init__(
        self,
        owner,
        x,
        y,
        categories,
        *,
        cache,
        stream_from_cpu=False,
        norm_methods=None,
        exclusive_network=False,
        feat_shuffle_method="latin",
        class_shuffle_method="shift",
        outlier_threshold=4.0,
        softmax_temperature=0.9,
        average_logits=True,
        support_many_classes=True,
        require_cache=False,
        n_jobs=None,
        **stage_options,
    ):
        if cache not in (False, True, "kv", "repr", "layer_repr"):
            raise ValueError("kv_cache must be False, True, 'kv', or 'repr'")
        if exclusive_network and cache:
            raise ValueError("An exclusive support context must be uncached")
        preprocessing = owner.config.preprocessing
        self.tensor_features = (
            preprocessing is not None and preprocessing.backend == "torch"
            and (isinstance(x, torch.Tensor) or isinstance(x, TabTensor) and x.supports_numeric_encoding)
        )
        if self.tensor_features:
            self.schema, frame = TabSchema.fit(x, categories, preserve_tensor=True)
        else:
            self.schema, frame = TabSchema.fit_array(x, categories, preserve_mixed=True)
        self.task = owner.task
        self.owner = owner
        self.exclusive_network = exclusive_network
        self.shape = frame.shape
        self.stage_options = stage_options
        self._prepare_execution()
        self.n_jobs = n_jobs
        self.batch_size = owner.config.estimator_batch_size
        self.postprocessing = owner.config.postprocessing or self.default_postprocessing
        if self.postprocessing is not None:
            softmax_temperature = self.postprocessing.temperature
            average_logits = self.postprocessing.average_logits
        self.temperature, self.average_logits = softmax_temperature, average_logits
        self.encoder, values = fit_ordinal_table(
            self.make_encoder(), frame, self.schema, tensor=self.tensor_features
        )
        self.classes = None
        if self.task == "classification":
            self.classes, targets = np.unique(
                context_labels(y, len(frame)), return_inverse=True
            )
            if len(self.classes) > self.network.max_classes:
                if require_cache:
                    raise ValueError(
                        "KV caching is not supported for hierarchical classification"
                    )
                if not support_many_classes:
                    raise ValueError(
                        "Enable support_many_classes to use hierarchical classification"
                    )
                # Mixed-radix encodings depend on the hierarchy, so retain the fitted support.
                cache = False
        else:
            targets = regression_targets(y, len(frame)).astype(np.float32)
            self.scaler = StandardScaler()
            targets = self.scaler.fit_transform(targets[:, None]).ravel()

        self.recipe = EnsembleGenerator(
            classification=self.classes is not None,
            n_estimators=owner.config.num_estimators,
            random_state=owner.config.seed,
            preprocessing=owner.config.preprocessing,
            norm_methods=owner.config.preprocessing.transforms
            if owner.config.preprocessing
            else norm_methods or ["none", "power"],
            feat_shuffle_method=feat_shuffle_method,
            class_shuffle_method=class_shuffle_method,
            outlier_threshold=outlier_threshold,
            **self.recipe_options(),
        ).fit(values, targets)
        self.kind = {
            False: "support",
            True: "kv",
            "kv": "kv",
            "repr": "row_representation",
            "layer_repr": "repr",
        }[cache]
        self.groups = []
        if cache:

            def encode(batch):
                members, xs, ys, shuffles, _ = batch
                try:
                    tree = self.encode_cache(xs, ys, shuffles, cache)
                    if not stream_from_cpu:
                        tree = tree_map_only(
                            torch.Tensor, lambda t: t.to(self.device), tree
                        )
                    self.groups.append(members)
                    return tree
                finally:
                    self.network.clear_cache()

            batches = self.recipe.batches(
                None, mode="train", batch_size=self.batch_size
            )
            self.fit_groups(batches, encode, stream_from_cpu=stream_from_cpu)
            if not self.keep_support_for_query_mask:
                self.recipe.release_support()

    @property
    def device(self):
        return next(self.owner.parameters()).device

    def embedding_networks(self):
        self._prepare_execution()
        return (self.network,)

    def _prepare_execution(self):
        if getattr(self, "_execution_device", None) == self.device:
            return
        if self.exclusive_network:
            self.network = self.owner.network
        else:
            # Public heads can serve multiple contexts with independent workspaces.
            memo = {id(t): t for t in self.owner.network.parameters()}
            self.network = deepcopy(self.owner.network, memo).eval()
        self.stage = self.stage_config(self.device, self.shape, **self.stage_options)
        self._execution_device = self.device

    def tensor(self, array):
        return torch.as_tensor(array, dtype=torch.float32, device=self.device)

    def encode_cache(self, xs, ys, shuffles, cache):
        self.network.forward_with_cache(
            X_train=self.tensor(xs), y_train=self.tensor(ys), **self.cell_options(shuffles),
            cache_mode=cache if isinstance(cache, str) else "kv", inference_config=self.stage,
        )
        return self.pack_cache(self.network._cache)

    def cached_output(self, xs, shuffles, tree, options):
        predict = (self.network.forward_with_cache if self.classes is not None
                   else self.network.predict_stats_with_cache)
        return predict(
            X_test=self.tensor(xs), cache=self.unpack_cache(tree),
            **self.cell_options(shuffles), **options, inference_config=self.stage,
        )

    @property
    def max_query_group_size(self):
        if self.keep_support_for_query_mask:
            return None
        return max(map(len, self.groups), default=None)

    def cache_blocks(self):
        for members, tree in self.resident_groups(self.groups):
            for name in ("column_attention", "row_attention"):
                for layer, kv in tree[name].items():
                    yield CacheBlock(name, kv, members, layer)
            for layer, rows in (tree.get("layer_inputs") or {}).items():
                yield CacheBlock("row_representation", rows, members, layer)
            yield CacheBlock("row_representation", tree["row_representation"], members)
            if "ecdf" in tree:
                yield CacheBlock("ecdf", tree["ecdf"], members)

    def move_cache(self, device):
        super().move_cache(device)
        self._prepare_execution()

    def query_feature_mask(self, frame):
        return None

    def _query_batches(self, frame, tensor):
        if tensor:
            frame = self.schema.tensor_query(frame)
        elif self.tensor_features:
            frame = self.schema.align(frame, preserve_tensor=True)
        else:
            frame = self.schema.align_array(frame, preserve_mixed=True, keep_device=self.kind != "support")
        feature_mask = self.query_feature_mask(frame)
        cached = self.kind != "support" and feature_mask is None
        if tensor and not cached:
            raise NotImplementedError("Tensor queries require a reusable fixed support cache")
        device_views = tensor or self.tensor_features or (cached and is_cuda_table(frame))
        query = encode_ordinal_table(self.encoder, frame, self.schema, tensor=device_views)
        batches = self.recipe.batches(
            query,
            mode="test" if cached else "both",
            batch_size=self.batch_size,
            feature_mask=feature_mask,
        )
        return batches, cached

    def query_columns(self, xs, orders):
        return xs

    def prepare_members(self, query):
        self._prepare_execution()
        batches, _ = self._query_batches(query, isinstance(query, TabTensor) and query.requires_grad)
        for _, xs, _, orders, _ in batches:
            masks = self.cell_options(orders).get("cat_mask")
            for i, values in enumerate(self.tensor(self.query_columns(xs, orders))):
                yield values, orders[i], None if masks is None else masks[i]

    def _prepared_batches(self, query):
        # Recover class permutations from the original plan. Only the
        # transformed features can change between replays of the same fit.
        plan = [entry for part in self.recipe.ensemble_configs_.values() for entry in part]
        for group in self.groups:
            orders, patterns = zip(*(plan[i] for i in group), strict=True)
            yield group, torch.stack([query.values[i] for i in group]), None, orders, patterns

    def _outputs(self, frame, *, tensor=False, **options):
        self._prepare_execution()
        if isinstance(frame, PreparedQuery):
            batches, cached = self._prepared_batches(frame), True
        else:
            batches, cached = self._query_batches(frame, tensor)
        groups = self.replay_groups(
            batches,
            cached=cached,
            device=self.device,
            cpu_dtype=next(self.network.parameters()).dtype,
        )
        for (_, xs, ys, shuffles, patterns), tree in groups:
            if cached:
                try:
                    if not isinstance(frame, PreparedQuery):
                        xs = self.query_columns(xs, shuffles)
                    out = self.cached_output(xs, shuffles, tree, options)
                finally:
                    self.network.clear_cache()
            else:
                x, y = self.tensor(xs), self.tensor(ys)
                if self.classes is not None:
                    try:
                        out = self.network(
                            x,
                            y,
                            feature_shuffles=shuffles,
                            **self.cell_options(shuffles),
                            **options,
                            inference_config=self.stage,
                        )
                    finally:
                        # A finished hierarchy references the full encoded support.
                        if hasattr(self.network.icl_predictor, "root"):
                            del self.network.icl_predictor.root
                else:
                    out = self.network.predict_stats(
                        x,
                        y,
                        **self.cell_options(shuffles),
                        **options,
                        inference_config=self.stage,
                    )
            yield patterns, out

    def _probabilities(self, frame, *, tensor):
        policy = self.postprocessing
        raw = tensor and requesting_logits()
        if raw and len(self.classes) > self.network.max_classes:
            raise NotImplementedError("Hierarchical probabilities have no single raw logit axis")
        outputs = self._outputs(
            frame, tensor=tensor,
            return_logits=True if policy or raw else self.average_logits,
            softmax_temperature=1.0 if policy else self.temperature,
        )
        if policy is not None or tensor:
            aligned = (
                align_class_logits(batch, patterns).float() for patterns, batch in outputs
            )
            if policy is not None:
                # A hierarchical head supplies log-probabilities. Calibrate just once.
                return classification_probabilities(aligned, policy)
            if raw and not self.average_logits:
                logits = torch.cat(list(aligned))
                retain_logits(logits)
                aligned = (logits / self.temperature).softmax(-1)
            mean = mean_members(aligned, kind="logits" if self.average_logits else "probabilities")
        else:
            mean = mean_aligned_class_scores(
                ((patterns, batch.float().cpu().numpy()) for patterns, batch in outputs),
                average_logits=self.average_logits,
            )
        return decode_class_mean(
            mean, average_logits=self.average_logits, temperature=self.temperature
        )

    @torch.no_grad()
    def probabilities(self, frame):
        if not len(frame):
            return np.empty((0, len(self.classes)), dtype=np.float32)
        with prediction_threads(self.n_jobs):
            result = self._probabilities(frame, tensor=False)
            return result.cpu().numpy() if isinstance(result, torch.Tensor) else result

    def _pooled_distribution(self, frame, *, tensor=False):
        policy = self.postprocessing
        members = (
            out.float()
            for _, out in self._outputs(frame, tensor=tensor, output_type="raw_quantiles")
        )
        pooled = mean_members(
            members, policy.trim_fraction, reducer=policy.member_reducer,
            kind="standardized_quantiles",
        )
        # The positive target scale preserves member order during trimming.
        grid = pooled * float(self.scaler.scale_[0]) + float(self.scaler.mean_[0])
        return QuantileToDistribution(grid.size(-1), policy.quantile_tails)(grid)

    def predict_tensor(self, x):
        with prediction_threads(self.n_jobs):
            if self.classes is not None:
                values = self._probabilities(x, tensor=True)
            elif self.postprocessing is not None:
                values = quantile_statistics(self._pooled_distribution(x, tensor=True), "mean", None)
            else:
                # The released recipe restores each member before averaging.
                members = (
                    out.float() * float(self.scaler.scale_[0]) + float(self.scaler.mean_[0])
                    for _, out in self._outputs(x, tensor=True, output_type="mean")
                )
                values = mean_members(members, kind="mean")
        return fitted_tensor_output(values, self.classes)

    @torch.no_grad()
    def statistics(self, frame, output_type="mean", alphas=None):
        names = [output_type] if isinstance(output_type, str) else list(output_type)
        levels = quantile_levels(
            alphas if alphas is not None else tuple(i / 10 for i in range(1, 10))
        )
        results = {name: [] for name in names}
        if not names or set(names) - {
            "mean",
            "quantiles",
            "raw_quantiles",
            "median",
            "variance",
        }:
            raise ValueError(f"Unknown regression statistic in {names}")
        # An explicit common policy pools quantiles in original target units before decoding.
        # The release recipe decodes individual members before averaging their statistics.
        if self.postprocessing is not None and len(frame):
            with prediction_threads(self.n_jobs):
                stats = quantile_statistics(self._pooled_distribution(frame), names, levels)
            return (
                stats.cpu().numpy()
                if len(names) == 1
                else {k: v.cpu().numpy() for k, v in stats.items()}
            )
        # Read the grid from the same forward, before each member is decoded.
        grids = [] if observing_members() else None
        requested = names if grids is None or "raw_quantiles" in names else [*names, "raw_quantiles"]
        with prediction_threads(self.n_jobs):
            if len(frame):
                for _, out in self._outputs(frame, output_type=requested, alphas=levels):
                    if grids is not None:
                        raw = out if len(requested) == 1 else out["raw_quantiles"]
                        grids.append(raw.float().cpu().numpy())
                    for key in names:
                        tensor = out if len(requested) == 1 else out[key]
                        array = tensor.float().cpu().numpy()
                        if key == "variance":
                            array = array * self.scaler.scale_[0] ** 2
                        else:
                            array = self.scaler.inverse_transform(
                                array.reshape(-1, 1)
                            ).reshape(array.shape)
                        results[key].append(array)
        if grids:
            observe_members(np.concatenate(grids), "standardized_quantiles")
        for key, parts in results.items():
            shape = {
                "quantiles": (0, len(levels)),
                "raw_quantiles": (0, self.owner.network.num_quantiles),
            }.get(key, (0,))
            if parts:
                results[key] = np.concatenate(parts).mean(0)
            else:
                results[key] = np.empty(shape, dtype=np.float32)
        return results[names[0]] if len(names) == 1 else results

    def predict(self, x, *, levels=DEFAULT_QUANTILES):
        if self.classes is not None:
            return ClassificationPrediction(self.probabilities(x), self.classes.copy())
        levels = quantile_levels(levels)
        stats = self.statistics(x, ["mean", "quantiles"], levels)
        return RegressionPrediction(stats["mean"], stats["quantiles"], levels)

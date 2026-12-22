"""Fitted table encoding and the released Nori regression recipe."""

from contextlib import contextmanager
from threading import RLock

import numpy as np
import pandas as pd
import torch

from ...context import CacheBlock, ManagedCache, PreparedContext
from ...postprocessing import QuantileDistribution
from ...preprocessing.columns import column_series, encoded_feature_matrix
from ...task import RegressionPrediction, TabSchema, quantile_levels, regression_targets
from .._numerical_support import CachedNumericalSupport
from .configs import inference_members
from .layers.quantile_dist import quantile_dist_mean_numpy, quantile_dist_mean_simple


_INFERENCE_LOCK = RLock()


@contextmanager
def feature_positions(device, seed):
    """Replay the same random feature positions without advancing the caller's RNG."""
    devices = [device] if device.type == "cuda" else []
    with _INFERENCE_LOCK, torch.random.fork_rng(devices=devices):
        torch.random.default_generator.manual_seed(seed)
        if devices:
            torch.cuda.default_generators[device.index].manual_seed(seed)
        yield


def _category_key(value):
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


class NoriSupport(ManagedCache):
    def __init__(self, head, schema, frame, targets):
        self.caches = []
        self.head = head
        self.schema = schema
        self.category_maps = {}
        for col in schema.categorical:
            observed = sorted(
                {_category_key(value) for value in column_series(frame, col).dropna()}
            )
            self.category_maps[col] = {key: i for i, key in enumerate(observed)}
        self.support = self._encode(frame)
        self.location = float(targets.mean())
        scale = float(targets.std())
        self.scale = scale if scale >= 1e-12 else 1.0
        self.labels = ((targets - self.location) / self.scale).astype(np.float32)
        self.predictor = None
        with _INFERENCE_LOCK:
            self._predictor()

    def _encode_category(self, frame, name):
        values = column_series(frame, name)
        if getattr(self, "category_maps", None) is None:
            return pd.Categorical(values, categories=self.categories[name]).codes
        mapping = self.category_maps[name]
        present = values.notna().to_numpy()
        codes = np.full(len(values), np.nan, dtype=np.float32)
        codes[present] = [
            mapping.get(_category_key(value), len(mapping)) for value in values[present]
        ]
        return codes

    def _encode(self, frame):
        return encoded_feature_matrix(frame, self.schema.categorical, self._encode_category)

    def _predictor(self):
        if self.predictor is None:
            from .execution.predictor import NoriPredictor

            config = self.head.config
            device = next(self.head.parameters()).device
            self.predictor = NoriPredictor(
                device=device,
                model=self.head.network,
                inference_config=inference_members(config),
                augmentations=config.augmentations,
                yj_skew_threshold=config.yj_skew_threshold,
                quantile_collapse=config.quantile_collapse,
                memory_policy=config.memory_policy,
                postprocessing=config.postprocessing,
                seed=config.recipe_seed,
            )
        return self.predictor

    def __getstate__(self):
        return {**vars(self), "predictor": None}

    @torch.inference_mode()
    def build_cache(self, sample, stream_from_cpu):
        from .member_cache import NoriCacheExecution, QueryDependentFeatures

        net = self.head.network
        predictor = self._predictor()
        if (not getattr(net, "supports_context_cache", True)
                or getattr(net, "two_phase_config", None) is not None
                or predictor.inference_with_DDP or predictor.mask_prediction
                or getattr(net, "mask_prediction", False)):
            return "support"
        caches = []
        session = NoriCacheExecution(caches, building=True, stream_from_cpu=stream_from_cpu)
        try:
            self._run(sample, session=session)
        except QueryDependentFeatures:
            return "support"
        if session.query_dependent or len(caches) != session.index or not caches:
            return "support"
        self.caches = caches
        self.member_features = tuple(session.member_features)
        return "kv"

    def cache_blocks(self):
        offset = 0
        for cache in self.caches:
            for tree in cache.resident_batches():
                yield CacheBlock("member_kv", tree, (offset,))
                offset += 1

    def move_cache(self, device):
        self.predictor = None
        self.caches = [cache.moved(device) for cache in self.caches]

    @torch.inference_mode()
    def _run(self, x_query, *, distribution=False, session=None):
        query = self._encode(self.schema.align(x_query, preserve_tensor=True))
        if not len(query):
            return np.empty(0, np.float64), None
        with _INFERENCE_LOCK:
            predictor = self._predictor()
            # The official predictor owns mixed precision and GPU SVD placement.
            from .execution import preprocess

            device = next(self.head.parameters()).device
            preprocess._GPU_SVD_DEVICE = device
            from .member_cache import NoriCacheExecution

            predictor.member_cache_execution = session or (
                NoriCacheExecution(self.caches) if self.caches else None
            )
            try:
                with torch.autocast(device.type, enabled=False):
                    output = predictor.predict(
                        self.support, self.labels, query, return_distribution=distribution
                    )
            finally:
                predictor.member_cache_execution = None
            if isinstance(output, torch.Tensor):
                output = output.detach().cpu().numpy()
            values = np.asarray(output, dtype=np.float64) * self.scale + self.location
            return values, predictor.regression_quantiles if distribution else None

    def predict_point(self, x_query):
        values, _ = self._run(x_query)
        return values.reshape(-1)

    def predict(self, x_query, *, levels=(0.1, 0.5, 0.9)):
        levels = quantile_levels(levels)
        bank, taus = self._run(x_query, distribution=True)
        if not bank.size:
            return RegressionPrediction(bank, np.empty((0, len(levels))), levels)
        bank = np.sort(np.atleast_2d(bank), axis=1)
        taus = np.asarray(taus, dtype=np.float64)
        if taus.shape != (bank.shape[1],):
            raise ValueError("Nori quantile metadata does not match the regression head")
        positions = np.interp(levels, taus, np.arange(bank.shape[1]))
        lower = np.floor(positions).astype(int)
        upper = np.minimum(lower + 1, bank.shape[1] - 1)
        mix = positions - lower
        values = bank[:, lower] * (1 - mix) + bank[:, upper] * mix
        mean = quantile_dist_mean_numpy(bank, taus, enforce_monotone_first=False)
        return RegressionPrediction(mean, values, levels)


def prepare_support(head, x, y, categorical_columns, recipe):
    if recipe != "official":
        raise ValueError(f"Unknown Nori inference recipe {recipe!r}")
    schema, frame = TabSchema.fit(x, categorical_columns, preserve_tensor=True)
    state = NoriSupport(head, schema, frame, regression_targets(y, len(frame)))
    return PreparedContext(state, kind="support", rows=len(frame), owner=head)


class CommonNoriSupport(CachedNumericalSupport):
    query_needs_support = False

    def can_cache_support(self, support):
        settings = self.head.network.preprocess_config_x
        return settings.get("normalize_on_train_only", True) or not (
            settings.get("normalize_x", False) or settings.get("remove_outliers", False)
        )

    def _member_forward(self, x, y):
        with feature_positions(self.device, self.head.config.seed):
            return self.head(x, y.float())

    def encode_group(self, support, labels):
        with feature_positions(self.device, self.head.config.seed):
            context = self.head.network.build_context_cache(support, labels.float())
        return vars(context)

    def decode_group(self, support, labels, query, layers):
        from .layers.transformer import ContextCache

        return self.head.network.apply_context_cache(query, ContextCache(**layers))

    def cache_blocks(self):
        if self.cache is not None:
            for group, tree in zip(self._groups(), self.cache.resident_batches(), strict=True):
                yield CacheBlock("kv", tree, tuple(group))

    def _grid_point(self, grid):
        taus = grid.new_tensor(self.head.network.regression_quantiles)
        return quantile_dist_mean_simple(grid, taus, enforce_monotone_first=False)

    def _quantile_statistics(self, grid, levels):
        # Integrate on the checkpoint's own quantile grid.
        taus = np.asarray(self.head.network.regression_quantiles)
        mean = quantile_dist_mean_numpy(grid.cpu().numpy(), taus, enforce_monotone_first=False)
        if not levels:
            return mean[:, None]
        dist = QuantileDistribution(grid, grid.new_tensor(taus), self.post.quantile_tails)
        quantiles = dist.icdf(grid.new_tensor(levels)).cpu().numpy()
        return np.column_stack((mean, quantiles))

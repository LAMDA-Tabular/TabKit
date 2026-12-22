"""Fitted contexts for the native TabPFN release ensembles."""

from copy import deepcopy

import torch

from ...context import CacheBlock, ManagedCache
from ...frozen_weights import frozen_alias_reductions
from ...task import (
    DEFAULT_QUANTILES,
    ClassificationPrediction,
    TabSchema,
    quantile_levels,
)


def official_estimator(head, categorical_indices, options):
    from .official_recipe.ensemble import ClassificationEnsemble, RegressionEnsemble

    heads = head if isinstance(head, list) else [head]
    classifier, regressor = getattr(
        heads[0], "release_ensemble_types", (ClassificationEnsemble, RegressionEnsemble)
    )
    cls = regressor if heads[0].task == "regression" else classifier
    policy = heads[0].config.postprocessing
    if policy is not None and heads[0].task == "classification":
        options = dict(options)
        options.setdefault("softmax_temperature", policy.temperature)
        options.setdefault("average_before_softmax", policy.average_logits)
    return cls(heads, categorical_indices, **options)


class OfficialContext(ManagedCache):
    fit_mode = "fit_preprocessors"

    def embedding_networks(self):
        return self.estimator.models_

    @classmethod
    def fit(
        cls,
        head,
        x,
        y,
        categorical_columns,
        *,
        exclusive=False,
        cache_mode=None,
        stream_from_cpu=False,
    ):
        schema, frame = TabSchema.fit_array(
            x, categorical_columns, positional=True, preserve_mixed=True
        )
        indices = [schema.columns.index(c) for c in schema.categorical]
        # Give an independently movable context its own module
        # tree so other contexts sharing the frozen head keep their placement.
        if not exclusive:
            memo = {
                id(p): torch.nn.Parameter(p.detach(), requires_grad=False)
                for p in head.parameters()
            }
            head = deepcopy(head, memo)
        precision = getattr(head.config, "inference_precision", "auto")
        options = dict(
            device=str(next(head.parameters()).device),
            fit_mode=cls.fit_mode,
            random_state=head.config.seed,
            n_estimators=head.config.num_estimators,
            ignore_pretraining_limits=True,
            inference_precision=getattr(torch, precision, precision),
        )
        if cache_mode is not None:
            options.update(
                fit_mode="fit_with_cache",
                cache_mode=cache_mode,
                kv_cache_on_host=stream_from_cpu,
                member_batch_size=head.config.estimator_batch_size,
            )
        estimator = official_estimator(head, indices, options)
        ctx = cls()
        with torch.autocast(next(head.parameters()).device.type, enabled=False):
            ctx.estimator = estimator.fit(frame, y)
        ctx.schema = schema
        ctx.member_features = getattr(ctx.estimator, "member_features", None)
        return ctx

    def staging_caches(self):
        cache = self.estimator.member_caches
        return (cache,) if cache is not None else ()

    @property
    def max_query_group_size(self):
        return max(map(len, self.estimator.cache_groups), default=None)

    @property
    def uses_query_windows(self):
        cache = self.estimator.member_caches
        return cache is not None and cache.stream_from_cpu

    def cache_blocks(self):
        cache = self.estimator.member_caches
        if cache is not None:
            for indices, tree in zip(
                self.estimator.cache_groups, cache.resident_batches(), strict=True
            ):
                yield CacheBlock(self.estimator.cache_mode, tree, tuple(indices))

    def move_cache(self, device):
        self.estimator.to(str(device))

    def checkpoint_execution_reductions(self, owner):
        return frozen_alias_reductions(owner.network, self.estimator.models_)

    def predict(self, x, *, levels=DEFAULT_QUANTILES):
        return self._predict(x, levels)

    def predict_point(self, x):
        return self._predict(x, None)

    def _predict(self, x, levels):
        frame = self.schema.align_array(x, positional=True, preserve_mixed=True)
        # The network scopes autocast to the forward. Keep target decoding and
        # probability aggregation at their release precision inside TabArena.
        device = next(self.estimator.models_[0].parameters()).device
        with torch.autocast(device.type, enabled=False):
            if levels is None:
                return self.estimator.predict(frame)
            if hasattr(self.estimator, "predict_proba"):
                return ClassificationPrediction(
                    self.estimator.predict_proba(frame), self.estimator.classes_.copy()
                )
            return self.estimator.predict_distribution(frame, quantile_levels(levels))

"""Fit the CPU preprocessing pipeline specified by a TabPFN v2-series release."""

from dataclasses import dataclass, replace
from types import SimpleNamespace

import numpy as np
import torch
from joblib import effective_n_jobs

from ...context import CacheBlock
from ...member_cache import MemberBatchCache, iter_member_batches
from .._tabpfn_shared.processing import _pack, _unpack
from .._tabpfn_shared.model_input import member_input
from .._tabpfn_shared.official import OfficialContext
from .._tabpfn_shared.official_recipe.ensemble import (
    ClassificationEnsemble,
    RegressionEnsemble,
)
from .._tabpfn_shared.official_recipe.members import Member
from .._tabpfn_shared.official_recipe.numerics import TorchSoftClipOutliers
from .._tabpfn_shared.v2_preprocessing.datamodel import Feature, FeatureModality, FeatureSchema
from .._tabpfn_shared.v2_preprocessing.pipeline_factory import (
    create_preprocessing_pipeline,
)


@dataclass
class TabPFNV2Member:
    seed: int
    indices: np.ndarray
    permutation: np.ndarray | None
    target: object | None
    view: dict

    @staticmethod
    def subsample_columns(widths, x, y, categorical, task, config, rng):
        method = config["FEATURE_SUBSAMPLING_METHOD"]
        if method == "balanced":
            return Member.subsample_columns(widths, x, y, categorical, task, config, rng)
        if method != "random":
            raise ValueError(f"Unsupported TabPFN v2 feature subsampling method: {method!r}")
        columns = x.shape[1]
        return [
            np.sort(rng.permutation(columns)[:size]) if size < columns else None
            for size in widths
        ]

    def prepare_input_feature_budget(self, x, schema, config, shift):
        name = self.view["name"]
        native_name = {"identity": "none", "rank_gaussian": "quantile_norm"}.get(name, name)
        member = SimpleNamespace(
            preprocess_config=SimpleNamespace(**{**self.view, "name": native_name}),
            polynomial_features=config["POLYNOMIAL_FEATURES"],
            feature_shift_count=shift,
            feature_shift_decoder=config["FEATURE_SHIFT_METHOD"],
            add_fingerprint_feature=config["FINGERPRINT_FEATURE"],
        )
        self.pipeline = create_preprocessing_pipeline(member, random_state=self.seed)
        limit = self.view["max_features_per_estimator"]
        # The published limit includes the columns added by this member's transforms.
        for width in range(min(schema.num_columns, limit), -1, -1):
            prefix = (
                schema if width == schema.num_columns
                else schema.slice_for_indices(list(range(width)))
            )
            if width + self.pipeline.num_added_features(len(x), prefix) <= limit:
                return width
        return 0

    def fit(self, x, y, schema, *, config, shift, task):
        if len(self.indices) != x.shape[1]:
            schema = schema.slice_for_indices(self.indices.tolist())
        self.x = self.pipeline.fit_transform(
            x, schema, feature_indices=self.indices, may_keep_input=True
        ).X
        self.y = np.asarray(y)
        if self.permutation is not None:
            self.y = self.permutation[self.y]
        elif self.target is not None:
            self.y = self.target.fit_transform(self.y[:, None]).ravel()
        sigma = config["OUTLIER_REMOVAL_STD"]
        if sigma == "auto":
            kind = "CLASSIFICATION" if task == "multiclass" else "REGRESSION"
            sigma = config[f"_{kind}_DEFAULT_OUTLIER_REMOVAL_STD"]
        self.clip = TorchSoftClipOutliers(sigma) if sigma is not None else None
        return self

    def fit_clip_bounds(self, x):
        bounds = self.clip.fit(x)
        # The release clips numerical features after the CPU pipeline. An
        # ordinal category code is still categorical, including after shuffling.
        excluded = [
            i for i, feature in enumerate(self.pipeline.final_feature_schema_.features)
            if feature.modality != FeatureModality.NUMERICAL
        ]
        if excluded:
            bounds["lower"][excluded] = -torch.inf
            bounds["upper"][excluded] = torch.inf
        return bounds

    def tensors(self, query, device, config):
        query = self.pipeline.transform(query, feature_indices=self.indices).X
        x = member_input(self.x, query, device)
        if self.clip is not None:
            bounds = self.fit_clip_bounds(x[: len(self.x)])
            x = self.clip.transform(x, bounds)
        return x, torch.as_tensor(self.y, dtype=torch.float32, device=device)


class V2CachedContext(OfficialContext):
    # One v2 pipeline owns one set of projections and clipping bounds.
    max_query_group_size = 1
    fit_mode = "fit_with_cache"

    def cache_blocks(self):
        staged = self.estimator.member_caches
        if staged is not None:
            for i, tree in enumerate(staged.resident_batches()):
                yield CacheBlock("member_kv", tree, (i,))
            return
        for i, cache in enumerate(self.estimator.kv_caches):
            bounds = getattr(self.estimator.members[i], "clip_bounds", None)
            if bounds is not None:
                yield CacheBlock("outlier_bounds", bounds, (i,))
            for layer, kv in cache.kv.items():
                yield CacheBlock("row_attention", kv, (i,), layer)
            for key in (
                "feature_cache",
                "scaler_cache",
                "feature_state",
                "test_y_embedding",
            ):
                value = getattr(cache, key, None)
                if value is not None:
                    yield CacheBlock(key, value, (i,))

    def move_cache(self, device):
        if self.estimator.member_caches is not None:
            self.estimator.member_caches.moved(device)
            return
        caches = [
            cache.to(device) for cache in self.estimator.kv_caches
        ]
        bounds = [
            (member, {k: v.to(device) for k, v in member.clip_bounds.items()})
            for member in self.estimator.members if hasattr(member, "clip_bounds")
        ]
        self.estimator.kv_caches = caches
        for member, values in bounds:
            member.clip_bounds = values

    def move_offloaded_with_owner(self, device):
        self.estimator.to(device)

    def move_with_owner(self, device):
        self.estimator.to(device)
        self.move_cache(device)


class CachedEnsemble:
    def _member_feature_schema(self):
        return FeatureSchema(features=[
            Feature(name=f"f{i}", modality=FeatureModality(kind.value))
            for i, kind in enumerate(self.encoder.modalities)
        ])

    def __init__(self, *args, fit_mode="fit_preprocessors", **kwargs):
        self.cache_at_fit = fit_mode == "fit_with_cache"
        self.kv_caches = None
        super().__init__(
            *args,
            fit_mode="fit_preprocessors" if self.cache_at_fit else fit_mode,
            **kwargs,
        )

    def fit(self, x, y):
        self.kv_caches = None
        self.member_features = [] if self.cache_at_fit else None
        super().fit(x, y)
        if self.cache_at_fit and self.constant is not None:
            self.kv_caches = []
        return self

    def _fit_members(self, members, x, y, schema, shifts):
        if not self.cache_at_fit:
            return super()._fit_members(members, x, y, schema, shifts)
        # CPU preprocessors may run concurrently. Consume each batch before
        # fitting the next, so completed members keep only their pipeline and KV.
        size = effective_n_jobs(self.jobs)
        fitted, caches = [], []
        if self.kv_cache_on_host:
            self.member_caches = MemberBatchCache(stream_from_cpu=True)
        for start in range(0, len(members), size):
            batch = slice(start, start + size)
            group = super()._fit_members(members[batch], x, y, schema, shifts[batch])
            caches.extend(self._build_caches(group, start))
            for member in group:
                member.x = None
            fitted.extend(group)
        self.kv_caches = caches
        return fitted

    @torch.inference_mode()
    def _build_caches(self, members, start):
        caches = []
        auto = self.device.type == "cuda" and self.precision in ("auto", "autocast")
        options = replace(
            self._performance_options(0, auto),
            kv_cache_on_host=getattr(self, "kv_cache_on_host", None),
        )
        for i, member in enumerate(members, start=start):
            net = self.models_[i % len(self.models_)]
            x = member_input(member.x, None, self.device)
            self.member_features.append(x.shape[-1])
            if member.clip is not None:
                member.clip_bounds = member.fit_clip_bounds(x)
                x = member.clip.transform(x, member.clip_bounds)
            if isinstance(self.precision, torch.dtype):
                x = x.to(self.precision)
            y = torch.as_tensor(member.y, device=self.device, dtype=x.dtype)
            with torch.autocast(self.device.type, enabled=auto):
                _, cache = net(
                    x[:, None],
                    y[:, None],
                    return_kv_cache=True,
                    performance_options=options,
                )
            if self.member_caches is None:
                caches.append(cache)
            else:
                self.cache_type = type(cache)
                self.member_caches.append((_pack(cache), vars(member).pop("clip_bounds", None)))
        return caches

    def _has_cached_members(self):
        return self.kv_caches is not None

    def _cached_member_batches(self, queries, options, autocast):
        for index, state in self._cached_entries():
            yield self.members[index], self._cached_scores(index, state, queries, options, autocast)

    def _cached_entries(self):
        if self.member_caches is None:
            for index, (member, cache) in enumerate(zip(self.members, self.kv_caches, strict=True)):
                yield index, (cache, getattr(member, "clip_bounds", None))
            return
        for index, (tree, bounds) in iter_member_batches(
            range(len(self.members)), cache=self.member_caches, device=self.device
        ):
            yield index, (_unpack(tree, self.cache_type), bounds)

    @torch.inference_mode()
    def _cached_scores(self, index, state, queries, options, autocast):
        member = self.members[index]
        net = self.models_[index % len(self.models_)]
        cache, bounds = state
        for query, option in zip(queries, options, strict=True):
            q = member.pipeline.transform(query, feature_indices=member.indices).X
            x = member_input(q, None, self.device)
            if member.clip is not None:
                x = member.clip.transform(x, bounds)
            if isinstance(self.precision, torch.dtype):
                x = x.to(self.precision)
            with torch.autocast(self.device.type, enabled=autocast):
                logits = net(
                    x[:, None],
                    None,
                    kv_cache=cache,
                    x_is_test_only=True,
                    performance_options=option,
                )
            yield self._scores(logits[:, 0])


class CachedClassifier(CachedEnsemble, ClassificationEnsemble):
    pass


class CachedRegressor(CachedEnsemble, RegressionEnsemble):
    pass

"""Bridge fitted table schemas and the two EXAONE ensemble recipes."""

import numpy as np
import pandas as pd
import torch

from ...context import CacheBlock, PreparedContext
from ...member_cache import MemberBatchCache
from ...preprocessing.columns import column_series, encode_category_codes
from ...tab_tensor import TabTensor
from ...task import (
    ClassificationPrediction,
    TabSchema,
    context_labels,
    regression_targets,
)
from .._numerical_support import (
    CachedNumericalSupport,
    HostTabSupport,
    prepare_family_support,
)
from .configuration_exaone_tabular import InferenceManifest, RuntimeConfig


class CachedNetwork:
    _network = None

    def _serving_network(self):
        if self._network is None:
            self._network = self.head.network.for_replay()
        return self._network

    def __getstate__(self):
        return {**vars(self), "_network": None}

    def move_cache(self, device):
        self._network = None
        super().move_cache(device)

    def encode_group(self, support, labels):
        return self._serving_network().encode_group(support, labels)

    def decode_group(self, support, labels, query, layers):
        return self._serving_network().decode_group(support, labels, query, layers)


class CommonSupport(CachedNetwork, CachedNumericalSupport):
    def embedding_networks(self):
        return (self._serving_network() if self.cache is not None else self.head.network,)

    def can_cache_support(self, support):
        return self.head.network.can_cache_support(support.float())


class OfficialSupport(CachedNetwork, HostTabSupport):
    @property
    def device(self):
        return self.recipe.device

    def __init__(
        self, head, x, y, categorical_columns, max_support_cells, max_vram_bytes
    ):
        from .official_recipe.recipe import ClassificationRecipe, RegressionRecipe

        self.head = head
        self.schema, frame = TabSchema.fit(x, categorical_columns, preserve_tensor=True)
        self.categories = {
            col: pd.Categorical(column_series(frame, col)).categories
            for col in self.schema.categorical
        }
        cls = head.task == "classification"
        feature_limit = head.config.feature_limit
        row_limit = head.config.row_limit
        if max_support_cells is not None:
            row_limit = min(
                row_limit,
                max(1, max_support_cells // min(feature_limit, frame.shape[1])),
            )
        p = next(head.parameters())
        runtime = RuntimeConfig(
            head.config.num_estimators,
            str(p.dtype).removeprefix("torch."),
            head.config.seed,
            feature_limit,
            row_limit,
        )
        manifest = InferenceManifest(
            head.config, runtime, getattr(head.network, "regression_config", None)
        )
        self.recipe = (ClassificationRecipe if cls else RegressionRecipe)(
            head, manifest, max_vram_bytes
        )
        labels = (
            context_labels(y, len(frame)) if cls else regression_targets(y, len(frame))
        )
        with torch.inference_mode(), torch.autocast(p.device.type, enabled=False):
            self.recipe.fit(self._matrix(x), labels)
        state = self.recipe._state()
        if state.get("codec") is None:
            self.member_features = tuple(
                state["support_x"].shape[1] + n_svd
                for n_svd, _ in state.get("passes", ((0, runtime.seed),))
                for _ in range(runtime.ensemble_count)
            )

    @torch.inference_mode()
    def build_cache(self, stream_from_cpu):
        from .official_recipe.ensemble import EnsemblePlan, build_ensemble_inputs

        recipe = self.recipe
        state = recipe._state()
        if state.get("codec") is not None or recipe.max_vram_bytes is not None:
            return "support"
        cls = self.head.task == "classification"
        xs = torch.as_tensor(state["support_x"], dtype=torch.float32, device=self.device)
        ys = torch.as_tensor(state["support_y"], dtype=torch.long if cls else torch.float32,
                             device=self.device)
        if cls and len(torch.unique(ys)) != len(state["classes"]):
            return "support"
        caches = {}
        for n_svd, seed in state.get("passes", ((0, recipe.manifest.runtime.seed),)):
            plan = EnsemblePlan(members=recipe.manifest.runtime.ensemble_count, seed=seed,
                                n_svd=n_svd, task=self.head.task,
                                transforms=self.head.config.member_transforms)
            prepared = build_ensemble_inputs(xs, ys, xs[:1], plan, for_cache=True)
            if prepared is None:
                return "support"
            support, labels, _, _ = prepared
            cache = MemberBatchCache(stream_from_cpu=stream_from_cpu)
            eligible = []
            for i, (x, y) in enumerate(zip(support.split(1), labels.split(1), strict=True)):
                if self.head.network.can_cache_support(x):
                    cache.append(self.encode_group(x, y))
                    eligible.append(i)
            if eligible:
                caches[n_svd, seed] = (tuple(eligible), cache)
        recipe.member_caches = caches
        if not caches:
            return "support"
        expected = len(state.get("passes", (None,))) * recipe.manifest.runtime.ensemble_count
        return "kv" if sum(len(ids) for ids, _ in caches.values()) == expected else "mixed"

    def cache_blocks(self):
        width = self.recipe.manifest.runtime.ensemble_count
        for group, (ids, cache) in enumerate(self.recipe.member_caches.values()):
            for i, tree in zip(ids, cache.resident_batches(), strict=True):
                yield CacheBlock("member_context", tree, (group * width + i,))

    def move_cache(self, device):
        self._network = None
        self.recipe.member_caches = {k: (ids, cache.moved(device))
                                    for k, (ids, cache) in self.recipe.member_caches.items()}

    def _matrix(self, x):
        frame = encode_category_codes(self.schema.align(x, preserve_tensor=True), self.categories)
        if isinstance(frame, TabTensor):
            values = frame.numeric_values(frame.columns).detach().cpu().numpy().copy()
        else:
            values = frame.to_numpy(dtype=np.float32, na_value=np.nan, copy=True)
        values[~np.isfinite(values)] = np.nan
        return values

    @torch.inference_mode()
    def predict_point(self, x):
        with torch.autocast(self.recipe.device.type, enabled=False):
            return self.recipe.predict(self._matrix(x))

    @torch.inference_mode()
    def predict(self, x):
        if self.recipe.head.task == "regression":
            return self.predict_point(x)
        with torch.autocast(self.recipe.device.type, enabled=False):
            probs = self.recipe.predict_proba(self._matrix(x))
        return ClassificationPrediction(probs, self.recipe.classes_)


def prepare_support(
    head,
    x,
    y,
    categorical_columns,
    recipe,
    *,
    max_support_cells=14_000_000,
    max_vram_bytes=None,
):
    if recipe == "common":
        return prepare_family_support(head, x, y, categorical_columns, CommonSupport)
    if recipe != "official":
        raise ValueError(f"Unknown EXAONE-Tabular recipe {recipe!r}")
    state = OfficialSupport(
        head, x, y, categorical_columns, max_support_cells, max_vram_bytes
    )
    return PreparedContext(state, kind="support", rows=len(x), owner=head)

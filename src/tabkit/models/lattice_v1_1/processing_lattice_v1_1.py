"""Eight train-only views for cached refit and joint support/query inference."""

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

from ...batching import cuda_available_bytes, request_batch_rows
from ...context import CacheBlock, MemberBatchContext
from ...postprocessing import align_class_logits, classification_probabilities, pool_member_scores
from ...preprocessing.ensemble import member_ranges
from ...task import (
    DEFAULT_QUANTILES,
    ClassificationPrediction,
    RegressionPrediction,
    TabSchema,
    classification_targets,
    quantile_levels,
    regression_targets,
)
from ..kumo.configuration_kumo import KumoConfig
from ..kumo.processing_kumo import KumoContext
from ..kumo.recipe import KumoRecipe
from ..lattice.official_recipe.adaptive_batching import member_budget
from .configuration_lattice_v1_1 import NATIVE_CLASSES
from .inference import memory
from .modeling_lattice_v1_1 import group_bounds
from .recipe import MEMBERS, Ensemble


class _SharedContext(KumoContext):
    """The common member recipe can also serve a joint forward without KV."""

    def move_cache(self, device):
        super().move_cache(device)
        if self.cache is None:
            self.support = tuple(t.to(device) for t in self.support)

    @torch.no_grad()
    def predict(self, x_query, *, levels=DEFAULT_QUANTILES, query_batch_size=None):
        if self.cache is not None:
            return super().predict(x_query, levels=levels, query_batch_size=query_batch_size)
        *inputs, target = self.support
        query = self.recipe.query(x_query)
        joint = [torch.cat((x, q)) for x, q in zip(inputs, query, strict=True)]
        return self._predict_groups(joint, target, None, levels)


def shared_context(head, x, y, categories, cache, stream_from_cpu):
    # An explicit shared transform opts out of the publisher's fixed eight views.
    config = head.config
    settings = KumoConfig(
        task=head.task, seed=config.seed, num_estimators=config.num_estimators,
        preprocessing=config.preprocessing, postprocessing=config.output_policy,
        max_context=len(x), max_features=500 if head.task == "classification" else 1000,
    )
    recipe = KumoRecipe(x, y, categories, settings, next(head.parameters()).device)
    state = _SharedContext(
        head.network, recipe, config.member_batch_size, stream_from_cpu=stream_from_cpu
    )
    if cache:
        state.fit()
    else:
        state.support = recipe.take_context()
    return state


def _member_width(config, device, rows, columns):
    if device.type == "cpu":
        return min(config.member_batch_size, config.num_estimators)
    work, kv, fixed = memory(config, columns, 2 if torch.is_autocast_enabled("cuda") else 4)
    free = min(38 * 1024**3, cuda_available_bytes(device))
    budget = min(free // 2, free - MEMBERS * (rows * kv + fixed))
    limit = min(
        config.member_batch_size, MEMBERS, member_budget(rows, columns, config.cell_channels),
        budget // (rows * (work + 2 * kv) + 2 * fixed),
    )
    return min(config.num_estimators, 1 << (max(1, limit).bit_length() - 1))


class LatticeV11Context(MemberBatchContext):
    supports_query_windows = True

    def __init__(self, head, x, y, categories, cache, stream_from_cpu):
        self.schema, frame = TabSchema.fit(x, categories)
        self.network = head.network
        self.config = head.config
        self.classification = head.task == "classification"
        if self.classification:
            targets = classification_targets(y, len(frame))
            self.classes, labels = np.unique(targets, return_inverse=True)
            self.many = len(self.classes) > NATIVE_CLASSES
        else:
            self.many = False
            self.scaler = StandardScaler()
            targets = regression_targets(y, len(frame))
            labels = self.scaler.fit_transform(targets[:, None]).ravel()
        categorical = [self.schema.columns.index(c) for c in self.schema.categorical]
        self.recipe = Ensemble(self.classification, categorical, head.config.seed, self.device)
        support, y = self.recipe.fit_transform(frame, labels)
        self.width = support.size(-1)
        self.member_features = (self.width,) * self.config.num_estimators
        batch = _member_width(self.config, self.device, len(frame), self.width)
        members = self.config.num_estimators
        self.groups = tuple(member_ranges(range(members), batch))
        self.max_query_group_size = batch
        if cache and not self.many:
            @torch.inference_mode()
            def encode(group):
                sl = slice(group.start, group.stop)
                return self.network.encode_support(
                    support[sl], y[sl], self.recipe.mask[sl], cache_content="kv"
                )

            self.fit_groups(self.groups, encode, stream_from_cpu=stream_from_cpu)
        else:
            self.support = support[:members], y[:members]
            if self.many and self.recipe.diversify:
                # Only the row encoder uses local IDs. The hierarchy needs full labels.
                bounds = group_bounds(len(self.classes), NATIVE_CLASSES)
                local = [i for lo, hi in zip(bounds, bounds[1:]) for i in range(hi - lo)]
                self.support += (y.new_tensor(local)[y[:members]],)

    @property
    def device(self):
        return next(self.network.parameters()).device

    def move_cache(self, device):
        super().move_cache(device)
        self.recipe.to(device)
        if self.cache is None:
            self.support = tuple(t.to(device) for t in self.support)

    def cache_blocks(self):
        if self.cache is None:
            yield CacheBlock("support", self.support, tuple(range(self.config.num_estimators)))
        for group, state in self.resident_groups(self.groups):
            members = tuple(group)
            for key, entry in state.items():
                if isinstance(key, tuple):
                    component, layer = key
                    yield CacheBlock(component, entry, members, layer)
                else:
                    yield CacheBlock("member_state", entry, members, name=key)

    def _scores(self, frame):
        x = self.recipe.transform(frame)
        mask = self.recipe.mask
        limit = request_batch_rows() or len(frame)
        # A joint validation pass repeats the entire support for each query
        # chunk. Apply the activation limits only when replaying cached KV.
        if self.cache is not None:
            limit = min(limit, member_budget(MEMBERS, self.width, self.config.cell_channels))
        if self.cache is not None and self.device.type == "cuda":
            work, _, _ = memory(self.config, self.width, 2 if torch.is_autocast_enabled("cuda") else 4)
            limit = min(limit, cuda_available_bytes(self.device) // (2 * MEMBERS * work))

        def prepare(group, state):
            sl = slice(group.start, group.stop)

            def decode(rows):
                query = x[sl, rows]
                if state is not None:
                    return self.network.decode_query(query, state, mask[sl], cache_content="kv")
                support, labels = self.support[:2]
                joint = torch.cat((support[sl], query), dim=1)
                if self.many:
                    local = self.support[2][sl] if len(self.support) > 2 else None
                    return self.network.many_class_logits(
                        joint, labels[sl], mask[sl], len(self.classes), row_labels=local
                    )
                return self.network(joint, labels[sl], mask[sl])

            return decode

        scores = self.predict_groups(
            self.groups, prepare, rows=len(frame), batch_rows=max(1, limit),
            device=self.device, row_axis=1,
        )
        return torch.cat(list(scores)).float()

    @torch.inference_mode()
    def _predict(self, x, levels=None):
        frame = self.schema.align(x)
        if not len(frame):
            if self.classification:
                return ClassificationPrediction(np.empty((0, len(self.classes))), self.classes.copy())
            return np.empty(0) if levels is None else RegressionPrediction(
                np.empty(0), np.empty((0, len(levels))), levels
            )
        scores = self._scores(frame)
        labels = self.recipe.labels[:self.config.num_estimators]
        if self.classification:
            aligned = align_class_logits(scores, labels)
            probabilities = classification_probabilities(aligned, self.config.output_policy)
            return ClassificationPrediction(probabilities.cpu().numpy(), self.classes.copy())
        scores.mul_(labels[:, None, None])
        scores.mul_(float(self.scaler.scale_[0])).add_(float(self.scaler.mean_[0]))
        policy = self.config.output_policy
        # Preserve the single reduction over members and quantiles for point prediction.
        default = not policy.member_reducer and not policy.trim_fraction
        if default:
            mean = scores.mean((0, 2)).cpu().numpy()
            if levels is None:
                return mean
        grid = pool_member_scores(scores.sort(dim=-1).values, policy, classes=None)
        if not default:
            mean = grid.mean(-1).cpu().numpy()
            if levels is None:
                return mean
        result = RegressionPrediction.from_quantile_grid(grid, levels, tails=policy.quantile_tails)
        return RegressionPrediction(mean, result.quantiles, result.levels)

    def predict_point(self, x):
        return self._predict(x)

    def predict(self, x, *, levels=DEFAULT_QUANTILES):
        return self._predict(x, None if self.classification else quantile_levels(levels))

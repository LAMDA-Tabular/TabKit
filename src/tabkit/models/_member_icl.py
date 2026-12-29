"""Run fitted table ensembles with joint context/query or reusable member KV groups."""

import numpy as np
import torch
from torch.utils._pytree import tree_map

from ..callbacks import requesting_logits, retain_logits
from ..context import CacheBlock, MemberBatchContext
from ..member_cache import iter_group_queries, iter_member_outputs
from ..modeling_outputs import fitted_tensor_output
from ..modeling_utils import categorical_mask_for
from ..prepared_query import PreparedQuery
from ..postprocessing import (
    align_class_logits, mean_array_members, mean_members, normalize_member_probabilities,
    normalize_probabilities, numpy_softmax, pool_member_scores,
)
from ..preprocessing.ensemble import (
    member_ranges, ordered_member_outputs, shifted_member_batches, shifted_member_groups,
)
from ..preprocessing.transforms import fit_array_views
from ..tab_tensor import TabTensor
from ..task import DEFAULT_QUANTILES, ClassificationPrediction, RegressionPrediction


class ShiftedMemberContext(MemberBatchContext):
    """Host-side views with cyclic label shifts and one fitted state per group."""

    def fit_shifted_members(
        self, features, targets, orders, methods, *, class_shift, preprocessing,
        release_pipeline, batch_size, temperature, average_logits,
    ):
        config = self.head.config
        post = config.postprocessing
        if temperature is None:
            temperature = (
                config.output_defaults()["temperature"] if post is None else post.temperature
            )
        if temperature <= 0:
            raise ValueError("softmax_temperature must be positive")
        if average_logits is None:
            average_logits = True if post is None else post.average_logits
        self.temperature = temperature
        self.average_logits = average_logits
        self.member_reducer = None if post is None else post.member_reducer
        self.trim_fraction = 0.0 if post is None else post.trim_fraction
        self.targets = targets
        self.batch_size = batch_size
        # Some regressors also draw offsets when pairing feature orders. Only
        # categorical tasks actually shift the training labels and query scores.
        self.groups = shifted_member_groups(
            orders, len(np.unique(targets)), methods, config.num_estimators,
            class_shift=class_shift, seed=config.seed,
        )
        self.processors = fit_array_views(
            features, self.groups, preprocessing, config.seed, release_pipeline=release_pipeline
        )

    @property
    def member_features(self):
        return tuple(len(order) for group in self.groups.values() for order, _ in group)

    def _batches(self, query, *, query_only=False):
        return shifted_member_batches(
            self.groups, self.processors, query, self.targets, self.batch_size,
            n_classes=None if self.classes is None else len(self.classes), query_only=query_only,
        )

    query_only = False
    normalize_output = False

    @property
    def need_logits(self):
        return self.average_logits or requesting_logits()

    def _aligned_groups(self, features):
        weight = next(self.head.parameters())
        batches = self._batches(features, query_only=self.query_only and self.cache is not None)
        for batch, state in self.replay_groups(
            batches, device=weight.device, cpu_dtype=weight.dtype
        ):
            values, targets, orders, shifts = batch
            outputs = self.forward_group(values, targets, orders, state)
            if self.classes is not None:
                width = len(self.classes)
                orders = (np.asarray(shifts)[:, None] + np.arange(width)) % width
                outputs = align_class_logits(outputs, orders)
            yield outputs

    def _pool(self, features, *, tensor):
        regression = self.classes is None
        kind = "logits" if self.average_logits else "probabilities"
        batches = self._aligned_groups(features)
        if not regression and not self.average_logits and requesting_logits():
            logits = torch.cat(list(batches))
            retain_logits(logits)
            batches = ((logits / self.temperature).softmax(-1),)
        groups = batches if tensor else (z for batch in batches for z in batch.cpu().numpy())
        reduce = mean_members if tensor else mean_array_members
        result = reduce(
            groups, self.trim_fraction, reducer=self.member_reducer,
            kind="standardized_mean" if regression else kind,
        )
        if regression:
            scores = result.float() if tensor else result.astype(np.float32)
            return scores.reshape(-1) * self.target_std + self.target_mean
        if self.average_logits:
            result = (
                (result / self.temperature).softmax(-1) if tensor
                else numpy_softmax(result, self.temperature)
            )
        elif self.member_reducer:
            result = normalize_member_probabilities(result)
        return normalize_probabilities(result) if self.normalize_output else result

    def predict_tensor(self, x):
        if self.cache is None:
            raise NotImplementedError("Tensor queries require a reusable fixed support cache")
        features = self.tensor_features(self.schema.tensor_query(x))
        return fitted_tensor_output(self._pool(features, tensor=True), self.classes)

    @torch.no_grad()
    def predict(self, x):
        if len(x):
            scores = self._pool(self.query_features(x), tensor=False)
        else:
            shape = (0,) if self.classes is None else (0, len(self.classes))
            scores = np.empty(shape, dtype=np.float32)
        if self.classes is not None:
            return ClassificationPrediction(scores, self.classes.copy())
        return RegressionPrediction(scores, np.empty((len(scores), 0), dtype=scores.dtype), ())


class MemberRecipeContext(MemberBatchContext):
    """One group plan for prefill, replay, cache inspection and device moves.

    Each family supplies its fitted recipe, group forward and cache layout.
    A group contains consecutive members with compatible input and target shapes.
    """

    def __init__(self, recipe, batch_size, *, stream_from_cpu, group_key=None):
        self.recipe = recipe
        self.batch_size = batch_size
        self.groups = tuple(member_ranges(recipe.members, batch_size, group_key=group_key))
        self.stream_from_cpu = stream_from_cpu

    @property
    def member_features(self):
        return tuple(len(member.order) for member in self.recipe.members)

    def _query_inputs(self, query, *, tensor=False):
        if isinstance(query, PreparedQuery):
            return query
        return self.recipe.query(query, tensor=tensor)

    def _features(self, group, inputs):
        if isinstance(inputs, PreparedQuery):
            return [inputs.values[i] for i in group]
        return self._transform_members([self.recipe.members[i] for i in group], inputs)

    def prepare_members(self, query):
        # A whole-context CPU offload parks the recipe too. Restore only its
        # buffers under the context lock, leaving every attention layer on CPU.
        device = self.device
        parked = self._recipe_buffers(device) if self.recipe.members[0].order.device != device else ()
        try:
            for mod, name, tensor in parked:
                setattr(mod, name, tensor.to(device))
            inputs = self._query_inputs(query, tensor=isinstance(query, TabTensor) and query.requires_grad)
            for group in self.groups:
                for i, values in zip(group, self._features(group, inputs), strict=True):
                    member = self.recipe.members[i]
                    yield values, member.order, member.categorical_mask
        finally:
            for mod, name, tensor in parked:
                setattr(mod, name, tensor)

    def _decode(self, scores, levels):
        """Convert pooled scores once, after the recipe restores order and scale."""
        if self.recipe.classes is not None:
            return ClassificationPrediction(scores.cpu().numpy(), self.recipe.classes.copy())
        if scores.ndim == 1:
            mean = scores.cpu().numpy()
            return RegressionPrediction(mean, np.empty((len(mean), 0), dtype=mean.dtype), ())
        return RegressionPrediction.from_quantile_grid(
            scores, levels, tails=self.recipe.post.quantile_tails
        )

    def predict_tensor(self, x_query):
        """Decode the fitted members without the final NumPy conversion."""
        if self.cache is None:
            raise ValueError("predict_tensor requires a cached fit")
        scores = self._tensor_scores(x_query)
        if self.recipe.classes is None and scores.ndim == 2:
            # Average the pooled quantile grid as in RegressionPrediction.
            scores = scores.float().mean(-1)
        return fitted_tensor_output(scores, self.recipe.classes)

    @property
    def max_query_group_size(self):
        return max(map(len, self.groups), default=None)

    def _predict_member_windows(
        self, x_query, size, levels, param, *, traversal, regression_width, input_views=1
    ):
        """Share staged groups across complete batches, retaining only inputs and scores on CPU."""
        query = getattr(x_query, "iloc", x_query)
        row_bytes = 0
        if len(self.groups) > 1:
            # Count features can double the input width. Prepared queries own their inputs.
            columns = 0 if isinstance(x_query, PreparedQuery) else np.shape(x_query)[1]
            width = regression_width if self.recipe.classes is None else len(self.recipe.classes)
            row_bytes = 2 * columns * 8 * input_views
            row_bytes += len(self.recipe.members) * width * max(4, param.element_size())

        def predict(window):
            if len(window) == 1:
                yield self._predict_batch(self._query_inputs(query[window.span]), levels)
                return
            pending = [[] for _ in window]
            host_inputs = []
            groups = self.replay_groups(self.groups, device=param.device, cpu_dtype=param.dtype)
            for group, state, index, batch in iter_group_queries(groups, window):
                last = group.stop == len(self.recipe.members)
                if isinstance(query, PreparedQuery):
                    inputs = query[batch]
                elif group.start == 0:
                    inputs = self._query_inputs(query[batch])
                    if not last:
                        host_inputs.append(tree_map(torch.Tensor.cpu, inputs))
                else:
                    inputs = tree_map(lambda t: t.to(param.device), host_inputs[index])
                current = self._window_scores(group, inputs, state)
                del inputs, state
                if last:
                    previous = [t.to(param.device) for t in pending[index]]
                    yield self._aggregate(previous + current, levels)
                    del previous
                    pending[index].clear()
                else:
                    pending[index].extend(t.cpu() for t in current)
                del current

        return self.predict_windows(
            len(x_query), size, predict, bytes_per_row=row_bytes,
            member_first=traversal == "member_first",
        )

    def _member_outputs(self, forward, *, cache, parameter, transform=None):
        predictions = iter_member_outputs(
            self.groups, forward, cache=cache,
            device=parameter.device, cpu_dtype=parameter.dtype,
        )
        return ordered_member_outputs(self.recipe.members, predictions, transform)

    def cache_blocks(self):
        for name, tensor in self.recipe.named_buffers():
            yield CacheBlock("recipe", tensor, name=name)
        if self.cache is not None:
            for group, state in self.resident_groups(self.groups):
                yield from self._group_blocks(tuple(group), state)

    def _group_blocks(self, members, state):
        raise NotImplementedError

    def _recipe_buffers(self, device):
        return [
            (mod, name, t)
            for mod in self.recipe.modules()
            for name, t in mod.named_buffers(recurse=False)
            if t.device != device
        ]

    def move_cache(self, device):
        # Stage every allocation before changing the active context.
        buffers = [
            (mod, name, t.to(device, non_blocking=device.type == "cuda"))
            for mod, name, t in self._recipe_buffers(device)
        ]
        cache = self.cache.moved(device) if self.cache is not None else None
        if device.type == "cuda":
            torch.cuda.current_stream(device).synchronize()
        for mod, name, tensor in buffers:
            setattr(mod, name, tensor)
        self.cache = cache


class ProjectedCacheNetwork(torch.nn.Module):
    """Networks whose column and row attention fill a shared projection dictionary."""

    def encode_support(self, support, labels, mask, *, cache_content):
        state = {}
        self(support, labels, mask, cache=state, cache_content=cache_content)
        return state

    def decode_query(self, query, state, mask, *, cache_content):
        # The network uses the label axis to locate the end of the support prefix.
        empty = query.new_empty((*query.shape[:-2], 0))
        return self(query, empty, mask, cache=state, cache_content=cache_content)


class MaskedSupportMixin:
    """Keep the fitted column mask and cache content with a tensor episode."""

    def encode_support(self, support, labels, categorical_mask=None, *, cache_content="auto"):
        mask = categorical_mask_for(support, categorical_mask)
        mode = self._cache_content(cache_content)
        return mask, mode, self.network.encode_support(support, labels, mask, cache_content=mode)

    def decode_query(self, query, state):
        mask, mode, cache = state
        return self.network.decode_query(query, cache, mask, cache_content=mode)


class MemberwiseKVContext(MemberRecipeContext):
    """Run fixed member recipes with a joint forward or reusable support.

    Families implement _member_inputs and return features, optional labels
    and column masks. Only a joint forward or prefill needs labels.
    """

    cache_content = "kv"
    squeeze_single_member = False

    pool_in_first_member_order = False
    regression_score_width = 1
    cache_traversal = "query_first"
    query_batch_size = None

    @property
    def device(self):
        return next(self.network.parameters()).device

    def __init__(
        self,
        network,
        recipe,
        batch_size,
        *,
        stream_from_cpu=False,
        cache_traversal="query_first",
        query_batch_size=None,
    ):
        super().__init__(recipe, batch_size, stream_from_cpu=stream_from_cpu)
        self.network = network
        self.cache_traversal = cache_traversal
        self.query_batch_size = query_batch_size

    @classmethod
    def create(cls, model, x, y, categorical_columns, *, stream_from_cpu=False):
        device = next(model.parameters()).device
        return cls(
            model.network,
            cls.recipe_class(x, y, categorical_columns, model.config, device),
            model.config.member_batch_size,
            stream_from_cpu=stream_from_cpu,
            cache_traversal=model.config.cache_traversal,
            query_batch_size=model.config.query_batch_size,
        )

    def fit(self):
        *inputs, target = self.recipe.take_context()

        def encode(group):
            support, labels, mask = self._member_inputs(group, inputs, target)
            return self.network.encode_support(support, labels, mask, cache_content=self.cache_content)

        self.fit_groups(self.groups, encode, stream_from_cpu=self.stream_from_cpu)

    @torch.no_grad()
    def predict(self, x_query, *, levels=DEFAULT_QUANTILES, query_batch_size=None):
        size = self.query_batch_size if query_batch_size is None else query_batch_size
        if size is not None and (type(size) is not int or size < 1):
            raise ValueError("query_batch_size must be a positive integer")
        if size is None or len(x_query) <= size:
            return self._predict_groups(
                self._query_inputs(x_query), None, self.cache, levels
            )

        return self._predict_member_windows(
            x_query, size, levels, next(self.network.parameters()),
            traversal=self.cache_traversal, regression_width=self.regression_score_width,
        )

    def _predict_batch(self, inputs, levels):
        return self._predict_groups(inputs, None, self.cache, levels)

    def _score_group(self, group, inputs, target, state):
        x, labels, mask = self._member_inputs(group, inputs, target)
        if state is None:
            scores = self.network(x, labels, mask)
        else:
            scores = self.network.decode_query(x, state, mask, cache_content=self.cache_content)
        if self.squeeze_single_member and len(group) == 1:
            return (scores,)
        return scores.unbind(0)

    def _window_scores(self, group, inputs, state):
        predictions = self._score_group(group, inputs, None, state)
        return [
            self.recipe.scores(self.recipe.members[i], pred)
            for i, pred in zip(group, predictions, strict=True)
        ]

    def predict_once(self, x_query, *, levels=DEFAULT_QUANTILES):
        *inputs, target = self.recipe.take_context()
        query = self.recipe.query(x_query)
        combined = [torch.cat((x, q)) for x, q in zip(inputs, query, strict=True)]
        return self._predict_groups(combined, target, None, levels)

    def _tensor_scores(self, x_query):
        inputs = self._query_inputs(x_query, tensor=True)
        return self._pool(self._group_outputs(inputs, None, self.cache))

    def _pool(self, outputs):
        scores = torch.stack(outputs)
        # Restore the FP32 query dtype before pooling logits, even under AMP.
        if self.recipe.classes is not None:
            scores = scores.float()
        return pool_member_scores(
            scores, self.recipe.post, classes=self.recipe.classes,
            reference=self.recipe.members[0] if self.pool_in_first_member_order else None,
        )

    def _aggregate(self, outputs, levels):
        return self._decode(self._pool(outputs), levels)

    def _predict_groups(self, inputs, target, cache, levels):
        return self._aggregate(self._group_outputs(inputs, target, cache), levels)

    def _group_outputs(self, inputs, target, cache):
        def forward(group, state):
            return self._score_group(group, inputs, target, state)

        return self._member_outputs(
            forward, cache=cache, parameter=next(self.network.parameters()),
            transform=self.recipe.scores,
        )

    def _group_blocks(self, members, state):
        for key, entry in state.items():
            if isinstance(key, tuple):
                component, layer = key
                yield CacheBlock(component, entry, members, layer)
            else:
                yield CacheBlock("member_state", entry, members, name=key)

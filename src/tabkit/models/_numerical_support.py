"""Shared numerical ensembles, including reusable KV and bounded-width class heads."""

from dataclasses import replace

import numpy as np
import pandas as pd
import torch

from ..context import CacheBlock, ManagedCache, MemberBatchContext, PreparedContext
from ..inference.presets import InferencePreset
from ..modeling_outputs import fitted_tensor_output
from ..modeling_utils import CachedSupportMixin, SupportSetPredictionMixin, TabModel
from ..postprocessing import bar_statistics, classification_probabilities, mean_members
from ..prepared_query import PreparedQuery
from ..preprocessing import OrdinalFrameEncoder
from ..preprocessing.ensemble import EnsembleMember, member_ranges
from ..preprocessing.transforms import ArrayNumericalView, fit_member_views
from ..processing_config import PostprocessingConfig, PreprocessingConfig
from ..task import (
    DEFAULT_QUANTILES,
    ClassificationPrediction,
    RegressionPrediction,
    TabSchema,
    context_labels,
    quantile_levels,
    regression_targets,
)


class HostTabSupport(ManagedCache):
    """Host-side table state follows the owner without moving any projected KV."""

    def cache_blocks(self):
        return ()

    def move_cache(self, device):
        # Support tables stay in host memory; forward follows the owning network.
        pass


class ArrayMember(EnsembleMember):
    def __init__(self, index, view_id, columns, class_indices=None):
        super().__init__(index, view_id)
        self.columns = columns
        self.register_buffer("class_indices", class_indices)


class NumericalEnsembleSupport(MemberBatchContext):
    """Fit numerical views once and reduce ordered scores for joint and cached queries.

    A family with a different input layout can implement forward_group. It receives
    fitted view IDs and returns [members, rows, ...] in each member's class order.
    """

    def __init__(self, head, x, y, categorical_columns, *, permutations=None, ddof=1):
        self.head = head
        self.fit_members(x, y, categorical_columns, permutations=permutations, ddof=ddof)

    @property
    def device(self):
        return next(self.head.parameters()).device

    @property
    def max_classes(self):
        return self.head.config.max_classes

    def _groups(self):
        return member_ranges(self.members, self.head.config.estimator_batch_size)

    def cache_blocks(self):
        return ()

    @property
    def member_features(self):
        return tuple(len(member.columns) for member in self.members)

    def fit_members(self, x, y, categorical_columns, *, permutations=None, ddof=1):
        head = self.head
        config = head.config
        schema, frame = TabSchema.fit(x, categorical_columns, preserve_tensor=True)
        self.encoder, values = OrdinalFrameEncoder.fit_views(frame, schema)
        self.post = config.postprocessing or PostprocessingConfig(**config.output_defaults())
        self.classes = None
        if head.task == "classification":
            self.classes, labels = np.unique(context_labels(y, len(frame)), return_inverse=True)
            if len(self.classes) > self.max_classes:
                raise ValueError(f"Checkpoint supports at most {self.max_classes} classes")
        else:
            targets = regression_targets(y, len(frame))
            self.center = targets.mean()
            self.scale = targets.std(ddof=ddof) if len(targets) > ddof else 0.0
            labels = (targets - self.center) / (self.scale or 1.0)
        self.labels = torch.as_tensor(labels)

        policy = config.preprocessing or PreprocessingConfig(transforms=("identity",))
        rng = np.random.default_rng(config.seed)
        view_ids, self.views = fit_member_views(
            policy, config.num_estimators,
            lambda name: ArrayNumericalView(values, name, policy, config.seed),
            share_custom=True,
        )
        self.members = []
        for i, view_id in enumerate(view_ids):
            # Keep the same random draws regardless of how members are batched.
            columns, classes = permutations or ("random" if i else "none", "none")
            indices = self._order(rng, values.shape[1], columns, i)
            class_indices = None
            if self.classes is not None and permutations is not None:
                order = self._order(rng, len(self.classes), classes, i)
                class_indices = torch.from_numpy(order)
            self.members.append(ArrayMember(i, view_id, indices, class_indices))

    @staticmethod
    def _order(rng, width, method, index):
        if method == "random":
            return rng.permutation(width)
        if method == "shift":
            return np.roll(np.arange(width), index)
        if method == "none":
            return np.arange(width)
        raise ValueError(f"Unsupported permutation {method!r}")

    def _member_forward(self, x, y, **options):
        if self.classes is None and self.head.regression_output == "mean":
            y = y.to(x)
        scores = self.head(x, y, **options)
        if "store" in options:
            return scores
        return self._check_scores(scores, x, y)

    def _check_scores(self, scores, x, y=None):
        self.head._check_query_output(scores, x, y)
        if self.classes is not None:
            if scores.ndim != 3 or scores.size(-1) < len(self.classes):
                raise ValueError("Expected one logit per class for each query row")
        elif self.head.regression_output == "mean" and scores.shape[2:] not in ((), (1,)):
            raise ValueError("Expected one regression mean per query row")
        return scores

    def _group_labels(self, group):
        if self.members[group[0]].class_indices is None:
            return self.labels.expand(len(group), -1)
        return torch.stack([self.members[i].class_indices[self.labels] for i in group])

    def _group_rows(self, group, views=None):
        if isinstance(views, PreparedQuery):
            return torch.stack([views.values[i] for i in group])
        arrays = []
        for i in group:
            member = self.members[i]
            key = member.view_id
            table = self.views[key].X_transformed_ if views is None else views[key]
            arrays.append(table[:, member.columns])
        if isinstance(arrays[0], torch.Tensor):
            return torch.stack(arrays)
        return torch.from_numpy(np.stack(arrays))

    def _table(self, group, views=None):
        return self._group_rows(group, views).to(next(self.head.parameters()))

    def forward_group(self, group, views, state):
        support, query = self._group_rows(group), self._group_rows(group, views)
        if support.device != query.device:
            support, query = support.to(self.device), query.to(self.device)
        rows = torch.cat((support, query), dim=1)
        labels = self._group_labels(group).to(self.device)
        return self._member_forward(rows.to(next(self.head.parameters())), labels)

    def _query_views(self, query):
        if isinstance(query, PreparedQuery):
            return query
        return {k: view.transform(query) for k, view in self.views.items()}

    def prepare_members(self, query):
        views = self._query_views(self.encoder.query_values(query))
        for group in self._groups():
            for i, values in zip(group, self._table(group, views), strict=True):
                yield values, self.members[i].columns, None

    def _logits(self, query):
        views = self._query_views(query)
        weight = next(self.head.parameters())
        for group, state in self.replay_groups(
            self._groups(), device=weight.device, cpu_dtype=weight.dtype
        ):
            scores = self.forward_group(group, views, state).float()
            if self.classes is not None:
                width = len(self.classes)
                if self.members[group[0]].class_indices is None:
                    scores = scores[..., :width]
                else:
                    scores = torch.stack([
                        self.members[i].align_scores(z, width)
                        for i, z in zip(group, scores, strict=True)
                    ])
            yield scores

    def predict_tensor(self, x_query):
        # Some fitted tables must replay the support: for example a constant
        # EXAONE column can become active only after the query rows arrive.
        if self.cache is None and not self.head.supports_input_grad:
            raise NotImplementedError("Tensor queries require reusable support for this table")
        query = x_query if isinstance(x_query, PreparedQuery) else self.encoder.query_tensor(x_query)
        parts = [self._predict_rows(rows, (), tensor=True) for rows in self._chunks(query)]
        return fitted_tensor_output(parts[0] if len(parts) == 1 else torch.cat(parts), self.classes)

    def _predict_rows(self, rows, levels, *, tensor=False):
        groups = self._logits(rows)
        if self.classes is not None:
            values = classification_probabilities(groups, self.post)
            return values if tensor else values.cpu().numpy()
        return self._regression_batch(groups, levels, tensor=tensor)

    def _predict_array(self, x, levels):
        query = x if isinstance(x, PreparedQuery) else self.encoder.query_values(x)
        pieces = [self._predict_rows(rows, levels) for rows in self._chunks(query)]
        if not pieces:
            width = len(self.classes) if self.classes is not None else 1 + len(levels)
            return np.empty((0, width))
        return pieces[0] if len(pieces) == 1 else np.concatenate(pieces)

    @torch.no_grad()
    def predict(self, x, *, levels=DEFAULT_QUANTILES):
        if self.classes is not None:
            return ClassificationPrediction(self._predict_array(x, ()), self.classes.copy())
        if self.head.regression_output == "mean":
            return self.predict_point(x)
        levels = quantile_levels(levels)
        stats = self._predict_array(x, levels)
        return RegressionPrediction(stats[:, 0], stats[:, 1:], levels)

    @torch.no_grad()
    def predict_point(self, x):
        return self._predict_array(x, ())[:, 0]

    def _chunks(self, query):
        size = self.head.config.query_chunk_size
        for start in range(0, len(query), size):
            yield query[start : start + size]

    def _bucket_statistics(self, groups, levels):
        borders = self.head.output_borders(self.device)
        return (bar_statistics(z / self.post.temperature, borders, levels) for z in groups)

    def _regression_batch(self, groups, levels, *, tensor=False):
        kind = self.head.regression_output
        if kind == "quantiles":
            # Quantile heads share one grid. Pool it before interpolation.
            grid = mean_members(
                groups, self.post.trim_fraction, reducer=self.post.member_reducer,
                kind="standardized_quantiles",
            ).sort(-1).values
            grid = grid * self.scale + self.center
            return self._grid_point(grid) if tensor else self._quantile_statistics(grid, levels)
        if kind == "bucket_logits":
            # Each member defines a distribution. Decode before averaging statistics.
            stats = self._bucket_statistics(groups, levels)
        elif kind == "mean":
            stats = (z.unsqueeze(-1) if z.ndim == 2 else z for z in groups)
        else:
            raise ValueError(f"Unsupported numerical ensemble output {kind!r}")
        pooled = mean_members(
            stats, self.post.trim_fraction, reducer=self.post.member_reducer,
            kind="standardized_mean_and_quantiles" if levels else "standardized_mean",
            quantile_levels=levels,
        )
        return self._restore_statistics(pooled[:, 0] if tensor else pooled, tensor=tensor)

    def _grid_point(self, grid):
        return grid.mean(-1)

    def _restore_statistics(self, stats, *, tensor=False):
        values = stats * self.scale + self.center
        return values if tensor else values.cpu().numpy()

    def _quantile_statistics(self, grid, levels):
        if not levels:
            return self._grid_point(grid).unsqueeze(-1).cpu().numpy()
        decoded = RegressionPrediction.from_quantile_grid(
            grid, levels, tails=self.post.quantile_tails
        )
        return np.column_stack((decoded.mean, decoded.quantiles))


class CachedNumericalSupport(NumericalEnsembleSupport):
    """Cache fixed support in member groups.

    The default head appends layer states to store and reads them back via kv.
    Other layouts override encode_group and decode_group together. Override
    can_cache_support when a query can change the fitted support representation.
    """

    query_needs_support = True

    def can_cache_support(self, support):
        return True

    def cache_blocks(self):
        for group, layers in self.resident_groups(self._groups()):
            for index, state in enumerate(layers):
                yield CacheBlock("kv", state, tuple(group), index)

    def encode_group(self, support, labels):
        layers = []
        self._member_forward(support, labels, store=layers)
        if not layers:
            raise ValueError("Cached forward must append layer states to store during prefill")
        return layers

    def decode_group(self, support, labels, query, layers):
        return self._member_forward(torch.cat((support, query), dim=1), labels, kv=layers)

    def build_cache(self, stream_from_cpu):
        def encode(group):
            x = self._table(group)
            if not self.can_cache_support(x):
                return None
            y = self._group_labels(group).to(self.device)
            return self.encode_group(x, y)

        if not self.fit_groups(self._groups(), encode, stream_from_cpu=stream_from_cpu):
            return "support"
        if not self.query_needs_support:
            for view in self.views.values():
                view.X_transformed_ = None
            self.labels = None
        return "kv"

    def forward_group(self, group, views, state):
        if state is None:
            return super().forward_group(group, views, state)
        rows = self._table(group, views)
        support = labels = None
        if self.query_needs_support:
            support = self._table(group)
            labels = self._group_labels(group).to(self.device)
        return self.decode_group(support, labels, rows, state)


def _many_class_codebook(n_classes, alphabet, seed):
    """Balance individual class coverage and maximize pairwise code distance."""
    from math import ceil, log
    from scipy.spatial.distance import pdist

    rest = alphabet - 1
    levels = ceil(log(n_classes, alphabet))
    coverage = max(ceil(n_classes / rest), levels)
    n_codes = max(coverage, min(coverage * 4, max(coverage, 4 * levels)))
    rng = np.random.RandomState(seed)
    best_score = best = None
    for _ in range(50):
        draw = np.random.RandomState(rng.randint(0, 2**31 - 1))
        book = np.full((n_codes, n_classes), rest)
        counts = np.zeros(n_classes, dtype=int)
        for row in book:
            chosen = np.argsort(counts + draw.uniform(0, 0.1, size=n_classes))[:rest]
            row[chosen] = draw.permutation(rest)
            counts[chosen] += 1
        if n_classes > 200:
            return book
        distances = pdist(book.T, metric="hamming") * n_codes
        score = (int(np.rint(distances.min())), distances.mean())
        if best_score is None or score > best_score:
            best_score, best = score, book
    return best


class ManyClassSupport(HostTabSupport):
    """Apply the released ECOC recipe to the family's own ten-class head."""

    def __init__(self, head, frame, labels, classes, schema, state_cls, options, *, seed=None):
        self.head, self.schema, self.classes = head, schema, classes
        self.frame, self.labels = frame, labels
        self.state_cls, self.options = state_cls, options
        self.codes = _many_class_codebook(
            len(classes), head.config.max_classes, head.config.seed if seed is None else seed
        )

    def predict(self, x):
        frame = self.schema.align(x)
        if not len(frame):
            return ClassificationPrediction(
                np.empty((0, len(self.classes))), self.classes.copy()
            )
        scores = np.zeros((len(frame), len(self.classes)), dtype=float)
        rest = self.head.config.max_classes - 1
        # The published ECOC wrapper queries its support and test rows together.
        # Keep that workload in the measured prediction path.
        queries = pd.concat((self.frame, frame), ignore_index=True)
        for code in self.codes:
            state = self.state_cls(
                self.head,
                self.frame,
                code[self.labels],
                self.schema.categorical,
                **self.options,
            )
            result = state.predict(queries)
            probs = np.zeros((len(frame), rest + 1), dtype=np.float64)
            probs[:, result.classes] = result.probabilities[len(self.frame) :]
            individual = code != rest
            scores[:, individual] += np.log(
                np.clip(probs[:, code[individual]], 1e-12, 1.0)
            )
        scores /= (self.codes != rest).sum(axis=0)
        probs = np.exp(scores - scores.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        return ClassificationPrediction(probs, self.classes.copy())


def prepare_family_support(head, x, y, categorical_columns, state_cls, **options):
    if head.task == "classification":
        classes, labels = np.unique(context_labels(y, len(x)), return_inverse=True)
        if len(classes) > head.config.max_classes:
            schema, frame = TabSchema.fit(x, categorical_columns)
            state = ManyClassSupport(
                head, frame, labels, classes, schema, state_cls, options
            )
            return PreparedContext(state, kind="support", rows=len(x), owner=head)
    state = state_cls(head, x, y, categorical_columns, **options)
    return PreparedContext(state, kind="support", rows=len(x), owner=head)


class NumericalICLModel(SupportSetPredictionMixin, TabModel):
    """A numerical task head with a complete table recipe for independent queries.

    Implement forward(x, y) with support followed by queries, batch first.
    Return logits [batch, queries, classes] or standardized means [batch, queries].
    Declare config_class and register this network for one or both tasks.
    A task-specific subclass can fix task to a single value.
    """

    classification_output = "logits"
    regression_output = "mean"
    supports_distribution = False
    context_kind = "support"
    managed_cache = True
    support_class = NumericalEnsembleSupport
    inference_preset = InferencePreset(
        tensor_input=True, independent_queries=True, member_batch_size=1,
    )

    def __init__(self, config):
        super().__init__(config)
        self.task = config.task

    @classmethod
    def from_native_checkpoint(cls, path, **options):
        from safetensors import safe_open

        from ..auto import AutoConfig

        declared = getattr(cls, "task", None)
        task = options.pop("task", declared)
        if declared and task != declared:
            raise ValueError(f"{cls.__name__} requires task={declared!r}")
        with safe_open(path, framework="pt") as snapshot:
            if "config" in (snapshot.metadata() or {}):
                config = AutoConfig._from_snapshot(snapshot)
                if not isinstance(config, cls.config_class) or (task and config.task != task):
                    raise ValueError("Checkpoint does not match the requested model and task")
                config = replace(config, **options)
            else:
                if task is None:
                    raise ValueError("Specify task when loading a state dict without a config")
                config = cls.config_class(task=task, **options)
            head = cls(config)
            head.load_state_dict(
                {key: snapshot.get_tensor(key) for key in snapshot.keys()}, assign=True
            )
        return head.eval()

    def prepare_support(self, x, y, *, categorical_columns=None):
        return prepare_family_support(self, x, y, categorical_columns, self.support_class)


class EncodedNumericalSupport(CachedNumericalSupport):
    """Only the encoded state survives prefill. No support rows are staged at query time."""

    query_needs_support = False

    def encode_group(self, support, labels):
        if self.classes is None and self.head.regression_output == "mean":
            labels = labels.to(support)
        state = self.head.encode_support(support, labels)
        if state is None:
            raise ValueError("encode_support must return a cache state")
        return state

    def decode_group(self, support, labels, query, layers):
        return self._check_scores(self.head.decode_query(query, layers), query)

    def cache_blocks(self):
        for group, state in self.resident_groups(self._groups()):
            yield CacheBlock(self.head.context_kind, state, tuple(group))


class CachedNumericalICLModel(CachedSupportMixin, NumericalICLModel):
    """Implement encode_support(x, y) and decode_query(query, state).

    State can be a nested tensor tree. The same two operations serve joint
    forward, prefill and cached replay. Heads needing the entire input on
    replay can instead implement forward(x, y, *, store=None, kv=None).
    """

    context_kind = "kv"
    tensor_query_requires = {}
    inference_preset = InferencePreset(
        tensor_input=True, independent_queries=True, member_batch_size=1,
        cache_devices=("device", "cpu", "cpu_members"),
    )

    @property
    def support_class(self):
        if hasattr(self, "encode_support") != hasattr(self, "decode_query"):
            raise TypeError("Implement both encode_support and decode_query")
        return EncodedNumericalSupport if hasattr(self, "encode_support") else CachedNumericalSupport

    def forward(self, x, y):
        boundary = y.size(1)
        state = self.encode_support(x[:, :boundary], y)
        return self.decode_query(x[:, boundary:], state)

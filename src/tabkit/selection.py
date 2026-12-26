"""Select support rows by position, before fitting any table transforms."""

# QuantileContext and KMeansContext are inspired by TabTune's context sampling.
# See docs/extensions/context-tools.md#references for the source revision.
# BalancedContext extends the idea of TabPFN's majority downsampling to a
# fixed multiclass budget. See docs/extensions/imbalanced-classification.md.

from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, replace
from typing import TYPE_CHECKING, Protocol

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from .tab_tensor import TabTensor


def _check_support(X, y=None):
    """Check the original row boundary and index before converting either input."""
    from .tab_tensor import TabTensor

    if isinstance(X, TabTensor) and X.support_rows not in (None, len(X)):
        raise ValueError("Pass only support rows. The table contains query rows.")
    if (
        isinstance(X, (pd.DataFrame, TabTensor))
        and isinstance(y, (pd.Series, pd.DataFrame))
        and not X.index.equals(y.index)
    ):
        raise ValueError("The target index must match the support index in order.")


class ContextSelector:
    """A reusable fit-time policy. Fit it separately to freeze one positional selection."""

    def fit(self, X, y, *, task="classification", seed=0):
        from .task import TabSchema, classification_targets, regression_targets

        if task not in ("classification", "regression"):
            raise ValueError("Expected classification or regression")
        _check_support(X, y)
        _, frame = TabSchema.fit(X, preserve_tensor=True)
        if task == "classification":
            targets = classification_targets(y, len(frame))
            _, labels = np.unique(targets, return_inverse=True)
        else:
            labels = regression_targets(y, len(frame))
        rows = self(frame, labels, task=task, seed=seed)
        return IndexContext(_positions(rows, len(frame)))

    def __call__(
        self, X: "pd.DataFrame | TabTensor", y, *, task: str, seed: int
    ) -> list[int] | tuple[int, ...] | np.ndarray:
        raise NotImplementedError


def _size(value):
    if type(value) is not int or value < 1:
        raise ValueError("Context size must be a positive integer")


def _positions(values, rows=None):
    if isinstance(values, (tuple, list)) and any(
        isinstance(i, (bool, np.bool_)) for i in values
    ):
        raise ValueError("Context positions must be integers")
    indices = np.asarray(values)
    if (
        indices.ndim != 1
        or not indices.size
        or indices.dtype.kind not in "iu"
        or indices.min() < 0
        or (rows is not None and indices.max() >= rows)
    ):
        raise ValueError("Expected nonempty, in-bounds integer context positions")
    if len(np.unique(indices)) != len(indices):
        raise ValueError("Context positions must be distinct")
    return indices.astype(np.intp, copy=True)


@dataclass(frozen=True)
class IndexContext(ContextSelector):
    """Fixed positional indices relative to the current fit, independent of index labels."""

    indices: tuple[int, ...]

    def __post_init__(self):
        object.__setattr__(self, "indices", tuple(_positions(self.indices).tolist()))

    def __call__(self, X, y, *, task, seed):
        return self.indices

    def select(self):
        """Return a fresh vector of the frozen support positions."""
        return np.asarray(self.indices, dtype=np.intp)


@dataclass(frozen=True)
class _SeededContext(ContextSelector):
    size: int
    seed: int | None = None

    def __post_init__(self):
        _size(self.size)
        if self.seed is not None and (type(self.seed) is not int or self.seed < 0):
            raise ValueError("Context seed must be a nonnegative integer")


@dataclass(frozen=True)
class RandomContext(_SeededContext):
    """Sample without replacement, retaining the input order."""

    def __call__(self, X, y, *, task, seed):
        if self.size >= len(X):
            return np.arange(len(X))
        rng = np.random.default_rng(seed if self.seed is None else self.seed)
        return np.sort(rng.choice(len(X), self.size, replace=False))

    def sample_stream(self, chunks, *, seed=0):
        """Sample (features, labels) chunks in one pass, retaining global positions."""
        from .streaming import sample_stream

        samples, _ = sample_stream(chunks, self, seed)
        return samples[0]


def _class_quotas(counts, size, *, require_all):
    if require_all and size < len(counts):
        raise ValueError("Context size must cover all classes")
    quota = counts.astype(float) * size / counts.sum()
    take = np.floor(quota).astype(int)
    if size >= len(counts):
        take = np.maximum(take, 1)
    excess = take.sum() - size
    for i in np.argsort(-take):
        if excess <= 0:
            break
        change = min(excess, take[i] - 1)
        take[i] -= change
        excess -= change
    for i in np.argsort(-(quota - take))[: size - take.sum()]:
        take[i] += 1
    return take


def _balanced_quotas(counts, size):
    """Share the budget equally, redistributing slots from exhausted classes."""
    if size < len(counts):
        raise ValueError("Context size must cover all classes")
    remaining = size
    for i, count in enumerate(np.sort(counts)):
        share = remaining // (len(counts) - i)
        if count > share:
            break
        remaining -= count
    take = np.minimum(counts, share)
    # Give indivisible slots to eligible classes in label order.
    take[np.flatnonzero(take < counts)[: size - take.sum()]] += 1
    return take


def _shared_quotas(counts, size):
    """TabArena's shared subset rounds toward the largest remaining population."""
    if size < len(counts):
        raise ValueError("Context size must cover all classes")
    take = np.maximum(1, counts * size // counts.sum())
    for _ in range(int(take.sum()) - size):
        take[take.argmax()] -= 1
    for _ in range(size - int(take.sum())):
        take[(counts - take).argmax()] += 1
    return take


def _strata(y, size, *, require_all=True, quotas=None):
    _, inverse, counts = np.unique(y, return_inverse=True, return_counts=True)
    take = (
        _class_quotas(counts, size, require_all=require_all)
        if quotas is None
        else quotas(counts, size)
    )
    # One stable grouping avoids scanning a large table once per class.
    groups = np.split(np.argsort(inverse.ravel(), kind="stable"), counts.cumsum()[:-1])
    return zip(groups, take, strict=True)


def stratified_indices(y, size, rng, *, require_all=False, quotas=None):
    """Proportional allocation with one slot per class when the budget permits."""
    return np.concatenate(
        [
            rng.choice(group, size=n, replace=False)
            for group, n in _strata(y, size, require_all=require_all, quotas=quotas)
            if n
        ]
    )


def select_shared_context(frame, y, *, size, task, seed):
    """Select one sorted subset before the ensemble fits any input or target transforms."""
    if size is None or len(frame) <= size:
        return frame, y, None
    from .task import context_labels, regression_targets

    rng = np.random.default_rng(seed)
    if task == "classification":
        targets = context_labels(y, len(frame))
        rows = stratified_indices(targets, size, rng, quotas=_shared_quotas)
    else:
        targets = regression_targets(y, len(frame))
        rows = rng.choice(len(frame), size=size, replace=False)
    rows.sort()
    if isinstance(frame, (tuple, list)):
        frame = np.asarray(frame)
    return _take_rows(frame, rows, family=True), targets[rows], rows


@dataclass(frozen=True)
class StratifiedContext(RandomContext):
    """Select a classification context with coverage of every training class."""

    def __call__(self, X, y, *, task, seed):
        if task != "classification":
            raise ValueError("StratifiedContext requires classification labels")
        if self.size >= len(X):
            return np.arange(len(X))
        rng = np.random.default_rng(seed if self.seed is None else self.seed)
        return np.sort(stratified_indices(y, self.size, rng, require_all=True))


@dataclass(frozen=True)
class BalancedContext(_SeededContext):
    """Sample up to size distinct rows, sharing the budget across classes."""

    def __call__(self, X, y, *, task, seed):
        from .task import classification_targets

        if task != "classification":
            raise ValueError("BalancedContext requires classification labels")
        _check_support(X, y)
        labels = classification_targets(y, len(X))
        if self.size >= len(X):
            return np.arange(len(X))
        rng = np.random.default_rng(seed if self.seed is None else self.seed)
        groups = _strata(labels, self.size, quotas=_balanced_quotas)
        selected = [rng.choice(rows, n, replace=False) for rows, n in groups]
        return np.sort(np.concatenate(selected))


@dataclass(frozen=True)
class QuantileContext(_SeededContext):
    """Sample regression rows proportionally from target quantile bins."""

    bins: int = 10

    def __post_init__(self):
        super().__post_init__()
        if type(self.bins) is not int or self.bins < 1:
            raise ValueError("bins must be a positive integer")

    def __call__(self, X, y, *, task, seed):
        if task != "regression":
            raise ValueError("QuantileContext requires regression targets")
        _check_support(X)
        if self.size >= len(X):
            return np.arange(len(X))
        rng = np.random.default_rng(seed if self.seed is None else self.seed)
        levels = np.linspace(0, 1, min(self.bins, self.size) + 1)[1:-1]
        cuts = np.quantile(y, levels, method="inverted_cdf")
        groups = np.searchsorted(cuts, np.asarray(y).ravel())
        return np.sort(stratified_indices(groups, self.size, rng))


def _cluster_features(X):
    from scipy.sparse import hstack
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    from .task import TabSchema

    schema, frame = TabSchema.fit(X)
    blocks = []
    numeric = frame.drop(columns=list(schema.categorical))
    if numeric.shape[1]:
        values = numeric.to_numpy(dtype=float, na_value=np.nan, copy=True)
        values[~np.isfinite(values)] = np.nan
        # Keep medians and variances in range without rounding normal binary values.
        largest = np.fmax.reduce(np.abs(values), axis=0, initial=0.0)
        np.ldexp(values, -np.frexp(largest)[1], out=values)
        values = pd.DataFrame(values)
        filled = values.fillna(values.median()).fillna(0)
        blocks.append(StandardScaler().fit_transform(filled))
    if schema.categorical:
        codes = np.column_stack([pd.factorize(frame[c])[0] for c in schema.categorical])
        blocks.append(OneHotEncoder(max_categories=64).fit_transform(codes))
        return hstack(blocks, format="csr")
    return blocks[0]


def _representatives(features, rows, size, rng):
    from sklearn.cluster import MiniBatchKMeans

    if size == len(rows):
        return rows
    if size == 1:
        return rng.choice(rows, size=1)
    model = MiniBatchKMeans(
        n_clusters=min(size, 512), n_init=1, random_state=int(rng.integers(2**31))
    )
    labels = model.fit_predict(features[rows])
    # A shuffled first occurrence samples uniformly inside each occupied cluster.
    order = rng.permutation(len(rows))
    _, first = np.unique(labels[order], return_index=True)
    keep = np.zeros(len(rows), dtype=bool)
    keep[first] = True
    keep[np.flatnonzero(~keep)[: size - len(first)]] = True
    return rows[order[keep]]


@dataclass(frozen=True)
class KMeansContext(_SeededContext):
    """Select diverse support rows, reserving proportional quotas for classification."""

    def __call__(self, X, y, *, task, seed):
        _check_support(X)
        if self.size >= len(X):
            return np.arange(len(X))
        rng = np.random.default_rng(seed if self.seed is None else self.seed)
        if task == "classification":
            groups = _strata(y, self.size, require_all=True)
        else:
            groups = [(np.arange(len(X)), self.size)]
        features = _cluster_features(X)
        selected = [
            _representatives(features, rows, size, rng)
            for rows, size in groups
        ]
        return np.sort(np.concatenate(selected))


@dataclass(frozen=True)
class RecentContext(ContextSelector):
    """Select the last rows of an ordered table or order stably by a time column."""

    size: int
    time_column: str | None = None

    def __post_init__(self):
        _size(self.size)

    def __call__(self, X, y, *, task, seed):
        if self.time_column is None:
            return np.arange(max(0, len(X) - self.size), len(X))
        if self.time_column not in X.columns:
            raise ValueError(f"Unknown time column {self.time_column!r}")
        if not isinstance(X, pd.DataFrame):
            return X.recent_rows(self.time_column, self.size)
        times = X[self.time_column]
        if times.isna().any():
            raise ValueError("Time column contains missing values")
        return np.argsort(times.to_numpy(), kind="stable")[-self.size :]


_SELECTORS = {
    "indices": IndexContext,
    "random": RandomContext,
    "stratified": StratifiedContext,
    "balanced": BalancedContext,
    "quantile": QuantileContext,
    "kmeans": KMeansContext,
    "recent": RecentContext,
}


def resolve_selector(value):
    if isinstance(value, (QueryContextSelector, FittedQueryContext)):
        raise TypeError("Pass query-dependent selectors to predict_with_context")
    if isinstance(value, dict):
        options = value.copy()
        kind = options.pop("kind", None)
        if kind not in _SELECTORS:
            raise ValueError(f"Unknown context selector {kind!r}")
        return _SELECTORS[kind](**options)
    if not callable(value):
        raise TypeError(
            "context_selector must be a callable or a selector configuration"
        )
    return value


def selector_config(value):
    """Keep built-in policies JSON compatible. Custom code stays local to the caller."""
    selector = resolve_selector(value)
    for name, cls in _SELECTORS.items():
        if type(selector) is cls:
            return {"kind": name, **asdict(selector)}
    return selector


def context_selections(value, count, seed):
    """Advance only the selection seed. Model and processing seeds stay fixed."""
    selector = resolve_selector(value)
    if count > 1 and isinstance(selector, (IndexContext, RecentContext)):
        raise ValueError("Multiple contexts require a sampling policy, not fixed rows")
    for i in range(count):
        if isinstance(selector, _SeededContext):
            base = seed if selector.seed is None else selector.seed
            yield replace(selector, seed=base + i), seed
        else:
            yield selector, seed + i


def select_context(selector, frame, y, *, task, seed, family=False):
    values = selector(frame, y, task=task, seed=seed)
    if family and values is None:
        return frame, y, None
    positions = _positions(values, len(frame))
    x = _take_rows(frame, positions, family=family)
    targets = y.iloc[positions] if hasattr(y, "iloc") else np.asarray(y)[positions]
    return x, targets, positions


def _take_rows(frame, positions, *, family=False):
    x = getattr(frame, "iloc", frame)[positions]
    return x if family else _support_categories(x)


def _support_categories(x):
    # Even a full training fold can retain the validation vocabulary after slicing.
    from .tab_tensor import TabTensor

    if isinstance(x, TabTensor):
        return x.remove_unused_categories()
    if isinstance(x, pd.DataFrame):
        x = x.copy(deep=False)
        for name in x.select_dtypes(include="category"):
            x[name] = x[name].cat.remove_unused_categories()
    return x


class ContextIndex(Protocol):
    """A fitted search index. Each result contains support positions, in context order."""

    def search(self, X_query, k: int) -> Iterable[list[int] | tuple[int, ...] | np.ndarray]: ...


class QueryContextSelector:
    """Build a search index once per support set, independently of the estimator."""

    size: int

    def build_index(self, X) -> ContextIndex:
        raise NotImplementedError

    def fit(self, X, y, *, task="classification", seed=0, categorical_columns=None):
        return FittedQueryContext(self, X, y, task, seed, categorical_columns)

    def __call__(self, X, y, X_query, *, task, seed):
        return self.build_index(X).search(X_query, min(self.size, len(X)))


@dataclass(frozen=True)
class RetrievalContext(QueryContextSelector):
    """Wrap a factory that receives aligned support features and returns a ContextIndex."""

    size: int
    index_factory: Callable

    def __post_init__(self):
        _size(self.size)

    def build_index(self, X):
        return self.index_factory(X)


@dataclass(frozen=True)
class NearestContext(QueryContextSelector):
    """Exact scaled Euclidean neighbors with bounded query and support blocks."""

    size: int
    batch_size: int = 128
    support_batch_size: int = 8192

    def __post_init__(self):
        _size(self.size)
        _size(self.batch_size)
        _size(self.support_batch_size)

    def build_index(self, X):
        from ._neighbors import ExactNeighbors

        return ExactNeighbors(X, self.batch_size, self.support_batch_size)


class FittedQueryContext:
    """Own an index and its matching support. Keep the source table unchanged while in use."""

    def __init__(self, selector, X, y, task, seed, categorical_columns):
        from .task import TabSchema, context_labels, regression_targets

        if task not in ("classification", "regression"):
            raise ValueError("Expected classification or regression")
        self.schema, self.support = TabSchema.fit(
            X, categorical_columns, preserve_tensor=True
        )
        self.task, self.seed = task, seed
        self.categorical_columns = self.schema.categorical if categorical_columns is not None else None
        self.target_name = y.name if isinstance(y, pd.Series) else None
        self.selector = selector
        if isinstance(selector, NearestContext) and self.schema.categorical:
            raise ValueError("NearestContext needs numerical columns")
        validate = context_labels if task == "classification" else regression_targets
        self.labels = validate(y, len(self.support))
        self.classes = np.unique(self.labels) if task == "classification" else None
        self.index = None
        if isinstance(selector, QueryContextSelector):
            self.index = selector.build_index(self.support)
            self.k = min(selector.size, len(self.support))
            if not callable(getattr(self.index, "search", None)):
                raise TypeError("An index must implement search(X_query, k)")

    def select(self, X_query):
        """Return a tuple of ordered support positions for each query."""
        query = self.schema.align(X_query, preserve_tensor=True)
        return tuple(self._selections(query))

    def _selections(self, query):
        if not len(query):
            raise ValueError("Provide at least one query")
        if self.index is not None:
            selections = self.index.search(query, self.k)
        else:
            selections = self.selector(
                self.support, self.labels, query, task=self.task, seed=self.seed
            )
        count = 0
        for count, selection in enumerate(selections, 1):
            if count > len(query):
                raise ValueError("Expected one context per query row")
            rows = _positions(selection, len(self.support))
            if self.index is not None and len(rows) != self.k:
                raise ValueError(f"Expected {self.k} distinct neighbors per query")
            yield tuple(rows.tolist())
        if count != len(query):
            raise ValueError("Expected one context per query row")

    def predict(self, model, X_query, *, return_indices=False):
        return self._predict(model, X_query, return_indices=return_indices)

    def _predict(self, model, X_query, *, return_indices, fit_seed=None):
        from .task import ClassificationPrediction

        if model.task != self.task:
            raise ValueError("Selector and estimator tasks differ")
        if model.options.get("context_selector") is not None or model.options.get("num_contexts", 1) != 1:
            raise ValueError("Use either a fit-time selector or a query-dependent selector")
        query = self.schema.align(X_query, preserve_tensor=True)
        groups = {}
        for i, rows in enumerate(self._selections(query)):
            groups.setdefault(rows, []).append(i)

        values = (
            np.empty(len(query)) if self.classes is None
            else np.zeros((len(query), len(self.classes)))
        )
        positions = [None] * len(query) if return_indices else None
        # One seed per request, shared by the selector and every temporary fit.
        if fit_seed is None:
            fit_seed = model._fit_seed()
        for rows, ids in groups.items():
            if return_indices:
                for i in ids:
                    positions[i] = rows
            indices = np.asarray(rows, dtype=np.intp)
            labels = self.labels[indices]
            if self.classes is not None and np.all(labels == labels[0]):
                values[ids, np.searchsorted(self.classes, labels[0])] = 1
                continue
            # Avoid revalidating the full support for each neighborhood. A local
            # identity selector still disables default family-level sampling.
            support = _take_rows(self.support, indices)
            part = getattr(query, "iloc", query)[ids]
            if self.target_name is not None:
                labels = pd.Series(labels, index=support.index, name=self.target_name)
            options = {
                **model.options,
                "random_state": fit_seed,
                "context_selector": IndexContext(range(len(rows))),
            }
            with model._prepare_context(support, labels, self.categorical_columns, options) as context:
                if self.classes is None:
                    values[ids] = context.predict_point(part)
                else:
                    prediction = context.predict(part)
                    columns = np.searchsorted(self.classes, prediction.classes)
                    values[np.ix_(ids, columns)] = prediction.probabilities
        result = (
            values if self.classes is None else ClassificationPrediction(values, self.classes.copy())
        )
        return (result, tuple(positions)) if return_indices else result


def predict_with_context(model, task, selector, *, return_indices):
    """Fit one short-lived context per distinct support, preserving query order."""
    from .task import TabTask

    if isinstance(selector, FittedQueryContext):
        if isinstance(task, TabTask):
            raise TypeError("Pass only X_query with a fitted selector")
        return selector.predict(model, task, return_indices=return_indices)
    if not isinstance(task, TabTask):
        raise TypeError("Pass a TabTask or fit the selector before passing X_query")
    seed = model._fit_seed()
    fitted = FittedQueryContext(
        selector, task.x_context, task.y_context, model.task, seed, task.categorical_columns,
    )
    return fitted._predict(model, task.x_query, return_indices=return_indices, fit_seed=seed)

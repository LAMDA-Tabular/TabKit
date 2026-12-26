"""Single-pass context sampling from feature and target chunks."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

from .selection import RandomContext, StratifiedContext, _class_quotas, resolve_selector
from .tab_tensor import TabTensor
from .task import classification_labels, regression_targets


@dataclass(frozen=True)
class ContextSample:
    """Sampled features, labels and positions relative to the concatenated stream."""

    X: object
    y: np.ndarray
    indices: np.ndarray
    input_rows: int


def _take(X, rows):
    if isinstance(X, TabTensor):
        # Do not retain the full chunk through an autograd graph.
        with torch.no_grad():
            return X[rows].remove_unused_categories(preserve_ordered=True)
    if isinstance(X, pd.DataFrame):
        part = X.iloc[rows].copy()
        for name in part.select_dtypes(include="category"):
            if not part[name].cat.ordered:
                part[name] = part[name].cat.remove_unused_categories()
        return part
    if isinstance(X, torch.Tensor):
        return X.detach().index_select(0, torch.as_tensor(rows, device=X.device))
    return X[rows]


def _concat(parts):
    if len(parts) == 1:
        return parts[0]
    if isinstance(parts[0], TabTensor):
        return TabTensor.concat_rows(parts)
    if isinstance(parts[0], pd.DataFrame):
        frame = pd.concat(parts)
        for name in parts[0].select_dtypes(include="category"):
            if not isinstance(frame[name].dtype, pd.CategoricalDtype):
                columns = [part[name] for part in parts]
                if all(isinstance(col.dtype, pd.CategoricalDtype) for col in columns):
                    frame[name] = pd.api.types.union_categoricals(columns)
        return frame
    if isinstance(parts[0], torch.Tensor):
        return torch.cat(parts)
    return np.concatenate(parts)


def _smallest(keys, limit):
    if len(keys) <= limit:
        return np.arange(len(keys))
    return np.argpartition(keys, limit - 1)[:limit]


class _Reservoir:
    """Keeping the smallest independent priorities gives a uniform sample."""

    def __init__(self):
        self.count = 0
        self.keys = np.empty(0)

    def update(self, X, y, rows, keys, offset, size):
        self.count += len(rows)
        old = len(self.keys)
        candidates = np.concatenate((self.keys, keys[rows]))
        keep = _smallest(candidates, size)
        new = rows[keep[keep >= old] - old]
        if not len(new):
            return
        selected = _take(X, new)
        if old:
            previous = keep[keep < old]
            self.X = _concat([_take(self.X, previous), selected])
            self.y = np.concatenate((self.y[previous], y[new]))
            self.positions = np.concatenate((self.positions[previous], offset + new))
            self.keys = np.concatenate((self.keys[previous], keys[new]))
        else:
            self.X, self.y = selected, y[new]
            self.positions, self.keys = offset + new, keys[new]


def sample_stream(chunks, policy, seed, *, count=1, task=None):
    """Independent reservoirs share one scan and global class proportions."""
    if type(policy) not in (RandomContext, StratifiedContext):
        raise TypeError("Streaming requires RandomContext or StratifiedContext")
    stratified = isinstance(policy, StratifiedContext)
    if stratified and task == "regression":
        raise ValueError("StratifiedContext requires classification labels")
    size = policy.size
    base = seed if policy.seed is None else policy.seed
    samplers = [(np.random.default_rng(base + i), {}) for i in range(count)]
    classes = set()
    validate = regression_targets if task == "regression" else classification_labels
    total = 0
    schema = None
    for X, y in chunks:
        if not isinstance(X, (TabTensor, pd.DataFrame, torch.Tensor)):
            X = np.asarray(X)
        if len(X.shape) != 2:
            raise ValueError("Expected two-dimensional feature chunks")
        layout = (type(X), X.shape[1], tuple(getattr(X, "columns", ())))
        if schema is None:
            schema = layout
        elif layout != schema:
            raise ValueError("All chunks must have the same table type and columns in order")
        y = validate(y, len(X))
        if not len(X):
            continue
        if stratified:
            labels, inverse, counts = np.unique(y, return_inverse=True, return_counts=True)
            groups = np.split(np.argsort(inverse.ravel(), kind="stable"), counts.cumsum()[:-1])
        else:
            labels, groups = [None], [np.arange(len(X))]
        if task == "classification":
            classes.update(labels if stratified else pd.unique(y))
        for rng, reservoirs in samplers:
            keys = rng.random(len(X))
            for label, rows in zip(labels, groups, strict=True):
                if label not in reservoirs:
                    if len(reservoirs) == size:
                        raise ValueError("Context size must cover all classes")
                    reservoirs[label] = _Reservoir()
                reservoirs[label].update(X, y, rows, keys, total, size)
        total += len(X)
    if not total:
        raise ValueError("Cannot sample an empty stream")
    return [_finish(pools, size, total) for _, pools in samplers], sorted(classes)


def _finish(reservoirs, size, total):
    pools = [reservoirs[key] for key in sorted(reservoirs)]
    counts = np.array([pool.count for pool in pools])
    quotas = _class_quotas(counts, min(size, total), require_all=True)
    selected = [_smallest(pool.keys, n) for pool, n in zip(pools, quotas, strict=True)]
    parts = list(zip(pools, selected, strict=True))
    positions = np.concatenate([pool.positions[ids] for pool, ids in parts])
    order = positions.argsort()
    X = _concat([_take(pool.X, ids) for pool, ids in parts])
    y = np.concatenate([pool.y[ids] for pool, ids in parts])
    return ContextSample(_take(X, order), y[order], positions[order], total)


@dataclass(frozen=True)
class StreamSelection:
    seed: int
    indices: tuple[np.ndarray, ...]
    input_rows: int
    classes: np.ndarray | None


def fit_stream(model, chunks, *, categorical_columns, offload):
    recipe = model.recipe.execution
    if recipe.get("context_selector") is None:
        raise ValueError("fit_stream requires RandomContext or StratifiedContext")
    policy = resolve_selector(recipe.get("context_selector"))
    seed = model._fit_seed()
    samples, classes = sample_stream(
        chunks, policy, seed, count=recipe.get("num_contexts", 1), task=model.task
    )
    # Normalize the compact table once. Each context still learns its own transforms.
    stream = StreamSelection(
        seed,
        tuple(s.indices for s in samples), samples[0].input_rows,
        np.asarray(classes) if classes else None,
    )
    return model._fit_table(
        _concat([s.X for s in samples]), np.concatenate([s.y for s in samples]),
        categorical_columns, temporary=False, offload=offload, stream=stream,
    )

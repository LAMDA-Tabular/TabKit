"""Monotone point predictions and binary probabilities for tabular estimators."""

# Copyright 2025 Prior Labs GmbH
# SPDX-License-Identifier: Apache-2.0
# Adapted from TabPFN Extensions for generic estimators, with additional
# recursive and isotonic methods. See THIRD_PARTY_LICENSES.md#prediction-extensions.

from collections.abc import Mapping
from numbers import Integral

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.base import ClassifierMixin, RegressorMixin
from sklearn.isotonic import isotonic_regression
from sklearn.utils.validation import check_is_fitted

from ._monotone import ConditionalReference, spline_change, spline_grid
from .ensemble._validation import _check_rows, _estimator_kind, _numbers
from .ensemble.fitted import FittedClassifierEnsemble, FittedRegressorEnsemble
from .ensemble.oof import _class_order, _CrossFitted, _fit, _ordered_probabilities, _targets
from .selection import _check_support, _support_categories
from .task import TabSchema


def _directions(constraints, schema):
    columns = pd.Index(schema.columns)
    if isinstance(constraints, Mapping):
        entries = constraints.items()
    else:
        values = np.asarray(constraints, dtype=object)
        if values.shape != (len(columns),):
            raise ValueError("Provide one monotone constraint per feature.")
        entries = enumerate(values)

    directions = {}
    for key, sign in entries:
        if isinstance(key, str) and key in columns:
            pos = columns.get_loc(key)
        elif isinstance(key, Integral) and not isinstance(key, bool) and 0 <= key < len(columns):
            pos = int(key)
        else:
            raise ValueError(f"Unknown feature in monotone constraints: {key!r}")
        if pos in directions:
            raise ValueError("Duplicate monotone constraint for one feature.")
        if isinstance(sign, bool) or not isinstance(sign, Integral) or sign not in (-1, 0, 1):
            raise ValueError("Monotone constraints must be integers -1, 0 or 1.")
        if sign and columns[pos] in schema.categorical:
            raise ValueError("Only numeric features can have monotone constraints.")
        directions[pos] = int(sign)
    active = {i: s for i, s in sorted(directions.items()) if s}
    if not active:
        raise ValueError("Specify at least one nonzero monotone constraint.")
    return active


def _values(frame, pos):
    column = frame.iloc[:, pos]
    if pd.api.types.is_bool_dtype(column.dtype):
        raise ValueError("Expected a numeric constrained feature.")
    try:
        values = column.to_numpy(dtype=float, na_value=np.nan)
    except (TypeError, ValueError) as error:
        raise ValueError("Expected a numeric constrained feature.") from error
    return _numbers(values, "Constrained features")


def _table(frame, schema):
    return frame if schema.named else frame.to_numpy()


def _references(frame):
    """Map equal reference rows to one probe without retaining query data."""
    data = frame.to_numpy(copy=False)
    # NumPy's row-wise unique treats repeated NaNs as different keys.
    # Factorize those rows together so they share a single curve and batch.
    if data.dtype.kind in "iuf" and frame.dtypes.nunique() == 1 and not np.isnan(data).any():
        _, rows, codes = np.unique(data, axis=0, return_index=True, return_inverse=True)
        return codes.ravel(), rows
    codes, _ = pd.factorize(pd.MultiIndex.from_frame(frame))
    return codes, np.unique(codes, return_index=True)[1]


def _grid(values, size):
    """Spend slots lost to repeated quantiles on frequent missing levels."""
    levels, counts = np.unique(values, return_counts=True)
    if len(levels) <= size:
        return levels
    knots = np.unique(np.quantile(values, np.linspace(0, 1, size)))
    if len(knots) == size:
        return knots
    available = np.flatnonzero(~np.isin(levels, knots))
    order = np.argsort(-counts[available], kind="stable")
    extra = available[order[:size - len(knots)]]
    return np.sort(np.concatenate((knots, levels[extra])))


def _paths(size, left):
    """Visit the shared middle knot, then descend to each adjacent knot pair."""
    lo = np.zeros_like(left)
    hi = np.full_like(left, size - 1)
    path = []
    for _ in range(size.bit_length()):
        mid = (lo + hi + 1) // 2
        # Repeat the last knot on shorter paths. Its clipped score is unchanged.
        if path:
            mid = np.where(lo <= hi, mid, path[-1])
        path.append(mid)
        lower = mid <= left
        lo = np.where(lower, mid + 1, lo)
        hi = np.where(lower, hi, mid - 1)
    return np.stack(path)


def _probe_layout(size, path, codes, rows):
    """Map each search path to a stable block of probes after the shared anchor."""
    # A single query takes one slot per remaining level, even if it finishes
    # early. Repeated references can visit both branches and share a full grid.
    repeated = np.bincount(codes) > 1
    depth = len(path) - 1
    widths = np.where(repeated, size - 1, depth)
    starts = widths.cumsum() - widths
    refs = np.repeat(np.arange(len(rows)), widths)
    slots = np.arange(len(refs)) - starts[refs]
    anchor = size // 2
    knots = slots + (slots >= anchor)
    single = ~repeated[refs]
    knots[single] = path[1 + slots[single], rows[refs[single]]]

    # The full grid omits the anchor. Single paths follow level order.
    local = np.where(
        repeated[codes], path[1:] - (path[1:] > anchor), np.arange(depth)[:, None]
    )
    return rows[refs], knots, starts[codes] + local


def _bounds(path, scores, left, direction):
    """Clip each knot to the ordered scores of its nearest ancestors."""
    low, high = -np.inf, np.inf
    for knot, score in zip(path, scores, strict=True):
        value = np.clip(direction * score, low, high)
        lower = knot <= left
        low = np.where(lower, value, low)
        high = np.where(lower, high, value)
    return direction * low, direction * high


def _interpolate(grid, left, values, low, high):
    """Interpolate each row on its own curve and hold the endpoints constant."""
    x = values.clip(grid[0], grid[-1])
    fraction = (x - grid[left]) / (grid[left + 1] - grid[left])
    # Clamp rounding at shared knots so a segment cannot overshoot the next.
    y = low + fraction * (high - low)
    return np.clip(y, np.minimum(low, high), np.maximum(low, high))


class _Monotone(_CrossFitted):
    def __init__(
        self, estimator, monotone_constraints, *, grid_size=9, batch_size=256,
        method="recursive", reference="fixed", random_state=0,
    ):
        self.estimator = estimator
        self.monotone_constraints = monotone_constraints
        self.grid_size = grid_size
        self.batch_size = batch_size
        self.method = method
        self.reference = reference
        self.random_state = random_state

    def fit(self, X, y, *, categorical_columns=None, groups=None):
        """Clone the estimator and learn the reference grids on training rows."""
        self._reset()
        _check_support(X, y)
        methods = ("recursive", "isotonic", "ispline")
        if not isinstance(self.method, str) or self.method not in methods:
            raise ValueError("Choose method='recursive', 'isotonic' or 'ispline'.")
        if not isinstance(self.reference, str) or self.reference not in ("fixed", "conditional"):
            raise ValueError("Choose reference='fixed' or 'conditional'.")
        if type(self.random_state) is not int or self.random_state < 0:
            raise ValueError("random_state must be a nonnegative integer.")
        if type(self.grid_size) is not int or self.grid_size < 2:
            raise ValueError("grid_size must be an integer of at least two.")
        if type(self.batch_size) is not int or self.batch_size < 1:
            raise ValueError("batch_size must be a positive integer.")
        classification = isinstance(self, ClassifierMixin)
        kind = "classifier" if classification else "regressor"
        method = "predict_proba" if classification else "predict"
        if _estimator_kind(self.estimator) not in (None, kind) or not callable(
            getattr(self.estimator, method, None)
        ):
            raise TypeError(f"Expected a {kind} with {method}.")
        schema, frame = TabSchema.fit(X, categorical_columns)
        directions = _directions(self.monotone_constraints, schema)
        targets = _targets(X, y, classification)
        if groups is not None:
            _check_rows(X, groups)
            _check_rows(y, groups)
            if np.shape(groups) != (len(X),) or np.any(pd.isna(groups)):
                raise ValueError("Provide one non-missing group per training row.")
        if classification:
            classes = np.unique(targets)
            if len(classes) != 2:
                raise ValueError("MonotoneClassifier requires binary labels.")

        grids = {}
        bases = {}
        for pos in directions:
            values = _values(frame, pos)
            if not np.isfinite(float(values.max()) - float(values.min())):
                raise ValueError("Constrained feature range is too large. Rescale it.")
            if values.min() == values.max():
                raise ValueError("A constrained feature must vary in the training data.")
            if self.method == "ispline":
                grid, bases[pos] = spline_grid(values, self.grid_size)
            else:
                grid = _grid(values, self.grid_size)
            grids[pos] = grid

        frame = _support_categories(frame)
        free = [i for i in range(frame.shape[1]) if i not in directions]
        reference = None
        if self.reference == "conditional":
            constrained = np.column_stack([_values(frame, i) for i in directions])
            reference = ConditionalReference(
                frame.iloc[:, free], constrained, schema.categorical, self.random_state
            )
        support = _table(frame, schema)
        model = _fit(self.estimator, support, targets, categorical_columns, groups)
        if classification:
            fitted = FittedClassifierEnsemble([model])
            self.class_order_ = _class_order(fitted, classes)
            self.classes_ = classes
        else:
            fitted = FittedRegressorEnsemble([model])
        self.schema_ = schema
        self.directions_ = directions
        self.grids_ = grids
        self.bases_ = bases
        self.free_ = free
        self.reference_ = reference
        if not classification and bases:
            self.y_mean_ = float(targets.mean())
            self.y_scale_ = float(targets.std()) + 1e-12
        self.n_features_in_ = len(schema.columns)
        self.fitted_ = fitted
        self.estimator_ = model
        return self

    def _scores(self, probes):
        table = _table(pd.concat(probes, ignore_index=True), self.schema_)
        if isinstance(self, ClassifierMixin):
            p = _ordered_probabilities(self.fitted_, table, self.classes_, self.class_order_)
            eps = 1e-6 if self.bases_ else 1e-12
            return logit(np.clip(p[:, 1], eps, 1 - eps))
        scores = self.fitted_.predict(table)
        if self.bases_:
            return (scores - self.y_mean_) / self.y_scale_
        return scores

    def _curves(self, reference):
        # Every probe keeps all other constrained features at fixed anchors.
        # The first column in the score matrix is the shared reference score.
        probes = [reference]
        for pos, grid in self.grids_.items():
            knots = grid if self.reference_ is not None else np.delete(grid, len(grid) // 2)
            for value in knots:
                probe = reference.copy(deep=False)
                probe[reference.columns[pos]] = value
                probes.append(probe)
        scores = self._scores(probes)
        return scores.reshape(len(probes), len(reference)).T

    def _recursive(self, reference, values):
        codes, rows = _references(reference)
        probes = [reference.iloc[rows]]
        offset = len(rows)
        paths = {}
        for pos, grid in self.grids_.items():
            left = np.searchsorted(grid, values[pos]).clip(1, len(grid) - 1) - 1
            path = _paths(len(grid), left)
            refs, knots, indices = _probe_layout(len(grid), path, codes, rows)
            probe = reference.iloc[refs].copy()
            probe[reference.columns[pos]] = grid[knots]
            probes.append(probe)
            paths[pos] = left, path, np.vstack((codes, offset + indices))
            offset += len(refs)

        scores = self._scores(probes)
        anchor = scores[codes]
        result = anchor.copy()
        for pos, (left, path, indices) in paths.items():
            low, high = _bounds(path, scores[indices], left, self.directions_[pos])
            prediction = _interpolate(self.grids_[pos], left, values[pos], low, high)
            if len(paths) == 1:
                return prediction
            result += prediction - anchor
        return result

    def _predict(self, X):
        check_is_fitted(self, "estimator_")
        frame = self.schema_.align(X)
        if not len(frame):
            raise ValueError("Provide at least one query row.")
        values = {i: _values(frame, i) for i in self.grids_}
        reference = frame.copy(deep=False)
        if self.reference_ is None:
            for pos, grid in self.grids_.items():
                reference[frame.columns[pos]] = grid[len(grid) // 2]
        else:
            anchors = self.reference_.predict(frame.iloc[:, self.free_])
            for pos, column in zip(self.grids_, anchors.T, strict=True):
                reference[frame.columns[pos]] = column

        if self.method != "recursive" or self.reference_ is not None:
            return self._full_grid(reference, values)

        if len(frame) <= self.batch_size:
            return _numbers(self._recursive(reference, values), "Monotone predictions")

        # Never split one curve across model calls. Different batch shapes
        # can round the same anchor differently on an accelerator.
        codes, _ = _references(reference)
        order = np.argsort(codes, kind="stable")
        ends = np.bincount(codes).cumsum()[self.batch_size - 1::self.batch_size]
        result = np.empty(len(frame))
        for batch in np.split(order, ends[ends < len(frame)]):
            columns = {i: x[batch] for i, x in values.items()}
            result[batch] = self._recursive(reference.iloc[batch], columns)
        return _numbers(result, "Monotone predictions")

    def _full_grid(self, reference, values):
        codes, rows = _references(reference)
        reference = reference.iloc[rows]
        scores = np.concatenate(
            [
                self._curves(reference.iloc[start:start + self.batch_size])
                for start in range(0, len(reference), self.batch_size)
            ]
        )
        result = scores[codes, 0].copy()
        offset = 1
        for pos, grid in self.grids_.items():
            width = len(grid) - int(self.reference_ is None)
            block = scores[:, offset:offset + width]
            offset += width
            if self.reference_ is None:
                block = np.insert(block, len(grid) // 2, scores[:, 0], axis=1)
            anchors = _values(reference, pos)
            direction = self.directions_[pos]
            if self.bases_:
                result += spline_change(
                    block, grid, self.bases_[pos], anchors, values[pos], codes, direction
                )
                continue
            if self.method == "recursive":
                left = np.arange(len(grid) - 1)
                path = _paths(len(grid), left)
                # One path per interval, shared across reference rows.
                low, high = _bounds(
                    path[:, None, :], block.T[path].transpose(0, 2, 1), left, direction
                )
                curves = np.column_stack((low, high[:, -1]))
            else:
                curves = np.stack(
                    [isotonic_regression(row, increasing=direction > 0) for row in block]
                )
            left = np.searchsorted(grid, values[pos]).clip(1, len(grid) - 1) - 1
            prediction = _interpolate(
                grid, left, values[pos], curves[codes, left], curves[codes, left + 1]
            )
            if len(self.grids_) == 1:
                return _numbers(prediction, "Monotone predictions")
            # Add only the change from the reference. Each term depends on
            # one constrained coordinate and the free features.
            left = np.searchsorted(grid, anchors).clip(1, len(grid) - 1) - 1
            rows = np.arange(len(anchors))
            baseline = _interpolate(
                grid, left, anchors, curves[rows, left], curves[rows, left + 1]
            )
            result += prediction - baseline[codes]
        if self.bases_ and isinstance(self, RegressorMixin):
            result = result * self.y_scale_ + self.y_mean_
        return _numbers(result, "Monotone predictions")


class MonotoneClassifier(ClassifierMixin, _Monotone):
    """Constrain the probability of classes_[1] along numeric features.

    Pass a mapping from names or positions to +1 (increasing) or -1
    (decreasing), or a vector with zeros for unconstrained columns.
    Use reference="conditional" for training-only ridge anchors and
    method="ispline" for monotone splines on binary log odds.
    The base classifier must make deterministic, row-independent predictions.
    """

    def predict_proba(self, X):
        positive = expit(self._predict(X))
        return np.column_stack((1 - positive, positive))

    def predict(self, X):
        prob = self.predict_proba(X)
        return self.classes_[prob.argmax(axis=1)]


class MonotoneRegressor(RegressorMixin, _Monotone):
    """Constrain point predictions along numeric features.

    Pass a mapping from names or positions to +1 (increasing) or -1
    (decreasing), or a vector with zeros for unconstrained columns.
    Use reference="conditional" for training-only ridge anchors and
    method="ispline" for monotone splines on standardized predictions.
    The base regressor must make deterministic, row-independent predictions.
    """

    def predict(self, X):
        return self._predict(X)

"""Tune decision thresholds for a fitted multiclass probability classifier."""

# Inspired by TabPFN's one-vs-rest F1 tuning and divisive decision rule.
# Independent count-based search and joint macro-F1 objectives for TabKit.
# See docs/extensions/multiclass-decision-threshold.md#references for the revision.

from numbers import Real

import numpy as np
import pandas as pd

from ..ensemble import FittedClassifierEnsemble, OOFResult
from ..ensemble._validation import _probability_order
from ..ensemble.fitted import _check_fits
from ..uncertainty._outputs import _index, _outputs
from ._validation import validation_data

# Increasing the grid index makes a class progressively easier to select.
_GRID = np.exp2(np.arange(32, -33, -1) / 16)
_STRATEGIES = ("ovr", "joint", "regularized", "constrained")


def _ovr_cutoff(scores, positive):
    grid = np.linspace(0.01, 0.99, 198)
    count = len(scores) - np.searchsorted(np.sort(scores), grid)
    hits = positive.sum() - np.searchsorted(np.sort(scores[positive]), grid)
    f1 = 2 * hits / (positive.sum() + count)
    # TabPFN takes the midpoint of the contiguous near-optimal region around
    # the first maximum, moving one step inward on a two-point edge plateau.
    best = f1.argmax()
    outside = np.flatnonzero(f1 < f1[best] - 0.002)
    left = outside[outside < best].max(initial=-1) + 1
    right = outside[outside > best].min(initial=len(grid)) - 1
    mid = (left + right) // 2
    return grid[1 if mid == 0 and right > 0 else mid]


def _sweep(y, counts, scores, k, rival, rival_score):
    """Evaluate every cutoff for class k with one switch per validation row."""
    # Locate the first winning index without materializing rows x grid scores.
    # Equal scores follow argmax's first-column rule, including exact zeros.
    lo = np.zeros(len(y), dtype=np.intp)
    hi = np.full_like(lo, len(_GRID))
    for _ in range(len(_GRID).bit_length()):
        mid = (lo + hi) // 2
        value = scores / _GRID[mid.clip(max=len(_GRID) - 1)]
        wins = (value > rival_score) | ((value == rival_score) & (k < rival))
        hi = np.where(wins, mid, hi)
        lo = np.where(wins, lo, np.minimum(mid + 1, hi))

    def remaining(mask):
        # Each switch removes one prediction from the previous winning class.
        size = len(counts)
        cells = lo[mask] * size + rival[mask]
        moved = np.bincount(cells, minlength=(len(_GRID) + 1) * size)
        moved = moved.reshape(-1, size)
        return moved.sum(axis=0) - moved[:-1].cumsum(axis=0)

    predicted = remaining(slice(None))
    hits = remaining(rival == y)
    predicted[:, k] = len(y) - predicted.sum(axis=1)
    gained = np.bincount(lo[y == k], minlength=len(_GRID) + 1)
    hits[:, k] = gained[:-1].cumsum()
    return (2 * hits / (counts + predicted)).mean(axis=1), hits.sum(axis=1)


def _joint_cutoffs(p, y, counts, penalty, max_drop):
    """Best improving single-coordinate moves, starting from ordinary argmax."""
    rows = np.arange(len(y))
    cutoffs = np.ones(len(counts))
    baseline = (p.argmax(axis=1) == y).sum()
    squares = np.log(_GRID) ** 2
    # A larger penalty makes even the smallest nonzero move cost more than
    # the entire range of macro F1. Avoid overflow for extreme strengths.
    if penalty > len(counts) / squares[len(squares) // 2 + 1]:
        return cutoffs
    for _ in range(64):
        scores = p / cutoffs
        first = scores.argmax(axis=1)
        scores[rows, first] = -1
        second = scores.argmax(axis=1)
        norm = np.log(cutoffs) ** 2
        best = None
        for k in range(len(counts)):
            rival = np.where(first == k, second, first)
            rival_score = p[rows, rival] / cutoffs[rival]
            f1, correct = _sweep(y, counts, p[:, k], k, rival, rival_score)
            cost = (norm.sum() - norm[k] + squares) / len(counts)
            objective = f1 - penalty * cost
            # Compare the lost fraction directly. Multiplying the budget by
            # the row count can round just below an allowed whole-row loss.
            objective[(baseline - correct) / len(y) > max_drop] = -np.inf
            current = objective[_GRID == cutoffs[k]].item()
            # Break ties by accuracy, then smaller log adjustments and class order.
            i = np.lexsort((cost, -correct, -objective))[0]
            key = (objective[i], correct[i], -cost[i])
            if objective[i] > current + 1e-12 and (best is None or key > best[0]):
                best = key, k, i
        if best is None:
            break
        _, k, i = best
        cutoffs[k] = _GRID[i]
    return cutoffs


class MulticlassDecisionThreshold:
    """Choose the class with the largest probability divided by its threshold.

    Wrap a fitted classifier with at least three classes. Supply thresholds
    in classes_ order or tune on independent validation rows or OOF results.
    The classifier stays fitted and unchanged. Rebuild after refitting it.
    """

    def __init__(self, classifier, *, thresholds=None):
        self.classifier = classifier
        self._checked = FittedClassifierEnsemble([classifier])
        self.classes_ = self._checked.classes_
        if len(self.classes_) < 3:
            raise ValueError("A multiclass decision requires at least three classes.")
        if thresholds is None:
            thresholds = np.ones(len(self.classes_))
        self.thresholds = thresholds

    @property
    def thresholds(self):
        """Divisors in classes_ order. Assigning new values clears best_score_."""
        return self._thresholds.copy()

    @thresholds.setter
    def thresholds(self, values):
        if np.ma.is_masked(values):
            raise ValueError("Thresholds must not contain masked values.")
        if isinstance(values, pd.Series):
            values = values.iloc[_probability_order(values.index, self.classes_)]
        raw = np.asarray(values, dtype=object)
        if raw.shape != self.classes_.shape or any(
            isinstance(v, (bool, np.bool_))
            or not isinstance(v, Real)
            or not float(np.finfo(float).tiny) <= v <= float(np.finfo(float).max)
            for v in raw
        ):
            raise ValueError("Provide one finite positive normal threshold per class.")
        self._thresholds = raw.astype(float)
        self.best_score_ = None

    @property
    def thresholds_(self):
        """The active thresholds, including any changes made by tune."""
        return self.thresholds

    def predict_proba(self, X):
        """Return the classifier's unchanged probabilities in classes_ order."""
        return next(self._checked._probabilities(X))[1]

    def predict(self, X) -> np.ndarray:
        """Return original class labels. Ties favor the first fitted class."""
        return self.classes_[(self.predict_proba(X) / self._thresholds).argmax(axis=1)]

    def _validation(self, X, y):
        if not isinstance(X, OOFResult):
            return validation_data(self._checked, X, y)
        if X.classes is None:
            raise ValueError("Expected classification OOF predictions.")
        _check_fits(self._checked._members)
        if np.ma.is_masked(self.classifier.classes_) or not np.array_equal(
            self.classes_, self.classifier.classes_
        ):
            raise ValueError("Classifier class order changed. Rebuild the rule.")
        _index(X, y)
        # Reorder both columns and encoded targets into fitted class order.
        _, p, classes, ids = _outputs(y, X, None, normalize=False)
        order = _probability_order(pd.Index(classes), self.classes_)
        return p[:, order], np.argsort(order)[ids]

    def tune(
        self, X, y, *, strategy="ovr", regularization=0.02, max_accuracy_drop=0.005
    ):
        """Choose thresholds on held-out rows or a complete classification OOFResult.

        All fitted classes must occur. 'ovr' tunes binary F1 independently.
        'joint' optimizes multiclass macro F1. 'regularized' penalizes the mean
        squared log threshold. 'constrained' limits the absolute validation
        accuracy drop relative to ordinary argmax. Store the unpenalized
        validation macro F1 in best_score_ and return self.
        """
        if not isinstance(strategy, str) or strategy not in _STRATEGIES:
            raise ValueError(f"strategy must be one of {_STRATEGIES}.")
        largest = float(np.finfo(float).max)
        for name, value, limit, default, required in (
            ("regularization", regularization, largest, 0.02, "regularized"),
            ("max_accuracy_drop", max_accuracy_drop, 1, 0.005, "constrained"),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not 0 <= value <= limit
            ):
                raise ValueError(f"{name} must be finite and in [0, {limit}].")
            if value != default and strategy != required:
                raise ValueError(
                    f"Only strategy='{required}' accepts non-default {name}."
                )

        p, ids = self._validation(X, y)
        counts = np.bincount(ids, minlength=len(self.classes_))
        if not counts.all():
            raise ValueError("Validation labels must cover every fitted class.")
        if strategy == "ovr":
            cutoffs = [_ovr_cutoff(col, ids == k) for k, col in enumerate(p.T)]
        else:
            penalty = float(regularization) if strategy == "regularized" else 0.0
            drop = float(max_accuracy_drop) if strategy == "constrained" else 1.0
            cutoffs = _joint_cutoffs(p, ids, counts, penalty, drop)
        pred = (p / cutoffs).argmax(axis=1)
        hits = np.bincount(ids[pred == ids], minlength=len(counts))
        predicted = np.bincount(pred, minlength=len(counts))
        self.thresholds = cutoffs
        self.best_score_ = float((2 * hits / (counts + predicted)).mean())
        return self

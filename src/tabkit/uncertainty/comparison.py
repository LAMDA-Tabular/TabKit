"""Paired percentile intervals for differences between held-out scores."""

# Inspired by NVIDIA Structured Data Models' event-level bootstrap example.
# See docs/extensions/context-tools.md#references for the source revision.

import warnings
from dataclasses import dataclass
from numbers import Integral

import numpy as np
import pandas as pd

from ..ensemble.oof import OOFResult
from ..task import ClassificationPrediction
from ._outputs import _absolute_errors, _index, _outputs
from ._validation import label_vector


@dataclass(frozen=True)
class PairedComparison:
    """Scores and a paired interval for the first score minus the second."""

    metric: str
    first: float
    second: float
    difference: float
    lower: float
    upper: float
    confidence: float
    n_units: int
    n_resamples: int
    n_valid: int


def _score_function(metric, y, values, labels, ids):
    if labels is None:
        if metric not in ("mae", "rmse"):
            raise ValueError("Regression metrics are mae and rmse.")
        errors = _absolute_errors(y, values)

        def loss(weights):
            # An outlier absent from this draw must not underflow the other errors.
            active = weights > 0
            sample = errors[active]
            scale = float(sample.max()) or 1.0
            scaled = sample / scale
            if metric == "rmse":
                return scale * np.sqrt(np.average(scaled**2, weights=weights[active]))
            return scale * np.average(scaled, weights=weights[active])

        return loss

    rows = np.arange(len(y))
    if metric == "accuracy":
        contributions = values.argmax(axis=1) == ids
    elif metric == "log_loss":
        contributions = -np.log(np.maximum(values[rows, ids], np.finfo(float).eps))
    elif metric == "brier":
        values[rows, ids] -= 1
        contributions = np.sum(values**2, axis=1)
    elif metric == "roc_auc":
        if len(labels) != 2 or len(np.unique(ids)) != 2:
            raise ValueError("Binary roc_auc requires both classes in the evaluation data.")
        from sklearn.metrics import roc_auc_score

        def auc(weights):
            if not 0 < weights @ ids < weights.sum():
                return np.nan
            return roc_auc_score(ids, values[:, 1], sample_weight=weights)

        return auc
    else:
        raise ValueError("Classification metrics are accuracy, log_loss, brier and roc_auc.")
    return lambda w: np.average(contributions, weights=w)


def _check_group_folds(codes, *predictions):
    for output in predictions:
        if isinstance(output, OOFResult):
            folds = pd.Series(np.asarray(output.fold_ids))
            if (folds.groupby(codes).nunique() > 1).any():
                warnings.warn(
                    "An evaluation group spans multiple folds. Group resampling "
                    "cannot prevent leakage during training. Check your splits.",
                    stacklevel=3,
                )
                return


def _paired_outputs(y_true, first, second, classes, metric):
    # Apply the comparison order only after reading each model's own class order.
    def read(prediction):
        ordered = isinstance(prediction, (OOFResult, ClassificationPrediction))
        return _outputs(y_true, prediction, None if ordered else classes)

    y, a, labels, ids = read(first)
    _, b, other, _ = read(second)
    if (labels is None) != (other is None):
        raise ValueError("Both predictions must describe the same task.")
    if labels is None:
        if classes is not None:
            raise ValueError("Regression predictions do not have classes.")
        return y, a, b, labels, ids
    if set(labels) != set(other):
        raise ValueError("Both predictions must describe the same classes.")

    order = labels
    if classes is not None:
        order = label_vector(classes, "Classes")
        if len(order) != len(labels) or set(order) != set(labels):
            raise ValueError("The supplied classes must match both predictions.")
    elif (
        metric == "accuracy"
        and not np.array_equal(labels, other)
        and any(((p == p.max(axis=1, keepdims=True)).sum(axis=1) > 1).any() for p in (a, b))
    ):
        # A tied maximum must resolve the same way when swapping the two models.
        try:
            order = np.sort(labels)
        except TypeError as error:
            raise ValueError("Specify classes to break ties for unordered labels.") from error

    if not np.array_equal(labels, order):
        positions = {label: i for i, label in enumerate(labels)}
        a = a[:, [positions[label] for label in order]]
        lookup = {label: i for i, label in enumerate(order)}
        ids = np.array([lookup[label] for label in y])
    if not np.array_equal(other, order):
        positions = {label: i for i, label in enumerate(other)}
        b = b[:, [positions[label] for label in order]]
    return y, a, b, order, ids


def paired_comparison(
    y_true,
    first,
    second,
    *,
    metric,
    classes=None,
    groups=None,
    n_resamples=2000,
    confidence=0.95,
    random_state=0,
):
    """Compare aligned predictions on the same rows with a paired bootstrap.

    Draw rows or whole groups with replacement. Each occurrence of a group
    contributes all its rows to both scores. Single-class AUC draws are skipped.
    Bounds are undefined if fewer than 90% of the requested draws are valid.
    """
    if (
        isinstance(n_resamples, bool)
        or not isinstance(n_resamples, Integral)
        or n_resamples < 2
    ):
        raise ValueError("n_resamples must be an integer of at least two.")
    if not isinstance(confidence, (int, float, np.floating)) or not 0 < confidence < 1:
        raise ValueError("confidence must be strictly between zero and one.")
    index = _index(y_true, first, second, groups)
    if index is not None and not index.is_unique:
        raise ValueError("Use unique row IDs or pass aligned arrays for positional comparison.")
    y, a, b, labels, ids = _paired_outputs(y_true, first, second, classes, metric)
    score_a = _score_function(metric, y, a, labels, ids)
    score_b = _score_function(metric, y, b, labels, ids)

    units = len(y)
    codes = None
    if groups is not None:
        group = label_vector(groups, "Groups")
        if len(group) != len(y):
            raise ValueError("Supply one group per row.")
        codes, names = pd.factorize(group)
        units = len(names)
        _check_group_folds(codes, first, second)
    if units < 2:
        raise ValueError("At least two independent rows or groups are required.")

    weights = np.ones(len(y), dtype=int)
    left, right = float(score_a(weights)), float(score_b(weights))
    rng = np.random.default_rng(random_state)
    draws = np.empty(n_resamples)
    for i in range(n_resamples):
        counts = np.bincount(rng.integers(units, size=units), minlength=units)
        weights = counts if codes is None else counts[codes]
        draws[i] = score_a(weights) - score_b(weights)
    valid = draws[np.isfinite(draws)]
    lower = upper = np.nan
    if len(valid) >= 0.9 * n_resamples:
        tail = (1 - confidence) / 2
        # Linear interpolation subtracts adjacent values, which can have opposite signs.
        divisor = 2 if np.abs(valid).max() > np.finfo(float).max / 2 else 1
        lower, upper = np.quantile(valid / divisor, [tail, 1 - tail]) * divisor
    return PairedComparison(
        metric, left, right, left - right, float(lower), float(upper),
        float(confidence), units, int(n_resamples), len(valid),
    )

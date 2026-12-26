"""Model-agnostic inspection helpers for tabular estimators."""

# Copyright 2026 Hachure-AI
# SPDX-License-Identifier: Apache-2.0
# Adapted from Lattice's explain/inspection.py. Changes include explicit
# scoring, score validation, and positional assignment for pandas columns.
# License and attribution: ../models/lattice/LICENSE and NOTICE.

import math
from collections.abc import Callable, Iterable, Mapping
from numbers import Integral

import numpy as np
import pandas as pd
from pandas.errors import InvalidIndexError
from sklearn.utils import check_random_state

from ._validation import check_targets, query_table
from .outputs import FeatureImportance


def _group_indices(data, columns, *, named):
    if not isinstance(columns, Iterable) or isinstance(columns, (str, bytes)):
        raise TypeError(
            "Each group must contain a sequence of column labels or indices."
        )
    columns = list(columns)
    if not columns:
        raise ValueError("Each group must contain at least one column.")
    if named:
        try:
            indices = [data.columns.get_loc(column) for column in columns]
        except KeyError as error:
            raise ValueError("Each group column label must be present in X.") from error
        except (InvalidIndexError, TypeError, ValueError) as error:
            raise ValueError(
                "Each group column must be a valid DataFrame column label."
            ) from error
        if any(not isinstance(index, Integral) for index in indices):
            raise ValueError(
                "Each group column label must identify exactly one column."
            )
    else:
        if any(
            not isinstance(index, Integral)
            or isinstance(index, (bool, np.bool_))
            or not 0 <= index < data.shape[1]
            for index in columns
        ):
            raise ValueError(
                "Array group columns must be valid zero-based integer indices."
            )
        indices = columns
    if len(set(indices)) != len(indices):
        raise ValueError("Each group must contain distinct columns.")
    return np.asarray(indices, dtype=int)


def _evaluate(scoring, estimator, X, y):
    value = np.asarray(scoring(estimator, X, y))
    if value.ndim == 0 and value.dtype.kind in "biuf":
        score = float(value)
        if math.isfinite(score):
            return score
    raise ValueError("scoring must return a finite real scalar.")


def grouped_permutation_importance(
    estimator,
    X,
    y,
    *,
    groups: Mapping,
    scoring: Callable,
    n_repeats: int = 5,
    random_state=None,
) -> FeatureImportance:
    """Report held-out score drops after jointly shuffling each feature group.

    Groups map names to DataFrame column labels or zero-based array column
    indices. Columns in a group share a row permutation. Groups may overlap
    and are perturbed independently, using the same permutations across groups.

    Pass a fitted estimator and a callable ``scoring(estimator, X, y)`` that
    returns a finite scalar with larger values indicating better performance.
    Targets stay in their original row order. For DataFrame features and
    pandas Series or DataFrame targets, both inputs must have the same row
    index in the same order. Treat the inputs to scoring as read-only.
    Use an integer seed or a NumPy RandomState for reproducibility.
    The default uses NumPy's global random state.

    Returns a FeatureImportance with group_names in input order, baseline_score,
    importances of shape (n_groups, n_repeats), and the per-group
    importances_mean and importances_std. Score drops may be negative.
    """
    if not isinstance(groups, Mapping) or not groups:
        raise ValueError("groups must map at least one name to a sequence of columns.")
    if not callable(scoring):
        raise TypeError("scoring must be a callable taking (estimator, X, y).")
    if (
        not isinstance(n_repeats, Integral)
        or isinstance(n_repeats, (bool, np.bool_))
        or n_repeats < 1
    ):
        raise ValueError("n_repeats must be a positive integer.")
    data = query_table(X)
    check_targets(data, y)
    named = isinstance(data, pd.DataFrame)

    group_names = tuple(groups)
    positions = [
        _group_indices(data, groups[name], named=named) for name in group_names
    ]
    rng = check_random_state(random_state)
    baseline = _evaluate(scoring, estimator, data, y)
    permutations = [rng.permutation(len(data)) for _ in range(n_repeats)]
    importances = np.empty((len(positions), n_repeats))
    for group, indices in enumerate(positions):
        shuffled = data.copy()
        for repeat, permutation in enumerate(permutations):
            if named:
                for index in indices:
                    shuffled.isetitem(index, data.iloc[permutation, index].array)
            else:
                shuffled[:, indices] = data[np.ix_(permutation, indices)]
            drop = baseline - _evaluate(scoring, estimator, shuffled, y)
            if not math.isfinite(drop):
                raise ValueError("The score drop is too large to represent.")
            importances[group, repeat] = drop

    # Scale before computing moments to avoid overflow for large finite drops.
    max_drop = np.abs(importances).max(axis=1)
    scale = np.where(max_drop == 0, 1, max_drop)
    # Keep small contributions when positive and negative drops cancel.
    means = np.array(
        [math.fsum(row) / len(row) for row in importances / scale[:, None]]
    )
    # Center before scaling the spread to retain differences between close drops.
    midpoint = importances.min(axis=1) / 2 + importances.max(axis=1) / 2
    centered = (importances - midpoint[:, None]) / scale[:, None]
    return FeatureImportance(
        group_names=group_names,
        baseline_score=baseline,
        importances=importances,
        importances_mean=means * scale,
        importances_std=centered.std(axis=1) * scale,
    )

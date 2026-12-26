#  Copyright (c) Prior Labs GmbH 2025.
#  Licensed under the Apache License, Version 2.0
# SPDX-License-Identifier: Apache-2.0
# Adapted for TabKit from https://github.com/PriorLabs/tabpfn-extensions
# See THIRD_PARTY_LICENSES.md#prediction-extensions for the revision and modifications.
"""Select features on shared folds."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import is_classifier
from sklearn.feature_selection import SequentialFeatureSelector
from sklearn.model_selection import check_cv, cross_val_score

from ._validation import check_targets, query_table


@dataclass(frozen=True)
class FeatureSelectionResult:
    selector: SequentialFeatureSelector
    support_mask: np.ndarray
    selected_indices: list[int]
    selected_names: list | None
    baseline_score_mean: float
    baseline_score_std: float
    selected_score_mean: float
    selected_score_std: float

    def to_frame(self):
        """Return the selected feature positions and their original column labels."""
        data = {"position": self.selected_indices}
        if self.selected_names is not None:
            data["feature"] = self.selected_names
        return pd.DataFrame(data)


def _positions(index, size):
    """Validate positions before checking that fold partitions are disjoint."""
    positions = np.asarray(index)
    if positions.dtype.kind == "b" and positions.shape == (size,):
        positions = np.flatnonzero(positions)
    if (
        positions.ndim != 1
        or positions.dtype.kind not in "iu"
        or not positions.size
        or (positions < 0).any()
        or (positions >= size).any()
    ):
        raise ValueError(
            "Each fold needs in-range row positions or a full Boolean mask."
        )
    return positions.astype(np.intp, copy=True)


def feature_selection(
    estimator,
    X,
    y,
    n_features_to_select,
    feature_names=None,
    *,
    cv=5,
    scoring=None,
    direction="forward",
    n_jobs=None,
):
    """Compare all and selected features on identical folds of development data."""
    X = query_table(X)
    if np.shape(y) != (len(X),):
        raise ValueError("Use a table and one target per row.")
    check_targets(X, y)
    if isinstance(X, pd.DataFrame) and feature_names is None:
        feature_names = list(X.columns)
    values = np.asarray(X)
    if feature_names is not None and (
        len(feature_names) != values.shape[1] or not pd.Index(feature_names).is_unique
    ):
        raise ValueError("Provide one unique name per feature.")
    splitter = check_cv(cv, y, classifier=is_classifier(estimator))
    folds = [
        (_positions(train, len(values)), _positions(test, len(values)))
        for train, test in splitter.split(values, y)
    ]
    if not folds or any(np.intersect1d(tr, te).size for tr, te in folds):
        raise ValueError("Supply non-overlapping training and validation rows.")
    options = {"cv": folds, "scoring": scoring, "n_jobs": n_jobs}

    def evaluate(data):
        scores = cross_val_score(estimator, data, y, error_score="raise", **options)
        if not np.isfinite(scores).all():
            raise ValueError("Expected finite cross-validation scores.")
        return float(scores.mean()), float(scores.std())

    baseline = evaluate(values)
    selector = SequentialFeatureSelector(
        estimator,
        n_features_to_select=n_features_to_select,
        direction=direction,
        **options,
    )
    subset = selector.fit_transform(values, y)
    selected = evaluate(subset)
    mask = selector.get_support()
    indices = np.flatnonzero(mask).tolist()
    names = None if feature_names is None else [feature_names[i] for i in indices]
    return FeatureSelectionResult(selector, mask, indices, names, *baseline, *selected)

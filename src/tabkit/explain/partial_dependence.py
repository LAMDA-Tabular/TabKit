#  Copyright (c) Prior Labs GmbH 2025.
#  Licensed under the Apache License, Version 2.0
# SPDX-License-Identifier: Apache-2.0
# Adapted for TabKit from https://github.com/PriorLabs/tabpfn-extensions
# See THIRD_PARTY_LICENSES.md#prediction-extensions for the revision and modifications.
"""Partial dependence and individual conditional expectations."""

from numbers import Integral

import numpy as np
import pandas as pd
from sklearn.inspection import PartialDependenceDisplay

from ._validation import class_column, fitted_classes, query_table, response_values
from .inspection import _group_indices
from .outputs import FeatureResponse


def _grid(column, resolution):
    if isinstance(resolution, bool) or not isinstance(resolution, Integral) or resolution < 2:
        raise ValueError("grid_resolution must be an integer of at least two.")
    observed = pd.Series(column).dropna()
    if not len(observed):
        raise ValueError("Provide values for a feature with no observed values.")
    unique = observed.unique()
    if pd.api.types.is_numeric_dtype(observed) and not pd.api.types.is_bool_dtype(observed):
        if len(unique) > resolution:
            return np.linspace(*observed.quantile([0.05, 0.95]), resolution)
        return np.sort(np.asarray(unique))
    if len(unique) > resolution:
        raise ValueError("Provide explicit values for a high-cardinality categorical feature.")
    return np.asarray(unique)


def partial_dependence(estimator, X, feature, *, values=None, grid_resolution=20, class_label=None):
    """Evaluate one column over a grid. Each grid point uses one prediction request."""
    data = query_table(X)
    named = isinstance(data, pd.DataFrame)
    (pos,) = _group_indices(data, [feature], named=named)
    column = data.iloc[:, pos] if named else data[:, pos]
    grid = _grid(column, grid_resolution) if values is None else np.asarray(values)
    if grid.ndim != 1 or not len(grid):
        raise ValueError("values must be a nonempty one-dimensional grid.")
    classes = fitted_classes(estimator)
    target = class_column(classes, class_label)
    if named:
        changed = data.copy()
        if isinstance(column.dtype, pd.CategoricalDtype):
            unknown = pd.Index(grid).dropna().difference(column.cat.categories)
            if len(unknown):
                raise ValueError("Grid values must belong to the fitted categories.")
    else:
        # Avoid truncating fractional edits to integral columns or casting numbers to text.
        numeric = data.dtype.kind in "biuf" and grid.dtype.kind in "biuf"
        dtype = np.result_type(data, grid) if numeric else object
        changed = data.astype(dtype, copy=True)
    curves = np.empty((len(data), len(grid)))
    for i, value in enumerate(grid):
        if named:
            replacements = np.repeat(value, len(data))
            if isinstance(column.dtype, pd.CategoricalDtype):
                replacements = pd.Categorical(replacements, dtype=column.dtype)
            changed.isetitem(pos, replacements)
        else:
            changed[:, pos] = value
        curves[:, i] = response_values(estimator, changed, classes, target)
    return FeatureResponse(
        feature,
        grid,
        curves,
        data.index if named else pd.RangeIndex(len(data)),
        None if target is None else classes[target],
    )


def partial_dependence_plots(
    estimator,
    X,
    features,
    *,
    grid_resolution=20,
    kind="average",
    class_label=None,
    target_class=None,
    ax=None,
    **options,
):
    """Plot partial dependence or ICE using the fitted prediction interface."""
    if target_class is not None:
        if class_label is not None:
            raise ValueError("Supply only one of class_label and target_class.")
        class_label = target_class
    labels = fitted_classes(estimator)
    column = class_column(labels, class_label)
    if labels is not None and len(labels) == 2 and column != 1:
        raise ValueError(
            "Binary sklearn plots use classes_[1]. Use partial_dependence().plot() for either class."
        )
    return PartialDependenceDisplay.from_estimator(
        estimator,
        X,
        features=features,
        grid_resolution=grid_resolution,
        kind=kind,
        target=None if column is None else labels[column],
        response_method="predict_proba" if labels is not None else "auto",
        method="brute",
        ax=ax,
        **options,
    )

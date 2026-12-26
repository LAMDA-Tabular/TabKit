#  Copyright (c) Prior Labs GmbH 2025.
#  Licensed under the Apache License, Version 2.0
# SPDX-License-Identifier: Apache-2.0
# Adapted for TabKit from https://github.com/PriorLabs/tabpfn-extensions
# See THIRD_PARTY_LICENSES.md#prediction-extensions for the revision and modifications.
"""Optional Shapley value and interaction explanations."""

from numbers import Integral

import numpy as np
import pandas as pd
from sklearn.base import clone

from ..ensemble import FittedClassifierEnsemble, FittedRegressorEnsemble
from ._validation import class_column, fitted_classes, query_table
from .outputs import FeatureEffects


def get_shapiq_explainer(
    model,
    data,
    *,
    index="SV",
    max_order=1,
    imputer="baseline",
    class_label=None,
    labels=None,
    random_state=0,
):
    """Build a shapiq explainer for one class probability or regression output.

    Choose a class by its fitted label. Binary classifiers default to classes_[1].
    Use baseline or marginal imputation, explicit infinity masking for models
    that support it, or refit a clone on subsets with imputer="refit".
    """
    import shapiq
    from shapiq.imputer import BaselineImputer, TabPFNImputer

    data = query_table(data)
    values = np.asarray(data)
    if values.dtype.kind not in "iuf" or not np.isfinite(values).all():
        raise ValueError("Provide a finite numerical background table.")
    columns = data.columns if isinstance(data, pd.DataFrame) else None
    labels_ = fitted_classes(model)
    column = class_column(labels_, class_label)
    if column is not None:
        fitted = FittedClassifierEnsemble([model])
    else:
        fitted = FittedRegressorEnsemble([model])

    def predict(rows):
        X = pd.DataFrame(rows, columns=columns) if columns is not None else rows
        if column is None:
            return fitted.predict(X)
        return fitted.predict_proba(X)[:, column]

    if imputer == "refit":
        if np.shape(labels) != (len(values),) or (
            columns is not None
            and isinstance(labels, pd.Series)
            and not labels.index.equals(data.index)
        ):
            raise ValueError("Refitting requires aligned labels for all training rows.")
        if column is not None:
            classes = pd.Index(fitted.classes_)
            if not np.array_equal(
                np.asarray(labels, dtype=object), np.asarray(labels).astype(object)
            ) or not classes.sort_values().equals(pd.Index(np.unique(labels))):
                raise ValueError("Refit labels must match the fitted class order.")

        def refitted_prediction(estimator, rows):
            if column is None:
                return estimator.predict(rows)
            # A clone may expose its probability columns in a different order.
            subset = FittedClassifierEnsemble([estimator])
            order = pd.Index(subset.classes_).get_indexer(classes)
            if len(order) != len(subset.classes_) or (order < 0).any():
                raise ValueError("Refitted classifier changed the class set.")
            return subset.predict_proba(rows)[:, order[column]]

        imputer = TabPFNImputer(
            model=clone(model),
            x_train=values,
            y_train=np.asarray(labels),
            empty_prediction=float(predict(values).mean()),
            predict_function=refitted_prediction,
        )
    elif imputer == "infinity":
        imputer = BaselineImputer(predict, np.full((1, values.shape[1]), np.inf))
    elif imputer not in ("baseline", "marginal"):
        raise ValueError("Unknown imputer.")
    explainer = shapiq.TabularExplainer(
        model=predict,
        data=values,
        imputer=imputer,
        index=index,
        max_order=max_order,
        random_state=random_state,
    )
    explainer._table_columns = columns
    explainer._table_width = values.shape[1]
    explainer._table_label = None if column is None else labels_[column]
    return explainer


def shapiq_to_shap_explanation(explainer, X, *, budget, feature_names=None):
    """Convert first-order explanations while preserving per-row baselines."""
    return _effects(explainer, X, budget, feature_names).to_shap()


def feature_effects(estimator, X, *, background, budget=128, class_label=None, **options):
    """Compute first-order values with shapiq, without importing the SHAP plotting package."""
    explainer = get_shapiq_explainer(estimator, background, class_label=class_label, **options)
    return _effects(explainer, X, budget)


def _effects(explainer, X, budget, feature_names=None):
    # Discarding pairwise contributions would break local accuracy.
    if getattr(explainer, "max_order", 1) != 1 or getattr(explainer, "index", "SV") != "SV":
        raise ValueError("The SHAP bridge requires first-order SV explanations.")
    X = query_table(X)
    values = np.asarray(X)
    if isinstance(budget, bool) or not isinstance(budget, Integral) or budget < 1:
        raise ValueError("Provide a positive integer budget.")
    columns = getattr(explainer, "_table_columns", None)
    if values.shape[1] != getattr(explainer, "_table_width", values.shape[1]) or (
        columns is not None and isinstance(X, pd.DataFrame) and not X.columns.equals(columns)
    ):
        raise ValueError("Query columns must match the background in order.")
    if values.dtype.kind not in "iuf" or not np.isfinite(values).all():
        raise ValueError("Provide a finite numerical query table.")
    if feature_names is None:
        names = X.columns if isinstance(X, pd.DataFrame) else columns
        feature_names = list(range(values.shape[1]) if names is None else names)
    if len(feature_names) != values.shape[1]:
        raise ValueError("Provide one feature name per column.")
    results = [explainer.explain(x=row, budget=budget) for row in values]
    scores = np.stack([r.get_n_order_values(1) for r in results])
    baselines = np.asarray([r.baseline_value for r in results])
    if (
        scores.shape != values.shape
        or not np.isfinite(scores).all()
        or not np.isfinite(baselines).all()
    ):
        raise ValueError("Invalid Shapley values or baselines.")
    return FeatureEffects(
        scores,
        baselines,
        values,
        feature_names,
        X.index if isinstance(X, pd.DataFrame) else pd.RangeIndex(len(X)),
        getattr(explainer, "_table_label", None),
    )

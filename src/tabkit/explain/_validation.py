"""Column labels, class order and row alignment shared by explanation methods."""

from copy import deepcopy

import numpy as np
import pandas as pd
from sklearn.exceptions import NotFittedError
from sklearn.utils.validation import check_consistent_length

from ..ensemble._validation import _check_rows, _estimator_kind, _numbers
from ..ensemble.oof import _class_order
from ..tab_tensor import TabTensor
from ..task import class_probabilities
from ..uncertainty._validation import label_vector


def query_table(X):
    if isinstance(X, TabTensor):
        X = X.to_pandas()
    named = isinstance(X, pd.DataFrame)
    data = X if named else np.asarray(X)
    if data.ndim != 2 or not all(data.shape):
        raise ValueError("X must be a nonempty two-dimensional table.")
    if named and not data.columns.is_unique:
        raise ValueError("X must have unique column labels.")
    return data


def check_targets(data, y):
    if y is None:
        raise ValueError("y must contain the held-out targets.")
    check_consistent_length(data, y)
    if (
        isinstance(data, pd.DataFrame)
        and isinstance(y, (pd.Series, pd.DataFrame))
        and not data.index.equals(y.index)
    ):
        raise ValueError("X and y must have the same index in the same row order.")


def fitted_classes(model):
    if callable(getattr(model, "predict_proba", None)):
        if getattr(model, "classes_", None) is None:
            raise NotFittedError("Fit the classifier before requesting an explanation.")
        labels = label_vector(model.classes_, "Classes")
        if len(set(labels)) != len(labels):
            raise ValueError("Expected distinct class labels.")
        return np.asarray(model.classes_).copy()
    if _estimator_kind(model) == "classifier":
        raise TypeError("Classifier explanations require predict_proba.")
    if not callable(getattr(model, "predict", None)):
        raise TypeError("Provide a fitted probability classifier or regressor.")
    return None


def class_column(classes, class_label):
    """Resolve a label to one probability column. Regression has no column."""
    if classes is None:
        if class_label is not None:
            raise ValueError("class_label requires classification.")
        return None
    if class_label is None and len(classes) == 2:
        return 1
    positions = {label: i for i, label in enumerate(classes)}
    try:
        return positions[class_label]
    except (KeyError, TypeError) as error:
        raise ValueError("Specify a class_label present in the model's classes.") from error


def response_values(model, query, classes, column=None):
    """Read aligned class probabilities (optionally one column) or point estimates."""
    X = deepcopy(query)
    if classes is None:
        result = model.predict(X)
        _check_rows(query, result)
        values = _numbers(result, "Predictions")
        if values.shape != (len(query),):
            raise ValueError("Expected one regression prediction per query.")
        return values.astype(float)
    order = _class_order(model, classes)
    if len(model.classes_) != len(classes):
        raise ValueError("Expected one distinct label per probability column.")
    result = model.predict_proba(X)
    _check_rows(query, result)
    if not np.array_equal(np.asarray(model.classes_)[order], classes):
        raise ValueError("The fitted class order changed during prediction.")
    if isinstance(result, pd.DataFrame) and not np.array_equal(result.columns, model.classes_):
        raise ValueError("Probability columns must follow classes_.")
    probabilities = class_probabilities(result, len(classes), rows=len(query))
    if column is None:
        return probabilities[:, order]
    return probabilities[:, order[column]].copy()

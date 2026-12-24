import numpy as np
import pandas as pd


def finite_array(values, name):
    try:
        array = np.asarray(values)
        if array.dtype.kind in "cmM":
            raise ValueError("complex or temporal values")
        array = array.astype(np.float64, copy=False)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{name} must contain finite real values.") from error
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain finite real values.")
    return array


def targets(y, name="Targets"):
    values = finite_array(y, name)
    if values.ndim != 1 or not values.size:
        raise ValueError(f"{name} must be a nonempty one-dimensional array.")
    return values


def interval_bounds(values, rows):
    bounds = finite_array(values, "Interval bounds")
    if bounds.shape != (rows, 2):
        raise ValueError("Expected one pair of interval bounds per row.")
    if np.any(bounds[:, 0] > bounds[:, 1]):
        raise ValueError("Lower interval bounds must be at most their upper bounds.")
    return bounds


def label_vector(values, name, *, allow_empty=False):
    if np.ma.is_masked(values):
        raise ValueError(f"{name} must not contain masked labels.")
    labels = np.asarray(values, dtype=object)
    if labels.ndim != 1 or (not labels.size and not allow_empty):
        raise ValueError(f"{name} must be a one-dimensional array of labels.")
    if pd.isna(labels).any():
        raise ValueError(f"{name} must contain non-missing labels.")
    try:
        set(labels)
    except TypeError as error:
        raise ValueError(f"{name} must contain hashable labels.") from error
    return labels

"""Align held-out labels and classifier probabilities before tuning."""

import numpy as np

from ..ensemble._validation import _check_rows
from ..tab_tensor import TabTensor
from ..uncertainty._validation import label_vector


def validation_data(checked, X, y):
    if isinstance(X, TabTensor) and X.support_rows not in (None, len(X)):
        raise ValueError("Validation rows must not include a query suffix.")
    _check_rows(X, y)
    labels = label_vector(y, "Validation labels")
    if len(labels) != len(X) or set(labels) != set(checked.classes_):
        raise ValueError(
            "Validation labels must match the rows and cover every fitted class."
        )
    # With positional features the labels may be the only source of row IDs.
    # Check them before the ensemble discards a probability DataFrame's index.
    _, p = next(checked._probabilities(X, row_reference=y))
    lookup = {label: i for i, label in enumerate(checked.classes_)}
    return p, np.array([lookup[label] for label in labels])

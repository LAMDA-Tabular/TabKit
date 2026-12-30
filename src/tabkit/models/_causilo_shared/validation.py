"""Validate inputs and output options shared by the estimators and model versions."""

from collections.abc import Iterable

import pandas as pd

_NAME_PREVIEW_LIMIT = 5


def describe_column_mismatch(expected: Iterable, actual: Iterable) -> str:
    """Name the first missing and unexpected columns so wide tables are easy to fix.

    Returns an empty string when both sides hold the same set of names.
    """
    expected = pd.Index(tuple(expected), dtype=object, tupleize_cols=False)
    actual = pd.Index(tuple(actual), dtype=object, tupleize_cols=False)
    return describe_unmatched_columns(expected[~expected.isin(actual)], actual[~actual.isin(expected)])


def describe_unmatched_columns(missing: pd.Index, unexpected: pd.Index) -> str:
    """Format column names that the caller found to be unmatched."""
    details = [
        f"{label} columns: {_preview_names(names)}"
        for label, names in (("Missing", missing), ("unexpected", unexpected))
        if len(names)
    ]
    return "; ".join(details)


def _preview_names(names: pd.Index) -> str:
    shown = repr(list(names[:_NAME_PREVIEW_LIMIT]))
    hidden = len(names) - _NAME_PREVIEW_LIMIT
    return f"{shown} and {hidden} more" if hidden > 0 else shown

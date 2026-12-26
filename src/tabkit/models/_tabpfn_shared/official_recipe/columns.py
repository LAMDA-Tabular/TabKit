# Copyright (c) Prior Labs GmbH 2026. Adapted from TabPFN; see NOTICE.
from __future__ import annotations

import math
from enum import Enum

import numpy as np
import pandas as pd


def drop_and_append(frame, expanded, blocks):
    """Assemble columns by position, sharing their buffers and ignoring row labels."""
    removed = set(expanded)
    kept = [frame.iloc[:, i] for i in range(frame.shape[1]) if i not in removed]
    columns = kept + [
        block.iloc[:, i] for block in blocks for i in range(block.shape[1])
    ]
    # Integer keys preserve repeated names. Arrays avoid alignment and copy=False
    # keeps pandas from consolidating equal-dtype columns into another wide block.
    result = pd.DataFrame(
        {i: col.array for i, col in enumerate(columns)},
        index=range(len(frame)),
        copy=False,
    )
    result.columns = [col.name for col in columns]
    return result


class FeatureModality(str, Enum):
    """The modality of a feature.

    This denotes what the column actually represents, not how it is stored. For
    instance, a numerical dtype could represent numerical features
    or categorical features, while a string could represent categorical
    or text features.
    """

    NUMERICAL = "numerical"
    CATEGORICAL = "categorical"
    TEXT = "text"
    CONSTANT = "constant"


_EARLY_EXIT_PREFIX_ROWS = 1024

PANDAS_BELOW_3 = int(pd.__version__.split(".")[0]) < 3


def _detect_feature_modality(
    s: pd.Series | np.ndarray,
    *,
    reported_categorical: bool,
    max_unique_for_category: int,
    min_unique_for_numerical: int,
    min_cardinality_for_text: int,
    big_enough_n_to_infer_cat: bool,
) -> FeatureModality:
    """Decide a single column's modality via heuristics."""
    if isinstance(s, np.ndarray) and s.dtype.kind not in "biuf":
        s = pd.Series(s)
    assert not isinstance(s.dtype, pd.CategoricalDtype), (
        "Categorical dtype must be converted before modality detection; "
        "preserve its intent in provided_categorical_indices."
    )
    decided_at = _decided_at(
        max_unique_for_category=max_unique_for_category,
        min_unique_for_numerical=min_unique_for_numerical,
        min_cardinality_for_text=min_cardinality_for_text,
    )
    n_unique = 0
    if len(s) > _EARLY_EXIT_PREFIX_ROWS:
        n_unique = _get_unique_with_sklearn_compatible_error(
            s[:_EARLY_EXIT_PREFIX_ROWS]
        )
    if n_unique < decided_at:
        n_unique = _get_unique_with_sklearn_compatible_error(s)

    if n_unique <= 1 and not reported_categorical:
        # All-missing or single-value. A declared-categorical column is exempt so
        # it still routes through the ordinal encoder instead of crashing as a
        # constant numeric column when predict sees an unseen string value.
        return FeatureModality.CONSTANT

    if isinstance(s, np.ndarray) or _is_numeric_pandas_series(s):
        return _numeric_modality(
            n_unique=n_unique,
            reported_categorical=reported_categorical,
            max_unique_for_category=max_unique_for_category,
            min_unique_for_numerical=min_unique_for_numerical,
            big_enough_n_to_infer_cat=big_enough_n_to_infer_cat,
        )

    # A pandas `category` column never arrives here as such: `X` is a numpy array
    # by now, and its intent travels in `provided_categorical_indices` instead.
    if pd.api.types.is_string_dtype(s.dtype):
        # A declared categorical is taken at face value: the cardinality cutoff
        # only sorts undeclared string columns into category or text.
        if reported_categorical or n_unique <= min_cardinality_for_text:
            return FeatureModality.CATEGORICAL
        return FeatureModality.TEXT
    raise ValueError(
        f"Unknown dtype: {s.dtype}, with {s.nunique(dropna=False)} unique values"
    )


def _decided_at(
    *,
    max_unique_for_category: int,
    min_unique_for_numerical: int,
    min_cardinality_for_text: int,
) -> int:
    """The distinct-value count at which every threshold below is cleared.

    Once a prefix of a column already holds this many distinct values, the full count
    would land in the same bucket, so the rest of the column need not be scanned.
    `min_cardinality_for_text` is included since it can exceed the other two.
    """
    return (
        max(
            max_unique_for_category,
            min_unique_for_numerical,
            min_cardinality_for_text,
            1,
        )
        + 1
    )


def _numeric_modality(
    *,
    n_unique: int,
    reported_categorical: bool,
    max_unique_for_category: int,
    min_unique_for_numerical: int,
    big_enough_n_to_infer_cat: bool,
) -> FeatureModality:
    """The modality of a numeric column with `n_unique` distinct values (NaN counted).

    A constant (or all-missing) column is `CONSTANT` unless declared categorical, so
    that it still routes through the ordinal encoder instead of crashing as a
    constant numeric column when predict sees an unseen value.
    """
    if n_unique <= 1 and not reported_categorical:
        return FeatureModality.CONSTANT
    if _detect_numeric_as_categorical(
        n_unique=n_unique,
        reported_categorical=reported_categorical,
        max_unique_for_category=max_unique_for_category,
        min_unique_for_numerical=min_unique_for_numerical,
        big_enough_n_to_infer_cat=big_enough_n_to_infer_cat,
    ):
        return FeatureModality.CATEGORICAL
    return FeatureModality.NUMERICAL


_INFERRED_NUMERIC_KINDS = frozenset(
    {"integer", "floating", "mixed-integer-float", "boolean", "decimal", "empty"}
)


def _is_numeric_pandas_series(s: pd.Series) -> bool:
    if pd.api.types.is_numeric_dtype(s.dtype):
        return True
    # A numeric column stored as object is the common case: a frame with one
    # non-numeric column arrives as a single object array. `infer_dtype` settles it in
    # C rather than a Python-level walk over every value.
    if pd.api.types.infer_dtype(s, skipna=True) in _INFERRED_NUMERIC_KINDS:
        return True
    if PANDAS_BELOW_3:
        return all(_is_numeric_or_missing_for_old_pandas(value) for value in s)
    # The generator above stops at the first non-numeric value; `pd.to_numeric`
    # coerces the whole column first, so reject on a prefix instead: one
    # non-numeric value anywhere settles the answer, so a prefix that already
    # fails proves the full column does too.
    if len(s) > _EARLY_EXIT_PREFIX_ROWS and not _all_numeric_or_missing(
        s.iloc[:_EARLY_EXIT_PREFIX_ROWS]
    ):
        return False
    return _all_numeric_or_missing(s)


def _all_numeric_or_missing(s: pd.Series) -> bool:
    """Whether every value in `s` is a number, a spelling of one, or missing."""
    coerced = pd.to_numeric(s, errors="coerce")
    is_numeric_or_missing = coerced.notna() | s.isna()
    return bool(is_numeric_or_missing.all())


def _is_numeric_or_missing_for_old_pandas(value: object) -> bool:
    # Below pandas 3.0, `pd.to_numeric` segfaults on a string whose scientific-notation
    # exponent lands in [2**31, 2**32), e.g. "8e2569614270" (pandas#63650), and a
    # segfault cannot be caught. Not vectorized, but no slower here: `pd.to_numeric`
    # also walks an object column value by value. Delete once the pandas floor is 3.0.
    try:
        parsed = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        # Not a number, so only a missing value still counts. `is_scalar` guards
        # `pd.isna`, which answers element-wise for a list or an array cell.
        return bool(pd.api.types.is_scalar(value) and pd.isna(value))
    # Anything else `float` accepted is already a number, not a spelling of one,
    # except a buffer: `float` reads any of them, pandas only `bytes`.
    if not isinstance(value, str):
        return not isinstance(value, (bytearray, memoryview))
    # Non-ASCII digits and spaces, e.g. "٣" and "\xa0 5".
    if not value.isascii():
        return False
    # PEP 515 digit separators, e.g. "1_000".
    if "_" in value:
        return False
    # The literal "nan", in any spelling: no other string parses to NaN.
    if math.isnan(parsed):
        return False
    # A finite literal too large for a float64, e.g. "1e400". Only a spelled-out
    # infinity counts as numeric.
    return not (math.isinf(parsed) and "inf" not in value.lower())


def _detect_numeric_as_categorical(
    n_unique: int,
    max_unique_for_category: int,
    min_unique_for_numerical: int,
    *,
    reported_categorical: bool,
    big_enough_n_to_infer_cat: bool,
) -> bool:
    """Detecting if a numerical feature is categorical depending on heuristics:
    - Feature reported as categoricals are treated as such, as long as they
      aren't highly cardinal.
    - For non-reported numerical ones, we infer them as such if they are
      sufficiently low-cardinal.
    """
    if reported_categorical:
        if n_unique <= max_unique_for_category:
            return True
    elif big_enough_n_to_infer_cat and n_unique < min_unique_for_numerical:
        return True
    return False


def _get_unique_with_sklearn_compatible_error(s: pd.Series | np.ndarray) -> int:
    """Calculate total distinct values once, treating NaN as a category."""
    try:
        return len(pd.unique(s))
    except TypeError as e:
        # The sklearn test is inserting a dict ({"foo": "bar"}) into the data to verify
        # that the estimator raises a TypeError with a specific message pattern
        # ("argument must be .* string.* number"). However, when pandas tries to
        # compute nunique() on a Series containing a dict, it fails with "unhashable
        # type: 'dict'" which doesn't match sklearn's expected error pattern.
        raise TypeError(
            f"argument must be a string or a number (columns must only contain strings "
            f"or numbers), got `{type(s.iloc[0]).__name__}`"
        ) from e

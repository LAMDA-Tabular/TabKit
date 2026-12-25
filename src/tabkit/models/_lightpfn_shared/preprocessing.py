# Adapted from LightPFN and LightPFN 2.0.1 (Apache-2.0). See their NOTICE files.
"""Column detection and class-balanced context sampling shared by LightPFN models."""

from numbers import Integral

import numpy as np
import pandas as pd

from ...preprocessing.columns import host_numeric_blocks, ordinal_array
from ...tab_tensor import TabTensor

AUTO_MAX_LEVELS = 20


def is_frame(X):
    return isinstance(X, TabTensor) or (
        hasattr(X, "columns") and hasattr(X, "dtypes") and hasattr(X, "iloc")
    )


def column_index(X):
    return pd.Index(X.columns) if isinstance(X, TabTensor) else X.columns


def fit_categories(X):
    """LightPFN retains declared ordering, including unused levels."""
    if isinstance(X, TabTensor):
        return {
            j: X.category_levels(name)
            for j, (name, kind) in enumerate(X.types.items())
            if kind == "categorical"
        }
    return {
        j: dtype.categories
        if isinstance(dtype, pd.CategoricalDtype)
        else X.iloc[:, j].astype("category").cat.categories
        for j, dtype in enumerate(X.dtypes)
        if is_categorical(dtype)
    }


def encode_frame(X, categories, origins=None, shift=None):
    """Encode both releases in original column order, retaining unknowns as NaN."""
    if isinstance(X, TabTensor):
        vocab = {X.columns[i]: levels for i, levels in categories.items()}
        offsets = {}
        for i, (kind, origin) in (origins or {}).items():
            name = X.columns[i]
            if kind == "offset":
                offsets[name] = origin
            else:
                # Datetimes use elapsed seconds in the publisher's recipe.
                X = X.with_numeric_columns({name: shift(X.series(name), (kind, origin))})
        return ordinal_array(X, vocab, offsets=offsets)

    out = np.empty(X.shape, dtype=np.float32)
    numeric = [
        j for j in range(X.shape[1]) if j not in categories and j not in (origins or {})
    ]
    done = set()
    for idx, values in host_numeric_blocks(X, numeric):
        out[:, idx] = values
        done.update(idx)
    if len(done) != X.shape[1]:
        for j, (_, column) in enumerate(X.items()):
            if j in categories:
                if isinstance(column.dtype, pd.CategoricalDtype):
                    lookup = np.append(
                        categories[j].get_indexer(column.dtype.categories), -1
                    )
                    codes = lookup[column.array.codes]
                else:
                    codes = categories[j].get_indexer(column)
                out[:, j] = np.where(codes < 0, np.nan, codes)
            elif origins is not None and (j in origins or is_time(column.dtype)):
                out[:, j] = shift(column, origins.get(j))
            elif j not in done:
                out[:, j] = pd.to_numeric(column).to_numpy(
                    dtype=np.float32, na_value=np.nan
                )
    return pd.DataFrame(out, index=X.index, columns=X.columns, copy=False)


def is_categorical(dtype):
    return (
        isinstance(dtype, pd.CategoricalDtype)
        or pd.api.types.is_object_dtype(dtype)
        or pd.api.types.is_string_dtype(dtype)
        or pd.api.types.is_bool_dtype(dtype)
    )


def is_time(dtype):
    """datetime64 (naive or tz-aware) and timedelta64 columns, NumPy or Arrow backed."""
    return getattr(dtype, "kind", None) in ("M", "m")


def _auto_column(v, max_levels, infinities_missing):
    """auto_categorical of one column's values (a NumPy array; NaN ignored)."""
    if v.dtype.kind not in "biuf":
        v = np.asarray(v, dtype=np.float64)
    if v.dtype.kind == "f":
        if infinities_missing:
            v = v[np.isfinite(v)]
        else:
            v = v[~np.isnan(v)]
            if not np.isfinite(v).all():
                return False
        if not np.all(v == np.floor(v)):
            return False
    if not len(v):
        return False
    lo, hi = int(v.min()), int(v.max())
    if lo == hi:
        return False
    if hi - lo < max_levels:
        # Integer range proves the cardinality bound, without sorting binary/count columns.
        return True
    # Sparse integer codes can span an arbitrary range. Count exactly, stopping as soon as the
    # limit is exceeded; never sort a full 50k-row column merely to reject it.
    levels = set()
    for start in range(0, len(v), 256):
        levels.update(np.unique(v[start : start + 256]).tolist())
        if len(levels) > max_levels:
            break
    return len(levels) <= max_levels


def categorical_mask(X, max_levels, *, infinities_missing, time_as_ticks):
    """Detect declared categories and low-cardinality, nonconstant integer columns."""
    if (
        isinstance(max_levels, bool)
        or not isinstance(max_levels, Integral)
        or max_levels < 2
    ):
        raise ValueError("max_levels must be an integer >= 2")
    if is_frame(X):
        mask, _ = fit_frame_columns(
            X, max_levels, infinities_missing=infinities_missing, time_as_ticks=time_as_ticks
        )
        return mask
    X = np.asarray(X)
    if X.ndim != 2:
        raise ValueError("auto_categorical needs a 2-D array")
    return np.array(
        [_auto_column(v, max_levels, infinities_missing) for v in X.T], dtype=bool
    )


def fit_frame_columns(X, max_levels, *, infinities_missing, time_as_ticks, fit_offsets=None):
    """Inspect each block at source precision once, before the float32 encoder.

    Both releases infer integer categories. The second can also center long
    IDs and timestamps, including when automatic category detection is off.
    """
    origins = {}
    out = np.zeros(X.shape[1], bool)
    if isinstance(X, TabTensor):
        out[:] = [kind == "categorical" for kind in X.types.values()]
    else:
        out[:] = [is_categorical(dtype) for dtype in X.dtypes]
    rest = np.flatnonzero(~out).tolist()
    done = set()
    for idx, A in host_numeric_blocks(X, rest):
        done.update(idx)
        if fit_offsets is not None:
            origins.update((idx[k], v) for k, v in fit_offsets(A).items())
        if max_levels is None or not len(A):
            continue
        # Vectorized screen per dtype block; columns whose integer range exceeds the bound need an exact
        # count and go through the per-column path, as do the empty and float columns with non-integers.
        if A.dtype.kind == "f":
            finite = np.isfinite(A)
            nan = ~finite if infinities_missing else np.isnan(A)
            ok = ((finite & (A == np.floor(A))) | nan).all(0) & (~nan).any(0)
            lo = np.where(nan, np.inf, A).min(0)
            hi = np.where(nan, -np.inf, A).max(0)
        else:
            ok = np.ones(A.shape[1], bool)
            lo, hi = A.min(0), A.max(0)
        for c, j in enumerate(idx):
            if not ok[c]:
                continue
            span = int(hi[c]) - int(lo[c])
            if span == 0:
                continue
            out[j] = (
                True
                if span < max_levels
                else _auto_column(A[:, c], max_levels, infinities_missing)
            )
    for j in rest:
        if j in done:
            continue
        # Nullable integers must not round through float64 before offset fitting.
        column = X.series(X.columns[j]) if isinstance(X, TabTensor) else X.iloc[:, j]
        if time_as_ticks and is_time(column.dtype):
            if fit_offsets is not None:
                origins[j] = (column.dtype.kind, column.min())
            values = column.dropna().astype("int64").to_numpy()
        else:
            values = column.dropna().to_numpy(dtype=getattr(column.dtype, "numpy_dtype", None))
            if fit_offsets is not None:
                offset = fit_offsets(values[:, None]).get(0)
                if offset is not None:
                    origins[j] = offset
        if max_levels is not None:
            out[j] = _auto_column(values, max_levels, infinities_missing)
    return (out if max_levels is not None else None), origins


def stratified_subsample(rng, y, n, min_per_class=5):
    """Sample n rows proportionally, reserving a minimum per class when possible."""
    classes, counts = np.unique(y, return_counts=True)
    if n < len(classes):
        raise ValueError("max_context must be at least the number of classes.")
    mins = np.minimum(counts, min_per_class)
    if mins.sum() > n:
        mins = np.minimum(counts, max(1, n // len(classes)))
    take = np.maximum(np.floor(counts * n / len(y)).astype(int), mins)
    while take.sum() > n:
        take[np.argmax(take - mins)] -= 1
    idx = np.concatenate(
        [
            rng.choice(np.flatnonzero(y == c), size=k, replace=False)
            for c, k in zip(classes, take)
        ]
    )
    if len(idx) < n:
        rest = np.setdiff1d(np.arange(len(y)), idx)
        idx = np.concatenate([idx, rng.choice(rest, size=n - len(idx), replace=False)])
    return np.sort(idx)

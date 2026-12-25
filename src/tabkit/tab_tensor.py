"""A typed, column-oriented table for the estimator and single-member tensor paths."""

from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from functools import cached_property

import numpy as np
import pandas as pd
import torch

_TYPES = ("numerical", "categorical", "datetime", "text", "id")
_OBJECT_NULLS = (None, pd.NA, pd.NaT)
_NUMERIC_BLOCK_CELLS = 1 << 20
_conversions = ContextVar("table_conversions", default=None)


class _Conversions(Counter):
    fallback = None


def record_table_fallback(reason):
    if (counts := _conversions.get()) is not None:
        counts.fallback = reason


@contextmanager
def record_table_conversions(*, propagate=False):
    """Count explicit table conversions without inspecting or retaining data."""
    parent = _conversions.get() if propagate else None
    counts = _Conversions()
    token = _conversions.set(counts)
    try:
        yield counts
    finally:
        _conversions.reset(token)
        if parent is not None:
            parent.update(counts)
            if counts.fallback:
                parent.fallback = counts.fallback


def is_cuda_table(frame):
    """Whether ordinary prediction can replay numerical and categorical views on CUDA."""
    return isinstance(frame, TabTensor) and frame.device.type == "cuda" and frame.supports_numeric_encoding


def _category_dtype(left, right):
    """Widen within a numeric kind without rounding integer category IDs."""
    if left == right == torch.bool:
        return torch.long
    integers = (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)
    if (left.is_floating_point and right.is_floating_point) or (left in integers and right in integers):
        return torch.promote_types(left, right)
    return None


def _numeric_category_codes(col, vocabulary):
    """Search fitted numeric levels, preserving the declared order of a pandas index."""
    order = None
    if isinstance(vocabulary, torch.Tensor):
        levels = vocabulary  # Sorted by category_histogram.
    elif (
        isinstance(vocabulary, pd.Index) and isinstance(vocabulary.dtype, np.dtype)
        and vocabulary.dtype.kind in "bif" and vocabulary.dtype.itemsize <= 8
        and vocabulary.dtype.isnative and vocabulary.is_unique and not vocabulary.hasnans
    ):
        levels = torch.from_numpy(vocabulary.to_numpy(copy=True))
        if not vocabulary.is_monotonic_increasing:
            levels, order = levels.sort()
    else:
        return None

    dtype = _category_dtype(col.values.dtype, levels.dtype)
    if dtype is None:
        return None
    if not len(levels):
        return torch.full_like(col.values, -1, dtype=torch.long)
    values = col.values.detach().to(dtype).contiguous()
    levels = levels.to(values)
    ids = torch.searchsorted(levels, values).clamp_max_(len(levels) - 1)
    unknown = col.null_mask() | (values != levels[ids])
    if order is not None:
        ids = order.to(values.device)[ids]
    return ids.masked_fill(unknown, -1)


def vocabulary_index(levels):
    """Convert only the vocabulary when a query needs pandas label matching."""
    if isinstance(levels, torch.Tensor):
        if levels.dtype in (torch.bfloat16, torch.float16):
            levels = levels.float()
        return pd.Index(levels.cpu().numpy())
    return levels


def numeric_block_indices(dtypes, rows, positions=None):
    """Group eligible columns by source dtype, skipping entries marked None."""
    if positions is None:
        positions = range(len(dtypes))
    groups = {}
    for index in positions:
        dtype = dtypes[index]
        if dtype is not None:
            groups.setdefault(dtype, []).append(index)
    width = max(1, _NUMERIC_BLOCK_CELLS // max(1, rows))
    for indices in groups.values():
        for start in range(0, len(indices), width):
            yield indices[start : start + width]


def _object_nulls(series, codes):
    """Keep literal object nulls for text encoders that stringify the input."""
    if not pd.api.types.is_object_dtype(series.dtype):
        return None
    nulls = None
    raw = series.to_numpy()
    for row in np.flatnonzero(codes < 0):
        for index, marker in enumerate(_OBJECT_NULLS, start=1):
            if raw[row] is marker:
                if nulls is None:
                    nulls = np.zeros(len(series), dtype=np.uint8)
                nulls[row] = index
                break
    return nulls


def _kind(column):
    dtype = column.dtype
    if pd.api.types.is_datetime64_any_dtype(dtype):
        return "datetime"
    if pd.api.types.is_numeric_dtype(dtype) and not pd.api.types.is_bool_dtype(dtype):
        return "numerical"
    return "categorical"


@dataclass(frozen=True)
class _Column:
    kind: str
    values: torch.Tensor
    dtype: object = None
    vocabulary: pd.Index | None = None
    missing: torch.Tensor | None = None
    # Host-only metadata. Dense/model category IDs always use -1 for nulls.
    object_nulls: np.ndarray | None = None

    def first_positions(self, rows):
        """First observed support row of each category, with slot zero for missing."""
        first = self.values.new_full((len(self.vocabulary) + 1,), rows)
        first.scatter_reduce_(
            0, self.values[:rows] + 1, torch.arange(rows, device=self.values.device), reduce="amin"
        )
        return first[1:]

    def support_codes(self, rows):
        # Row selection can omit or reorder labels, even inside one vocabulary.
        # Sort only the vocabulary and keep missing and query-only IDs at -1.
        first = self.first_positions(rows)
        order = first.argsort()
        ranks = torch.empty_like(order)
        ranks[order] = torch.arange(len(order), device=order.device)
        codes = torch.cat((first.new_full((1,), -1), ranks.masked_fill(first == rows, -1)))
        return codes[self.values + 1]

    def to(self, device, *, non_blocking=False):
        return replace(
            self,
            values=self.values.to(device, non_blocking=non_blocking),
            missing=None if self.missing is None else self.missing.to(device, non_blocking=non_blocking),
        )

    @property
    def implicit_boolean(self):
        # Boolean values are discrete but some release encoders only promote
        # strings and explicitly declared categories.
        return (
            self.vocabulary is not None
            and not isinstance(self.dtype, pd.CategoricalDtype)
            and pd.api.types.is_bool_dtype(self.dtype)
        )

    def null_mask(self):
        if self.vocabulary is not None:
            return self.values < 0
        if self.missing is not None:
            return self.missing
        if self.kind == "datetime":
            return self.values == pd.NaT.value
        return self.values.isnan()

    def dictionary(self):
        """Factorize discrete numbers on their device, copying only unique labels."""
        if self.vocabulary is not None:
            return self
        if self.kind == "datetime" or self.values.dtype in (torch.uint16, torch.uint32, torch.uint64):
            # Preserve timezone and unsigned integer semantics for pandas-only dtypes.
            values = self.series(pd.RangeIndex(len(self.values))).astype("category")
            levels = values.cat.categories
            codes = torch.tensor(values.cat.codes.to_numpy(), device=self.values.device, dtype=torch.long)
        else:
            valid = ~self.null_mask()
            labels, inverse = torch.unique(self.values.detach()[valid], return_inverse=True)
            if labels.dtype in (torch.bfloat16, torch.float16):
                labels = labels.float()
            # pandas has no float16 index. Keep the promoted vocabulary in float32.
            dtype = None if self.dtype == np.dtype("float16") else self.dtype
            levels = pd.Index(labels.cpu().numpy(), dtype=dtype)
            codes = torch.full_like(valid, -1, dtype=torch.long)
            codes[valid] = inverse
        return _Column("categorical", codes, self.dtype, levels)

    def series(self, index):
        tensor = self.values.detach().cpu()
        if tensor.dtype == torch.bfloat16:
            tensor = tensor.float()
        values = tensor.numpy()
        if self.vocabulary is not None:
            values = pd.Categorical.from_codes(values, categories=self.vocabulary)
            if isinstance(self.dtype, pd.CategoricalDtype):
                # astype can leave unordered categories in encounter order. An
                # ordinal encoder needs the original codes even for unordered labels.
                values = values.set_categories(self.dtype.categories, ordered=self.dtype.ordered)
                return pd.Series(values, index=index)
            if (
                pd.api.types.is_integer_dtype(self.dtype)
                or pd.api.types.is_bool_dtype(self.dtype)
            ) and (tensor < 0).any():
                return pd.Series(values, index=index)
        elif self.kind == "datetime":
            # Preserve the timestamp unit and time zone through its integer storage.
            values = pd.array(values, dtype=self.dtype)
        result = pd.Series(values, index=index, copy=False)
        if self.missing is not None:
            if self.dtype is not None:
                result = result.astype(self.dtype)
            elif not tensor.is_floating_point():
                # Preserve integer precision, including IDs wider than a float64 mantissa.
                prefix = "UInt" if values.dtype.kind == "u" else "Int"
                dtype = "boolean" if tensor.dtype == torch.bool else f"{prefix}{values.itemsize * 8}"
                result = result.astype(dtype)
            result = result.mask(self.missing.cpu().numpy())
        if self.dtype is not None and self.kind != "datetime":
            result = result.astype(self.dtype)
        if (
            self.kind == "categorical"
            and not self.implicit_boolean
            and pd.api.types.is_numeric_dtype(result)
        ):
            result = result.astype("category")
        if self.object_nulls is not None:
            for i, marker in enumerate(_OBJECT_NULLS, start=1):
                result.iloc[self.object_nulls == i] = marker
        return result


def _concat_column(tables, name):
    """Concatenate aligned columns, remapping only dictionary entries on the host."""
    columns = [t._by_name[name] for t in tables]
    first = columns[0]
    if any(
        col.kind != first.kind
        or col.values.dtype != first.values.dtype
        or (col.vocabulary is None) != (first.vocabulary is None)
        for col in columns[1:]
    ):
        raise ValueError(f"Incompatible storage for column {name!r}")

    dtype, vocabulary = first.dtype, first.vocabulary
    if vocabulary is None:
        if any(col.dtype != dtype for col in columns[1:]):
            raise ValueError(f"Incompatible dtype for column {name!r}")
        values = torch.cat([col.values for col in columns])
    else:
        # Unordered categoricals can declare different labels in each chunk.
        # Ordered categories need one shared order, even if a chunk omits levels.
        if isinstance(dtype, pd.CategoricalDtype) and not dtype.ordered:
            if not all(
                isinstance(c.dtype, pd.CategoricalDtype) and not c.dtype.ordered for c in columns
            ):
                raise ValueError(f"Incompatible category order for column {name!r}")
            levels = dtype.categories.append([c.dtype.categories for c in columns[1:]]).unique()
            dtype = pd.CategoricalDtype(levels)
        elif any(col.dtype != dtype for col in columns[1:]):
            raise ValueError(f"Incompatible dtype for column {name!r}")
        vocabulary = vocabulary.append([c.vocabulary for c in columns[1:]]).unique()
        values = torch.cat(
            [
                col.values
                if col.vocabulary.equals(vocabulary)
                else t.category_codes(name, vocabulary)
                for t, col in zip(tables, columns, strict=True)
            ]
        )

    missing = nulls = None
    if any(col.missing is not None for col in columns):
        missing = torch.cat([col.null_mask() for col in columns])
    if any(col.object_nulls is not None for col in columns):
        nulls = np.concatenate(
            [
                col.object_nulls
                if col.object_nulls is not None
                else np.zeros(len(col.values), dtype=np.uint8)
                for col in columns
            ]
        )
    return _Column(first.kind, values, dtype, vocabulary, missing, nulls)


@dataclass(frozen=True)
class TabTensor:
    """One named table with device-resident values and host-side column metadata.

    The vocabulary of each discrete column is fitted on support rows only.
    Raw dates and text require a deliberate encoding for dense network inputs.
    """

    columns: tuple
    _data: tuple[_Column, ...]
    index: pd.Index
    support_rows: int | None = None
    _encoded: torch.Tensor | None = None

    @classmethod
    def from_tensor(cls, values, *, columns=None, categorical_columns=()):
        """Wrap already encoded rows without copying or detaching the tensor."""
        if values.ndim != 2 or not values.size(1):
            raise ValueError("Expected a nonempty feature axis in [rows, columns]")
        names = tuple(range(values.size(1)) if columns is None else columns)
        if len(set(names)) != len(names) or len(names) != values.size(1):
            raise ValueError("Expected a unique name per input column")
        cat = set(categorical_columns)
        if not cat.issubset(names):
            raise ValueError("Unknown categorical column")
        data = tuple(
            _Column("categorical" if name in cat else "numerical", col)
            for name, col in zip(names, values.unbind(1), strict=True)
        )
        return cls(names, data, pd.RangeIndex(len(values)), _encoded=values)

    @classmethod
    def from_columns(cls, columns, *, categorical_columns=(), missing_masks=None, vocabularies=None):
        """Wrap named 1D tensors without promoting their dtypes or decoding rows.

        True in a missing mask marks a null. A vocabulary maps integer codes to
        labels, with -1 reserved for missing values. Other categorical columns
        store their original numeric values until support rows are selected.
        """
        if not columns:
            raise ValueError("Expected at least one column")
        masks, vocab = missing_masks or {}, vocabularies or {}
        categories = set(categorical_columns) | vocab.keys()
        if (categories | masks.keys()) - columns.keys():
            raise ValueError("Unknown column in metadata")
        data = []
        valid_codes = []
        for name, values in columns.items():
            if not isinstance(values, torch.Tensor) or values.ndim != 1 or values.is_complex():
                raise TypeError("Each column must be a real 1D tensor")
            if data and (values.device != data[0].values.device or len(values) != len(data[0].values)):
                raise ValueError("Columns require equal lengths on one device")
            mask = masks.get(name)
            if mask is not None and (
                not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool
                or mask.device != values.device or mask.shape != values.shape
            ):
                raise ValueError("Expected a matching boolean missing mask on the column device")
            if name in vocab:
                levels = pd.Index(vocab[name])
                if not levels.is_unique or levels.hasnans or values.dtype not in (torch.int32, torch.int64):
                    raise ValueError("Use unique non-null labels and int32 or int64 category codes")
                codes = values.long()
                if mask is not None:
                    codes = codes.masked_fill(mask, -1)
                valid_codes.append(((codes >= -1) & (codes < len(levels))).all())
                data.append(_Column("categorical", codes, pd.CategoricalDtype(levels), levels))
            else:
                kind = "categorical" if name in categories or values.dtype == torch.bool else "numerical"
                if mask is not None and values.is_floating_point():
                    mask = mask | values.isnan()
                data.append(_Column(kind, values, missing=mask))
        if valid_codes and not torch.stack(valid_codes).all():
            raise ValueError("Category code outside its vocabulary")
        return cls(tuple(columns), tuple(data), pd.RangeIndex(len(data[0].values)))

    @classmethod
    def from_pandas(cls, frame, *, types=None, support_rows=None, device="cpu"):
        """Encode mixed columns. Give support_rows for a joint support/query table."""
        if not frame.columns.is_unique or not len(frame.columns):
            raise ValueError("Table columns must be nonempty and unique")
        n = len(frame) if support_rows is None else support_rows
        if not 0 <= n <= len(frame):
            raise ValueError("Invalid support_rows")
        types = types or {}
        if types.keys() - set(frame.columns):
            raise ValueError("Unknown column type override")
        data = []
        for name, series in frame.items():
            kind = types.get(name, _kind(series))
            if kind not in _TYPES:
                raise ValueError(f"Unknown semantic type {kind!r}")
            vocab = missing = object_nulls = None
            dtype = series.dtype
            if kind == "numerical":
                if not pd.api.types.is_numeric_dtype(dtype):
                    raise ValueError(f"Expected a numerical dtype for {name!r}")
                # Plain NumPy floats keep NaN inline and plain integers cannot
                # contain nulls. Only nullable integers need a separate mask.
                storage = getattr(dtype, "numpy_dtype", dtype)
                if isinstance(dtype, np.dtype):
                    array = series.to_numpy(dtype=storage, copy=True)
                elif pd.api.types.is_integer_dtype(dtype):
                    mask = series.isna().to_numpy()
                    if mask.any():
                        missing = torch.tensor(mask, device=device)
                    array = series.to_numpy(dtype=storage, copy=True, na_value=0)
                else:
                    array = series.to_numpy(dtype=storage, copy=True, na_value=np.nan)
            elif kind == "datetime":
                dates = pd.to_datetime(series)
                dtype, array = dates.dtype, dates.array.asi8.copy()
            else:
                vocab = pd.Index(pd.unique(series.iloc[:n].dropna().astype(object)))
                array = vocab.get_indexer(series)
                object_nulls = _object_nulls(series, array)
            data.append(
                _Column(
                    kind, torch.as_tensor(array, device=device), dtype, vocab, missing, object_nulls
                )
            )
        table = cls(tuple(frame.columns), tuple(data), frame.index.copy(), support_rows)
        declared = [name for name, kind in types.items() if kind == "categorical"]
        return table.with_categorical_columns(declared) if declared else table

    def __len__(self):
        return len(self.index)

    @property
    def shape(self):
        return len(self), len(self.columns)

    @property
    def requires_grad(self):
        return any(col.values.requires_grad for col in self._data)

    @property
    def is_complex(self):
        return any(col.values.is_complex() for col in self._data)

    def rename_columns(self, names):
        """Replace the column labels without copying data or changing column order."""
        names = tuple(names)
        if len(set(names)) != len(names) or len(names) != self.shape[1]:
            raise ValueError("Expected a unique name per input column")
        return self if names == self.columns else replace(self, columns=names)

    def with_categorical_columns(self, names):
        """Treat additional columns as categories while sharing the original data."""
        names = set(names)
        if names - set(self.columns):
            raise ValueError("Unknown categorical column")
        def promote(col):
            if col.kind == "numerical":
                return replace(col, kind="categorical")
            if col.implicit_boolean:
                return replace(col, dtype=pd.CategoricalDtype(col.vocabulary.sort_values()))
            return col

        data = tuple(
            promote(col) if name in names else col
            for name, col in zip(self.columns, self._data, strict=True)
        )
        return replace(self, _data=data)

    @property
    def category_columns(self):
        """Categories for profiles that promote strings but leave booleans unreported."""
        return tuple(
            name for name, column in zip(self.columns, self._data, strict=True)
            if column.kind == "categorical" and not column.implicit_boolean
        )

    def with_numeric_booleans(self):
        """Decode implicit Boolean columns as 0/1, retaining nulls and declared categories."""
        if not any(col.implicit_boolean for col in self._data):
            return self
        data = []
        for col in self._data:
            if col.implicit_boolean:
                levels = torch.as_tensor(
                    [*col.vocabulary, float("nan")], device=self.device, dtype=torch.float32
                )
                col = _Column("numerical", levels[col.values])
            data.append(col)
        return replace(self, _data=tuple(data), _encoded=None)

    @property
    def has_category_vocabulary(self):
        """Whether any column stores local dictionary IDs that must be aligned across tables."""
        return any(col.vocabulary is not None for col in self._data)

    @property
    def supports_numeric_encoding(self):
        """Columns suitable for direct numeric and vocabulary encoding."""
        return all(
            col.kind in ("numerical", "categorical")
            and col.values.dtype != torch.uint64
            for col in self._data
        )

    @cached_property
    def _by_name(self):
        # Wide-table encoders read one column at a time. A sliced or renamed
        # table gets its own mapping because dataclasses.replace omits this cache.
        return dict(zip(self.columns, self._data, strict=True))

    @classmethod
    def concat_rows(cls, tables):
        """Join support chunks on their device, preserving row indices and local category labels.

        Chunks must use the same column order, storage types and device. Combine
        labeled rows before splitting off queries or fitting a support vocabulary.
        """
        tables = tuple(tables)
        if not tables or not all(isinstance(t, cls) for t in tables):
            raise TypeError("Expected a non-empty sequence of TabTensor instances")
        first = tables[0]
        if any(t.columns != first.columns or t.device != first.device for t in tables[1:]):
            raise ValueError("Row chunks require matching columns and device")
        if any(t.support_rows not in (None, len(t)) for t in tables):
            raise ValueError("Concatenate support rows before adding queries")
        if len(tables) == 1:
            return first
        index = first.index.append([t.index for t in tables[1:]])
        support = len(index) if any(t.support_rows is not None for t in tables) else None
        if all(t._encoded is not None for t in tables):
            types = first.types
            if any(
                t._encoded.dtype != first._encoded.dtype or t.types != types for t in tables[1:]
            ):
                raise ValueError("Row chunks require matching dtypes and column types")
            joined = cls.from_tensor(
                torch.cat([t._encoded for t in tables]),
                columns=first.columns,
                categorical_columns=first.category_columns,
            )
            return replace(joined, index=index, support_rows=support)
        data = tuple(_concat_column(tables, name) for name in first.columns)
        return cls(first.columns, data, index, support)

    @classmethod
    def concat_columns(cls, tables):
        """Join disjoint column blocks for the same rows without copying tensor data."""
        first, *rest = tables
        columns = dict(first._by_name)
        for table in rest:
            if (not first.index.equals(table.index) or first.device != table.device
                    or first.support_rows != table.support_rows):
                raise ValueError("Column blocks need matching rows, support boundary and device")
            if columns.keys() & table._by_name.keys():
                raise ValueError("Column blocks must have unique names")
            columns.update(table._by_name)
        return replace(first, columns=tuple(columns), _data=tuple(columns.values()), _encoded=None)

    def select_columns(self, names):
        """Reorder or select columns without copying their storage."""
        names = tuple(names)
        if names == self.columns:
            return self
        if not names or len(set(names)) != len(names) or set(names) - set(self.columns):
            raise ValueError("Expected distinct existing columns")
        return replace(
            self, columns=names, _data=tuple(self._by_name[k] for k in names),
            _encoded=self._column_view(names),
        )

    def _column_view(self, names):
        """Keep consecutive columns as a matrix view, including strided inputs."""
        if self._encoded is not None and names:
            start = self.columns.index(names[0])
            if self.columns[start : start + len(names)] == names:
                return self._encoded[:, start : start + len(names)]
        return None

    def recent_rows(self, name, size):
        """Sort numeric or datetime rows on device and return the most recent positions."""
        if type(size) is not int or size < 1:
            raise ValueError("Expected a positive number of recent rows")
        col = self._by_name[name]
        if col.kind in ("numerical", "datetime") and col.values.dtype not in (
            torch.uint16,
            torch.uint32,
            torch.uint64,
        ):
            if col.null_mask().any():
                raise ValueError("Time column contains missing values")
            return col.values.argsort(stable=True)[-size:].cpu().numpy()
        # Label ordering differs from the order of the local dictionary codes.
        times = self.series(name)
        if times.isna().any():
            raise ValueError("Time column contains missing values")
        return np.argsort(times.to_numpy(), kind="stable")[-size:]

    def __getitem__(self, rows):
        """Select rows by position while retaining the fitted category vocabulary."""
        if isinstance(rows, torch.Tensor):
            if rows.ndim != 1 or rows.dtype not in (torch.int32, torch.int64, torch.bool):
                raise TypeError("Expected a 1D integer index or boolean row mask")
            # Only row positions cross to the host for the pandas index and object nulls.
            host_rows = rows.detach().cpu().numpy()
            rows = rows.to(self.device)
        elif isinstance(rows, (slice, list, np.ndarray)):
            host_rows = rows
        else:
            raise TypeError("Use a row slice or an array of row positions")
        index = self.index[host_rows]
        support = self.support_rows
        if isinstance(rows, slice) and rows.step is not None and rows.step < 0:
            rows = np.arange(len(self))[rows]
        if support is not None and isinstance(rows, slice):
            start, stop, stride = rows.indices(len(self))
            support = len(range(start, min(stop, support), stride))
        elif support is not None:
            positions = np.arange(len(self))[host_rows]
            support = int(np.count_nonzero(positions < support))
            if np.any(positions[:support] >= self.support_rows):
                raise ValueError("Support rows must precede query rows")
        if isinstance(rows, np.ndarray) and self.device.type != "cpu":
            # Transfer the index once for all columns and their null masks.
            rows = torch.as_tensor(np.ascontiguousarray(rows), device=self.device)
        if self._encoded is not None:
            return replace(
                type(self).from_tensor(
                    self._encoded[rows],
                    columns=self.columns,
                    categorical_columns=[
                        name
                        for name, kind in self.types.items()
                        if kind == "categorical"
                    ],
                ),
                index=index,
                support_rows=support,
            )
        columns = tuple(
            replace(
                col,
                values=col.values[rows],
                missing=None if col.missing is None else col.missing[rows],
                object_nulls=None if col.object_nulls is None else col.object_nulls[host_rows],
            )
            for col in self._data
        )
        return replace(self, _data=columns, index=index, support_rows=support)

    @property
    def is_numerical(self):
        return all(col.kind == "numerical" for col in self._data)

    def missing_mask(self):
        """Return [rows, columns] null indicators on the table device."""
        if self._encoded is not None:
            return self._encoded.isnan()
        return torch.stack([col.null_mask() for col in self._data], dim=1)

    def all_missing_columns(self):
        """Compute the per-column missing mask without decoding categorical labels."""
        if self._encoded is not None:
            return self._encoded.isnan().all(dim=0).cpu().numpy()
        return torch.stack([col.null_mask().all() for col in self._data]).cpu().numpy()

    def finite_or_missing(self):
        """Replace infinite numerical values by NaN without changing the caller's table."""

        if self._encoded is not None and self.is_numerical:
            x = self._encoded
            if not x.is_floating_point():
                return self
            values = x.masked_fill(x.isinf(), torch.nan)
            data = tuple(replace(col, values=v) for col, v in zip(self._data, values.unbind(1)))
            return replace(self, _encoded=values, _data=data)

        def clean(column):
            values = column.values
            if column.kind != "numerical" or not values.is_floating_point():
                return column
            return replace(column, values=values.masked_fill(values.isinf(), torch.nan))

        return replace(self, _data=tuple(map(clean, self._data)), _encoded=None)

    def host_array(self, names=None):
        """Read a block for CPU encoders, retaining labels, missing values and numeric precision.

        Pure numeric blocks use the dense tensor path. A mixed block uses object
        storage only when the receiving algorithm needs the original labels.
        """
        if names is not None:
            names = tuple(names)
            if not names:
                return np.empty((len(self), 0))
        table = self if names is None else self.select_columns(names)
        if table.is_numerical:
            return table.numeric_array()
        table._record_conversion("numpy")
        out = np.empty(table.shape, dtype=object)
        done = set()
        for positions, block in table.numeric_blocks():
            out[:, positions] = block._numeric_array()
            done.update(positions)
        for i, col in enumerate(table._data):
            if i not in done:
                out[:, i] = col.series(table.index).to_numpy(dtype=object, na_value=np.nan)
        return out

    def map_categories(self, names, transform):
        """Rename discrete labels, preserving row order, missing codes and the other columns."""
        names = set(names)
        if not names.issubset(self.columns):
            raise ValueError("Unknown categorical column")
        data = []
        for name, column in zip(self.columns, self._data, strict=True):
            if name not in names:
                data.append(column)
                continue
            if column.kind != "categorical":
                raise ValueError(f"Expected a categorical column for {name!r}")
            column = column.dictionary()
            labels = column.vocabulary.map(transform)
            dtype = (
                pd.CategoricalDtype(
                    column.dtype.categories.map(transform), ordered=column.dtype.ordered
                )
                if isinstance(column.dtype, pd.CategoricalDtype)
                else pd.CategoricalDtype(labels)
            )
            data.append(_Column("categorical", column.values, dtype, labels))
        return replace(self, _data=tuple(data), _encoded=None)

    def with_numeric_columns(self, values):
        """Replace or append named numeric columns without rebuilding unaffected columns."""
        columns = self._by_name.copy()
        for name, value in values.items():
            if isinstance(value, np.ndarray) and (
                not value.flags.writeable or any(stride < 0 for stride in value.strides)
            ):
                value = value.copy()
            tensor = torch.as_tensor(value, device=self.device)
            if tensor.shape != (len(self),) or tensor.is_complex():
                raise ValueError("Expected one real value per table row")
            columns[name] = _Column("numerical", tensor)
        return replace(self, columns=tuple(columns), _data=tuple(columns.values()), _encoded=None)

    def with_category_codes(self, vocabularies):
        """Apply support vocabulary codes without copying the other columns."""
        data = tuple(
            _Column("numerical", self.category_codes(name, vocabularies[name]))
            if name in vocabularies else col
            for name, col in zip(self.columns, self._data, strict=True)
        )
        return replace(self, _data=data, _encoded=None)

    def numeric_array(self):
        """Materialize one host matrix for NumPy processors, preserving precision."""
        if not self.is_numerical:
            raise ValueError("A numeric array requires numerical columns")
        self._record_conversion("numpy")
        return self._numeric_array()

    def _numeric_array(self):
        dtype = self._data[0].values.dtype
        for col in self._data:
            if col.missing is not None or col.values.dtype != dtype:
                dtype = torch.float64
                break
        if dtype == torch.bfloat16:
            dtype = torch.float32
        return self.numeric_values(self.columns, dtype=dtype).detach().cpu().numpy()

    def numeric_blocks(self, positions=None):
        """Yield (positions, table) for homogeneous, unmasked numerical columns.

        Keep integer IDs in their original dtype until the consumer has chosen
        an encoding. Columns with separate null masks need explicit handling.
        Each block shares storage and bounds a subsequent dense conversion.
        """
        dtypes = [
            col.values.dtype if col.kind == "numerical" and col.missing is None else None
            for col in self._data
        ]
        for block in numeric_block_indices(dtypes, len(self), positions):
            yield block, self.select_columns(self.columns[i] for i in block)

    def numeric_values(self, names, *, dtype=torch.float32, offsets=None):
        """Read numeric columns, retaining nulls and avoiding a host round trip."""
        names = tuple(names)
        if _conversions.get() is not None:
            for source in {self._by_name[name].values.dtype for name in names} - {dtype}:
                self._record_conversion(f"{source}->{dtype}")
        if self._encoded is not None and not offsets and names:
            if names == self.columns and self.is_numerical:
                return self._encoded.to(dtype=dtype)
            for name in names:
                if self._by_name[name].kind != "numerical":
                    raise ValueError(f"Expected a numerical column for {name!r}")
            block = self._column_view(names)
            if block is not None:
                return block.to(dtype=dtype)
            from .preprocessing.column_ops import gather_columns

            positions = {name: i for i, name in enumerate(self.columns)}
            return gather_columns(self._encoded, [positions[name] for name in names], dtype)
        parts = []
        for name in names:
            col = self._by_name[name]
            if col.kind != "numerical":
                raise ValueError(f"Expected a numerical column for {name!r}")
            raw = col.values
            if offsets and name in offsets:
                origin = offsets[name]
                if not raw.is_floating_point() and isinstance(origin, int):
                    # Difference the halves before casting IDs wider than 53 bits.
                    bits = raw.long()
                    high = bits >> 32
                    if raw.dtype == torch.uint64:
                        high = high & 0xFFFFFFFF
                    raw = (high.double() - (origin >> 32)) * 2**32 + (
                        (bits & 0xFFFFFFFF).double() - (origin & 0xFFFFFFFF)
                    )
                else:
                    raw = raw.double() - origin
            values = raw.to(dtype=dtype)
            if col.missing is not None:
                values = values.masked_fill(col.missing, torch.nan)
            parts.append(values)
        if not parts:
            return torch.empty((len(self), 0), dtype=dtype, device=self.device)
        return torch.stack(parts, dim=1)

    def varying_columns(self):
        """Return nonconstant columns, counting a missing value as a distinct value."""
        if len(self) < 2:
            return ()
        if self._encoded is not None:
            x = self._encoded
            different = x != x[:1]
            if x.is_floating_point():
                different &= ~(x.isnan() & x[:1].isnan())
            keep = different.any(dim=0).tolist()
            return tuple(name for name, valid in zip(self.columns, keep, strict=True) if valid)
        flags = []
        for col in self._data:
            x = col.values
            different = x != x[0]
            if x.is_floating_point():
                different &= ~(x.isnan() & x[0].isnan())
            if col.missing is not None:
                mask = col.missing
                different = (mask != mask[0]) | (~mask & different)
            flag = different.any()
            if col.object_nulls is not None and np.any(col.object_nulls != col.object_nulls[0]):
                flag = flag | True
            flags.append(flag)
        keep = torch.stack(flags).tolist()
        return tuple(name for name, valid in zip(self.columns, keep, strict=True) if valid)

    def numeric_null_columns(self, names):
        """Find columns needing imputation with one device synchronization."""
        names = tuple(names)
        if not names:
            return ()
        if self._encoded is not None and self.is_numerical and names == self.columns:
            missing = self._encoded.isnan().any(dim=0).tolist()
            return tuple(name for name, flag in zip(names, missing, strict=True) if flag)
        flags = []
        for name in names:
            col = self._by_name[name]
            if col.kind != "numerical":
                raise ValueError(f"Expected a numerical column for {name!r}")
            flags.append(col.null_mask().any())
        return tuple(
            name for name, flag in zip(names, torch.stack(flags).tolist(), strict=True) if flag
        )

    def remove_unused_categories(self, *, preserve_ordered=False):
        """Rebuild a sliced support table's vocabularies without decoding whole columns."""
        if self._encoded is not None:
            return self
        data = []
        for name, col in zip(self.columns, self._data, strict=True):
            if col.vocabulary is not None:
                levels = self.category_levels(name, observed=True)
                dtype = col.dtype
                if isinstance(dtype, pd.CategoricalDtype) and not (preserve_ordered and dtype.ordered):
                    levels = dtype.categories[dtype.categories.isin(levels)]
                    dtype = pd.CategoricalDtype(levels, ordered=dtype.ordered)
                col = replace(
                    col, dtype=dtype, vocabulary=levels, values=self.category_codes(name, levels)
                )
            data.append(col)
        return replace(self, _data=tuple(data))

    def category_levels(self, name, *, observed=False):
        """Declared category order, or first occurrence on the current support rows."""
        col = self._by_name[name]
        if not observed and isinstance(col.dtype, pd.CategoricalDtype):
            return col.dtype.categories
        if col.vocabulary is None:
            col = col.dictionary()
            if not observed:
                return col.vocabulary
        if not observed:
            # A sliced object column can retain labels absent from the support rows.
            return self.category_counts(name)[0]
        # A row slice can omit, repeat or reorder categories. Only copy the compact
        # index to the host, never the full column of labels.
        first = col.first_positions(len(self)).cpu().numpy()
        used = np.flatnonzero(first < len(self))
        return col.vocabulary.take(used[first[used].argsort()])

    def category_histogram(self, name):
        """Use sorted, on-device levels for numerical categories without a dictionary."""
        col = self._by_name[name]
        if (
            col.vocabulary is None and col.kind != "datetime"
            and col.values.dtype not in (torch.uint16, torch.uint32, torch.uint64)
        ):
            values = col.values.detach()[~col.null_mask()]
            return torch.unique(values, sorted=True, return_counts=True)
        return self.category_counts(name)

    def category_counts(self, name, *, first_seen=False):
        """Count observed labels, preserving declared order even in first-seen mode."""
        col = self._by_name[name]
        if col.vocabulary is None:
            col = col.dictionary()
            counts = torch.bincount(col.values + 1, minlength=len(col.vocabulary) + 1)[1:]
            return col.vocabulary, counts.cpu().numpy()
        # Keep only the vocabulary and its counts on the host, including after a row slice.
        counts = torch.bincount(col.values + 1, minlength=len(col.vocabulary) + 1)[1:].cpu().numpy()
        if first_seen and not isinstance(col.dtype, pd.CategoricalDtype):
            levels = self.category_levels(name, observed=True)
        else:
            labels = pd.Series(col.vocabulary, dtype=col.dtype).astype("category")
            levels = labels[counts > 0].cat.remove_unused_categories().cat.categories
        return levels, counts[col.vocabulary.get_indexer(levels)]

    def category_codes(self, name, vocabulary, *, label_transform=None):
        """Align local category IDs with the context vocabulary. Unknowns map to -1."""
        col = self._by_name[name]
        if col.vocabulary is not None and col.vocabulary is vocabulary and label_transform is None:
            return col.values
        if col.vocabulary is None and col.kind != "datetime" and label_transform is None:
            codes = _numeric_category_codes(col, vocabulary)
            if codes is not None:
                return codes
        vocabulary = vocabulary_index(vocabulary)
        col = col.dictionary()
        labels = col.vocabulary if label_transform is None else col.vocabulary.map(label_transform)
        # Only the (typically small) dictionary is mapped on the host.
        mapping = np.append(vocabulary.get_indexer(labels), -1)
        return torch.as_tensor(mapping, device=self.device)[col.values]

    def category_matrix(self, vocabularies, *, label_transform=None):
        """Encode columns in mapping order using pandas indices or sorted tensor levels."""
        if not vocabularies:
            return torch.empty((len(self), 0), device=self.device, dtype=torch.long)
        return torch.stack([
            self.category_codes(name, levels, label_transform=label_transform)
            for name, levels in vocabularies.items()
        ], dim=1)

    def episode_codes(self, name, query):
        """Encode support then query using first-observed support IDs and -1 for unknowns."""
        left, right = self._by_name[name], query._by_name[name]
        if left.vocabulary is not None and right.vocabulary is not None:
            # Align only the small dictionaries on the host. Derive observed
            # support ranks and filter query-only codes entirely on the device.
            codes = right.values
            if left.vocabulary is not right.vocabulary:
                codes = query.category_codes(name, left.vocabulary)
            codes = torch.cat((left.values, codes.to(self.device)))
            return replace(left, values=codes).support_codes(len(self))
        dtype = _category_dtype(left.values.dtype, right.values.dtype)
        if (
            left.vocabulary is None and right.vocabulary is None and dtype is not None
            and left.kind != "datetime" and right.kind != "datetime"
        ):
            train = left.values.detach().to(dtype)
            test = right.values.detach().to(self.device, dtype=dtype)
            valid = ~left.null_mask()
            levels, inverse = torch.unique(train[valid], sorted=True, return_inverse=True)
            codes = train.new_full((len(self) + len(query),), -1, dtype=torch.long)
            if not len(levels):
                return codes
            first = inverse.new_full((len(levels),), len(self))
            first.scatter_reduce_(
                0, inverse, torch.arange(len(inverse), device=self.device), reduce="amin"
            )
            ranks = torch.empty_like(first)
            ranks[first.argsort()] = torch.arange(len(levels), device=self.device)
            codes[: len(self)][valid] = ranks[inverse]
            idx = torch.searchsorted(levels, test.contiguous()).clamp_max_(len(levels) - 1)
            known = (levels[idx] == test) & ~right.null_mask().to(self.device)
            codes[len(self) :] = torch.where(known, ranks[idx], -1)
            return codes
        vocab = self.category_levels(name, observed=True)
        return torch.cat((
            self.category_codes(name, vocab), query.category_codes(name, vocab).to(self.device)
        ))

    def series(self, name):
        """Decode one column for a vocabulary or a pandas-only processor."""
        self._record_conversion("series")
        return self._by_name[name].series(self.index)

    @property
    def types(self):
        return {k: col.kind for k, col in zip(self.columns, self._data, strict=True)}

    @property
    def device(self):
        return self._data[0].values.device

    def copy(self):
        """Isolate values, masks and row labels before invoking an external table processor."""
        encoded = None if self._encoded is None else self._encoded.clone()
        data = tuple(
            replace(
                col,
                values=col.values.clone() if encoded is None else encoded[:, i],
                missing=None if col.missing is None else col.missing.clone(),
                object_nulls=None if col.object_nulls is None else col.object_nulls.copy(),
            )
            for i, col in enumerate(self._data)
        )
        return replace(self, _data=data, _encoded=encoded, index=self.index.copy(deep=True))

    def _record_conversion(self, destination):
        counts = _conversions.get()
        if counts is not None:
            counts[f"{self.device}->{destination}"] += 1

    def to(self, device, *, non_blocking=False):
        if self._encoded is not None:
            encoded = self._encoded.to(device, non_blocking=non_blocking)
            data = tuple(
                replace(col, values=values)
                for col, values in zip(self._data, encoded.unbind(1), strict=True)
            )
            result = replace(self, _encoded=encoded, _data=data)
        else:
            data = tuple(col.to(device, non_blocking=non_blocking) for col in self._data)
            result = replace(self, _data=data)
        if result.device != self.device:
            self._record_conversion(result.device)
        return result

    def to_pandas(self):
        self._record_conversion("pandas")
        if self._encoded is not None and all(c.kind == "numerical" for c in self._data):
            values = self._encoded.detach().cpu()
            if values.dtype == torch.bfloat16:
                values = values.float()
            return pd.DataFrame(values.numpy(), index=self.index, columns=self.columns)
        return pd.DataFrame(
            {
                k: col.series(self.index)
                for k, col in zip(self.columns, self._data, strict=True)
            }
        )

    @classmethod
    def stack(cls, tables, *, dtype=torch.float32, support_rows=None):
        """Encode independent, equal-shaped tables as [batch, rows, columns] and masks.

        Vocabularies and categorical masks are local to each table. For ragged
        inputs use TabBatch.from_tasks to group compatible shapes first.
        """
        tables = tuple(tables)
        if not tables or not all(isinstance(table, cls) for table in tables):
            raise TypeError("Expected a non-empty sequence of TabTensor instances")
        first = tables[0]
        if any(t.shape != first.shape or t.device != first.device for t in tables):
            raise ValueError("Batched tables require equal shapes on one device")
        batches = [t.dense(dtype=dtype, support_rows=support_rows) for t in tables]
        if len(batches) == 1:
            values, mask = batches[0]
            return values.unsqueeze(0), mask.unsqueeze(0)
        values, masks = zip(*batches, strict=True)
        return torch.stack(values), torch.stack(masks)

    def dense(self, *, dtype=torch.float32, support_rows=None):
        """Return encoded rows and their categorical mask on the current device."""
        if any(col.kind not in ("numerical", "categorical") for col in self._data):
            raise ValueError(
                "Encode datetime, text and id columns before a dense forward"
            )
        if support_rows is not None:
            if not 0 < support_rows <= len(self):
                raise ValueError("Invalid support_rows")
            if self.support_rows is not None and support_rows != self.support_rows:
                raise ValueError(
                    "support_rows disagrees with the fitted table vocabulary"
                )
        mask = torch.tensor(
            [col.kind == "categorical" for col in self._data], device=self.device
        )
        if self._encoded is not None:
            return self._encoded.to(dtype=dtype), mask
        parts = []
        for col in self._data:
            values = col.values
            if (
                col.vocabulary is not None
                and self.support_rows is None
                and support_rows is not None
            ):
                values = col.support_codes(support_rows)
            values = values.to(dtype=dtype)
            if col.missing is not None:
                values = values.masked_fill(col.missing, torch.nan)
            parts.append(values)
        return torch.stack(parts, dim=1), mask

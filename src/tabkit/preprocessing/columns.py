# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Context-fitted numeric columns, category codes and frequency features."""

import numpy as np
import pandas as pd
import torch
from torch import nn

from ..tab_tensor import TabTensor, numeric_block_indices, vocabulary_index


def fit_categories(frame, columns=None):
    """Retain declared category order, including unused levels, from the support table."""
    if isinstance(frame, TabTensor):
        names = frame.category_columns if columns is None else columns
        return {name: frame.category_levels(name) for name in names}
    if columns is not None:
        return {name: frame[name].astype("category").cat.categories for name in columns}
    return {
        col: dtype.categories for col, dtype in frame.dtypes.items()
        if isinstance(dtype, pd.CategoricalDtype)
    }


def category_counts(frame, name, *, first_seen=False):
    """Observed support labels and their aligned, non-null counts."""
    if isinstance(frame, TabTensor):
        return frame.category_counts(name, first_seen=first_seen)
    values = frame[name]
    if first_seen and not isinstance(values.dtype, pd.CategoricalDtype):
        levels = pd.Index(values.dropna().unique())
        counts = values.value_counts(sort=False)
        return levels, counts.reindex(levels, fill_value=0).to_numpy()
    values = values.astype("category").cat.remove_unused_categories()
    return values.cat.categories, values.value_counts(sort=False).to_numpy()


def encode_category_codes(frame, vocabularies):
    """Apply support-table codes to discrete columns. Unseen and missing values get -1."""
    if not vocabularies:
        return frame
    if isinstance(frame, TabTensor):
        return frame.with_category_codes(vocabularies)
    frame = frame.copy(deep=False)
    for col, categories in vocabularies.items():
        frame[col] = pd.Categorical(frame[col], categories=categories).codes
    return frame


def column_series(frame, name):
    return frame.series(name) if isinstance(frame, TabTensor) else frame[name]


def host_numeric_blocks(frame, positions=None):
    """Read plain numeric columns for host recipes, without decoding discrete labels.

    Yield original positions and a block that may share input storage. Callers
    must leave it unchanged and handle other columns with their fitted rules.
    """
    if isinstance(frame, TabTensor):
        for indices, block in frame.numeric_blocks(positions):
            yield indices, block.numeric_array()
    elif isinstance(frame, pd.DataFrame):
        dtypes = [
            dtype if isinstance(dtype, np.dtype) and dtype.kind in "biuf" else None
            for dtype in frame.dtypes
        ]
        for indices in numeric_block_indices(dtypes, len(frame), positions):
            # A slice lets pandas share the source block for adjacent columns.
            start = indices[0]
            stop = start + len(indices)
            key = slice(start, stop) if indices == list(range(start, stop)) else indices
            yield indices, frame.iloc[:, key].to_numpy(dtype=dtypes[start])
    elif isinstance(frame, np.ndarray) and frame.dtype.kind in "biuf":
        if positions is None:
            yield range(frame.shape[1]), frame
        else:
            yield positions, frame[:, positions]


def encoded_feature_matrix(frame, categorical, encode_column, *, order="C"):
    """Batch numeric reads and let the fitted recipe encode discrete columns.

    Return a private float32 host matrix in the original column order. An
    imputer or another mutating consumer must never alias the caller's table.
    """
    discrete = set(categorical)
    names = [col for col in frame.columns if col not in discrete]
    out = np.empty(frame.shape, dtype=np.float32, order=order)
    if names:
        numeric = (
            frame.numeric_values(names).detach().cpu().numpy()
            if isinstance(frame, TabTensor)
            else frame.loc[:, names].to_numpy(dtype=np.float32, na_value=np.nan)
        )
        if not discrete:
            out[:] = numeric
        else:
            out[
                :, [i for i, col in enumerate(frame.columns) if col not in discrete]
            ] = numeric
    for i, col in enumerate(frame.columns):
        if col in discrete:
            out[:, i] = encode_column(frame, col)
    return out


def categorical_columns(frame, *, include_constant=False, dropna=False):
    """Count missing values as one distinct value unless the recipe excludes them."""
    lower = 0 if include_constant else 1
    if isinstance(frame, TabTensor):
        # Sorted NaNs share the final bin. Some recipes exclude that bin.
        kinds = frame.types
        categorical = {k for k, kind in kinds.items() if kind != "numerical"}
        if len(frame) >= 151:
            names = [c for c in frame.columns if c not in categorical]
            # Bound workspace on wide tables and transfer a single mask per block.
            width = max(1, (1 << 20) // len(frame))
            for start in range(0, len(names), width):
                block = names[start : start + width]
                values = frame.numeric_values(block, dtype=torch.float64)
                ordered = values.sort(dim=0).values
                left, right = ordered[:-1], ordered[1:]
                changes = (left != right) & ~(left.isnan() & right.isnan())
                count = changes.sum(dim=0) + 1
                if dropna:
                    count -= ordered[-1].isnan().long()
                chosen = ((count > lower) & (count <= 3)).tolist()
                categorical.update(
                    name for name, use in zip(block, chosen, strict=True) if use
                )
        return tuple(c for c in frame.columns if c in categorical)
    return tuple(
        col
        for col, series in frame.items()
        if not pd.api.types.is_numeric_dtype(series)
        or pd.api.types.is_bool_dtype(series)
        or (len(series) >= 151 and lower < series.nunique(dropna=dropna) <= 3)
    )


def varying_columns(x):
    if len(x) == 1:
        return torch.arange(x.size(1), device=x.device)
    return ((x != x[:1]).any(0) & ~x.isnan().all(0)).nonzero().flatten()


def ordinal_values(
    frame, numeric, vocabularies, *, fill=None, numeric_first=False, missing=-1, dtype=torch.float64
):
    """Encode a mixed query with the support's column order, vocabulary and null policy."""
    values = frame.numeric_values(numeric, dtype=dtype)
    if fill is not None:
        values = torch.where(values.isnan(), torch.as_tensor(fill, device=values.device), values)
    if not vocabularies:
        return values
    codes = frame.category_matrix(vocabularies).to(values)
    if missing != -1:
        codes = codes.masked_fill(codes < 0, missing)
    return torch.cat((values, codes) if numeric_first else (codes, values), dim=1)


def ordinal_matrix(frame, vocabularies, *, dtype, offsets=None, label_transform=None, missing=torch.nan):
    """Keep source column order and use the fitted recipe's missing category code."""
    numeric = [name for name in frame.columns if name not in vocabularies]
    values = frame.numeric_values(numeric, dtype=dtype, offsets=offsets)
    if not vocabularies:
        return values
    columns = dict(zip(numeric, values.unbind(1), strict=True))
    codes = frame.category_matrix(vocabularies, label_transform=label_transform)
    encoded = codes.to(dtype=dtype)
    if missing != -1:
        encoded.masked_fill_(codes < 0, missing)
    columns.update(zip(vocabularies, encoded.unbind(1), strict=True))
    return torch.stack([columns[name] for name in frame.columns], dim=1)


def ordinal_array(frame, vocabularies, *, offsets=None, missing=torch.nan, order="C"):
    """Transfer one encoded matrix to host processors that may mutate their input."""
    matrix = ordinal_matrix(frame, vocabularies, dtype=torch.float32, offsets=offsets, missing=missing)
    array = matrix.detach().cpu().numpy()
    # With categorical columns ordinal_matrix already allocated private storage.
    if vocabularies and order == "C":
        return array
    return array.copy(order=order)


class TensorOrdinalEncoder:
    """Sorted support labels followed by numbers, with the fitted recipe's null policy."""

    def __init__(self, frame, schema, *, preserve_missing=False):
        self.schema = schema
        # Explicit declarations can promote numerical columns. Retain the table's
        # own discrete columns too, including nullable booleans.
        categories = set(schema.categorical)
        categories.update(name for name, kind in frame.types.items() if kind == "categorical")
        self.numeric = tuple(c for c in schema.columns if c not in categories)
        self.vocabs = {}
        for c in schema.columns:
            if c in categories:
                levels, _ = frame.category_histogram(c)
                self.vocabs[c] = levels if torch.is_tensor(levels) else levels.sort_values()
        self.categorical_mask_ = np.arange(len(schema.columns)) < len(self.vocabs)
        self.fill = None
        if not preserve_missing:
            values = frame.numeric_values(self.numeric, dtype=torch.float64)
            self.fill = torch.nanmean(values, dim=0).nan_to_num(nan=0.0)

    def transform(self, x):
        return TabTensor.from_tensor(self.query_values(x))

    def query_values(self, x):
        frame = self.schema.align(x, preserve_tensor=True)
        if not isinstance(frame, TabTensor):
            frame = TabTensor.from_pandas(frame)
        return self._values(frame)

    def query_tensor(self, x):
        return self._values(self.schema.tensor_query(x))

    def transform_tensor(self, frame):
        return TabTensor.from_tensor(self._values(frame))

    def _values(self, frame):
        return ordinal_values(
            frame, self.numeric, self.vocabs, fill=self.fill,
            missing=torch.nan if self.fill is None else -1,
        )


def query_frame(x, schema, encoder, *, tensor=False):
    """Align raw queries or reuse a fitted encoder without breaking tensor gradients."""
    if not tensor:
        return schema.align(x, preserve_tensor=True) if encoder is None else encoder.transform(x)
    if encoder is None:
        return schema.tensor_query(x)
    if not hasattr(encoder, "transform_tensor"):
        raise NotImplementedError("The fitted encoder has no tensor implementation")
    return encoder.transform_tensor(encoder.schema.tensor_query(x))


class InputColumns(nn.Module):
    """Encode against fitted vocabularies, keeping unknowns and missing codes at -1."""

    def __init__(self, schema, frame, device, *, count_min_cardinality=50):
        super().__init__()
        self.schema = schema
        self.numeric = [c for c in schema.columns if c not in schema.categorical]
        # Raw categories are aligned by label, never by independently assigned query codes.
        tensor = isinstance(frame, TabTensor)
        self._levels = {}
        self.count_indices = []
        for col in schema.columns:
            if col not in schema.categorical:
                continue
            if tensor:
                observed, frequencies = frame.category_histogram(col)
            else:
                observed = frame[col].dropna().unique()
            i = len(self._levels)
            if torch.is_tensor(observed):
                values = observed
                self.register_buffer(f"levels_{i}", values.to(device))
                self._levels[col] = f"levels_{i}"
            else:
                values = pd.Index(observed.tolist()).sort_values()
                self._levels[col] = values
            if len(values) > count_min_cardinality:
                if torch.is_tensor(values):
                    missing = len(frame) - frequencies.sum().reshape(1)
                    counts = torch.cat((missing, frequencies)).to(device)
                elif tensor:
                    # Reuse the histogram instead of materializing all support
                    # codes again. The first bin represents missing labels.
                    order = observed.get_indexer(values)
                    histogram = np.r_[len(frame) - frequencies.sum(), frequencies[order]]
                    counts = torch.as_tensor(histogram, device=device)
                else:
                    codes = torch.as_tensor(values.get_indexer(frame[col]), device=device)
                    counts = (codes + 1).bincount(minlength=len(values) + 1)
                self.register_buffer(f"counts_{i}", counts.float().log1p())
                self.count_indices.append(i)

    @property
    def vocabs(self):
        if not hasattr(self, "_levels"):
            return self.__dict__["vocabs"]
        return {
            name: getattr(self, levels) if isinstance(levels, str) else levels
            for name, levels in self._levels.items()
        }

    def forward(self, frame, device, *, numeric_dtype=torch.float32):
        if isinstance(frame, TabTensor):
            numeric = frame.numeric_values(self.numeric, dtype=numeric_dtype).to(
                device=device, dtype=torch.float64
            )
        else:
            values = frame[self.numeric].to_numpy(
                dtype=np.float64 if numeric_dtype == torch.float64 else np.float32,
                na_value=np.nan, copy=True
            )
            numeric = torch.as_tensor(values, device=device).double()
        levels = self.vocabs
        if not levels:
            return numeric, numeric[:, :0]
        if isinstance(frame, TabTensor):
            codes = frame.category_matrix(levels).to(device)
        else:
            indices = [vocabulary_index(vocab).get_indexer(frame[col]) for col, vocab in levels.items()]
            codes = torch.as_tensor(np.stack(indices, axis=1), device=device)
        if self.count_indices:
            counts = [
                getattr(self, f"counts_{i}").to(device)[codes[:, i] + 1] for i in self.count_indices
            ]
            codes = torch.cat((torch.stack(counts, dim=1), codes), dim=1)
        return numeric, codes.double()

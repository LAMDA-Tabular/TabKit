"""Numerical and categorical views for the LimiX-2 member recipes. See NOTICE."""

from __future__ import annotations

import warnings
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.preprocessing import (
    FunctionTransformer,
    LabelEncoder,
    MinMaxScaler,
    OrdinalEncoder,
)

from .transforms import DatetimePreprocessor

NA_PLACEHOLDER = "__MISSING__"

FEATURE_ENCODER_MODES = ("current", "train_test", "train_unknown_nan")


def _is_label_encode_column(series: pd.Series) -> bool:
    """Decide whether a column should be LabelEncoded before MinMaxScaler."""
    dtype = series.dtype
    if pd.api.types.is_object_dtype(dtype):
        return True
    if isinstance(dtype, pd.CategoricalDtype):
        return True
    return pd.api.types.is_string_dtype(dtype) and (
        not pd.api.types.is_numeric_dtype(dtype)
    )


def encode_categorical_features(X_train, X_test, feature_encoder_mode="current"):
    """Encode object/string/category columns according to the selected feature encoding mode."""
    if feature_encoder_mode not in FEATURE_ENCODER_MODES:
        raise ValueError(
            f"Unknown feature_encoder_mode={feature_encoder_mode!r}; expected one of {FEATURE_ENCODER_MODES}"
        )
    for col in list(X_train.columns):
        if not _is_label_encode_column(X_train[col]):
            continue
        try:
            feature_encoder = LabelEncoder()
            if feature_encoder_mode == "train_test":
                combined = pd.concat(
                    [X_train[col], X_test[col]], axis=0, ignore_index=True
                )
                feature_encoder.fit(combined)
                X_train[col] = feature_encoder.transform(X_train[col])
                X_test[col] = feature_encoder.transform(X_test[col])
            elif feature_encoder_mode == "train_unknown_nan":
                X_train[col] = feature_encoder.fit_transform(X_train[col])
                category_to_code = {
                    category: code
                    for code, category in enumerate(feature_encoder.classes_)
                }
                X_test[col] = X_test[col].map(category_to_code).astype(float)
            else:
                X_train[col] = feature_encoder.fit_transform(X_train[col])
                X_test[col] = feature_encoder.transform(X_test[col])
        except Exception:
            X_train = X_train.drop(columns=[col])
            X_test = X_test.drop(columns=[col])
    return (X_train, X_test)


class NumericInputs:
    def convert_x_dtypes(
        self, x: np.ndarray, dtypes: Literal["float32", "float64"] = "float64"
    ):
        """Convert a numpy feature table to a DataFrame and cast numeric columns to the requested float dtype."""
        NUMERIC_DTYPE_KINDS = "?bBiufm"
        OBJECT_DTYPE_KINDS = "OV"
        if x.dtype.kind in NUMERIC_DTYPE_KINDS:
            x = pd.DataFrame(x, copy=False, dtype=dtypes)
        elif x.dtype.kind in OBJECT_DTYPE_KINDS:
            x = pd.DataFrame(x, copy=True)
            x = x.convert_dtypes()
        else:
            raise ValueError(f"Unsupport string dtypes! {x.dtype}")
        integer_columns = x.select_dtypes(include=["number"]).columns
        if len(integer_columns) > 0:
            x[integer_columns] = x[integer_columns].astype(dtypes)
        return x

    def convert_category2num(
        self,
        x,
        dtype: np.floating = np.float64,
        placeholder: str = NA_PLACEHOLDER,
        train_rows: int | None = None,
    ):
        """Ordinal-encode category/string/bool columns. Missing strings are filled with a placeholder then restored to NaN."""
        ordinal_encoder = OrdinalEncoder(
            categories="auto",
            dtype=dtype,
            handle_unknown="use_encoded_value",
            unknown_value=np.nan,
            encoded_missing_value=np.nan,
        )
        col_encoder = ColumnTransformer(
            transformers=[
                (
                    "encoder",
                    ordinal_encoder,
                    make_column_selector(dtype_include=["category", "string", "bool"]),
                )
            ],
            remainder=FunctionTransformer(),
            sparse_threshold=0.0,
            verbose_feature_names_out=False,
        )
        string_cols = x.select_dtypes(include=["string", "object"]).columns
        if len(string_cols) > 0:
            x[string_cols] = x[string_cols].fillna(placeholder)
        if train_rows is None:
            n_train = len(x)
        else:
            n_train = int(train_rows)
            if n_train <= 0 or n_train > len(x):
                raise ValueError(
                    f"training row count {n_train} is outside [1, {len(x)}]"
                )
        if n_train == len(x):
            X_encoded = col_encoder.fit_transform(x)
        else:
            col_encoder.fit(x.iloc[:n_train])
            X_encoded = col_encoder.transform(x)
        string_cols_ix = [x.columns.get_loc(col) for col in string_cols]
        placeholder_mask = x[string_cols] == placeholder
        string_cols_ix_2 = list(range(len(string_cols_ix)))
        X_encoded[:, string_cols_ix_2] = np.where(
            placeholder_mask, np.nan, X_encoded[:, string_cols_ix_2]
        )
        return X_encoded

    def get_categorical_features_indices(self, x: np.ndarray):
        """When the training sample is long enough, treat columns with too few unique training values as categorical."""
        if x.shape[0] < self.min_seq_len_for_category_infer:
            return []
        categorical_idx = []
        for idx, col in enumerate(x.T):
            if len(np.unique(col)) < self.min_unique_num_for_numerical_infer:
                categorical_idx.append(idx)
        return categorical_idx

    def _encode_scale_cls_features(
        self, x_train: pd.DataFrame, x_test: pd.DataFrame
    ) -> tuple[np.ndarray, np.ndarray]:
        """Encode categorical columns with feature_encoder_mode and MinMax-scale using a scaler fit on train."""
        x_train, x_test = encode_categorical_features(
            x_train.copy(deep=True),
            x_test.copy(deep=True),
            feature_encoder_mode=getattr(self, "feature_encoder_mode", "current"),
        )
        if x_train.shape[1] == 0:
            raise ValueError("classification preprocessing removed every feature")
        train_values = np.asarray(x_train, dtype=np.float64)
        test_values = np.asarray(x_test, dtype=np.float64)
        finite_col = ~np.isnan(train_values).all(axis=0)
        if finite_col.all():
            scaler = MinMaxScaler()
            return (
                np.asarray(scaler.fit_transform(train_values)),
                np.asarray(scaler.transform(test_values)),
            )
        scaled_train = np.full(train_values.shape, np.nan, dtype=np.float64)
        scaled_test = np.full(test_values.shape, np.nan, dtype=np.float64)
        if finite_col.any():
            scaler = MinMaxScaler()
            scaled_train[:, finite_col] = scaler.fit_transform(
                train_values[:, finite_col]
            )
            scaled_test[:, finite_col] = scaler.transform(test_values[:, finite_col])
        return (scaled_train, scaled_test)

    def _member_numeric_inputs(
        self,
        frame: pd.DataFrame,
        *,
        train_size: int,
        cast_float32: bool,
        task_type: Literal["Classification", "Regression"] = "Classification",
    ) -> list[tuple[np.ndarray, list[int]]]:
        """Build task-appropriate numeric inputs for every ensemble member. Datetime detection and imputation are fit on support only so query dates cannot leak."""
        if not isinstance(frame, pd.DataFrame):
            raise TypeError("member preprocessing requires a pandas DataFrame")
        if train_size <= 0 or train_size >= len(frame):
            raise ValueError(
                f"train_size must be in [1, {len(frame) - 1}], received {train_size}"
            )
        if frame.columns.duplicated().any():
            raise ValueError("duplicate feature names are not supported")
        if task_type not in {"Classification", "Regression"}:
            raise ValueError(
                f"member preprocessing does not support task_type={task_type!r}"
            )
        enabled_policies = self.datetime_preprocessing_enabled
        cache: dict[bool, tuple[np.ndarray, list[int]]] = {}
        inputs: list[tuple[np.ndarray, list[int]]] = []
        for enabled in enabled_policies:
            if enabled not in cache:
                converted_frame = frame.copy(deep=True).reset_index(drop=True)
                if enabled:
                    datetime_preprocessor = DatetimePreprocessor().fit(
                        converted_frame.iloc[:train_size].copy()
                    )
                    if datetime_preprocessor.columns_:
                        converted_frame = pd.concat(
                            [
                                datetime_preprocessor.transform(
                                    converted_frame.iloc[:train_size].copy()
                                ),
                                datetime_preprocessor.transform(
                                    converted_frame.iloc[train_size:].copy()
                                ),
                            ],
                            ignore_index=True,
                        )
                        converted_frame.columns = pd.RangeIndex(
                            converted_frame.shape[1]
                        )
                if task_type == "Classification":
                    train_values, test_values = self._encode_scale_cls_features(
                        converted_frame.iloc[:train_size].copy(),
                        converted_frame.iloc[train_size:].copy(),
                    )
                    values = np.concatenate([train_values, test_values], axis=0)
                else:
                    values = self.convert_category2num(
                        converted_frame.copy(), train_rows=train_size
                    )
                if cast_float32:
                    values = values.astype(np.float32)
                categorical_indices = self.get_categorical_features_indices(
                    values[:train_size]
                )
                cache[enabled] = (values, categorical_indices)
            values, categorical_indices = cache[enabled]
            inputs.append((values, categorical_indices.copy()))
        return inputs


# Large-table sampling from AutoGluon TabArena (Apache-2.0).


def stratified_row_subsample(
    y: np.ndarray, n_keep: int, *, classification: bool, seed: int
) -> np.ndarray:
    """Sorted indices of ``n_keep`` rows: per class in proportion, every class kept, or uniform for regression."""
    y = np.asarray(y)
    n_rows = len(y)
    rng = np.random.default_rng(seed)
    if n_keep >= n_rows:
        return np.arange(n_rows)
    if not classification:
        return np.sort(rng.choice(n_rows, size=n_keep, replace=False))
    _classes, inverse = np.unique(y, return_inverse=True)
    counts = np.bincount(inverse)
    if n_keep < len(counts):
        return np.sort(rng.choice(n_rows, size=n_keep, replace=False))
    quota = np.maximum(1, np.floor(counts * n_keep / n_rows).astype(int))
    while (
        quota.sum() > n_keep
    ):  # the floor plus the per-class minimum can overshoot by a few rows
        candidates = np.flatnonzero(quota > 1)
        quota[candidates[np.argmax(quota[candidates])]] -= 1
    while quota.sum() < n_keep:
        quota[np.argmax(counts - quota)] += 1
    keep = np.concatenate(
        [
            rng.choice(np.flatnonzero(inverse == k), size=int(q), replace=False)
            for k, q in enumerate(quota)
        ]
    )
    return np.sort(keep)


def univariate_top_columns(
    X: pd.DataFrame, y: np.ndarray, n_keep: int, *, classification: bool
) -> list:
    """The ``n_keep`` columns of ``X`` with the highest univariate F-score against ``y``, in their original order.

    Non-numeric columns are factorized and missing values take the column median (a constant column scores
    0), so the ranking runs on any frame a wrapper stores. All columns when there is nothing to drop.
    """
    if X.shape[1] <= n_keep:
        return list(X.columns)
    from sklearn.feature_selection import f_classif, f_regression

    encoded = np.empty(X.shape, dtype=np.float64)
    for j in range(X.shape[1]):
        column = X.iloc[:, j]
        if isinstance(
            column.dtype, pd.CategoricalDtype
        ) or not pd.api.types.is_numeric_dtype(column.dtype):
            codes = pd.factorize(column, use_na_sentinel=True)[0].astype(np.float64)
            values = np.where(codes < 0, np.nan, codes)
        else:
            values = column.to_numpy(dtype=np.float64, na_value=np.nan)
        finite = np.isfinite(values)
        encoded[:, j] = np.where(
            finite, values, np.median(values[finite]) if finite.any() else 0.0
        )
    with warnings.catch_warnings():
        warnings.simplefilter(
            "ignore"
        )  # a constant column warns and scores nan, a perfect one scores inf
        scores = (f_classif if classification else f_regression)(
            encoded, np.asarray(y)
        )[0]
    scores = np.nan_to_num(scores, nan=0.0, posinf=np.finfo(np.float64).max, neginf=0.0)
    keep = np.sort(np.argsort(-scores, kind="stable")[:n_keep])
    return [X.columns[i] for i in keep]

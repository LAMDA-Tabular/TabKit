"""Published LimiX-2 feature transforms. Built with StableAI LimiX; see NOTICE."""

import hashlib
import warnings
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from kditransform import KDITransformer
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.impute import SimpleImputer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    OrdinalEncoder,
    PowerTransformer,
    QuantileTransformer,
    RobustScaler,
    StandardScaler,
)
from sklearn.utils import resample
from sklearn.utils.validation import check_is_fitted
from typing_extensions import override

MAXINT_RANDOM_SEED = int(np.iinfo(np.int32).max)
DATETIME_FEATURES = ("unix_ns", "year", "month", "day", "dayofweek")


def _pandas_mixed_datetime_format_works() -> bool:
    parsed = pd.to_datetime(
        pd.Series(["2020-01-01", "01/02/2020"]),
        utc=True,
        errors="coerce",
        format="mixed",
    )
    return bool(parsed.notna().all())


_PANDAS_MIXED_DATETIME = _pandas_mixed_datetime_format_works()


def _parse_datetime_series(series: pd.Series) -> pd.Series:
    """Parse mixed-format datetime values to UTC timestamps, compatible with pandas 1.x and 2.x."""
    if _PANDAS_MIXED_DATETIME:
        return pd.to_datetime(series, utc=True, errors="coerce", format="mixed")
    try:
        parsed = pd.to_datetime(series, utc=True, errors="coerce", format="mixed")
    except (TypeError, ValueError):
        parsed = pd.to_datetime(series, utc=True, errors="coerce")
    if series.notna().any() and parsed.notna().sum() == 0:
        parsed = pd.to_datetime(series, utc=True, errors="coerce")
    return parsed


class SkipAllNaNStandardScaler(StandardScaler):
    """StandardScaler that does not reduce all-NaN columns."""

    def fit(self, X, y=None, sample_weight=None):
        values = np.asarray(X)
        if values.ndim != 2 or values.size == 0:
            return super().fit(X, y, sample_weight)
        finite_col = ~np.isnan(values).all(axis=0)
        if finite_col.all():
            return super().fit(X, y, sample_weight)
        filled = np.array(values, dtype=np.float64, copy=True)
        empty_col = ~finite_col
        filled[:, empty_col] = 0.0
        super().fit(filled, y, sample_weight)
        if self.mean_ is not None:
            self.mean_[empty_col] = np.nan
        if self.var_ is not None:
            self.var_[empty_col] = np.nan
        if self.scale_ is not None:
            self.scale_[empty_col] = np.nan
        n_seen = getattr(self, "n_samples_seen_", None)
        if isinstance(n_seen, np.ndarray) and n_seen.shape == empty_col.shape:
            n_seen[empty_col] = 0
        return self


class SelectiveInversePipeline(Pipeline):
    """sklearn Pipeline subclass whose inverse_transform can skip named steps such as mean imputation."""

    def __init__(self, steps, skip_inverse=None):
        """Store skip_inverse and delegate to the parent initializer."""
        super().__init__(steps)
        self.skip_inverse = skip_inverse or []

    def inverse_transform(self, X):
        """Inverse-transform from last step to first, skipping unfitted steps and names in skip_inverse."""
        if X.shape[1] == 0:
            return X
        for step_idx in range(len(self.steps) - 1, -1, -1):
            name, transformer = self.steps[step_idx]
            try:
                check_is_fitted(transformer)
            except Exception:
                continue
            if name in self.skip_inverse:
                continue
            if hasattr(transformer, "inverse_transform"):
                X = transformer.inverse_transform(X)
                if np.any(np.isnan(X)):
                    print(
                        f"After reverse RebalanceFeatureDistribution of {name}, there is nan"
                    )
        return X


class RobustPowerTransformer(PowerTransformer):
    """PowerTransformer that can revert columns with bad variance or magnitude, and clip overflow to finite training bounds."""

    def __init__(
        self,
        method: Literal["yeo-johnson", "box-cox"] = "yeo-johnson",
        standardize: bool = True,
        copy: bool = True,
        var_tolerance: float = 0.001,
        max_abs_value: float = 100,
    ) -> None:
        """Store every PowerTransformer parameter explicitly so ColumnTransformer.clone cannot silently restore defaults."""
        super().__init__(method=method, standardize=standardize, copy=copy)
        self.var_tolerance = var_tolerance
        self.max_abs_value = max_abs_value
        self.restore_indices_: np.ndarray | None = None
        self.finite_min_: np.ndarray | None = None
        self.finite_max_: np.ndarray | None = None
        self.range_clip_fallback_count_: int = 0
        self.last_range_clip_count_: int = 0

    def _record_finite_bounds(self, X: np.ndarray) -> None:
        """Record per-column finite min/max for later overflow clipping."""
        data = np.asarray(X)
        self.finite_min_ = np.full(data.shape[1], np.nan, dtype=np.float64)
        self.finite_max_ = np.full(data.shape[1], np.nan, dtype=np.float64)
        for index in range(data.shape[1]):
            finite_values = data[np.isfinite(data[:, index]), index]
            if finite_values.size:
                self.finite_min_[index] = np.min(finite_values)
                self.finite_max_[index] = np.max(finite_values)
        self.range_clip_fallback_count_ = 0
        self.last_range_clip_count_ = 0

    def _clip_to_fitted_bounds(self, X: np.ndarray) -> tuple[np.ndarray, int]:
        """Clip the input to the finite range recorded at fit time."""
        if self.finite_min_ is None or self.finite_max_ is None:
            raise RuntimeError("finite training bounds are unavailable")
        data = np.asarray(X).copy()
        if data.ndim != 2 or data.shape[1] != self.finite_min_.shape[0]:
            raise ValueError("input feature count does not match fitted bounds")
        clipped_count = 0
        for index, (lower, upper) in enumerate(zip(self.finite_min_, self.finite_max_)):
            if not np.isfinite(lower) or not np.isfinite(upper):
                continue
            original = data[:, index].copy()
            np.clip(data[:, index], lower, upper, out=data[:, index])
            changed = ~np.isnan(original) & (original != data[:, index])
            clipped_count += int(np.count_nonzero(changed))
        return (data, clipped_count)

    @staticmethod
    def _is_float_overflow_error(error: ValueError) -> bool:
        """Return whether a ValueError was caused by inf or values too large for float32."""
        message = str(error)
        return (
            "contains infinity" in message
            or "too large for dtype('float32')" in message
        )

    def fit(self, X, y=None):
        """Record finite bounds and fit the parent PowerTransformer."""
        self._record_finite_bounds(X)
        fitted = super().fit(X, y)
        self.restore_indices_ = np.array([], dtype=int)
        return fitted

    def fit_transform(self, X, y=None):
        """Fit and transform, marking columns that should revert based on variance or magnitude."""
        self._record_finite_bounds(X)
        Z = super().fit_transform(X, y)
        self.restore_indices_ = self._should_revert(Z)
        return Z

    def _should_revert(self, Z: np.ndarray) -> np.ndarray:
        """Find columns whose transformed variance is not near 1 or that contain overly large values."""
        variances = np.nanvar(Z, axis=0)
        bad_var = np.flatnonzero(np.abs(variances - 1.0) > self.var_tolerance)
        bad_large = np.flatnonzero(np.any(Z > self.max_abs_value, axis=0))
        return np.unique(np.concatenate([bad_var, bad_large]))

    def _apply_reversion(self, Z: np.ndarray, X: np.ndarray) -> np.ndarray:
        """Replace marked columns with their pre-transform values."""
        if self.restore_indices_.size > 0:
            Z[:, self.restore_indices_] = X[:, self.restore_indices_]
        return Z

    def transform(self, X):
        """Apply the power transform and restore columns in restore_indices_. On overflow, clip then retry."""
        try:
            Z = super().transform(X)
            return self._apply_reversion(Z, X)
        except ValueError as error:
            if not self._is_float_overflow_error(error):
                raise
            safe_X, clipped_count = self._clip_to_fitted_bounds(X)
            if clipped_count == 0:
                raise
            Z = super().transform(safe_X)
            self.range_clip_fallback_count_ += 1
            self.last_range_clip_count_ = clipped_count
            warnings.warn(
                f"RobustPowerTransformer clipped {clipped_count} values to finite training bounds after PowerTransformer overflow: {error}",
                RuntimeWarning,
                stacklevel=2,
            )
            return self._apply_reversion(Z, safe_X)

    def _yeo_johnson_optimize(self, x: np.ndarray) -> float:
        """Optimize the Yeo-Johnson lambda while swallowing NaN/Inf crashes and ignoring overflow warnings."""
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore", message="overflow encountered", category=RuntimeWarning
                )
                return super()._yeo_johnson_optimize(x)
        except Exception:
            return np.nan

    def _yeo_johnson_transform(self, x: np.ndarray, lmbda: float) -> np.ndarray:
        """Apply the Yeo-Johnson transform. If lambda is nan, return the original column."""
        if np.isnan(lmbda):
            return x
        return super()._yeo_johnson_transform(x, lmbda)


def looks_like_datetime(series: pd.Series) -> bool:
    """Return whether a string/object column looks like datetime (sampled parse, missing rate at most 80%)."""
    if not (
        pd.api.types.is_object_dtype(series.dtype)
        or isinstance(series.dtype, pd.StringDtype)
    ):
        return False
    if series.isnull().all():
        return False
    try:
        pd.to_numeric(series)
    except (ValueError, TypeError):
        try:
            sample = (
                series.sample(n=500, random_state=0) if len(series) > 500 else series
            )
            parsed = _parse_datetime_series(sample)
            return bool(parsed.isnull().mean() <= 0.8)
        except Exception:
            return False
    return False


@dataclass(frozen=True)
class DatetimeColumnState:
    """State for one detected datetime column: original position, missing fill timestamp, and generated output names."""

    position: int
    fill_value: pd.Timestamp
    output_columns: tuple[str, ...]


class DatetimePreprocessor:
    """Detect datetime columns on train and expand them into unix_ns/year/month/day/dayofweek numeric features."""

    @staticmethod
    def _validate_frame(X: pd.DataFrame) -> None:
        """Require a DataFrame with unique column names."""
        if not isinstance(X, pd.DataFrame):
            raise TypeError("datetime preprocessing requires a DataFrame")
        if X.columns.duplicated().any():
            raise ValueError("duplicate feature names are not supported")

    @staticmethod
    def _parse(series: pd.Series) -> pd.Series:
        """Parse one column via _parse_datetime_series."""
        return _parse_datetime_series(series)

    def fit(self, X: pd.DataFrame) -> "DatetimePreprocessor":
        """Detect datetime columns on the given table and record fill values and output names. Labels are not used."""
        self._validate_frame(X)
        states: list[DatetimeColumnState] = []
        existing_names = {str(column) for column in X.columns}
        generated_names: set[str] = set()
        for position in range(X.shape[1]):
            series = X.iloc[:, position]
            if not (
                pd.api.types.is_datetime64_any_dtype(series.dtype)
                or looks_like_datetime(series)
            ):
                continue
            parsed = self._parse(series)
            fill_value = parsed.mean()
            if pd.isna(fill_value):
                raise ValueError(
                    f"datetime column at position {position} has no valid value"
                )
            output_columns = tuple(
                (f"__datetime_{position}__{feature}" for feature in DATETIME_FEATURES)
            )
            collisions = (existing_names | generated_names).intersection(output_columns)
            if collisions:
                raise ValueError(
                    f"generated datetime feature names collide: {sorted(collisions)}"
                )
            generated_names.update(output_columns)
            states.append(
                DatetimeColumnState(
                    position=position,
                    fill_value=fill_value,
                    output_columns=output_columns,
                )
            )
        self.feature_names_in_ = tuple(X.columns)
        self.columns_ = tuple(states)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Drop detected datetime source columns and append expanded numeric date features. Missing values use the fitted fill_value."""
        if not hasattr(self, "columns_"):
            raise RuntimeError("DatetimePreprocessor is not fitted")
        self._validate_frame(X)
        if tuple(X.columns) != self.feature_names_in_:
            raise ValueError("transform columns differ from fitted columns")
        detected_positions = {state.position for state in self.columns_}
        result = X.iloc[
            :,
            [
                position
                for position in range(X.shape[1])
                if position not in detected_positions
            ],
        ].copy()
        for state in self.columns_:
            parsed = self._parse(X.iloc[:, state.position]).fillna(state.fill_value)
            result[state.output_columns[0]] = pd.to_numeric(parsed)
            result[state.output_columns[1]] = parsed.dt.year.astype(np.int64)
            result[state.output_columns[2]] = parsed.dt.month.astype(np.int64)
            result[state.output_columns[3]] = parsed.dt.day.astype(np.int64)
            result[state.output_columns[4]] = parsed.dt.dayofweek.astype(np.int64)
        return result


class BasePreprocess:
    """Abstract base for inference preprocess steps. Defines fit/transform/fit_transform."""

    def fit(
        self, x: np.ndarray, categorical_features: list[int], seed: int, **kwargs
    ) -> list[int]:
        """Fit preprocess state from data."""
        raise NotImplementedError

    def transform(self, x: np.ndarray, **kwargs) -> tuple[np.ndarray, list[int]]:
        """Transform data with fitted state."""
        raise NotImplementedError

    def fit_transform(
        self, x: np.ndarray, categorical_features: list[int], seed: int, **kwargs
    ) -> tuple[np.ndarray, list[int]]:
        """Fit, then transform."""
        self.fit(x, categorical_features, seed, **kwargs)
        return self.transform(x, **kwargs)


def infer_random_state(
    random_state: int | np.random.RandomState | np.random.Generator | None,
) -> tuple[int, np.random.Generator]:
    """Normalize several random-source types into (integer seed, numpy Generator)."""
    if random_state is None:
        np_rng = np.random.default_rng()
        return (int(np_rng.integers(0, MAXINT_RANDOM_SEED)), np_rng)
    if isinstance(random_state, (int, np.integer)):
        return (int(random_state), np.random.default_rng(random_state))
    if isinstance(random_state, np.random.RandomState):
        seed = int(random_state.randint(0, MAXINT_RANDOM_SEED))
        return (seed, np.random.default_rng(seed))
    if isinstance(random_state, np.random.Generator):
        return (int(random_state.integers(0, MAXINT_RANDOM_SEED)), random_state)
    raise ValueError(f"Invalid random_state {random_state}")


class FilterValidFeatures(BasePreprocess):
    """Drop feature columns that are constant on the training rows, or all-NaN on the training rows."""

    def __init__(self):
        """Initialize valid-column masks and related state to empty."""
        self.valid_features: list[bool] | None = None
        self.categorical_idx: list[int] | None = None
        self.invalid_indices: list[int] | None = None
        self.invalid_features: list[int] | None = None

    @override
    def fit(
        self,
        x: np.ndarray,
        categorical_features: list[int],
        seed: int,
        y: np.ndarray | None = None,
        **kwargs,
    ) -> list[int]:
        """Mark columns that vary on the training rows. Drop training columns that are all-NaN."""
        self.categorical_idx = categorical_features
        if y is None:
            n_train = x.shape[0]
        else:
            n_train = len(y)
            if n_train <= 0 or n_train > x.shape[0]:
                raise ValueError(
                    f"training row count {n_train} is outside [1, {x.shape[0]}]"
                )
        reference = x[:n_train]
        n_features = x.shape[1]
        if reference.shape[0] >= 2 and n_features:
            constant = (reference[:1] == reference).mean(axis=0) == 1.0
        else:
            constant = np.zeros(n_features, dtype=bool)
        valid = ~np.asarray(constant, dtype=bool)
        invalid = np.asarray(constant, dtype=bool)
        if y is not None and n_train > 0 and n_features:
            all_nan_train = np.all(np.isnan(reference), axis=0)
            valid = valid & ~all_nan_train
            invalid = invalid | all_nan_train
        self.valid_features = valid
        self.invalid_indices = invalid
        if not any(self.valid_features):
            raise ValueError("All features are constant! Please check your data.")
        self.categorical_idx = [
            index
            for index, idx in enumerate(np.where(self.valid_features)[0])
            if idx in categorical_features
        ]
        return self.categorical_idx

    @override
    def transform(self, x: np.ndarray, **kwargs) -> tuple[np.ndarray, list[int]]:
        """Slice by valid_features and keep dropped-column values for missing-value inversion."""
        assert self.valid_features is not None, (
            "You must call fit first to get effective_features"
        )
        self.invalid_features = x[:, self.invalid_indices]
        return (x[:, self.valid_features], self.categorical_idx)


class FeatureShuffler(BasePreprocess):
    """Reorder columns with rotate/shuffle and keep categorical indices in sync."""

    def __init__(
        self, mode: Literal["rotate", "shuffle"] | None = "shuffle", offset: int = 0
    ):
        """Store the reorder mode and offset."""
        super().__init__()
        self.mode = mode
        self.offset = offset
        self.random_seed = None
        self.feature_indices = None
        self.categorical_indices = None

    @override
    def fit(
        self, x: np.ndarray, categorical_features: list[int], seed: int, **kwargs
    ) -> list[int]:
        """Build feature_indices from the mode and compute categorical indices after reordering."""
        n_features = x.shape[1]
        self.random_seed = seed
        indices = np.arange(n_features)
        if self.mode == "rotate":
            self.feature_indices = np.roll(indices, self.offset)
        elif self.mode == "shuffle":
            _, rng = infer_random_state(self.random_seed)
            self.feature_indices = rng.permutation(indices)
        elif self.mode is None:
            self.feature_indices = np.arange(n_features)
        else:
            raise ValueError(f"Unsupported reordering mode: {self.mode}")
        is_categorical = np.isin(np.arange(n_features), categorical_features)
        self.categorical_indices = np.where(is_categorical[self.feature_indices])[
            0
        ].tolist()
        return self.categorical_indices

    @override
    def transform(self, x: np.ndarray, **kwargs) -> tuple[np.ndarray, list[int]]:
        """Reorder features with the fitted column permutation."""
        if self.feature_indices is None:
            raise RuntimeError("Please call the fit method first to initialize")
        if len(self.feature_indices) != x.shape[1]:
            raise ValueError(
                "The number of features in the input data does not match the training data"
            )
        return (x[:, self.feature_indices], self.categorical_indices or [])


class CategoricalFeatureEncoder(BasePreprocess):
    """Encode categorical columns with ordinal, shuffled-ordinal, or one-hot encoding, or leave them numeric."""

    def __init__(
        self,
        encoding_strategy: Literal[
            "ordinal",
            "ordinal_strict_feature_shuffled",
            "ordinal_shuffled",
            "onehot",
            "numeric",
            "none",
        ]
        | None = "ordinal",
        onehot_size_fallback: bool = True,
    ):
        """Store the encoding strategy and one-hot fallback switch."""
        super().__init__()
        self.encoding_strategy = encoding_strategy
        self.onehot_size_fallback = onehot_size_fallback
        self.random_seed = None
        self.transformer = None
        self.category_mappings = None
        self.categorical_features = None
        self.onehot_fallback_triggered = False
        self.onehot_input_shape = None
        self.onehot_output_shape = None

    @override
    def fit_transform(
        self,
        x: np.ndarray,
        categorical_features: list[int],
        seed: int,
        y: np.ndarray | None = None,
        **kwargs,
    ) -> tuple[np.ndarray, list[int]]:
        """Record the random seed and run encoding."""
        self.random_seed = seed
        return self._fit_transform(x, categorical_features, y=y)

    @staticmethod
    def _training_view(
        X: np.ndarray, y: np.ndarray | None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Split a concatenated matrix into training rows and query rows."""
        if y is None:
            return (X, X[:0])
        n_train = len(y)
        if n_train <= 0 or n_train > len(X):
            raise ValueError(f"training row count {n_train} is outside [1, {len(X)}]")
        return (X[:n_train], X[n_train:])

    @staticmethod
    def _transform_train_and_query(
        transformer, X_train: np.ndarray, X_query: np.ndarray
    ) -> np.ndarray:
        """Transform training and query rows with one fitted encoder and stack them."""
        transformed_train = np.asarray(transformer.transform(X_train))
        if len(X_query) == 0:
            return transformed_train
        transformed_query = np.asarray(transformer.transform(X_query))
        if transformed_train.ndim == 1:
            transformed_train = transformed_train.reshape(-1, 1)
            transformed_query = transformed_query.reshape(-1, 1)
        return np.concatenate([transformed_train, transformed_query], axis=0)

    def _fit_transform(
        self,
        X: np.ndarray,
        categorical_features: list[int],
        y: np.ndarray | None = None,
    ) -> tuple[np.ndarray, list[int]]:
        """Fit ordinal or one-hot encoding on training rows, then transform every row."""
        X_train, X_query = self._training_view(X, y)
        ct, categorical_features = self._create_transformer(
            X_train, categorical_features
        )
        if ct is None:
            self.transformer = None
            return (X, categorical_features)
        _, rng = infer_random_state(self.random_seed)
        if self.encoding_strategy.startswith("ordinal"):
            ct.fit(X_train)
            Xt = self._transform_train_and_query(ct, X_train, X_query)
            categorical_features = list(range(len(categorical_features)))
            if self.encoding_strategy.endswith("_shuffled"):
                self.category_mappings = {}
                Xt = np.array(Xt, copy=True)
                for col_ix in categorical_features:
                    col_cats = len(
                        ct.named_transformers_["ordinal_encoder"].categories_[col_ix]
                    )
                    perm = rng.permutation(col_cats)
                    self.category_mappings[col_ix] = perm
                    col_data = Xt[:, col_ix]
                    valid_mask = ~np.isnan(col_data)
                    col_data[valid_mask] = perm[
                        col_data[valid_mask].astype(int)
                    ].astype(col_data.dtype)
        elif self.encoding_strategy == "onehot":
            self.onehot_fallback_triggered = False
            self.onehot_input_shape = tuple(X.shape)
            ct.fit(X_train)
            Xt = self._transform_train_and_query(ct, X_train, X_query)
            self.onehot_output_shape = tuple(Xt.shape)
            if self.onehot_size_fallback and Xt.size >= 1000000:
                self.onehot_fallback_triggered = True
                ct = None
                Xt = X
            else:
                categorical_features = list(range(Xt.shape[1]))[
                    ct.output_indices_["one_hot_encoder"]
                ]
        else:
            raise ValueError(f"Unknown categorical transform {self.encoding_strategy}")
        self.transformer = ct
        self.categorical_features = categorical_features
        return (Xt, categorical_features)

    @staticmethod
    def get_least_common_category_count(column: np.ndarray) -> int:
        """Return the occurrence count of the rarest category in one column."""
        if len(column) == 0:
            return 0
        return int(np.unique(column, return_counts=True)[1].min())

    def _create_transformer(
        self, data: np.ndarray, categorical_columns: list[int]
    ) -> tuple[ColumnTransformer | None, list[int]]:
        """Build an OrdinalEncoder/OneHotEncoder ColumnTransformer, or return None for numeric/none."""
        if self.encoding_strategy.startswith("ordinal"):
            suffix = self.encoding_strategy[len("ordinal") :]
            if "feature_shuffled" in suffix:
                categorical_columns = [
                    idx
                    for idx in categorical_columns
                    if self._is_valid_common_category(data[:, idx], suffix)
                ]
            remainder_columns = [
                idx for idx in range(data.shape[1]) if idx not in categorical_columns
            ]
            self.feature_indices = categorical_columns + remainder_columns
            return (
                ColumnTransformer(
                    [
                        (
                            "ordinal_encoder",
                            OrdinalEncoder(
                                handle_unknown="use_encoded_value", unknown_value=np.nan
                            ),
                            categorical_columns,
                        )
                    ],
                    remainder="passthrough",
                ),
                categorical_columns,
            )
        elif self.encoding_strategy == "onehot":
            return (
                ColumnTransformer(
                    [
                        (
                            "one_hot_encoder",
                            OneHotEncoder(
                                drop="if_binary",
                                sparse_output=False,
                                handle_unknown="ignore",
                            ),
                            categorical_columns,
                        )
                    ],
                    remainder="passthrough",
                ),
                categorical_columns,
            )
        elif self.encoding_strategy in ("numeric", "none"):
            return (None, categorical_columns)
        raise ValueError(f"Unsupported encoding strategy: {self.encoding_strategy}")

    def _is_valid_common_category(self, column: np.ndarray, suffix: str) -> bool:
        """Return whether a column meets the common-category rule used by feature_shuffled strategies."""
        min_count = self.get_least_common_category_count(column)
        unique_count = len(np.unique(column))
        if "strict_feature_shuffled" in suffix:
            return min_count >= 10 and unique_count < len(column) // 10
        return min_count >= 10


class QTx(QuantileTransformer):
    """QuantileTransformer variant that silently lowers n_quantiles when it exceeds the sample count."""

    def __init__(
        self,
        *,
        n_quantiles: int = 1000,
        output_distribution: Literal["uniform", "normal"] = "uniform",
        ignore_implicit_zeros: bool = False,
        subsample: int = 10000,
        random_state: int | np.random.RandomState | None = None,
        copy: bool = True,
        enable_parallel: bool = True,
        num_jobs: int = 16,
        parallel_threashold: int = 150000,
    ) -> None:
        """Expand the sklearn signature explicitly and remember the originally requested n_quantiles."""
        self._preferred = n_quantiles
        self.enable_parallel = enable_parallel
        self.parallel_threashold = parallel_threashold
        self.num_jobs = num_jobs
        super().__init__(
            n_quantiles=n_quantiles,
            output_distribution=output_distribution,
            ignore_implicit_zeros=ignore_implicit_zeros,
            subsample=subsample,
            random_state=random_state,
            copy=copy,
        )

    def _dense_fit(self, X, random_state):
        """Compute percentiles for dense matrices."""
        if self.ignore_implicit_zeros:
            warnings.warn(
                "'ignore_implicit_zeros' takes effect only with sparse matrix. This parameter has no effect."
            )
        n_samples, n_features = X.shape
        references = self.references_ * 100
        if self.subsample is not None and self.subsample < n_samples:
            X = resample(
                X, replace=False, n_samples=self.subsample, random_state=random_state
            )
        if not self.enable_parallel:
            self.quantiles_ = np.nanpercentile(X, references, axis=0)
        else:
            assert X.ndim == 2, f"X must be 2D, got {X.ndim}D with shape {X.shape}"
            if n_samples * n_features < self.parallel_threashold:
                self.quantiles_ = np.nanpercentile(X, references, axis=0)
            else:
                n_jobs = min(self.num_jobs, X.shape[1])
                quantiles = Parallel(n_jobs=n_jobs, prefer="threads")(
                    (
                        delayed(np.nanpercentile)(X[:, i], references)
                        for i in range(X.shape[1])
                    )
                )
                self.quantiles_ = np.column_stack(quantiles)
        self.quantiles_ = np.maximum.accumulate(self.quantiles_)

    def fit(self, X, y=None):
        """Clamp n_quantiles to [1, min(preferred, n_samples, subsample)] then fit the parent."""
        m = getattr(X, "shape", [0])[0]
        q = [self._preferred, m, self.subsample]
        q = max(1, min(*q))
        object.__setattr__(self, "n_quantiles", q)
        rs = getattr(self, "random_state", None)
        if isinstance(rs, np.random.Generator):
            rs = np.random.RandomState(int(rs.integers(0, 2**32)))
        elif hasattr(rs, "bit_generator"):
            raise ValueError(f"Unsupported random_state type: {type(rs)}")
        self.random_state = rs
        return super().fit(X, y)


class KDIX(KDITransformer):
    """KDITransformer variant that fills NaNs with column means for fit/transform, then restores NaN locations after transform."""

    def _more_tags(self):
        """Tell sklearn that this estimator allows NaNs."""
        d = {}
        d.update(allow_nan=True)
        return d

    def fit(self, X, y=None):
        """Accept numpy or torch, fill NaNs with column means, then fit the parent."""
        if hasattr(X, "detach"):
            base = X.cpu().numpy()
        else:
            base = np.asarray(X)
        means = np.nanmean(base, axis=0)
        cleaned = np.where(np.isnan(base), means, base)
        return super().fit(cleaned, y)

    def transform(self, X):
        """Fill NaNs, apply KDI, then write original NaN locations back."""
        if isinstance(X, torch.Tensor):
            mat = X.cpu().numpy()
        else:
            mat = np.array(X, copy=False)
        nan_pos = np.isnan(mat)
        col_means = np.nanmean(mat, axis=0)
        col_means = np.where(np.isnan(col_means), 0, col_means)
        filled = np.where(np.isnan(mat), col_means, mat)
        res = super().transform(filled)
        np.putmask(res, nan_pos, np.nan)
        return res


class RebalanceFeatureDistribution(BasePreprocess):
    """Apply distribution transforms from worker_tags to continuous (optionally discrete) columns, and optionally append TruncatedSVD components."""

    def __init__(
        self,
        *,
        worker_tags: list[str] | None = ["quantile"],
        discrete_flag: bool = False,
        original_flag: bool = False,
        svd_tag: Literal["svd"] | None = None,
        svd_max_components: int | None = None,
        joined_svd_feature: bool = True,
        joined_log_normal: bool = True,
        enable_parallel: bool = True,
        num_jobs: int = 16,
    ):
        """Store distribution-rebalancing and SVD options."""
        super().__init__()
        self.worker_tags = worker_tags
        self.discrete_flag = discrete_flag
        self.original_flag = original_flag
        self.random_state = None
        self.svd_tag = svd_tag
        if svd_max_components is not None and svd_max_components <= 0:
            raise ValueError("svd_max_components must be positive when provided")
        self.svd_max_components = svd_max_components
        self.worker: Pipeline | ColumnTransformer | None = None
        self.joined_svd_feature = joined_svd_feature
        self.joined_log_normal = joined_log_normal
        self.enable_parallel = enable_parallel
        self.num_jobs = num_jobs
        self.feature_indices = None

    @staticmethod
    def _identity_transform(x):
        return x

    @staticmethod
    def _nan_to_num_keep_nan(x):
        return np.nan_to_num(x, nan=np.nan, neginf=np.nan, posinf=np.nan)

    @staticmethod
    def _shift_by_abs_min(x):
        return x + np.abs(np.nanmin(x))

    @staticmethod
    def _add_epsilon(x):
        return x + 1e-10

    def fit(
        self, x: np.ndarray, categorical_features: list[int], seed: int, **kwargs
    ) -> list[int]:
        """Build a ColumnTransformer (and optional SVD) from sample/feature counts and fit on x only."""
        self.random_state = seed
        n_samples, n_features = x.shape
        worker, self.dis_ix = self._set(n_samples, n_features, categorical_features)
        worker.fit(x)
        self.worker = worker
        return self.dis_ix

    @override
    def transform(self, x: np.ndarray, **kwargs) -> np.ndarray:
        """Apply the fitted distribution transform and optional SVD."""
        assert self.worker is not None
        return (self.worker.transform(x), self.dis_ix)

    @override
    def fit_transform(
        self,
        x: np.ndarray,
        categorical_features: list[int],
        seed: int,
        *,
        y: np.ndarray,
        **kwargs,
    ) -> tuple[np.ndarray, list[int]]:
        """Split train/test by len(y), fit on train only, transform each side, then concatenate."""
        assert y is not None, "The input y cannot be None"
        x_train_ = x[: len(y)]
        x_test_ = x[len(y) :]
        if x_train_.shape[1] != x_test_.shape[1]:
            x_test_ = x_test_[:, : x_train_.shape[1]]
        categorical_idx_ = self.fit(x_train_, categorical_features, seed)
        x_train_, categorical_idx_ = self.transform(x_train_)
        x_test_, categorical_idx_ = self.transform(x_test_)
        x_ = np.concatenate([x_train_, x_test_], axis=0)
        return (x_, categorical_idx_)

    def _set(self, n_samples: int, n_features: int, categorical_features: list[int]):
        """Build the sklearn pipeline from worker_tags and SVD config, possibly lowering svd_n_comp to the memory budget."""
        static_seed, rng = infer_random_state(self.random_state)
        all_ix = list(range(n_features))
        workers = []
        cont_ix = [i for i in all_ix if i not in categorical_features]
        if self.original_flag:
            trans_ixs = (
                categorical_features + cont_ix if self.discrete_flag else cont_ix
            )
            workers.append(("original", "passthrough", all_ix))
            dis_ix = categorical_features
        elif self.discrete_flag:
            trans_ixs = categorical_features + cont_ix
            self.feature_indices = categorical_features + cont_ix
            dis_ix = []
        else:
            workers.append(("discrete", "passthrough", categorical_features))
            trans_ixs, dis_ix = (cont_ix, list(range(len(categorical_features))))
        for worker_tag in self.worker_tags:
            if worker_tag == "logNormal":
                sworker = Pipeline(
                    steps=[
                        (
                            "save_standard",
                            Pipeline(
                                steps=[
                                    (
                                        "i2n_pre",
                                        FunctionTransformer(
                                            func=self._nan_to_num_keep_nan,
                                            inverse_func=self._identity_transform,
                                            check_inverse=False,
                                        ),
                                    ),
                                    (
                                        "fill_missing_pre",
                                        SimpleImputer(
                                            missing_values=np.nan,
                                            strategy="mean",
                                            keep_empty_features=True,
                                        ),
                                    ),
                                    (
                                        "feature_shift",
                                        FunctionTransformer(
                                            func=self._shift_by_abs_min
                                        ),
                                    ),
                                    (
                                        "add_epsilon",
                                        FunctionTransformer(func=self._add_epsilon),
                                    ),
                                    (
                                        "logNormal",
                                        FunctionTransformer(np.log, validate=False),
                                    ),
                                    (
                                        "i2n_post",
                                        FunctionTransformer(
                                            func=self._nan_to_num_keep_nan,
                                            inverse_func=self._identity_transform,
                                            check_inverse=False,
                                        ),
                                    ),
                                    (
                                        "fill_missing_post",
                                        SimpleImputer(
                                            missing_values=np.nan,
                                            strategy="mean",
                                            keep_empty_features=True,
                                        ),
                                    ),
                                ]
                            ),
                        )
                    ]
                )
            elif worker_tag == "quantile_uniform_10":
                sworker = QTx(
                    output_distribution="uniform",
                    n_quantiles=max(n_samples // 10, 2),
                    random_state=static_seed,
                    enable_parallel=self.enable_parallel,
                    num_jobs=self.num_jobs,
                )
            elif worker_tag == "quantile_uniform_5":
                sworker = QTx(
                    output_distribution="uniform",
                    n_quantiles=max(n_samples // 5, 2),
                    random_state=static_seed,
                    enable_parallel=self.enable_parallel,
                    num_jobs=self.num_jobs,
                )
            elif worker_tag == "quantile_uniform_all_data":
                sworker = QTx(
                    output_distribution="uniform",
                    n_quantiles=max(n_samples // 5, 2),
                    random_state=static_seed,
                    subsample=n_samples,
                    enable_parallel=self.enable_parallel,
                    num_jobs=self.num_jobs,
                )
            elif worker_tag == "power":
                self.feature_indices = categorical_features + cont_ix
                self.dis_ix = dis_ix
                nan_to_mean_transformer = SimpleImputer(
                    missing_values=np.nan, strategy="mean", keep_empty_features=True
                )
                sworker = SelectiveInversePipeline(
                    steps=[
                        ("power_transformer", RobustPowerTransformer(standardize=True)),
                        (
                            "inf_to_nan_1",
                            FunctionTransformer(
                                func=self._nan_to_num_keep_nan,
                                inverse_func=self._identity_transform,
                                check_inverse=False,
                            ),
                        ),
                        ("nan_to_mean_1", nan_to_mean_transformer),
                        ("scaler", SkipAllNaNStandardScaler()),
                        (
                            "inf_to_nan_2",
                            FunctionTransformer(
                                func=self._nan_to_num_keep_nan,
                                inverse_func=self._identity_transform,
                                check_inverse=False,
                            ),
                        ),
                        ("nan_to_mean_2", nan_to_mean_transformer),
                    ],
                    skip_inverse=["nan_to_mean_1", "nan_to_mean_2"],
                )
            elif worker_tag == "quantile_norm_10":
                sworker = QTx(
                    output_distribution="normal",
                    n_quantiles=max(n_samples // 10, 2),
                    random_state=static_seed,
                    enable_parallel=self.enable_parallel,
                    num_jobs=self.num_jobs,
                )
            elif worker_tag == "quantile_norm_5":
                sworker = QTx(
                    output_distribution="normal",
                    n_quantiles=max(n_samples // 5, 2),
                    random_state=static_seed,
                    enable_parallel=self.enable_parallel,
                    num_jobs=self.num_jobs,
                )
            elif worker_tag == "quantile_norm_all_data":
                sworker = QTx(
                    output_distribution="normal",
                    n_quantiles=max(n_samples // 5, 2),
                    random_state=static_seed,
                    subsample=n_samples,
                    enable_parallel=self.enable_parallel,
                    num_jobs=self.num_jobs,
                )
            elif worker_tag == "norm_and_kdi":
                sworker = FeatureUnion(
                    [
                        (
                            "norm",
                            QTx(
                                output_distribution="normal",
                                n_quantiles=max(n_samples // 10, 2),
                                random_state=static_seed,
                                enable_parallel=self.enable_parallel,
                                num_jobs=self.num_jobs,
                            ),
                        ),
                        ("kdi", KDIX(alpha=1.0, output_distribution="uniform")),
                    ]
                )
            elif worker_tag == "robust":
                sworker = RobustScaler(unit_variance=True)
            elif worker_tag == "kdi_uni":
                sworker = KDIX(alpha=1.0, output_distribution="uniform")
            elif worker_tag is None:
                sworker = FunctionTransformer(self._identity_transform)
            elif worker_tag.startswith("kdi_uni_alpha_"):
                alpha = float(worker_tag.split("_")[-1])
                sworker = KDIX(alpha=alpha, output_distribution="uniform")
            elif worker_tag.startswith("kdi_norm_alpha_"):
                alpha = float(worker_tag.split("_")[-1])
                sworker = KDIX(alpha=alpha, output_distribution="normal")
            elif worker_tag == "kdi_norm":
                sworker = KDIX(alpha=1.0, output_distribution="normal")
            else:
                sworker = FunctionTransformer(self._identity_transform)
            if worker_tag in [
                "quantile_uniform_10",
                "quantile_uniform_5",
                "quantile_uniform_all_data",
            ]:
                self.n_quantile_features = len(trans_ixs)
            workers.append((f"feat_transform_{worker_tag}", sworker, trans_ixs))
        CT_worker = ColumnTransformer(workers, remainder="drop", sparse_threshold=0.0)
        if self.svd_tag == "svd" and n_features >= 2:
            svd_limits = [n_samples // 10 + 1, n_features // 2]
            if self.svd_max_components is not None:
                svd_limits.append(self.svd_max_components)
            requested_svd_n_comp = max(1, min(svd_limits))
            self.svd_n_comp = requested_svd_n_comp
            if self.svd_n_comp <= 0:
                worker = CT_worker
                self.worker = worker
                return (worker, dis_ix)
            svd_worker = FeatureUnion(
                [
                    ("default", FunctionTransformer(func=self._identity_transform)),
                    (
                        "svd",
                        Pipeline(
                            steps=[
                                (
                                    "save_standard",
                                    Pipeline(
                                        steps=[
                                            (
                                                "i2n_pre",
                                                FunctionTransformer(
                                                    func=self._nan_to_num_keep_nan,
                                                    inverse_func=self._identity_transform,
                                                    check_inverse=False,
                                                ),
                                            ),
                                            (
                                                "fill_missing_pre",
                                                SimpleImputer(
                                                    missing_values=np.nan,
                                                    strategy="mean",
                                                    keep_empty_features=True,
                                                ),
                                            ),
                                            (
                                                "standard",
                                                SkipAllNaNStandardScaler(
                                                    with_mean=False
                                                ),
                                            ),
                                            (
                                                "i2n_post",
                                                FunctionTransformer(
                                                    func=self._nan_to_num_keep_nan,
                                                    inverse_func=self._identity_transform,
                                                    check_inverse=False,
                                                ),
                                            ),
                                            (
                                                "fill_missing_post",
                                                SimpleImputer(
                                                    missing_values=np.nan,
                                                    strategy="mean",
                                                    keep_empty_features=True,
                                                ),
                                            ),
                                        ]
                                    ),
                                ),
                                (
                                    "svd",
                                    TruncatedSVD(
                                        algorithm="arpack",
                                        n_components=self.svd_n_comp,
                                        random_state=static_seed,
                                    ),
                                ),
                            ]
                        ),
                    ),
                ]
            )
            worker = Pipeline([("worker", CT_worker), ("svd_worker", svd_worker)])
        else:
            self.svd_n_comp = 0
            worker = CT_worker
        self.worker = worker
        return (worker, dis_ix)


_HASH_MODULUS = 10**12


def float_hash_arr(input_array: np.ndarray) -> float:
    """SHA256-hash an array's bytes and normalize to a float fingerprint in [0, 1)."""
    array_bytes = input_array.tobytes()
    hash_hex = hashlib.sha256(array_bytes).hexdigest()
    hash_int = int(hash_hex, 16)
    normalized_hash = hash_int % _HASH_MODULUS / _HASH_MODULUS
    return normalized_hash


class FingerprintFeatureEncoder(BasePreprocess):
    """Append a per-row hash fingerprint column. Collisions are resolved across training rows only; each query row is hashed against that frozen state."""

    def __init__(self, rng_seed: int | np.random.Generator | None = None):
        """Initialize salt and categorical indices to empty."""
        super().__init__()
        self.salt_value = None
        self.categorical_features = None

    @override
    def fit(
        self, x: np.ndarray, categorical_features: list[int], seed: int, **kwargs
    ) -> list[int]:
        """Sample a 16-bit salt and remember categorical indices."""
        _, rng = infer_random_state(seed)
        self.salt_value = int(rng.integers(0, 65536))
        self.categorical_features = categorical_features
        return categorical_features.copy()

    @staticmethod
    def _fingerprint_row(
        current_row: np.ndarray,
        existing_hashes: set[float],
        next_increment_by_row: dict[bytes, int],
        *,
        record: bool,
    ) -> float:
        """Hash one salted row, rehashing while that hash is already taken."""
        row_key = current_row.tobytes()
        increment = next_increment_by_row.get(row_key, 0)
        hash_val = float_hash_arr(
            current_row if increment == 0 else current_row + increment
        )
        rehash_useless = False
        while hash_val in existing_hashes:
            increment += 1
            new_hash = float_hash_arr(current_row + increment)
            if new_hash == hash_val:
                rehash_useless = True
                break
            hash_val = new_hash
        if record:
            existing_hashes.add(hash_val)
            if rehash_useless:
                next_increment_by_row.pop(row_key, None)
            else:
                next_increment_by_row[row_key] = increment + 1
        return hash_val

    @override
    def transform(
        self,
        x: np.ndarray,
        is_test: bool = False,
        y: np.ndarray | None = None,
        **kwargs,
    ) -> tuple[np.ndarray, list[int]]:
        """Append a fingerprint column on the right. Training rows resolve collisions among themselves; each query row is hashed independently against the frozen training state."""
        if self.salt_value is None:
            raise RuntimeError("Must call fit() before transform()")
        n_samples = x.shape[0]
        if is_test:
            if (
                getattr(self, "train_hashes_", None) is None
                or getattr(self, "train_increments_", None) is None
            ):
                raise RuntimeError(
                    "Must transform training rows before transforming query rows"
                )
            n_train = 0
        elif y is None:
            n_train = n_samples
        else:
            n_train = len(y)
            if n_train <= 0 or n_train > n_samples:
                raise ValueError(
                    f"training row count {n_train} is outside [1, {n_samples}]"
                )
        fingerprint_col = np.zeros(n_samples, dtype=x.dtype)
        salted_data = x + self.salt_value
        if not is_test:
            existing_hashes: set[float] = set()
            next_increment_by_row: dict[bytes, int] = {}
            for idx in range(n_train):
                fingerprint_col[idx] = self._fingerprint_row(
                    salted_data[idx],
                    existing_hashes,
                    next_increment_by_row,
                    record=True,
                )
            self.train_hashes_ = existing_hashes
            self.train_increments_ = next_increment_by_row
        for idx in range(n_train, n_samples):
            fingerprint_col[idx] = self._fingerprint_row(
                salted_data[idx],
                self.train_hashes_,
                self.train_increments_,
                record=False,
            )
        transformed = np.column_stack([x, fingerprint_col.reshape(-1, 1)])
        return (transformed, self.categorical_features)


class PolynomialInteractionGenerator(BasePreprocess):
    """Sample feature pairs and generate standardized pairwise product interaction columns."""

    def __init__(
        self,
        *,
        max_interaction_features: int | None = None,
        random_generator: int | np.random.Generator | None = None,
    ):
        """Store the interaction-column cap and enable runtime interaction generation by default."""
        super().__init__()
        self.max_interactions = max_interaction_features
        if self.max_interactions:
            assert max_interaction_features > 0, (
                "max_interaction_features must be greater than 0"
            )
        else:
            self.max_interactions = 100
        self.primary_factor_indices: np.ndarray | None = None
        self.secondary_factor_indices: np.ndarray | None = None
        self.feature_normalizer = SkipAllNaNStandardScaler(with_mean=False)
        self.categorical_features = None

    @override
    def fit(
        self,
        x: np.ndarray,
        categorical_features: list[int],
        seed: int,
        y: np.ndarray | None = None,
        **kwargs,
    ) -> list[int]:
        """Fit StandardScaler on training rows and sample factor pairs. Factor indices are empty when runtime generation is disabled."""
        assert x.ndim == 2, "Input matrix must be 2-dimensional"
        _, random_engine = infer_random_state(seed)
        if x.size == 0:
            return categorical_features.copy()
        feature_count = x.shape[1]
        max_possible_combinations = feature_count * (feature_count + 1) // 2
        actual_interaction_count = (
            min(self.max_interactions, max_possible_combinations)
            if self.max_interactions is not None
            else max_possible_combinations
        )
        if y is None:
            n_train = x.shape[0]
        else:
            n_train = len(y)
            if n_train <= 0 or n_train > x.shape[0]:
                raise ValueError(
                    f"training row count {n_train} is outside [1, {x.shape[0]}]"
                )
        self.feature_normalizer.fit(x[:n_train])
        self._generate_interaction_pairs(
            feature_count, actual_interaction_count, random_engine
        )
        self.categorical_features = categorical_features
        return categorical_features

    def _generate_interaction_pairs(
        self, total_features: int, required_pairs: int, rng: np.random.Generator
    ) -> None:
        """Randomly generate unique (i, j) factor pairs with j >= i."""
        self.primary_factor_indices = rng.choice(
            np.arange(total_features), size=required_pairs, replace=True
        )
        self.secondary_factor_indices = np.full_like(self.primary_factor_indices, -1)
        for i in range(required_pairs):
            while self.secondary_factor_indices[i] == -1:
                a = self.primary_factor_indices[i]
                used_b = self.secondary_factor_indices[self.primary_factor_indices == a]
                allowed_b = [b for b in range(a, total_features) if b not in used_b]
                if len(allowed_b) == 0:
                    self.primary_factor_indices[i] = rng.choice(
                        np.arange(total_features)
                    )
                    continue
                else:
                    self.secondary_factor_indices[i] = rng.choice(allowed_b)

    @override
    def transform(self, x: np.ndarray, **kwargs) -> tuple[np.ndarray, list[int]]:
        """Standardize the input and, when enabled, concatenate pairwise product interaction columns."""
        assert x.ndim == 2, "Input matrix must be 2-dimensional"
        if x.size == 0:
            return (x, [])
        standardized_features = self.feature_normalizer.transform(x)
        interaction_features = (
            standardized_features[:, self.primary_factor_indices]
            * standardized_features[:, self.secondary_factor_indices]
        )
        transformed_output = np.column_stack(
            [standardized_features, interaction_features]
        )
        return (transformed_output, self.categorical_features)

# Copyright (c) 2025, Soda team @ Inria. BSD-3-Clause. See ../models/tabicl_v2/LICENSE-TabICL.txt.
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
import torch
from scipy.sparse import issparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.preprocessing import (
    OrdinalEncoder,
    StandardScaler,
    PowerTransformer,
    QuantileTransformer,
    RobustScaler,
)
from sklearn.utils.validation import check_is_fitted

from ..tab_tensor import TabTensor
from .columns import TensorOrdinalEncoder, ordinal_values

try:
    from sklearn.utils.validation import validate_data

    _ALLOW_NAN = {"ensure_all_finite": "allow-nan"}
except ImportError:  # scikit-learn < 1.6
    _ALLOW_NAN = {"force_all_finite": "allow-nan"}

    def validate_data(estimator, *args, **kwargs):
        return estimator._validate_data(*args, **kwargs)


def _as_floats(block):
    if isinstance(block, pd.DataFrame):
        return block.to_numpy(dtype=np.float64, na_value=np.nan)
    return np.asarray(block, dtype=np.float64)


def _as_categories(block):
    if isinstance(block, pd.DataFrame):
        return block.to_numpy(dtype=object, na_value=np.nan)
    return np.asarray(block, dtype=object)


class TransformToNumerical(TransformerMixin, BaseEstimator):
    """Transform non-numerical data in a DataFrame to numerical representations."""

    # Some release recipes use a narrower set of pandas selectors.
    categorical_dtypes = ("string", "object", "category", "boolean", "bool")

    def __init__(
        self, verbose: bool = False, *, numeric_first=False, keep_empty_features=True,
        categorical_indices=None, preserve_missing=False,
    ):
        self.verbose = verbose
        self.numeric_first = numeric_first
        self.keep_empty_features = keep_empty_features
        self.categorical_indices = categorical_indices
        self.preserve_missing = preserve_missing

    def _columns(self, X):
        """Resolve positions on the original table before imputation drops empty columns."""
        if self.categorical_indices is not None:
            width = np.shape(X)[1]
            positions = list(self.categorical_indices)
            if any(
                isinstance(i, (bool, np.bool_))
                or not isinstance(i, (int, np.integer))
                or not 0 <= i < width
                for i in positions
            ):
                raise ValueError("categorical_indices must contain valid original-column indices.")
            selected = set(positions)
            if len(selected) != len(positions):
                raise ValueError("categorical_indices must not contain duplicates.")
            return positions, [i for i in range(width) if i not in selected]

        if isinstance(X, TabTensor):
            kinds = tuple(X.types.values())
            return (
                [i for i, kind in enumerate(kinds) if kind == "categorical"],
                [i for i, kind in enumerate(kinds) if kind == "numerical"],
            )

        import warnings

        categorical = make_column_selector(dtype_include=list(self.categorical_dtypes))(X)
        numeric = make_column_selector(dtype_include="number")(X)
        high_cardinality = [col for col in categorical if X[col].nunique() > 40]
        if high_cardinality:
            warnings.warn(
                f"The following categorical columns have a cardinality above 40: {high_cardinality}. "
                "High-cardinality columns might benefit from a better encoding than ordinal encoding, "
                "e.g. Skrub's TableVectorizer for strings."
            )
        selected = set(categorical) | set(numeric)
        dropped = {col: str(dt) for col, dt in X.dtypes.items() if col not in selected}
        if dropped:
            warnings.warn(f"The following columns are not used due to their data type: {dropped}")
        return (
            [X.columns.get_loc(col) for col in categorical],
            [X.columns.get_loc(col) for col in numeric],
        )

    def fit(self, X, y=None):
        self.fit_transform(X, y)
        return self

    def fit_transform(self, X, y=None):
        """Decode support once and keep the block already computed by sklearn."""
        imputer = (
            FunctionTransformer(_as_floats) if self.preserve_missing
            else SimpleImputer(keep_empty_features=self.keep_empty_features)
        )
        if self.categorical_indices is None and not hasattr(X, "columns"):
            if issparse(X):
                raise TypeError(
                    "The ordinal table encoder requires dense input. "
                    "Convert X to a dense array, e.g. with X.toarray()."
                )
            try:
                np.asarray(X).astype(np.float64, copy=False)
            except (ValueError, TypeError) as e:
                raise type(e)(
                    "NumPy arrays passed to the ordinal encoder must be castable to a numeric dtype, "
                    f"but casting to float64 failed with: {e}. "
                    "Pass categorical or string columns in a pandas DataFrame."
                ) from None
            self.tfm_ = imputer
        else:
            cat_pos, numeric_pos = self._columns(X)
            missing = np.nan if self.preserve_missing else -1
            encoder = OrdinalEncoder(
                dtype=np.float64 if self.preserve_missing else np.int64,
                handle_unknown="use_encoded_value",
                unknown_value=missing, encoded_missing_value=missing,
            )
            if self.preserve_missing:
                encoder = Pipeline([
                    ("missing", FunctionTransformer(_as_categories)),
                    ("ordinal", encoder),
                ])
            categorical = ("categorical", encoder, cat_pos)
            numeric = ("continuous", imputer, numeric_pos)
            self.tfm_ = ColumnTransformer(
                [numeric, categorical] if self.numeric_first else [categorical, numeric]
            )
        values = self.tfm_.fit_transform(X.host_array() if isinstance(X, TabTensor) else X)
        # Densely encoded input uses only an imputer. Mixed-column pipelines can
        # reorder or drop columns, so describe the output rather than the input.
        positions = getattr(self.tfm_, "output_indices_", {}).get("categorical", slice(0))
        self.categorical_mask_ = np.zeros(values.shape[1], dtype=bool)
        self.categorical_mask_[positions] = True
        if self.verbose and isinstance(X, pd.DataFrame) and hasattr(self.tfm_, "transformers_"):
            for name, tfm, pos in self.tfm_.transformers_:
                if tfm != "drop":
                    print(f"Columns classified as {name}: {list(X.columns[pos])}")
        return values

    def transform(self, X):
        """Transform features using the fitted transformer."""
        check_is_fitted(self, "tfm_")
        return self.tfm_.transform(X.host_array() if isinstance(X, TabTensor) else X)

    def tensor_values(self, frame, schema):
        """Replay the fitted category order and missing-value policy on the input device."""

        if not isinstance(self.tfm_, ColumnTransformer):
            columns = schema.columns
            imputer = self.tfm_
            vocabs = {}
        else:
            blocks = {k: (op, pos) for k, op, pos in self.tfm_.transformers_}
            imputer, positions = blocks["continuous"]
            columns = [schema.columns[i] for i in positions]
            encoder, categories = blocks["categorical"]
            if isinstance(encoder, Pipeline):
                encoder = encoder.named_steps["ordinal"]
            vocabs = {
                schema.columns[i]: pd.Index(vocab).dropna()
                for i, vocab in zip(categories, getattr(encoder, "categories_", ()), strict=True)
            }
        fill = None
        if columns and not self.preserve_missing:
            fill = imputer.statistics_
            if not self.keep_empty_features:
                keep = ~np.isnan(fill)
                columns = [c for c, use in zip(columns, keep, strict=True) if use]
                fill = fill[keep]
        return ordinal_values(
            frame, columns, vocabs, fill=fill, numeric_first=self.numeric_first,
            missing=torch.nan if self.preserve_missing else -1,
        )


def ordinal_input(frame, schema):
    if isinstance(frame, TabTensor):
        return frame.with_categorical_columns(schema.categorical)
    if isinstance(frame, np.ndarray):
        return frame
    encoded = frame.copy(deep=False)
    for col in schema.categorical:
        encoded[col] = encoded[col].astype("category")
    return encoded.set_axis(range(len(schema.columns)), axis=1)


def fit_ordinal_table(encoder, frame, schema, *, tensor=False):
    """Fit on typed values before crossing the optional sklearn array boundary."""
    if (
        isinstance(frame, TabTensor) and frame.supports_numeric_encoding
        and encoder.keep_empty_features and not encoder.numeric_first
        and encoder.categorical_indices is None
    ):
        encoder = TensorOrdinalEncoder(frame, schema, preserve_missing=encoder.preserve_missing)
        return encoder, encode_ordinal_table(encoder, frame, schema, tensor=tensor)
    return encoder, encoder.fit_transform(ordinal_input(frame, schema))


def encode_ordinal_table(encoder, frame, schema, *, tensor):
    """Encode an aligned query with the same support vocabulary and output layout."""
    if isinstance(encoder, TensorOrdinalEncoder):
        if isinstance(frame, pd.DataFrame):
            frame = TabTensor.from_pandas(frame)
        elif isinstance(frame, np.ndarray):
            frame = TabTensor.from_tensor(torch.as_tensor(frame), columns=schema.columns)
        values = encoder.query_tensor(frame)
        return values if tensor else values.detach().cpu().numpy()
    if tensor:
        return encoder.tensor_values(frame, schema)
    return encoder.transform(ordinal_input(frame, schema))


class OrdinalFrameEncoder:
    """Encode categories and mean-impute numerical columns using only fitted rows."""

    def __init__(self, frame, schema, *, encoder=None):
        self.schema = schema
        self.encoder = (
            TransformToNumerical().fit(ordinal_input(frame, schema)) if encoder is None else encoder
        )
        self.width = (
            frame.shape[1] if isinstance(frame, np.ndarray)
            else sum(len(cols) for _, op, cols in self.encoder.tfm_.transformers_ if op != "drop")
        )

    @classmethod
    def fit_transform(cls, frame, schema):
        """Return the fitted state and the already encoded support rows separately."""
        encoder = TransformToNumerical()
        values = encoder.fit_transform(ordinal_input(frame, schema))
        return cls(frame, schema, encoder=encoder), values

    @classmethod
    def fit_views(cls, frame, schema):
        """Keep mixed tensor input typed until the fitted numerical views are applied."""
        if isinstance(frame, TabTensor) and frame.supports_numeric_encoding:
            encoder = TensorOrdinalEncoder(frame, schema)
            return encoder, encoder.query_tensor(frame).detach()
        return cls.fit_transform(frame, schema)

    @classmethod
    def fit_optional(cls, frame, schema, preprocessing):
        """Return the fitted input encoder and its frame for the requested recipe."""
        if preprocessing is None or preprocessing.input_encoding == "family":
            return None, frame
        if isinstance(frame, TabTensor) and frame.supports_numeric_encoding:
            encoder = TensorOrdinalEncoder(frame, schema)
            return encoder, encoder.transform(frame)
        encoder, values = cls.fit_transform(frame, schema)
        return encoder, pd.DataFrame(values, index=frame.index)

    def transform(self, x):
        return self._transform_frame(self.schema.align(x))

    def transform_tensor(self, frame):
        """Apply the existing support vocabulary and imputer to numerical tensors."""
        return TabTensor.from_tensor(self.encoder.tensor_values(frame, self.schema))

    def query_tensor(self, x):
        return self.encoder.tensor_values(self.schema.tensor_query(x), self.schema)

    def query_values(self, x):
        if isinstance(x, TabTensor) and x.supports_numeric_encoding and len(x):
            return self.query_tensor(x)
        return self.transform_array(x).astype(float, copy=False)

    def transform_array(self, x):
        """Return numeric features without reconstructing a frame for array consumers."""
        return self._transform_values(self.schema.align_array(x, preserve_mixed=True))

    def _transform_values(self, frame):
        if not len(frame):
            return np.empty((0, self.width))
        return self.encoder.transform(ordinal_input(frame, self.schema))

    def _transform_frame(self, frame):
        return pd.DataFrame(self._transform_values(frame), index=frame.index)


def varying_feature_mask(X, threshold=1, *, keep_missing=False, keep_one=True):
    """Find nonconstant features without sorting each column in the common case."""
    if len(X) <= threshold:
        return np.ones(X.shape[1], dtype=bool)
    if threshold == 1:
        # Finite-only recipes validate first. For missing-aware recipes even
        # a single NaN makes an otherwise constant column informative.
        keep = (X != X[:1]).any(axis=0)
        if isinstance(keep, torch.Tensor):
            # Only the mask is needed on the host for the member permutations.
            keep = keep.cpu().numpy()
    else:
        keep = np.array([
            (keep_missing and np.isnan(col).any()) or np.unique(col).size > threshold
            for col in X.T
        ])
    if keep_one and keep.size and not keep.any():
        keep[0] = True
    return keep


class _ColumnTransform(TransformerMixin, BaseEstimator):
    allow_nan = False

    def _validate(self, X, *, reset=True):
        return validate_data(self, X, reset=reset, **(_ALLOW_NAN if self.allow_nan else {}))


class UniqueFeatureFilter(_ColumnTransform):
    """Filter that removes features with only one unique value in the training set."""

    keep_one = True

    def __init__(self, threshold: int = 1):
        self.threshold = threshold

    def fit(self, X, y=None):
        """Learn which features to keep based on unique value counts."""
        if isinstance(X, torch.Tensor) and self.threshold == 1:
            self.n_features_in_ = X.shape[1]
            if not self.allow_nan and not torch.isfinite(X).all():
                raise ValueError("Expected finite features after imputation")
        else:
            X = self._validate(X)

        self.features_to_keep_ = varying_feature_mask(
            X, self.threshold, keep_missing=self.allow_nan, keep_one=self.keep_one
        )
        self.n_features_out_ = np.sum(self.features_to_keep_)

        return self

    def transform(self, X):
        """Filter features according to unique value counts."""
        check_is_fitted(self)
        if isinstance(X, torch.Tensor):
            return X[:, self.features_to_keep_]
        X = self._validate(X, reset=False)

        return X[:, self.features_to_keep_]


class OutlierRemover(_ColumnTransform):
    """Transformer that clips extreme values based on training data distribution."""

    def __init__(self, threshold: float = 4.0):
        self.threshold = threshold

    @staticmethod
    def _moments(X):
        std = np.nanstd(X, axis=0, ddof=1 if X.shape[0] > 1 else 0)
        return np.nanmean(X, axis=0), np.maximum(std, 1e-6)

    def fit(self, X, y=None):
        """Refit column bounds after excluding observations outside the first interval."""
        X = self._validate(X)
        mean, std = self._moments(X)
        radius = self.threshold * std
        clean = X.copy()
        clean[(X < mean - radius) | (X > mean + radius)] = np.nan
        self.means_, self.stds_ = self._moments(clean)
        self.lower_bounds_ = self.means_ - self.threshold * self.stds_
        self.upper_bounds_ = self.means_ + self.threshold * self.stds_
        return self

    def transform(self, X):
        """Clip values based on learned bounds with log-based adjustments."""
        check_is_fitted(self)
        X = self._validate(X, reset=False)
        X = np.maximum(-np.log1p(np.abs(X)) + self.lower_bounds_, X)
        X = np.minimum(np.log1p(np.abs(X)) + self.upper_bounds_, X)

        return X


class CustomStandardScaler(_ColumnTransform):
    """Custom implementation of standard scaling with clipping."""

    def __init__(
        self, clip_min: float = -100, clip_max: float = 100, epsilon: float = 1e-6
    ):
        self.clip_min = clip_min
        self.clip_max = clip_max
        self.epsilon = epsilon

    def _moments(self, X):
        return np.mean(X, axis=0), np.std(X, axis=0) + self.epsilon

    def fit(self, X, y=None):
        """Compute the mean and std to be used for scaling."""
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        self.mean_, self.scale_ = self._moments(self._validate(X))
        return self

    def transform(self, X):
        """Standardize features by removing the mean and scaling to unit variance."""
        if len(X.shape) == 1:
            is_vector = True
            X = X.reshape(-1, 1)
        else:
            is_vector = False

        check_is_fitted(self)
        X = self._validate(X, reset=False)

        X_scaled = (X - self.mean_) / self.scale_
        X_clipped = np.clip(X_scaled, self.clip_min, self.clip_max)

        return X_clipped.reshape(-1) if is_vector else X_clipped

    def inverse_transform(self, X):
        """Scale back the data to the original representation."""
        if len(X.shape) == 1:
            is_vector = True
            X = X.reshape(-1, 1)
        else:
            is_vector = False

        check_is_fitted(self)
        X = self._validate(X, reset=False)
        X_out = X * self.scale_ + self.mean_

        return X_out.reshape(-1) if is_vector else X_out


class RTDLQuantileTransformer(BaseEstimator, TransformerMixin):
    """Quantile transformer adapted for tabular deep learning models."""

    def __init__(
        self,
        noise: float = 1e-3,
        n_quantiles: int = 1000,
        subsample: int = 1_000_000_000,
        output_distribution: str = "normal",
        random_state: Optional[int] = None,
    ):
        self.noise = noise
        self.n_quantiles = n_quantiles
        self.subsample = subsample
        self.output_distribution = output_distribution
        self.random_state = random_state

    def fit(self, X, y=None):
        """Fit the quantile transformer to training data with optional noise addition."""
        # Calculate the number of quantiles based on data size
        n_quantiles = max(min(X.shape[0] // 30, self.n_quantiles), 10)

        # Initialize QuantileTransformer
        normalizer = QuantileTransformer(
            output_distribution=self.output_distribution,
            n_quantiles=n_quantiles,
            subsample=self.subsample,
            random_state=self.random_state,
        )

        # Add noise if required
        X_modified = self._add_noise(X) if self.noise > 0 else X

        # Fit the normalizer
        normalizer.fit(X_modified)

        # Show that it's fitted
        self.normalizer_ = normalizer

        return self

    def transform(self, X, y=None):
        """Transform data using the fitted quantile transformer."""
        check_is_fitted(self)
        return self.normalizer_.transform(X)

    def _add_noise(self, X):
        """Add noise to the input data proportional to feature standard deviations."""
        stds = np.std(X, axis=0, keepdims=True)
        noise_std = self.noise / np.maximum(stds, self.noise)
        rng = np.random.default_rng(self.random_state)
        X_noisy = X + noise_std * rng.standard_normal(X.shape)
        return X_noisy


def yeo_johnson_array(X, lambdas, block_cells=1 << 20):
    """Apply fitted column exponents without moving NumPy query batches to a GPU."""
    # Both adjacent sklearn stages use NumPy. Stay on the host and avoid
    # creating a CPU thread team for every operation on a small query.
    out = np.empty_like(X)
    rows = max(1, block_cells // X.shape[1])
    for start in range(0, len(X), rows):
        x = X[start : start + rows]
        exponent = np.where(x >= 0, lambdas, 2 - lambdas)
        magnitude = np.log1p(np.abs(x))
        # At lambda=0 (positive) and lambda=2 (negative) the limit is log1p.
        nonzero = np.abs(exponent) >= np.finfo(exponent.dtype).eps
        np.divide(np.expm1(exponent * magnitude), exponent, out=magnitude, where=nonzero)
        np.copysign(magnitude, x, out=out[start : start + rows])
    return out


class BatchedYeoJohnson:
    """Fit independent columns on the execution device, keep fitted state on CPU."""

    _block_cells = 1 << 20

    def __init__(self, device):
        self.device = device

    def fit_lambdas(self, X, *, solver=None, block_cells=None):
        """Fit one exponent per column, preserving the support's layout and precision."""
        from .power import fit_power_lambdas

        # Bound the FP64 search workspace without sampling rows or dropping columns.
        width = max(1, (block_cells or self._block_cells) // len(X))
        lambdas = np.empty(X.shape[1], dtype=X.dtype)
        for start in range(0, X.shape[1], width):
            cols = slice(start, start + width)
            values = torch.as_tensor(X[:, cols], device=self.device)
            powers = (
                fit_power_lambdas(values, search_dtype=torch.float64)
                if solver is None else solver(values)
            )
            lambdas[cols] = powers.cpu().numpy().ravel()
        return lambdas

    def fit_transform(self, X, *, lambdas=None):
        self.lambdas_ = self.fit_lambdas(X) if lambdas is None else lambdas
        self.scaler_ = StandardScaler(copy=False)
        return self.scaler_.fit_transform(yeo_johnson_array(X, self.lambdas_, self._block_cells))

    def transform(self, X):
        return self.scaler_.transform(yeo_johnson_array(X, self.lambdas_, self._block_cells))


class StandardizedArrayView(_ColumnTransform):
    """Views of the same support can share the scaler, never their fitted output."""

    scaler_class = CustomStandardScaler
    promote_float16 = True

    def fit(self, X, y=None):
        return self.fit_standardized(self.standardize_support(X))

    def standardize_support(self, X):
        X = self._validate(X)
        if self.promote_float16 and X.dtype == np.float16:
            X = X.astype(np.float32)
        scaler = self.scaler_class()
        return scaler, scaler.fit_transform(X), X.dtype

    def fit_standardized(self, support):
        self.standard_scaler_, scaled, dtype = support
        self.n_features_in_ = scaled.shape[1]
        self._fit_scaled(scaled, dtype)
        return self


class PreprocessingPipeline(StandardizedArrayView):
    """Preprocessing pipeline for tabular data."""

    finite_bound = None

    def __init__(
        self,
        normalization_method: str = "power",
        outlier_threshold: float = 4.0,
        random_state: Optional[int] = None,
        power_device=None,
    ):
        self.power_device = power_device
        self.normalization_method = normalization_method
        self.outlier_threshold = outlier_threshold
        self.random_state = random_state

    def _fit_scaled(self, X_scaled, dtype):
        if self.normalization_method != "none":
            if self.normalization_method == "power":
                self.normalizer_ = (
                    PowerTransformer(method="yeo-johnson", standardize=True)
                    if getattr(self, "power_device", None) is None
                    else BatchedYeoJohnson(self.power_device)
                )
            elif self.normalization_method == "quantile":
                self.normalizer_ = QuantileTransformer(
                    output_distribution="normal", random_state=self.random_state
                )
            elif self.normalization_method == "quantile_rtdl":
                self.normalizer_ = Pipeline(
                    [
                        (
                            "quantile_rtdl",
                            RTDLQuantileTransformer(
                                output_distribution="normal",
                                random_state=self.random_state,
                            ),
                        ),
                        ("std", StandardScaler()),
                    ]
                )
            elif self.normalization_method == "robust":
                self.normalizer_ = RobustScaler(unit_variance=True)
            else:
                raise ValueError(
                    f"Unknown normalization method: {self.normalization_method}"
                )

            self.X_min_ = np.min(X_scaled, axis=0, keepdims=True)
            self.X_max_ = np.max(X_scaled, axis=0, keepdims=True)
            X_normalized = self.normalizer_.fit_transform(X_scaled)
        else:
            self.normalizer_ = None
            X_normalized = X_scaled

        if self.finite_bound is not None:
            X_normalized = np.clip(X_normalized, -self.finite_bound, self.finite_bound)
        self.outlier_remover_ = OutlierRemover(threshold=self.outlier_threshold)
        self.X_transformed_ = self.outlier_remover_.fit_transform(X_normalized)

    def transform_tensor(self, query):
        """Replay the fitted scaler, normalization and clipping with query gradients."""
        from .power import yeo_johnson_transform

        scale = self.standard_scaler_
        x = (query - query.new_tensor(scale.mean_)) / query.new_tensor(scale.scale_)
        x = x.clamp(scale.clip_min, scale.clip_max)
        norm = self.normalizer_
        if isinstance(norm, (PowerTransformer, BatchedYeoJohnson)):
            scaler = norm.scaler_ if isinstance(norm, BatchedYeoJohnson) else norm._scaler
            x = yeo_johnson_transform(x, x.new_tensor(norm.lambdas_))
            x = (x - x.new_tensor(scaler.mean_)) / x.new_tensor(scaler.scale_)
        elif isinstance(norm, RobustScaler):
            x = (x - x.new_tensor(norm.center_)) / x.new_tensor(norm.scale_)
        elif isinstance(norm, QuantileTransformer):
            x = normal_ranks_tensor(x, norm)
        elif self.normalization_method == "quantile_rtdl":
            x = normal_ranks_tensor(x, norm["quantile_rtdl"].normalizer_)
            scaler = norm["std"]
            x = (x - x.new_tensor(scaler.mean_)) / x.new_tensor(scaler.scale_)
        elif norm is not None:
            raise NotImplementedError(
                f"Tensor queries do not support fitted {self.normalization_method!r} views. "
                "Fit with preprocessing={'backend': 'torch'} for differentiable views."
            )
        clip = self.outlier_remover_
        if self.finite_bound is not None:
            x = x.clamp(-self.finite_bound, self.finite_bound)
        x = torch.maximum(x.new_tensor(clip.lower_bounds_) - x.abs().log1p(), x)
        return torch.minimum(x.new_tensor(clip.upper_bounds_) + x.abs().log1p(), x)

    def transform(self, X):
        """Apply the preprocessing pipeline."""
        check_is_fitted(self)
        X = validate_data(self, X, reset=False, copy=True)
        if self.promote_float16 and X.dtype == np.float16:
            X = X.astype(np.float32)
        # Standard scaling
        X = self.standard_scaler_.transform(X)
        # Normalization
        if self.normalizer_ is not None:
            try:
                # this can fail in rare cases if there is an outlier in X that was not present in fit()
                X = self.normalizer_.transform(X)
            except ValueError:
                # clip values to train min/max
                X = np.clip(X, self.X_min_, self.X_max_)
                X = self.normalizer_.transform(X)
        # Outlier removal
        if self.finite_bound is not None:
            X = np.clip(X, -self.finite_bound, self.finite_bound)
        X = self.outlier_remover_.transform(X)

        return X


def normal_ranks_tensor(values, fitted):
    """Interpolate both sides of ties and clip the tails like QuantileTransformer."""
    from .numerical import rank_probabilities

    x = values.double().T
    knots = x.new_tensor(fitted.quantiles_.T).contiguous()
    levels = x.new_tensor(fitted.references_).expand_as(knots)
    lower = rank_probabilities(x, knots, levels, right_ties=True)
    upper = -rank_probabilities(-x, -knots.flip(-1), -levels.flip(-1), right_ties=True)
    # sklearn writes the interpolated probabilities back into the input dtype.
    # Even the endpoint comparisons depend on how x +/- eps rounds in float32.
    p = (0.5 * (lower + upper)).to(values).double()
    eps = 1e-7
    p = p.masked_fill(values.T + eps > knots[:, -1:], 1)
    p = p.masked_fill(values.T - eps < knots[:, :1], 0)
    bound = eps - np.spacing(1.0)
    return torch.special.ndtri(p.clamp(bound, 1 - bound)).T.to(values)

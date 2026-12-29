"""Public task and prediction objects, plus schema checks shared by the families."""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import torch
from scipy.sparse import issparse
from sklearn.utils.multiclass import check_classification_targets

from .distributions import (
    PredictiveDistribution,
    row_values,
    sampling_args,
    search_rows,
    tempered_probabilities,
)
from .tab_tensor import TabTensor, is_cuda_table

if TYPE_CHECKING:
    from .ensemble.mixture import RegressionMixture


@dataclass(frozen=True)
class TabTask:
    x_context: object
    y_context: object
    x_query: object
    categorical_columns: tuple | None = None
    y_query: object | None = None


def class_probabilities(values, n_classes, *, rows=None):
    """Validate class probabilities at their source precision before pooling."""
    if np.ma.is_masked(values):
        raise ValueError("Probabilities must not contain masked values.")
    raw = np.asarray(values)
    if (
        raw.ndim != 2
        or raw.shape[1] != n_classes
        or (rows is not None and len(raw) != rows)
    ):
        raise ValueError("Expected one probability per row and fitted class.")
    if raw.dtype.kind not in "iuf" or not np.isfinite(raw).all():
        raise ValueError("Probabilities must contain finite real numbers.")
    eps = np.finfo(raw.dtype).eps if raw.dtype.kind == "f" else 0
    if np.any((raw < 0) | (raw > 1)) or not np.allclose(
        raw.sum(axis=1, dtype=float), 1, rtol=0, atol=max(1e-5, eps)
    ):
        raise ValueError("Probabilities must be in [0, 1] and each row must sum to 1.")
    return raw.astype(float, copy=False)


@dataclass(frozen=True)
class ClassificationPrediction:
    probabilities: np.ndarray
    classes: np.ndarray
    distribution_kind = "categorical"

    @property
    def labels(self):
        return self.classes[self.probabilities.argmax(axis=1)]

    @property
    def point(self):
        """Predicted labels, in the same order as the query rows."""
        return self.labels

    def _law(self):
        labels = pd.Index(self.classes)
        if not len(labels) or not labels.is_unique or labels.hasnans:
            raise ValueError("Expected distinct, non-missing class labels")
        p = class_probabilities(self.probabilities, len(labels))
        return labels, p / p.sum(axis=1, keepdims=True)

    def log_prob(self, y):
        """Log mass of the original labels, with -inf for unseen classes."""
        labels, p = self._law()
        values, squeeze = row_values(np.asarray(y, dtype=object), len(p))
        indices = labels.get_indexer(values.ravel()).reshape(values.shape)
        mass = p[np.arange(len(p))[:, None], indices]
        with np.errstate(divide="ignore"):
            out = np.log(np.where(indices < 0, 0, mass))
        return out[:, 0] if squeeze else out

    def sample(self, n=1, *, random_state=None, temperature=1.0):
        """Draw original class labels shaped [draws, rows]."""
        rng, temperature = sampling_args(n, random_state, temperature)
        labels, p = self._law()
        cumulative = tempered_probabilities(p, temperature).cumsum(axis=1)
        cumulative[:, -1] = 1
        indices = search_rows(cumulative, rng.random((len(p), n)), "right")
        return labels.to_numpy()[indices.T]


def predict_point(predictor, x, **options):
    """Return regression point predictions, using a family's cheaper path when available."""
    if options.keys() == {"query_batch_size"}:
        batched = getattr(predictor, "predict_point_batched", None)
        if batched is not None:
            return batched(x, **options)
    method = getattr(predictor, "predict_point", None)
    if method is not None and not options:
        return method(x)
    prediction = predictor.predict(x, **options)
    if isinstance(prediction, ClassificationPrediction):
        raise ValueError("Point prediction requires a regression model")
    # Distribution objects carry per-row means. Arrays expose a reduction method.
    mean = getattr(prediction, "mean", None)
    return prediction if mean is None or callable(mean) else mean


def _array(x):
    if isinstance(x, torch.Tensor):
        values = x.detach().cpu()
        if values.dtype == torch.bfloat16:
            values = values.float()
        return values.numpy()
    return np.asarray(x)


def _feature_table(x, preserve_tensor):
    """Validate without moving device-backed tables or copying a named frame."""
    named = isinstance(x, (pd.DataFrame, TabTensor))
    if isinstance(x, TabTensor):
        if x.is_complex:
            raise ValueError("Complex data not supported")
        if not preserve_tensor:
            x = x.to_pandas()
    elif isinstance(x, pd.DataFrame):
        if any(pd.api.types.is_complex_dtype(dt) for dt in x.dtypes):
            raise ValueError("Complex data not supported")
    else:
        if issparse(x) or (isinstance(x, torch.Tensor) and x.layout != torch.strided):
            raise TypeError("Sparse input is not supported. Pass a dense table.")
        array = x if isinstance(x, torch.Tensor) else np.asarray(x)
        if array.ndim != 2:
            raise ValueError(
                "Features must be a two-dimensional table. Reshape your data."
            )
        if (
            array.is_complex()
            if isinstance(array, torch.Tensor)
            else np.iscomplexobj(array)
        ):
            raise ValueError("Complex data not supported")
        if (
            preserve_tensor
            and isinstance(array, torch.Tensor)
            and array.shape[1]
            and array.dtype != torch.bool
        ):
            x = TabTensor.from_tensor(array.detach())
        else:
            x = pd.DataFrame(_array(array)).infer_objects()
    return named, x


@dataclass(frozen=True)
class TabSchema:
    columns: tuple
    named: bool
    categorical: tuple

    @classmethod
    def fit(cls, x, categorical_columns=None, *, preserve_tensor=False):
        named, frame = _feature_table(x, preserve_tensor)
        if not len(frame):
            raise ValueError("Context needs at least one row (got 0 samples)")
        if not frame.shape[1]:
            raise ValueError(
                f"0 feature(s) (shape={frame.shape}) while a minimum of 1 is required."
            )
        if isinstance(frame, pd.DataFrame) and not frame.columns.is_unique:
            raise ValueError("Context needs unique column names")
        if categorical_columns is not None:
            categorical = tuple(categorical_columns)
        elif isinstance(frame, TabTensor):
            categorical = tuple(
                c for c, kind in frame.types.items() if kind != "numerical"
            )
        else:
            categorical = tuple(
                c
                for c, dt in frame.dtypes.items()
                if not pd.api.types.is_numeric_dtype(dt)
                or pd.api.types.is_bool_dtype(dt)
            )
        if not set(categorical).issubset(frame.columns):
            raise ValueError("Unknown categorical column")
        return cls(tuple(frame.columns), named, categorical), frame

    @classmethod
    def fit_array(cls, x, categorical_columns=None, *, positional=False, preserve_mixed=False):
        """Validate named columns before passing numeric tensors to CPU recipes."""
        schema, frame = cls.fit(x, categorical_columns, preserve_tensor=True)
        return schema, schema._array_input(frame, positional, preserve_mixed)

    def align_array(self, x, *, positional=False, preserve_mixed=False, keep_device=False):
        frame = self.align(x, preserve_tensor=True)
        if keep_device and is_cuda_table(frame):
            return frame
        return self._array_input(frame, positional, preserve_mixed)

    def tensor_query(self, x):
        """Interpret a dense query in fitted column order without detaching it."""
        if isinstance(x, torch.Tensor):
            if x.ndim != 2 or x.shape[1] != len(self.columns) or not x.is_floating_point():
                raise ValueError(f"Expected a floating query of shape [rows, {len(self.columns)}]")
            x = TabTensor.from_tensor(x, columns=self.columns)
        if not isinstance(x, TabTensor):
            raise TypeError("predict_tensor expects a torch.Tensor or TabTensor")
        if not len(x):
            raise ValueError("predict_tensor needs at least one query row")
        if x.is_complex or not x.supports_numeric_encoding:
            raise ValueError("Tensor queries require numerical or categorical columns")
        if x.columns != self.columns:
            if set(x.columns) != set(self.columns):
                raise ValueError("Query columns do not match context columns")
            x = x.select_columns(self.columns)
        return x

    def _array_input(self, frame, positional, preserve_mixed):
        if isinstance(frame, TabTensor):
            if frame.supports_numeric_encoding:
                if not self.categorical and frame.is_numerical:
                    return frame.numeric_array()
                if preserve_mixed:
                    return frame
            frame = frame.to_pandas()
        return frame.set_axis(range(len(self.columns)), axis=1) if positional else frame

    def align(self, x, *, preserve_tensor=False, estimator="TabSchema"):
        named, frame = _feature_table(x, preserve_tensor)
        if self.named != named:
            raise ValueError(
                "Use the same named or positional input format as the context"
            )
        if frame.shape[1] != len(self.columns):
            raise ValueError(
                f"X has {frame.shape[1]} features, but {estimator} is expecting "
                f"{len(self.columns)} features as input. Query columns do not match context columns"
            )
        if tuple(frame.columns) == self.columns:
            return frame
        if set(frame.columns) != set(self.columns):
            raise ValueError("Query columns do not match context columns")
        if isinstance(frame, TabTensor):
            return frame.select_columns(self.columns)
        return frame.loc[:, list(self.columns)]


def classification_labels(y, rows):
    labels = _array(y)
    if labels.ndim == 2 and labels.shape[1] == 1:
        labels = labels[:, 0]
    if labels.shape != (rows,) or pd.isna(labels).any():
        raise ValueError("Expected one non-missing classification label per row")
    return labels


def query_label_ids(y, rows, classes):
    """Map query labels to support class order without introducing new classes."""
    ids = pd.Index(classes).get_indexer(classification_labels(y, rows))
    if (ids < 0).any():
        raise ValueError("Query labels include a class absent from the context")
    return ids


def context_labels(y, rows):
    labels = classification_labels(y, rows)
    if len(pd.unique(labels)) < 2:
        raise ValueError(
            "Classification requires at least two context classes, got one class"
        )
    return labels


def classification_targets(y, rows):
    """Validate class identities before converting labels to integer codes."""
    labels = context_labels(y, rows)
    if labels.dtype == object:
        labels = pd.Series(labels).infer_objects().to_numpy()
    if labels.dtype.kind == "f" and not np.isfinite(labels).all():
        raise ValueError("Classification labels must be finite.")
    if isinstance(y, (list, tuple)) and not np.array_equal(
        np.asarray(y, dtype=object).ravel(), labels
    ):
        raise ValueError("Label coercion would change class identities.")
    check_classification_targets(labels)
    return labels


def regression_targets(y, rows):
    values = _array(y)
    if values.shape == (rows, 1):
        values = values[:, 0]
    if values.shape != (rows,) or not np.isfinite(values.astype(float)).all():
        raise ValueError("Expected one finite regression target per row")
    return values.astype(float)


DEFAULT_QUANTILES = (0.1, 0.5, 0.9)


def quantile_levels(levels):
    levels = tuple(float(p) for p in levels)
    if (
        not levels
        or any(not 0 < p < 1 for p in levels)
        or len(set(levels)) != len(levels)
    ):
        raise ValueError("Expected distinct quantile levels strictly between 0 and 1")
    return levels


@dataclass(frozen=True)
class RegressionPrediction:
    """Released point and quantile estimates with an optional full predictive law."""

    mean: np.ndarray
    quantiles: np.ndarray
    levels: tuple[float, ...]
    distribution: "PredictiveDistribution | RegressionMixture | None" = field(default=None, repr=False)

    @property
    def point(self):
        """Point predictions in the original target units."""
        return self.mean

    def __post_init__(self):
        if self.mean.ndim != 1 or self.quantiles.shape != (
            len(self.mean),
            len(self.levels),
        ):
            raise ValueError(
                "Expected a mean per row and one column per quantile level"
            )
        if self.distribution is not None and len(self.distribution) != len(self.mean):
            raise ValueError("Expected one distribution per prediction row")

    @classmethod
    def from_quantile_grid(cls, output, levels, *, tails="clip"):
        """Decode a head whose Q outputs represent ranks 1/(Q+1), ..., Q/(Q+1)."""
        levels = quantile_levels(levels)
        if output.ndim != 2 or output.size(-1) == 0:
            raise ValueError(
                "Expected a non-empty quantile grid for each prediction row"
            )
        raw = output.detach().float()
        count = raw.size(-1)
        if tails == "exponential":
            from .postprocessing import QuantileToDistribution

            dist = QuantileToDistribution(count)(raw)
            values = dist.icdf(raw.new_tensor(levels)).cpu().numpy()
            return cls(raw.mean(-1).cpu().numpy(), values, levels)
        if tails == "error" and (
            min(levels) < 1 / (count + 1) or max(levels) > count / (count + 1)
        ):
            raise ValueError("Requested quantile level lies outside the model grid")
        if tails not in ("error", "clip"):
            raise ValueError(f"Unknown quantile tail policy {tails!r}")
        index = np.clip(np.asarray(levels) * (count + 1) - 1, 0, count - 1)
        lo, hi = np.floor(index).astype(int), np.ceil(index).astype(int)
        lower, upper = raw[:, lo].cpu().numpy(), raw[:, hi].cpu().numpy()
        quantiles = lower + (index - lo) * (upper - lower)
        return cls(raw.mean(-1).cpu().numpy(), quantiles, levels)

    def as_distribution(self):
        if self.distribution is not None:
            return self.distribution
        if len(self.levels) == 0:
            raise ValueError("This regressor returned point estimates only")
        return PredictiveDistribution.from_quantiles(self.levels, self.quantiles)

    @property
    def distribution_kind(self):
        if self.distribution is None and len(self.levels) == 0:
            return None
        return self.as_distribution().kind

    def median(self):
        return self.quantile(0.5)

    def mode(self):
        return self.as_distribution().mode()

    def std(self):
        return np.sqrt(self.variance())

    def quantile(self, level):
        """Keep requested model quantiles, interpolating only additional levels."""
        q = np.asarray(level, dtype=float)
        if q.ndim == 0:
            if q in self.levels:
                return self.quantiles[:, self.levels.index(q)]
            return self.as_distribution().quantile(q)
        if q.ndim != 1:
            raise ValueError("Expected a scalar or a vector of quantile levels")
        indices = pd.Index(self.levels).get_indexer(q)
        known = indices >= 0
        if known.all():
            return self.quantiles[:, indices]
        result = np.empty((len(self.mean), len(q)))
        result[:, known] = self.quantiles[:, indices[known]]
        result[:, ~known] = self.as_distribution().quantile(q[~known])
        return result

    def cdf(self, y, *, side="right"):
        return self.as_distribution().cdf(y, side=side)

    def log_prob(self, y):
        return self.as_distribution().log_prob(y)

    def sample(self, n=1, *, random_state=None, temperature=1.0):
        return self.as_distribution().sample(n, random_state=random_state, temperature=temperature)

    def variance(self):
        return self.as_distribution().variance()

    def expected_improvement(self, best_f, *, maximize=True):
        return self.as_distribution().expected_improvement(best_f, maximize=maximize)

    def probability_of_improvement(self, best_f, *, maximize=True):
        return self.as_distribution().probability_of_improvement(best_f, maximize=maximize)

    def interval(self, lower=0.1, upper=0.9):
        if lower >= upper:
            raise ValueError("Expected lower < upper")
        return self.quantile((lower, upper))


def concatenate_predictions(parts):
    """Reassemble query batches from the same fitted task in their original order."""
    first = parts[0]
    if len(parts) == 1:
        return first
    if isinstance(first, dict):
        return {key: np.concatenate([part[key] for part in parts]) for key in first}
    if isinstance(first, ClassificationPrediction):
        return ClassificationPrediction(
            np.concatenate([p.probabilities for p in parts]), first.classes
        )
    if isinstance(first, RegressionPrediction):
        laws = [p.distribution for p in parts]
        law = None if any(d is None for d in laws) else first.distribution.concatenate(laws)
        return RegressionPrediction(
            np.concatenate([p.mean for p in parts]),
            np.concatenate([p.quantiles for p in parts]),
            first.levels,
            law,
        )
    return np.concatenate(parts)

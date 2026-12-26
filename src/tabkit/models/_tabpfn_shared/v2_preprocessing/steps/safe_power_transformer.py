# Adapted from Prior Labs TabPFN 977c5c6b for TabKit.
#  Copyright (c) Prior Labs GmbH 2026.

"""The centered feature transform used by TabPFN v2 recipes."""

from __future__ import annotations

from typing import ClassVar

import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted
from typing_extensions import override

from ...scaling import (
    SafePowerTransformer as _SafePowerTransformer,
    _is_constant_feature,
    _yeojohnson_inverse_transform,
    _yeojohnson_normmax,
)


def _power_transform_from_log(
    log_y: np.ndarray | float, power: float
) -> np.ndarray | float:
    """Return ``(y^power - 1) / power`` given ``log(y)``, or ``log(y)`` for power 0.

    This is the Box-Cox transform of ``y``. Working from the log keeps it accurate
    for ``y`` close to 1.
    """
    if abs(power) < np.spacing(1.0):
        return log_y
    return np.expm1(power * log_y) / power


def _yeojohnson_centered_transform(
    x: np.ndarray, lmbda: float, log_mean: float
) -> np.ndarray:
    """Yeo-Johnson transform of ``x`` relative to the geometric mean, in float64.

    For x >= 0 the classic transform is::

        y = ((1 + x)^lambda - 1) / lambda

    In a column far from zero, such as a year, the power can be so small in every
    row that subtracting 1 rounds the differences between rows away. This function
    takes the power of a number close to 1 instead::

        ratio = (1 + x) / g
        y = (ratio^lambda - 1) / lambda

    Here g is the geometric mean of 1 + x over the fitted column. For a given
    lambda the result is the classic one shifted and scaled, so it is the same
    after standardization.

    Args:
        x: The values of one column.
        lmbda: The power, lambda.
        log_mean: log(g), stored by the fit as the mean of
            ``sign(x) * log(1 + |x|)``. With 0 the result is the classic transform.
    """
    x = np.asarray(x, dtype=np.float64)
    # Plain floats, so the result does not depend on the scalar types passed in.
    lmbda, log_mean = float(lmbda), float(log_mean)
    if log_mean < 0:
        # A mostly negative column is transformed as its mirror image. Yeo-Johnson
        # is symmetric: flipping the sign of x and replacing lambda by 2 - lambda
        # flips the sign of the result.
        return -_yeojohnson_centered_transform(-x, 2 - lmbda, -log_mean)

    nonnegative = x >= 0
    out = np.empty_like(x)
    out[nonnegative], out[~nonnegative] = _power_of_ratio(
        *_log_ratio(x, log_mean), lmbda, log_mean
    )
    return out


def _log_ratio(x: np.ndarray, log_mean: float) -> tuple[np.ndarray, np.ndarray]:
    """Step 1 of `_yeojohnson_centered_transform`, which does not depend on lambda.

    Returns the logs that step 2, `_power_of_ratio`, takes a power of: one array
    for the values x >= 0 and one for the other values. Expects ``log_mean >= 0``.
    """
    x_at_mean = np.expm1(log_mean)  # the x at which 1 + x equals g
    nonnegative = x >= 0

    # Values x >= 0:
    #
    # 1. ratio = (1 + x) / g, kept as its log.
    #    For a row near the mean, log(1 + x) and log(g) are almost equal, and
    #    subtracting them would lose the digits that tell rows apart. There the
    #    ratio is formed from x - x_at_mean instead, a subtraction that is exact
    #    when the two are within a factor of two (Sterbenz lemma). Far from the
    #    mean that route fails in turn, and the two logs are safe to subtract.
    x_pos = x[nonnegative]
    near_mean = (x_pos >= x_at_mean / 2) & (x_pos <= 2 * x_at_mean)
    distance = np.where(near_mean, (x_pos - x_at_mean) / (1 + x_at_mean), 0.0)
    log_ratio = np.where(near_mean, np.log1p(distance), np.log1p(x_pos) - log_mean)

    # Values x < 0 get the log that the classic formula takes a power of.
    return log_ratio, np.log1p(-x[~nonnegative])


def _power_of_ratio(
    log_ratio: np.ndarray, log_negative: np.ndarray, lmbda: float, log_mean: float
) -> tuple[np.ndarray, np.ndarray]:
    """Step 2 of `_yeojohnson_centered_transform`, from the two arrays of step 1."""
    # Values x >= 0:
    #
    # 2. y = (ratio^lambda - 1) / lambda.
    y_pos = _power_transform_from_log(log_ratio, lmbda)

    # Values x < 0. In a mostly positive column these lie across zero from the
    # rest, and the classic formula, -((1 - x)^(2 - lambda) - 1) / (2 - lambda),
    # is accurate for them. Compared with the classic result, step 1 scaled and
    # shifted the values above. The same scale and shift here make the two parts
    # join at x = 0.
    value_at_zero = _power_transform_from_log(-log_mean, lmbda)  # y at x = 0
    scale = np.exp(-lmbda * log_mean)
    classic = -_power_transform_from_log(log_negative, 2 - lmbda)
    return y_pos, value_at_zero + scale * classic


def _yeojohnson_centered_inverse_transform(
    z: np.ndarray, lmbda: float, log_mean: float
) -> np.ndarray:
    """Inverse of `_yeojohnson_centered_transform`: its steps undone in reverse.

    As `_yeojohnson_inverse_transform`, the result stays inside the range of the
    dtype of ``z``, so that extreme values neither overflow nor warn.
    """
    z = np.asarray(z)
    lmbda, log_mean = float(lmbda), float(log_mean)
    if log_mean < 0:
        # The mirror image, as in the transform.
        return -_yeojohnson_centered_inverse_transform(-z, 2 - lmbda, -log_mean)

    limit = np.finfo(z.dtype if np.issubdtype(z.dtype, np.floating) else float).max
    z = z.astype(np.float64)
    x_at_mean = np.expm1(log_mean)
    value_at_zero = _power_transform_from_log(-log_mean, lmbda)
    # The transform is increasing, so its value at x = 0 separates the two parts.
    nonnegative = z >= value_at_zero
    x = np.empty_like(z)

    # Values from x >= 0.
    #
    # Undo step 2: recover the log of the ratio from y.
    log_ratio = z[nonnegative]
    if abs(lmbda) >= np.spacing(1.0):
        log_ratio = np.log1p(lmbda * log_ratio) / lmbda
    # Undo step 1: recover x from the ratio. Written around x_at_mean, so that
    # rows near the mean keep their differences. The log of 1 + x is capped just
    # below the largest float, as in the classic inverse, so exp cannot overflow.
    log_max = np.log(np.finfo(np.float64).max)
    log_ratio = np.minimum(log_ratio, log_max - 4 * np.spacing(log_max) - log_mean)
    x[nonnegative] = x_at_mean + (1 + x_at_mean) * np.expm1(log_ratio)

    # Values from x < 0: undo the shift and the scale, then the classic formula.
    classic = (z[~nonnegative] - value_at_zero) * np.exp(lmbda * log_mean)
    x[~nonnegative] = _yeojohnson_inverse_transform(classic, lmbda)
    return np.clip(x, -limit, limit)


def _fit_yeojohnson_centered(x: np.ndarray) -> tuple[float, float]:
    """Fit one column: its maximum-likelihood lambda and the ``log_mean`` to store."""
    x = np.asarray(x[~np.isnan(x)], dtype=np.float64)  # missing values do not count
    if x.size == 0:
        return np.nan, 0.0
    # On a constant column the search would only fit rounding noise. Leave the
    # column unchanged: lambda = 1 with log_mean = 0 is the identity.
    if _is_constant_feature(x.var(), x.mean(), x.size):
        return 1.0, 0.0
    # The log of the geometric mean is the mean of the logs. Each log carries the
    # sign of its value, so that a mostly negative column gets a negative mean.
    log_mean = float(np.mean(np.sign(x) * np.log1p(np.abs(x))))

    # Step 1 of the transform does not depend on lambda, so the search computes it
    # once and repeats only step 2. A mostly negative column is searched as its
    # mirror image, as in the transform.
    mirrored = log_mean < 0
    x_mirrored = -x if mirrored else x
    logs = _log_ratio(x_mirrored, abs(log_mean))
    nonnegative = x_mirrored >= 0

    def log_likelihood(lmbda: float, data: np.ndarray) -> np.ndarray:
        # The Yeo-Johnson log-likelihood has two terms: one in the variance of the
        # transformed column and one in the sum of its logs (`_yeojohnson_llf`).
        # Dividing by the geometric mean makes the second term constant, so the
        # variance alone decides. A vanishing variance is reported as inf, as
        # there.
        y = np.empty_like(x)
        y[nonnegative], y[~nonnegative] = _power_of_ratio(
            *logs, 2 - lmbda if mirrored else lmbda, abs(log_mean)
        )
        var = y.var()
        if not var >= np.finfo(np.float64).tiny:
            return np.array(np.inf)
        return np.array(-data.size / 2 * np.log(var))

    # The same search, within the same bounds on lambda, as the classic fit.
    lmbda = _yeojohnson_normmax(x, log_likelihood=log_likelihood)
    return float(lmbda), log_mean


class SafePowerTransformer(_SafePowerTransformer):
    """Variant of PowerTransformer that uses the scipy yeo-johnson functions
    which have been fixed to avoid overflow issues.

    Args:
        method: The power transform method, as in `PowerTransformer`.
        standardize: Whether to standardize the transformed output.
        copy: Whether to copy the input.
        relative_to_geometric_mean: Whether to compute the Yeo-Johnson transform
            relative to each column's geometric mean instead of relative to zero.
            This keeps columns that are far from zero compared with their spread,
            such as years, from collapsing to a constant. The output differs from
            the classic transform by a shift and a scale per column, so it is the
            same once standardized. Off by default, which keeps the
            unstandardized output equal to scikit-learn's.

    Attributes:
        log_means_: With ``relative_to_geometric_mean``, the mean of
            ``sign(x) * log(1 + |x|)`` of each fitted column.
    """

    _parameter_constraints: ClassVar[dict] = {
        **_SafePowerTransformer._parameter_constraints,
        "relative_to_geometric_mean": ["boolean"],
    }

    def __init__(
        self,
        method: str = "yeo-johnson",
        *,
        standardize: bool = True,
        copy: bool = True,
        relative_to_geometric_mean: bool = False,
    ) -> None:
        super().__init__(method=method, standardize=standardize, copy=copy)
        self.relative_to_geometric_mean = relative_to_geometric_mean

    def _is_centered(self) -> bool:
        return self.relative_to_geometric_mean and self.method == "yeo-johnson"

    @override
    def _fit(
        self, X: np.ndarray, y: object = None, force_transform: bool = False
    ) -> np.ndarray:
        if not self._is_centered():
            return super()._fit(X, y, force_transform=force_transform)
        X = self._check_input(X, in_fit=True)
        if not self.copy and not force_transform:
            X = X.copy()  # `fit` must not change its input

        self.lambdas_ = np.empty(X.shape[1], dtype=X.dtype)
        self.log_means_ = np.zeros(X.shape[1])
        with np.errstate(invalid="ignore"):  # hide NaN warnings
            for i in range(X.shape[1]):
                lmbda, log_mean = _fit_yeojohnson_centered(X[:, i])
                self.lambdas_[i], self.log_means_[i] = lmbda, log_mean
                if self.standardize or force_transform:
                    # With the stored lambda, as `transform` does.
                    X[:, i] = _yeojohnson_centered_transform(
                        X[:, i], self.lambdas_[i], log_mean
                    )

        if self.standardize:
            self._scaler = StandardScaler(copy=False).set_output(transform="default")
            X = self._scaler.fit_transform(X)
        return X

    @override
    def transform(self, X: np.ndarray) -> np.ndarray:
        if not self._is_centered():
            return super().transform(X)
        check_is_fitted(self)
        X = self._check_input(X, in_fit=False, check_shape=True)
        with np.errstate(invalid="ignore"):  # hide NaN warnings
            for i in range(X.shape[1]):
                X[:, i] = _yeojohnson_centered_transform(
                    X[:, i], self.lambdas_[i], self.log_means_[i]
                )
        return self._scaler.transform(X) if self.standardize else X

    @override
    def inverse_transform(self, X: np.ndarray) -> np.ndarray:
        if not self._is_centered():
            return super().inverse_transform(X)
        check_is_fitted(self)
        X = self._check_input(X, in_fit=False, check_shape=True)
        if self.standardize:
            X = self._scaler.inverse_transform(X)
        with np.errstate(invalid="ignore"):  # hide NaN warnings
            for i in range(X.shape[1]):
                X[:, i] = _yeojohnson_centered_inverse_transform(
                    X[:, i], self.lambdas_[i], self.log_means_[i]
                )
        return X

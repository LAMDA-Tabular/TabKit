"""Conditional randomization of a held-out feature with a fixed statistic."""

from dataclasses import dataclass
from numbers import Integral

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ConditionalRandomizationResult:
    """Observed statistic, Monte Carlo p-value and the ordered null statistics."""

    statistic: float
    pvalue: float
    null_distribution: np.ndarray
    alternative: str


def conditional_randomization_test(
    observed, conditional, statistic, *, n_resamples=99, alternative="greater", random_state=None
):
    """Compare one observed column with draws conditional on the other features.

    Pass a TabKit predictive distribution aligned to the evaluation rows or a
    callable taking a NumPy Generator and returning one vector of replacement
    values. The statistic takes one vector and returns a finite scalar. Keep
    the outcome model, evaluation labels and other features fixed.

    Finite-sample validity requires exchangeable observed and resampled vectors
    under the null. A learned conditional generally gives an approximate test.
    """
    if alternative not in ("greater", "less"):
        raise ValueError("alternative must be 'greater' or 'less'")
    if not isinstance(n_resamples, Integral) or isinstance(n_resamples, bool) or n_resamples < 1:
        raise ValueError("n_resamples must be a positive integer")
    values = np.asarray(observed)
    if values.ndim != 1 or not values.size:
        raise ValueError("Expected a nonempty observed column")
    rng = np.random.default_rng(random_state)
    sample = getattr(conditional, "sample", None)
    if not callable(sample) and not callable(conditional):
        raise TypeError("Provide a conditional distribution or a callable sampler")

    def evaluate(column):
        column = np.asarray(column)
        if column.shape != values.shape or pd.isna(column).any():
            raise ValueError("Expected one non-missing feature value per evaluation row")
        score = np.asarray(statistic(column.copy()))
        if score.ndim or score.dtype.kind not in "iuf" or not np.isfinite(score):
            raise ValueError("statistic must return a finite scalar")
        return float(score)

    actual = evaluate(values)
    null = np.empty(n_resamples)
    for index in range(n_resamples):
        if callable(sample):
            draw, = sample(1, random_state=rng)
        else:
            draw = conditional(rng)
        null[index] = evaluate(draw)
    # Include ties and the observed vector in the reference rank.
    extreme = null >= actual if alternative == "greater" else null <= actual
    pvalue = (1 + np.count_nonzero(extreme)) / (1 + len(null))
    return ConditionalRandomizationResult(actual, pvalue, null, alternative)

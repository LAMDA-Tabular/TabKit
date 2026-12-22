# Copyright 2025 Prior Labs GmbH
# SPDX-License-Identifier: Apache-2.0
# Adapted from PriorLabs/tabpfn-extensions, monotone/monotone.py.
# See THIRD_PARTY_LICENSES.md#prediction-extensions for the revision and changes.
"""Training-only conditional references and monotone spline corrections."""

import itertools
import warnings

import numpy as np
import pandas as pd
from scipy.interpolate import BSpline
from scipy.optimize import nnls
from sklearn.linear_model import Ridge

_SPLINE_SUBDIV = 16
_MAX_LEVELS = 255


class _ReferenceDesign:
    """Encode free columns using only the rows used for fitting the ridge."""

    def __init__(self, frame, categorical):
        self.numeric = [c for c in frame if c not in categorical]
        self.levels = {}
        self.omitted = []
        for name in frame:
            if name in categorical:
                levels = pd.Index(frame[name].dropna().unique())
                if len(levels) > _MAX_LEVELS:
                    self.omitted.append(name)
                elif len(levels):
                    self.levels[name] = levels

    def transform(self, frame):
        columns = [frame[self.numeric].to_numpy(dtype=float, na_value=np.nan)]
        for name, levels in self.levels.items():
            codes = levels.get_indexer(frame[name])
            columns.append(codes[:, None] == np.arange(len(levels)))
        return np.concatenate(columns, axis=1)


class _ReferenceRidge:
    def __init__(self, frame, targets, design):
        self.design = design
        x = self.design.transform(frame)
        self.mean = np.nansum(x, axis=0) / np.maximum(1, (~np.isnan(x)).sum(axis=0))
        centered = np.where(np.isnan(x), 0, x - self.mean)
        self.scale = np.maximum(centered.std(axis=0), 1e-8)
        self.model = Ridge(alpha=0.01 * len(x), solver="cholesky").fit(
            centered / self.scale, targets
        )

    def predict(self, frame):
        x = self.design.transform(frame)
        centered = np.where(np.isnan(x), 0, x - self.mean)
        # Ridge can squeeze a single output. Preserve [rows, targets] when
        # subtracting held-out values to avoid an accidental pairwise matrix.
        return self.model.predict(centered / self.scale).reshape(len(frame), -1)


class ConditionalReference:
    """Use a ridge only for columns with held-out R² above 0.1."""

    def __init__(self, frame, targets, categorical, seed):
        self.medians = np.median(targets, axis=0)
        self.selected = np.zeros(targets.shape[1], dtype=bool)
        self.ridge = None
        if not frame.shape[1] or len(frame) < 3:
            return
        design = _ReferenceDesign(frame, categorical)
        if design.omitted:
            warnings.warn(
                f"Reference model omits columns with over 255 levels: {design.omitted}",
                UserWarning,
                stacklevel=3,
            )
        if not design.numeric and not design.levels:
            return
        half = np.random.default_rng(seed).permutation(len(frame)) < len(frame) // 2
        training = frame.iloc[half]
        available = _ReferenceDesign(training, categorical)
        if not available.numeric and not available.levels:
            return
        ridge = _ReferenceRidge(training, targets[half], available)
        held = targets[~half]
        error = held - ridge.predict(frame.iloc[~half])
        r2 = 1 - np.mean(error ** 2, axis=0) / np.maximum(held.var(axis=0), 1e-12)
        self.selected = r2 > 0.1
        if self.selected.any():
            self.ridge = _ReferenceRidge(frame, targets[:, self.selected], design)

    def predict(self, frame):
        values = np.tile(self.medians, (len(frame), 1))
        if self.ridge is not None:
            values[:, self.selected] = self.ridge.predict(frame)
        return values


def _ramps(t: np.ndarray, g: np.ndarray) -> np.ndarray:
    """[n, G + 1] nondecreasing basis of t [n] on grid g [G].

    G - 1 unit ramps between grid points and two linear edge terms, so a curve keeps
    its end slopes outside the grid.
    """
    span = g[-1] - g[0]
    # Clipping far outside the grid keeps the basis finite and nondecreasing.
    t = np.clip(t, g[0] - 1e6 * span, g[-1] + 1e6 * span)
    r = np.clip((t[:, None] - g[:-1]) / (g[1:] - g[:-1]), 0, 1)
    lo = np.minimum(t - g[0], 0) / span
    hi = np.maximum(t - g[-1], 0) / span
    return np.concatenate([r, lo[:, None], hi[:, None]], 1)


def _ispline_basis(x: np.ndarray, n_points: int) -> tuple[np.ndarray, np.ndarray]:
    """Cubic I-splines with knots at quantiles of x, written as ramp weights.

    Returns a fine grid r [R] and P [J + 2, R + 1] >= 0: row j of P gives basis
    function j as weights on `_ramps(t, r)`; the last two rows are the edge slopes.
    """
    n_int = int(np.clip(n_points - 4, 1, 8))
    knots = np.unique(np.quantile(x, np.linspace(0, 1, n_int + 2)))
    r = np.unique(
        np.concatenate(
            [
                np.linspace(a, b, _SPLINE_SUBDIV + 1)
                for a, b in itertools.pairwise(knots)
            ]
        )
    )
    t = np.concatenate([[knots[0]] * 3, knots, [knots[-1]] * 3])
    if np.diff(r).min() < np.finfo(float).tiny:
        raise ValueError("Rescale the constrained feature before fitting an I-spline.")
    B = BSpline.design_matrix(r, t, 3).toarray()
    ispl = np.cumsum(B[:, ::-1], 1)[:, ::-1][:, 1:]
    P = np.zeros((ispl.shape[1] + 2, len(r) + 1))
    P[:-2, : len(r) - 1] = np.clip(np.diff(ispl, axis=0), 0, None).T
    P[-2, -2] = P[-1, -1] = 1
    return r, P


def _ispline_coefs(
    curves: np.ndarray, g: np.ndarray, r: np.ndarray, P: np.ndarray
) -> np.ndarray:
    """[n, J + 2] >= 0: per row, the NNLS I-spline fit of curves [n, G] on grid g
    (free intercept), and the fit's end slopes as edge weights.
    """
    J = len(P) - 2
    D = _ramps(g, r) @ P[:J].T
    D = D - D.mean(0)
    y = curves - curves.mean(1, keepdims=True)
    coef = np.zeros((len(curves), J + 2))
    for i in range(len(curves)):
        coef[i, :J] = nnls(D, y[i])[0]
    w = coef[:, :J] @ P[:J, : len(r) - 1]
    span = r[-1] - r[0]
    coef[:, J] = w[:, 0] / (r[1] - r[0]) * span
    coef[:, J + 1] = w[:, -1] / (r[-1] - r[-2]) * span
    return coef


def spline_grid(values, size):
    levels = np.unique(values)
    grid = np.quantile(levels, np.linspace(0, 1, min(len(levels), size)), method="nearest")
    return grid, _ispline_basis(levels, len(grid))


def spline_change(scores, grid, basis, anchors, values, codes, direction):
    """Apply a nonnegative slope floor in standardized score units."""
    fine, weights = basis
    coefficients = _ispline_coefs(direction * scores, grid, fine, weights)
    slopes = np.maximum(coefficients, 1e-4) @ weights
    moved = _ramps(values, fine) - _ramps(anchors, fine)[codes]
    return direction * (slopes[codes] * moved).sum(axis=1)

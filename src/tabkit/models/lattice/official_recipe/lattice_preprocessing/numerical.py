# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Support-fitted numeric recipe, implemented with device tensors.

Transform kernels adapted from NVIDIA structured-data-models (Apache-2.0;
see NOTICE in this directory)."""

from __future__ import annotations

import numpy as np
import torch

from .....preprocessing.numerical import (
    fit_rank_gaussian,
    normal_quantile,
    rank_probabilities,
    robust_scaling,
    sigma_bounds,
    sigma_clip,
    soft_clip,
    standardization,
)
from .....preprocessing.power import apply_power, fit_transform_power


class LatticeNumericView:
    """Float64 standardization → one distribution transform → log clipping.

    Missing values remain missing until the ensemble fills them from the
    transformed support means. Neither fitting nor column selection sees query.
    """

    def __init__(
        self,
        method,
        device="cpu",
        outlier_threshold=4.0,
        *,
        kdi_alpha=0.0,
        rank_uniform=False,
        max_knots=0,
    ):
        self.method = method
        self.device_ = torch.device(device)
        self.outlier_threshold = outlier_threshold
        self.kdi_alpha = kdi_alpha
        self.rank_uniform = rank_uniform
        self.max_knots = max_knots

    def to(self, device):
        self.device_ = torch.device(device)
        for name, value in vars(self).copy().items():
            if isinstance(value, torch.Tensor):
                setattr(self, name, value.to(self.device_))
        return self

    def __getstate__(self):
        state = vars(self).copy()
        for name, value in state.items():
            if isinstance(value, torch.Tensor):
                state[name] = value.cpu()
        state["device_"] = torch.device("cpu")
        return state

    def _tensor(self, X):
        if isinstance(X, torch.Tensor):
            return X.to(device=self.device_, dtype=torch.float64)
        return torch.as_tensor(
            np.ascontiguousarray(X), dtype=torch.float64, device=self.device_
        )

    @torch.no_grad()
    def fit_standardization(self, X):
        """All views on a numeric or category block share this support state."""
        x = self._tensor(X)
        keep = torch.ones(x.shape[1], dtype=torch.bool, device=x.device)
        if len(x) > 1:
            keep = (x != x[:1]).any(0) & ~x.isnan().all(0)
        mask = keep.cpu().numpy()
        if not mask.all():
            x = x[:, np.flatnonzero(mask)]
        mean, scale = standardization(x, eps=1e-6)
        return mask, mean, scale, ((x - mean) / scale).clamp(-100, 100)

    @torch.no_grad()
    def fit_standardized(self, support):
        self.keep_, self.mean_, self.scale_, z = support
        transformed = z
        if z.shape[1] and self.method == "power":
            (self.lambdas_, self.power_mean_, self.power_scale_), transformed = fit_transform_power(z)
        elif z.shape[1] and self.method != "none":
            if self.method == "robust":
                self.median_, self.iqr_ = robust_scaling(z)
            elif self.method == "rank":
                self.rank_values_, self.rank_probabilities_ = fit_rank_gaussian(z, max_knots=8192)
                if self.max_knots and self.rank_values_.shape[1] > self.max_knots:
                    # Regression uses a coarser grid after fitting the full rank view.
                    step = (self.rank_values_.shape[1] - 1) / (self.max_knots - 1)
                    idx = torch.round(torch.arange(self.max_knots) * step).long()
                    self.rank_values_ = self.rank_values_[:, idx]
                    self.rank_probabilities_ = self.rank_probabilities_[:, idx]
            else:
                raise ValueError(f"Unknown Lattice transform: {self.method}")
            transformed = self._distribution(z)
        self.lower_, self.upper_ = sigma_bounds(transformed, self.outlier_threshold)
        return sigma_clip(transformed, self.lower_, self.upper_)

    def _distribution(self, z):
        if not z.shape[1] or self.method == "none":
            return z
        if self.method == "power":
            return apply_power(z, self.lambdas_, self.power_mean_, self.power_scale_)
        if self.method == "robust":
            return soft_clip((z - self.median_) / self.iqr_, 3.0)
        columns = z.T.contiguous()
        probabilities = rank_probabilities(columns, self.rank_values_, self.rank_probabilities_)
        if self.kdi_alpha:
            # KDI-lite: blend the empirical rank with the normal CDF so tied or
            # discrete columns get a smooth, strictly increasing quantile map.
            parametric = 0.5 * (1.0 + torch.erf(columns / (2.0 ** 0.5)))
            probabilities = (1.0 - self.kdi_alpha) * probabilities + (
                self.kdi_alpha * parametric
            )
        if self.rank_uniform:
            # Uniform margins: keeps the view bounded instead of blowing up tails.
            return probabilities.T.masked_fill(z.isnan(), torch.nan)
        return normal_quantile(probabilities).T.masked_fill(z.isnan(), torch.nan)

    @torch.no_grad()
    def standardize(self, X):
        x = self._tensor(X)
        if not self.keep_.all():
            x = x[:, np.flatnonzero(self.keep_)]
        return ((x - self.mean_) / self.scale_).clamp(-100, 100)

    @torch.no_grad()
    def transform_standardized(self, z):
        return sigma_clip(self._distribution(z), self.lower_, self.upper_)

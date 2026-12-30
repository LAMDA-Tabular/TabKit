# Copyright 2026 Aiden-Jeon. Apache-2.0, see NOTICE for third-party attribution.
# Adapted for TabKit inference and native context management.
"""Convert the 999 quantiles of each member to a common distribution."""

from __future__ import annotations

import numpy as np
import torch
from sklearn.preprocessing import PowerTransformer

from .configuration_tabsil_v1_5 import N_QUANTILES

CHUNK_ELEMENTS = 1 << 26


def quantile_levels(
    n: int = N_QUANTILES, device: torch.device | str | None = None, dtype=torch.float32
) -> torch.Tensor:
    return torch.arange(1, n + 1, device=device, dtype=dtype) / (n + 1)


def quantiles_to_bucket_probs(q: torch.Tensor, borders: torch.Tensor) -> torch.Tensor:
    shape = q.shape
    q = q.float().reshape(-1, shape[-1])
    borders = borders.float().to(q.device)
    q = q.sort(-1).values.clamp(borders[0], borders[-1])
    n = q.shape[-1]
    tau = quantile_levels(n, q.device)
    step = max(1, CHUNK_ELEMENTS // borders.numel())
    out = []
    for i in range(0, q.shape[0], step):
        qi = q[i : i + step]
        b = borders.expand(qi.shape[0], -1).contiguous()
        hi = torch.searchsorted(qi.contiguous(), b, side="left")
        lo_i, hi_i = ((hi - 1).clamp(0, n - 1), hi.clamp(0, n - 1))
        q_lo, q_hi = (qi.gather(-1, lo_i), qi.gather(-1, hi_i))
        width = q_hi - q_lo
        frac = torch.where(width > 0, (b - q_lo) / width.clamp_min(1e-30), 1.0).clamp(
            0, 1
        )
        cdf = tau[lo_i] + frac * (tau[hi_i] - tau[lo_i])
        cdf = torch.where(hi == 0, 0.0, torch.where(hi == n, 1.0, cdf))
        cdf[:, -1] = 1.0
        out.append((cdf[:, 1:] - cdf[:, :-1]).clamp_min(0.0))
    return torch.cat(out).reshape(*shape[:-1], borders.numel() - 1)


def _probs_on_borders(
    probs: torch.Tensor, frm: torch.Tensor, to: torch.Tensor
) -> torch.Tensor:
    cdf = torch.cat([torch.zeros_like(probs[:, :1]), probs.cumsum(-1)], dim=-1)
    idx = (torch.searchsorted(frm, to) - 1).clamp(0, len(frm) - 2)
    width = (frm[idx + 1] - frm[idx]).clamp_min(1e-12)
    share = ((to - frm[idx]) / width).clamp(0, 1)
    at_to = cdf[:, idx] + probs[:, idx] * share
    at_to[:, to <= frm[0]] = 0.0
    at_to[:, to >= frm[-1]] = 1.0
    at_to[:, 0], at_to[:, -1] = (0.0, 1.0)
    return (at_to[:, 1:] - at_to[:, :-1]).clamp_min(0)


def _clipped_inverse(
    transform: PowerTransformer, u_train: np.ndarray, z_train: np.ndarray | None = None
):
    lo, hi = (float(u_train.min()), float(u_train.max()))

    def g(u: np.ndarray) -> np.ndarray:
        u = np.clip(np.asarray(u, dtype=np.float64).reshape(-1, 1), lo, hi)
        with np.errstate(all="ignore"):
            z = transform.inverse_transform(u).ravel()
        if z_train is None:
            return z
        z_lo, z_hi = (float(np.min(z_train)), float(np.max(z_train)))
        end = np.where(u.ravel() > (lo + hi) / 2, z_hi, z_lo)
        return np.clip(np.where(np.isfinite(z), z, end), z_lo, z_hi)

    return g


def _bucket_values(borders: torch.Tensor, u_train: np.ndarray) -> np.ndarray:
    b = borders.double().numpy()
    values = (b[1:] + b[:-1]) / 2
    values[0] = max(b[0], min(b[1], float(u_train.min())))
    values[-1] = min(b[-1], max(b[-2], float(u_train.max())))
    return values


class RegressionTargets:
    """Fit the two target maps once, independent of member ordering."""

    def __init__(self, y, borders, use_power):
        y = np.asarray(y, dtype=np.float64)
        self.mean, self.std = float(y.mean()), float(y.std()) + 1e-12
        z = (y - self.mean) / self.std
        self.targets = {False: z}
        self.values = {
            False: torch.tensor(_bucket_values(borders, z), dtype=torch.float32)
        }
        self.border_map = None
        if use_power:
            transform = PowerTransformer(method="yeo-johnson", standardize=True)
            u = transform.fit_transform(z.reshape(-1, 1)).ravel()
            inverse = _clipped_inverse(transform, u, z)
            b = borders.double().numpy()
            self.targets[True] = u
            self.values[True] = torch.tensor(
                np.clip(inverse(_bucket_values(borders, u)), b[0], b[-1]),
                dtype=torch.float32,
            )
            self.border_map = torch.tensor(
                np.clip(np.maximum.accumulate(inverse(b)), b[0], b[-1]),
                dtype=torch.float32,
            )

    def decode(self, logits, borders, power, distribution):
        probs = quantiles_to_bucket_probs(logits, borders)
        probs = torch.softmax(probs.clamp_min(1e-30).log(), dim=-1)
        means = probs @ self.values[power].to(probs.device)
        if not distribution:
            return means[:, None]
        if power:
            probs = _probs_on_borders(probs, self.border_map.to(probs.device), borders)
        return torch.cat([means[:, None], probs], dim=-1)

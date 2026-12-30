# Adapted from LightPFN and LightPFN 2.0.1 (Apache-2.0).
# See lightpfn/NOTICE and lightpfn_v2/NOTICE.
"""Context-only target normalization and quantile heads shared by both generations."""

import torch
from torch import nn

TAUS = torch.arange(1, 1000, dtype=torch.float32) / 1000


class QuantileHead(nn.Module):
    """999 outputs conditioned on the retrieved target moments (lightpfn.model_v2.heads.QuantileHead)."""

    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(width + 2, 128), nn.GELU(), nn.Linear(128, 999))

    def forward(self, h, mean, scale, *, sort=True):
        delta = self.net(torch.cat([h, mean.to(h.dtype), scale.to(h.dtype)], -1)).float()
        q = mean + scale * delta
        return q.sort(-1).values if sort else q


class RegressionModules(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.col_label = nn.Linear(1, cfg.col_dim)
        self.refine_label = nn.Linear(1, cfg.col_dim) if cfg.row_refine else None
        self.icl_label = nn.Linear(1, cfg.icl_dim)
        self.task = nn.Parameter(torch.zeros(cfg.icl_dim))
        self.head = QuantileHead(cfg.icl_dim)


def normalize_targets(y, validate=True):
    """y: (B, n) context targets -> float32 z, float64 mean and scale (B,). Finite targets only."""
    if y.ndim != 2 or not y.is_floating_point() or (validate and not bool(torch.isfinite(y).all())):
        raise ValueError("regression targets must be a finite float (B, n) tensor")
    y64 = y.double()
    mean = y64.mean(1)
    scale = y64.std(1, correction=0).clamp_min(1e-6)
    return ((y64 - mean[:, None]) / scale[:, None]).float(), mean, scale

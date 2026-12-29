"""Piecewise-uniform statistics for the released TabDPT-1.3 regression head."""

import torch

from ...task import RegressionPrediction
from .._tabpfn_shared.bar_distribution import BarDistribution


def distribution_statistics(full, levels):
    logits = full["logits"].float()
    borders = full["borders"].float()
    with torch.autocast(device_type=logits.device.type, enabled=False):
        if borders[0] == borders[-1]:
            # A constant target can collapse the rescaled bin borders in FP32.
            mean = borders[0].expand(logits.shape[0]).clone()
            quantiles = borders[0].expand(logits.shape[0], len(levels)).clone()
        else:
            distribution = BarDistribution(borders)
            mean = full["mean"] if "mean" in full else distribution.mean(logits)
            quantiles = torch.stack([distribution.icdf(logits, level) for level in levels], dim=-1)
    return RegressionPrediction(mean.cpu().numpy(), quantiles.cpu().numpy(), tuple(levels))

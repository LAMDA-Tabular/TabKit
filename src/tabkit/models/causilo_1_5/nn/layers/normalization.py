"""Causilo uses a fixed RMSNorm epsilon across inference dtypes."""

from torch import nn


def create_norm(width: int) -> nn.RMSNorm:
    return nn.RMSNorm(width, eps=1e-5)

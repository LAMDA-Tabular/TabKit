"""Causilo uses a fixed RMSNorm epsilon across inference dtypes."""

import torch
from torch import Tensor, nn

from .....nn.rmsnorm import try_grid_rms_norm
from ...kernels import triton_enabled


def create_norm(width: int) -> nn.RMSNorm:
    return nn.RMSNorm(width, eps=1e-5)


def attention_input(norm: nn.Module, rows: Tensor, *, prefix: Tensor | None = None) -> Tensor:
    """Read transposed columns or pack normalized row features after their latent tokens."""
    if rows.is_cuda and triton_enabled():
        result = try_grid_rms_norm(rows, norm, prefix=prefix)
        if result is not None:
            return result
    normalized = norm(rows)
    return normalized if prefix is None else torch.cat((prefix, normalized), dim=-2)

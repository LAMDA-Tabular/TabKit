"""Lazy CUDA inference kernels. Importing this package does not require Triton."""

from functools import cache

import torch


@cache
def _supported(device):
    return torch.cuda.get_device_capability(device) >= (8, 0)


def can_fuse(x: torch.Tensor) -> bool:
    """Common device and autograd guard for forward-only, eager kernels."""
    return (
        x.is_cuda
        and torch.version.cuda is not None
        and not torch.is_grad_enabled()
        and not torch.compiler.is_compiling()
        and _supported(x.device)
    )


def is_feature_grid(x: torch.Tensor) -> bool:
    """Rows of contiguous channels in a sliced or transposed table."""
    return x.ndim in (3, 4) and x.layout == torch.strided and x.stride(-1) == 1 and not x.is_neg()

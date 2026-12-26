# Adapted from Prior Labs TabPFN e1a3550. See ../LICENSE and NOTICE.
from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import torch


def as_tensor_to_read(array: np.ndarray | torch.Tensor, **kwargs: Any) -> torch.Tensor:
    """`torch.as_tensor` of an array the caller only reads, which may be read-only.

    Preprocessing can hand back the caller's own array, a read-only memmap among
    them; torch warns about any read-only array it does not copy.
    """
    if not isinstance(array, (np.ndarray, torch.Tensor)):
        raise TypeError(f"Expected an array or a tensor, got {type(array).__name__}.")
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="The given NumPy array is not writable"
        )
        return torch.as_tensor(array, **kwargs)

"""Plain tensor containers that can be moved and serialized without rebuilding attention."""

from dataclasses import dataclass

import torch
from torch import Tensor

from ..._causilo_shared.cache import KVPair as KVPair, LayerState


@dataclass(frozen=True)
class FrequencyWeights:
    """Row multiplicities prepared once per execution, shared by every attention layer.

    Fit/prediction orchestration prepares this object on the execution device;
    runners reuse it across members, chunks and retries without converting counts.
    The additive bias broadcasts across members, feature groups, heads and
    queries. Compute its logarithm in FP32 before any lower-precision cast so
    large counts cannot overflow FP16. This metadata is not part of K/V caches.
    """

    log_bias: Tensor
    count: int

    @classmethod
    def prepare(cls, frequencies: Tensor, device: torch.device) -> "FrequencyWeights":
        return cls(
            frequencies.to(device=device, dtype=torch.float32).log()[None, None, :],
            int(frequencies.sum().item()),
        )


@dataclass(frozen=True)
class BlockCache:
    """Layer states in forward execution order; query rows never enter this state."""

    layers: tuple[LayerState, ...]


@dataclass(frozen=True)
class CacheResult:
    """Updated training activations plus the context collected while producing them."""

    rows: Tensor
    cache: BlockCache

"""Key/value projections for column and prediction layers."""

from __future__ import annotations

from dataclasses import dataclass, field

from ....member_cache import stage_layers
from ..._causilo_shared.cache import KVPair as KVPair, LayerState


@dataclass
class BlockCache:
    """Map each layer index to its prepared context."""

    layers: dict[int, LayerState] = field(default_factory=dict)

    def __getitem__(self, indices) -> BlockCache:
        """Slice all layers along the leading batch axes."""
        return BlockCache({index: pair[indices] for index, pair in self.layers.items()})

    def to(self, device) -> BlockCache:
        """Move all layers to the requested device."""
        return BlockCache({index: pair.to(device) for index, pair in self.layers.items()})

    def staged(self, device, *, prefetch=True):
        """Replay in network order, including caches assembled out of order."""
        ordered = [self.layers[i] for i in range(len(self.layers))]
        return stage_layers(ordered, device, prefetch=prefetch)

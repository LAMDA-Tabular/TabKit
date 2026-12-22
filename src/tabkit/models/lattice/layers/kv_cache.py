# Adapted from TabICL v2 (https://github.com/soda-inria/tabicl).
# Copyright (c) 2025 Soda team @ Inria. BSD 3-Clause License.
# See ../NOTICE and LICENSE.

"""Lattice column projections, rank statistics and ICL layer state."""

from __future__ import annotations
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass

import torch
from torch import Tensor
from torch.utils._pytree import tree_map_only

from ....nn.kv_cache import KVCache as LayerKVCache, KVCacheEntry, LayerInputCache, QuantizedProjection


@dataclass
class KVCache(LayerKVCache):
    """Layer KV plus the support ECDF used to rank query cells."""

    ecdf: Optional[Dict[str, Tensor]] = None

    def __getitem__(self, indices) -> KVCache:
        sliced = super().__getitem__(indices)
        if self.ecdf is not None:
            sliced.ecdf = {name: value[indices] for name, value in self.ecdf.items()}
        return sliced

    def __setitem__(self, indices, other: KVCache):
        super().__setitem__(indices, other)
        if other.ecdf is not None:
            if self.ecdf is None:
                self.ecdf = {name: value.clone() for name, value in other.ecdf.items()}
            else:
                for name, value in other.ecdf.items():
                    self.ecdf[name][indices] = value.to(self.ecdf[name].device)

    def to(self, device, dtype=None, non_blocking=False) -> KVCache:
        moved = super().to(device, dtype=dtype, non_blocking=non_blocking)
        if self.ecdf is not None:
            moved.ecdf = {
                name: value.to(device=device, non_blocking=non_blocking)
                for name, value in self.ecdf.items()
            }
        return moved

    @classmethod
    def concat(cls, caches: List[KVCache], dim: int = 0) -> KVCache:
        merged = super().concat(caches, dim)
        if caches and all(cache.ecdf is not None for cache in caches):
            merged.ecdf = {
                name: torch.cat([cache.ecdf[name] for cache in caches], dim=dim)
                for name in caches[0].ecdf
            }
        return merged

    def preallocate(self, reference: KVCache, batch_shape: tuple, device="cpu", dtype=None):
        super().preallocate(reference, batch_shape, device=device, dtype=dtype)
        if reference.ecdf is not None:
            if self.ecdf is None:
                self.ecdf = {}
            for name, tensor in reference.ecdf.items():
                shape = tuple(batch_shape) + tuple(tensor.shape[1:])
                self.ecdf[name] = torch.zeros(shape, dtype=tensor.dtype, device=device)


@dataclass
class LatticeCache:
    """Top-level cache container for the entire LatticeModel model.

    This aggregates caches for different components of LatticeModel:

    - ColEmbedding cache (for ISAB blocks in column embedding)
    - ICLearning cache (for Encoder layers in the ICL transformer)

    Attributes
    ----------
    col_cache : Optional[KVCache]
        Cache for ColEmbedding ISAB blocks.

    row_repr : Optional[Tensor]
        Cached row representations from the model.

    icl_cache : KVCache | LayerInputCache | None
        Projected keys and values or normalized inputs for each ICL layer.

    train_shape : Tuple[int, int, int]
        Shape ``(batch_size, train_size, num_features)`` of training data the
        cache was built with.

    num_classes : Optional[int]
        Number of classes in classification tasks (0 for regression).
        Stored when caching to ensure consistent output shape during cache use.
    """

    col_cache: Optional[KVCache] = None
    row_repr: Optional[Tensor] = None
    icl_cache: KVCache | LayerInputCache | None = None
    train_shape: Tuple[int, int, int] = (0, 0, 0)
    num_classes: Optional[int] = None

    def __post_init__(self):
        """Initialize sub-caches if not provided."""
        if self.col_cache is None:
            self.col_cache = KVCache()
        if self.icl_cache is None:
            self.icl_cache = KVCache()

    @property
    def cache_type(self) -> str:
        """Distinguish layer inputs from one support embedding for full replay."""
        if isinstance(self.icl_cache, LayerInputCache) and self.icl_cache.kv:
            return "layer_repr"
        if self.row_repr is not None:
            return "repr"
        col_populated = self.col_cache is not None and self.col_cache.kv
        icl_populated = self.icl_cache is not None and self.icl_cache.kv
        if col_populated or icl_populated:
            return "kv"
        return "empty"

    def cache_size_mb(self) -> int:
        """Return the memory occupied by cached tensors in MB."""
        return self.size_bytes() // (1024 * 1024)

    def is_empty(self) -> bool:
        """Check if the cache is empty."""
        col_empty = self.col_cache is None or not self.col_cache.kv
        row_empty = self.row_repr is None
        icl_empty = self.icl_cache is None or not self.icl_cache.kv

        return col_empty and row_empty and icl_empty

    def slice_batch(self, start: int, end: int) -> LatticeCache:
        """Slice this cache along the batch dimension (dim 0).

        Parameters
        ----------
        start : int
            Start index of the batch slice.

        end : int
            End index of the batch slice (exclusive).

        Returns
        -------
        LatticeCache
            New cache with sliced tensors (views of the original tensors).
        """
        indices = slice(start, end)
        return LatticeCache(
            col_cache=self.col_cache[indices] if self.col_cache else KVCache(),
            row_repr=self.row_repr[indices] if self.row_repr is not None else None,
            icl_cache=self.icl_cache[indices] if self.icl_cache else KVCache(),
            train_shape=(end - start, self.train_shape[1], self.train_shape[2]),
            num_classes=self.num_classes,
        )

    def as_tensor_tree(self):
        def entries(block):
            return {i: kv.as_tuple() for i, kv in block.kv.items()}

        inputs = isinstance(self.icl_cache, LayerInputCache)
        return dict(
            column_attention=entries(self.col_cache),
            row_attention={} if inputs else entries(self.icl_cache),
            layer_inputs=self.icl_cache.kv if inputs else None,
            ecdf=self.col_cache.ecdf,
            row_representation=self.row_repr,
            train_shape=tuple(self.train_shape),
            num_classes=self.num_classes,
        )

    @classmethod
    def from_tensor_tree(cls, tree):
        def block(name, ecdf=None):
            return KVCache(
                {i: KVCacheEntry(*pair) for i, pair in tree[name].items()}, ecdf=ecdf
            )

        return cls(
            col_cache=block("column_attention", tree["ecdf"]),
            icl_cache=(
                LayerInputCache(tree["layer_inputs"])
                if tree.get("layer_inputs") is not None else block("row_attention")
            ),
            row_repr=tree["row_representation"],
            train_shape=tree["train_shape"],
            num_classes=tree["num_classes"],
        )

    def tensors(self):
        """Visit the same storage for accounting, pinned copies and stream tracking."""
        for cache in (self.col_cache, self.icl_cache):
            if isinstance(cache, LayerInputCache):
                for entry in cache.kv.values():
                    yield from entry.values()
            elif cache is not None:
                for entry in cache.kv.values():
                    for tensor in entry.as_tuple():
                        if isinstance(tensor, Tensor):
                            yield tensor
                        elif tensor is not None:
                            yield tensor.data
                            yield tensor.scale
                if cache.ecdf is not None:
                    yield from cache.ecdf.values()
        if self.row_repr is not None:
            yield self.row_repr

    def map_tensors(self, transform):
        tree = tree_map_only(Tensor, transform, self.as_tensor_tree())
        return LatticeCache.from_tensor_tree(tree)

    def record_stream(self, stream):
        """Keep transferred tensors alive while the compute stream uses them."""
        for tensor in self.tensors():
            if tensor.is_cuda:
                tensor.record_stream(stream)

    def size_bytes(self):
        """Logical byte size, including ECDF statistics and row representations."""
        return sum(tensor.numel() * tensor.element_size() for tensor in self.tensors())

    def to(self, device, dtype=None, non_blocking=False) -> LatticeCache:
        """Move all cached tensors to the given device and optionally cast dtype.

        Parameters
        ----------
        device : str or torch.device
            Target device (e.g. ``'cpu'``, ``'cuda:0'``).

        dtype : torch.dtype or None
            Target dtype. If None, preserves the existing dtype.

        Returns
        -------
        LatticeCache
            New cache with all tensors on the target device.
        """
        return LatticeCache(
            col_cache=self.col_cache.to(device, dtype=dtype, non_blocking=non_blocking) if self.col_cache else KVCache(),
            row_repr=self.row_repr.to(device=device, dtype=dtype, non_blocking=non_blocking)
            if self.row_repr is not None else None,
            icl_cache=self.icl_cache.to(device, dtype=dtype, non_blocking=non_blocking) if self.icl_cache else KVCache(),
            train_shape=self.train_shape,
            num_classes=self.num_classes,
        )


def cache_on_device(cache, device):
    """Stage an explicit replay cache without changing the fitted state."""
    if cache is None or not cache.kv:
        return cache
    entry = next(iter(cache.kv.values()))
    key = entry["rows"] if isinstance(cache, LayerInputCache) else entry.key
    if isinstance(key, QuantizedProjection):
        key = key.data
    return cache if key is None or key.device == device else cache.to(device)

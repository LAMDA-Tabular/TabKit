# Adapted from Prior Labs TabPFN e1a3550 for TabKit. See LICENSE and NOTICE.
#  Copyright (c) Prior Labs GmbH 2026.

"""KV cache data structures for explicit cache passing through architectures.

Provides cache containers for storing key-value projections from attention
layers, enabling efficient inference by reusing computed values across
different test sets without storing state inside the model.

Quantized entries use the shared KV formats with separate K and V scales
per member (INT8 or FP8) or per head (FP8).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import TypeVar, cast

import torch
from torch import Tensor
from typing_extensions import override

from ...nn.kv_cache import (
    RegisteredKVFormats,
    kv_cache_formats,
    unpack_kv,
    MEMBER_KV_DTYPES,
    FP8PerHeadTensor,
    QuantizedProjection,
    cache_projections,
    record_kv_cache_format,
)

_T = TypeVar("_T")

QUANTIZED_KV_DTYPE: torch.dtype = torch.int8  # default
FP8_KV_DTYPE: torch.dtype = torch.float8_e4m3fn

# Release names remain valid alongside the common explicit format names.
_RELEASE_FORMATS = {
    "int8": "int8_per_member",
    "fp8": "fp8_per_member",
    "adaptive": "int8_per_member",
}
TABPFN_KV_CACHE_FORMATS = RegisteredKVFormats(*_RELEASE_FORMATS)


def _concat_query_scales(entries):
    scales = [entry.query_scale for entry in entries]
    if all(scale is None for scale in scales):
        return None
    if any(scale is None for scale in scales):
        raise ValueError("Cannot batch calibrated and uncalibrated ICL caches together")
    return torch.cat(scales)


def cache_precision_options(selection, device):
    from ...nn.attention import group_setting

    precision = group_setting(selection, "icl")
    fmt = _RELEASE_FORMATS.get(precision, precision)
    if fmt == "native":
        dtype = None
    elif fmt == "fp8_per_head":
        dtype = FP8_KV_DTYPE
    elif fmt in MEMBER_KV_DTYPES:
        dtype = MEMBER_KV_DTYPES[fmt]
    elif fmt in kv_cache_formats():
        return dict(kv_cache_format=fmt)
    else:
        raise ValueError(f"Unknown KV cache format {precision!r}")
    if dtype == FP8_KV_DTYPE and torch.device(device).type == "mps":
        raise ValueError("FP8 KV storage requires a device with float8 casts")
    return dict(
        kv_storage_dtype=dtype,
        kv_cache_per_head=fmt == "fp8_per_head",
        kv_cache_follows_attention_grid=precision == "adaptive",
        quantize_context=precision in MEMBER_KV_DTYPES,
    )


def context_cache_format(options):
    """Return the common format to apply before attention, or None for release behavior."""
    if fmt := getattr(options, "kv_cache_format", None):
        return fmt
    dtype = getattr(options, "kv_storage_dtype", None)
    if dtype == FP8_KV_DTYPE and getattr(options, "kv_cache_per_head", False):
        return "fp8_per_head"
    if getattr(options, "quantize_context", False):
        return "fp8_per_member" if dtype == FP8_KV_DTYPE else "int8_per_member"
    return None


def finish_layer_cache(entry, options, site):
    """Keep prepared KV, or apply the release storage policy to the test heads."""
    if isinstance(entry, LayerRepr):
        return entry, entry.projection_dtype
    if isinstance(entry, QuantizedKVCacheEntry):
        return entry, entry.source_dtype
    return entry.at_storage_dtype(
        getattr(options, "kv_storage_dtype", None),
        per_head=getattr(options, "kv_cache_per_head", False),
        follow_grid=getattr(options, "kv_cache_follows_attention_grid", False),
        site=site,
    ), entry.key.dtype


@dataclass
class LayerRepr:
    rows: Tensor
    projection_dtype: torch.dtype
    query_scale: Tensor | None = None

    def is_valid(self):
        return True

    def to(self, device):
        scale = self.query_scale.to(device) if self.query_scale is not None else None
        return LayerRepr(self.rows.to(device), self.projection_dtype, scale)

    @staticmethod
    def concatenate(entries):
        return LayerRepr(torch.cat([entry.rows for entry in entries]),
                         entries[0].projection_dtype, _concat_query_scales(entries))


@dataclass
class KVCacheEntry:
    """A single key-value cache entry for one attention layer.

    Attributes:
        key: Cached key projections, shape ``(B, N_train, num_kv_heads, head_dim)``.
        value: Cached value projections, shape ``(B, N_train, num_kv_heads, head_dim)``.
        grid_dtype: The lower-precision dtype whose grid ``key`` and ``value``
            already lie on, when the attention call that produced them rounded
            them there. Storing the entry at this dtype loses nothing.
    """

    key: Tensor | None = None
    value: Tensor | None = None
    grid_dtype: torch.dtype | None = None
    # Post-SSMax support scale for each query head, shaped (B, 1, Hq, 1).
    query_scale: Tensor | None = None

    def is_valid(self) -> bool:
        """Check if this cache entry contains valid data."""
        return self.key is not None and self.value is not None

    def to(self, device: torch.device | str) -> KVCacheEntry:
        """Move this entry to the given device. Returns a new KVCacheEntry."""
        if not self.is_valid():
            return KVCacheEntry()
        return KVCacheEntry(
            key=self.key.to(device),
            value=self.value.to(device),
            grid_dtype=self.grid_dtype,
            query_scale=None
            if self.query_scale is None
            else self.query_scale.to(device),
        )

    def at_storage_dtype(
        self,
        dtype: torch.dtype | None,
        *,
        follow_grid: bool = False,
        per_head: bool = False,
        site: str | None = None,
    ) -> KVCacheEntry | QuantizedKVCacheEntry:
        """This entry as the cache stores it.

        Args:
            dtype: The storage dtype, or ``None`` to keep the computed dtype.
            follow_grid: Store at ``grid_dtype`` instead, when it is set
                (``kv_cache_precision="adaptive"``).
        """
        if follow_grid and self.grid_dtype is not None:
            dtype = self.grid_dtype
        if dtype is None:
            record_kv_cache_format("native", site)
            return self
        return self.quantize(dtype, per_head=per_head, site=site)

    @staticmethod
    def concatenate(entries: Sequence[KVCacheEntry]) -> KVCacheEntry:
        """One entry holding the batch elements of ``entries`` in order."""
        assert all(entry.is_valid() for entry in entries)
        return KVCacheEntry(
            key=torch.cat([entry.key for entry in entries]),
            value=torch.cat([entry.value for entry in entries]),
            query_scale=_concat_query_scales(entries),
        )

    def quantize(
        self,
        dtype: torch.dtype = QUANTIZED_KV_DTYPE,
        *,
        per_head: bool = False,
        site: str | None = None,
    ) -> QuantizedKVCacheEntry:
        """Quantize K and V independently with per-member or per-head scales.

        Args:
            dtype: Target quantization dtype (default `QUANTIZED_KV_DTYPE`).
        """
        assert self.is_valid()
        if dtype == torch.int8 and not per_head:
            fmt = "int8_per_member"
        elif dtype == FP8_KV_DTYPE:
            fmt = "fp8_per_head" if per_head else "fp8_per_member"
        else:
            raise ValueError(
                f"Unsupported TabPFN KV dtype {dtype}, per_head={per_head}"
            )
        return QuantizedKVCacheEntry.from_projections(
            cache_projections((self.key, self.value), fmt, site=site),
            self.query_scale,
            self.value.dtype,
        )


@dataclass
class QuantizedKVCacheEntry:
    """Quantized key-value cache entry with scale factors.

    Stores K/V as quantized tensors alongside scale factors for symmetric
    quantization: ``float_value = quantized_value * scale``. The quantized
    dtype is implicit in the stored tensors (see ``self.key.dtype``);
    the scale already encodes the dtype's quantization range, so dequantizing
    requires no extra dtype bookkeeping.

    Attributes:
        key: Quantized key projections, shape ``(B, N_train, num_kv_heads, head_dim)``.
        value: Quantized value projections, shape ``(B, N_train, num_kv_heads,
        head_dim)``.
        key_scale: Release scalar or per-member ``(B, 1, 1, 1)`` scale,
            or ``(B, 1, Hkv, 1)`` for per-head storage.
        value_scale: Scale factor for values, shaped like ``key_scale``.
    """

    key: Tensor | None = None
    value: Tensor | None = None
    key_scale: Tensor | None = None
    value_scale: Tensor | None = None
    per_head: bool = False
    query_scale: Tensor | None = None
    # Decoder keys retain the projection dtype even when ICL KV is packed early.
    source_dtype: torch.dtype | None = None
    projection_types: tuple[type, type] | None = None

    @classmethod
    def from_projections(cls, kv, query_scale, source_dtype):
        """Wrap shared storage without rounding or copying its tensors a second time."""
        k, v = kv
        per_head = k.storage_format == "fp8_per_head"
        custom = not per_head and k.storage_format not in MEMBER_KV_DTYPES
        # Match the release scalar layout for one member with a cross-head scale.
        scalar = not custom and not per_head and k.data.size(0) == 1
        return cls(
            k.data,
            v.data,
            k.scale.squeeze() if scalar else k.scale,
            v.scale.squeeze() if scalar else v.scale,
            per_head=per_head,
            query_scale=query_scale,
            source_dtype=source_dtype,
            projection_types=(type(k), type(v)) if custom else None,
        )

    @property
    def storage_format(self):
        if self.projection_types is not None:
            return self.projections()[0].storage_format
        if self.per_head:
            return "fp8_per_head"
        return "int8_per_member" if self.key.dtype == torch.int8 else "fp8_per_member"

    def _batch_scale(self, scale: Tensor) -> Tensor:
        if scale.ndim == 0:
            scale = scale.reshape(1, 1, 1, 1)
        return scale.expand(self.key.size(0), -1, -1, -1)

    def projections(self):
        """Expose packed K/V to a registered kernel, with broadcastable scale views."""
        if self.projection_types is not None:
            kt, vt = self.projection_types
            return kt(self.key, self.key_scale), vt(self.value, self.value_scale)
        projection = FP8PerHeadTensor if self.per_head else QuantizedProjection

        def wrap(data, scale):
            return projection(data, self._batch_scale(scale))

        return wrap(self.key, self.key_scale), wrap(self.value, self.value_scale)

    def is_valid(self) -> bool:
        """Check if this cache entry contains valid data."""
        return (
            self.key is not None
            and self.value is not None
            and self.key_scale is not None
            and self.value_scale is not None
        )

    def to(self, device: torch.device | str) -> QuantizedKVCacheEntry:
        """Move this entry to the given device."""
        if not self.is_valid():
            return QuantizedKVCacheEntry()
        return QuantizedKVCacheEntry(
            key=self.key.to(device),
            value=self.value.to(device),
            key_scale=self.key_scale.to(device),
            value_scale=self.value_scale.to(device),
            per_head=self.per_head,
            query_scale=None
            if self.query_scale is None
            else self.query_scale.to(device),
            source_dtype=self.source_dtype,
            projection_types=self.projection_types,
        )

    @staticmethod
    def concatenate(
        entries: Sequence[QuantizedKVCacheEntry],
    ) -> QuantizedKVCacheEntry:
        """One entry holding the batch elements of ``entries`` in order.

        A scalar scale is expanded to one per batch element first, so the result
        always scales per batch element.
        """
        assert all(entry.is_valid() for entry in entries)

        if any(e.storage_format != entries[0].storage_format for e in entries):
            raise ValueError("Cannot concatenate different KV storage formats")

        return QuantizedKVCacheEntry(
            key=torch.cat([entry.key for entry in entries]),
            value=torch.cat([entry.value for entry in entries]),
            key_scale=torch.cat(
                [e._batch_scale(e.key_scale) for e in entries]
            ),
            value_scale=torch.cat(
                [e._batch_scale(e.value_scale) for e in entries]
            ),
            per_head=entries[0].per_head,
            query_scale=_concat_query_scales(entries),
            source_dtype=entries[0].source_dtype,
            projection_types=entries[0].projection_types,
        )

    def dequantize(self, dtype: torch.dtype) -> KVCacheEntry:
        """Dequantize back to a full-precision :class:`KVCacheEntry`."""
        assert self.is_valid()
        if self.projection_types is not None:
            kv = unpack_kv(*self.projections(), dtype=dtype, row_dim=-3)
            return KVCacheEntry(*kv, query_scale=self.query_scale)
        return KVCacheEntry(
            key=self.key.to(dtype) * self.key_scale.to(dtype),
            value=self.value.to(dtype) * self.value_scale.to(dtype),
            query_scale=self.query_scale,
        )


LayerCacheEntry = KVCacheEntry | QuantizedKVCacheEntry | LayerRepr


@dataclass
class KVCache(ABC):
    """Stores each ICL layer’s projected K/V or its training-row inputs.

    This is the base class for the architecture-specific caches. These
    store the per-layer key/value projections in ``kv`` and add their own fitted
    preprocessing / embedding state as extra fields.

    Attributes:
        kv: Maps layer/block index to cached key-value projections.
    """

    kv: dict[int, LayerCacheEntry] = field(default_factory=dict)

    def is_populated(self) -> bool:
        """True when the cache contains valid data."""
        return any(entry.is_valid() for entry in self.kv.values())

    def is_empty(self) -> bool:
        """True when the cache has not been populated yet."""
        return not self.is_populated()

    @abstractmethod
    def to(self, device: torch.device | str) -> KVCache:
        """Move all entries to the given device. Returns a new KVCache."""
        return KVCache(kv=self._kv_to(device))

    def _kv_to(
        self, device: torch.device | str
    ) -> dict[int, LayerCacheEntry]:
        """Move the per-layer KV entries to the given device."""
        return {idx: entry.to(device) for idx, entry in self.kv.items()}

    @classmethod
    def concatenate(cls, caches: Sequence[KVCache]) -> KVCache:
        """One cache holding the batch elements of ``caches`` in order.

        Consumes ``caches``: their per-layer entries are released as the result is
        assembled, so the transient memory is one layer's worth rather than a
        second copy of the whole cache.
        """
        raise NotImplementedError(f"{cls.__name__} cannot concatenate caches.")

    @staticmethod
    def _consume_and_concatenate_layers(
        caches: Sequence[KVCache],
    ) -> dict[int, LayerCacheEntry]:
        """Concatenate the per-layer KV entries along the batch, layer by layer.

        Pops each layer from the source caches once it is copied, so the caller
        gives up ownership of ``caches``.
        """
        layers = list(caches[0].kv)
        assert all(list(cache.kv) == layers for cache in caches)
        kv: dict[int, LayerCacheEntry] = {}
        for idx in layers:
            entries = [cache.kv.pop(idx) for cache in caches]
            kv[idx] = type(entries[0]).concatenate(entries)
        return kv

    @staticmethod
    def _cat(items: Sequence[_T], dim: int = 0) -> _T:
        """Concatenate tensors along ``dim``, also inside dicts and lists.

        Every item must have the same structure; ``None`` passes through when all
        items are ``None``.
        """
        first = items[0]
        if first is None:
            assert all(item is None for item in items)
            return first
        if isinstance(first, dict):
            keys = list(first)
            assert all(list(item) == keys for item in items)  # type: ignore[arg-type]
            return {k: KVCache._cat([item[k] for item in items], dim) for k in keys}  # type: ignore[index, return-value]
        if isinstance(first, list):
            return [  # type: ignore[return-value]
                KVCache._cat(parts, dim)
                for parts in zip(*items, strict=True)  # type: ignore[arg-type]
            ]
        return torch.cat(items, dim=dim)  # type: ignore[arg-type, return-value]

    @staticmethod
    def _dict_of_tensors_to(
        state: dict[str, Tensor] | None, device: torch.device | str
    ) -> dict[str, Tensor] | None:
        """Move a dict of tensors to the given device (passing through ``None``)."""
        if state is None:
            return None
        return {k: v.to(device) for k, v in state.items()}

    @staticmethod
    def _list_of_tensors_to(
        tensors: list[Tensor] | None, device: torch.device | str
    ) -> list[Tensor] | None:
        """Move a list of tensors to the given device (passing through ``None``)."""
        if tensors is None:
            return None
        return [t.to(device) for t in tensors]


@dataclass
class TabPFNCache(KVCache):
    """Top-level cache container for the TabPFN explicit KV cache.

    Stores everything needed to skip stages 0-2 for train rows and reuse
    cached K/V in the ICL transformer.

    Attributes:
        kv: Per-layer KV cache for the ICL transformer blocks.
        decoder_keys: Projected many-class decoder keys of shape
            `(B, N_train, H_dec, D_dec)`, i.e. the decoder's `k_projection`
            already applied to the post-ICL, post-norm train embeddings. `None`
            for a regression cache, which has no many-class decoder. Caching the
            keys rather than the embeddings they come from is smaller
            (`H_dec * D_dec` is below the ICL width) and keeps the projection off
            the predict path.
        train_shape: `(batch_size, num_train)` for validation.
        num_classes: Number of output logits inferred from the support labels.
        scaler_cache: Fitted standard-scaler statistics (`mean`, `std`). Allows
            standardising test-only data without train rows present.
        ecdf_context: ECDF bucket edges and their rank bounds per column, `(3,
            B, C, K)` at `ECDF_CONTEXT_DTYPE`, against which test cells are
            ranked. `K` is `min(cell_ecdf_num_buckets, n_train)`, so on a tall
            table this stops growing with the row count.
        inducing_hidden: Per-block inducing hidden states from the
            distribution embedder, each of shape `(B*C_out, n_ind, E)`.
            Allows running `cross_attn_block2` on test rows without
            recomputing `cross_attn_block1` from train rows.
    """

    decoder_keys: torch.Tensor | None = None
    train_shape: tuple[int, int] = (0, 0)
    scaler_cache: dict[str, torch.Tensor] | None = None
    ecdf_context: torch.Tensor | None = None
    inducing_hidden: list[torch.Tensor] | None = None
    num_classes: int | None = None

    @override
    def to(self, device: torch.device | str) -> TabPFNCache:
        """Move all cached tensors to the given device."""
        return replace(
            self,
            kv=self._kv_to(device),
            decoder_keys=(
                self.decoder_keys.to(device) if self.decoder_keys is not None else None
            ),
            scaler_cache=self._dict_of_tensors_to(self.scaler_cache, device),
            ecdf_context=(
                self.ecdf_context.to(device) if self.ecdf_context is not None else None
            ),
            inducing_hidden=self._list_of_tensors_to(self.inducing_hidden, device),
        )

    @override
    @classmethod
    def concatenate(cls, caches: Sequence[KVCache]) -> TabPFNCache:
        """One cache holding the batch elements of ``caches`` in order."""
        assert all(isinstance(cache, TabPFNCache) for cache in caches)
        member_caches = cast("Sequence[TabPFNCache]", caches)
        num_train = {cache.train_shape[1] for cache in member_caches}
        assert len(num_train) == 1, "Caches to concatenate differ in train rows."
        # The joint classifier uses the maximum label across the batch.
        counts = [cache.num_classes for cache in member_caches]
        return TabPFNCache(
            kv=cls._consume_and_concatenate_layers(caches),
            num_classes=None if None in counts else max(counts),
            decoder_keys=cls._cat([c.decoder_keys for c in member_caches]),
            train_shape=(sum(c.train_shape[0] for c in member_caches), num_train.pop()),
            scaler_cache=cls._cat([c.scaler_cache for c in member_caches]),
            # The ECDF context carries the batch on its second axis.
            ecdf_context=cls._cat([c.ecdf_context for c in member_caches], dim=1),
            inducing_hidden=cls._cat([c.inducing_hidden for c in member_caches]),
        )

    def quantize(self, dtype: torch.dtype = QUANTIZED_KV_DTYPE) -> TabPFNCache:
        """Pack dense ICL K/V with per-member scales in INT8 (default) or E4M3.

        Reuse existing packed entries, decoder keys and preprocessing state.
        """
        quantized_kv = {
            idx: (entry.quantize(dtype) if isinstance(entry, KVCacheEntry) else entry)
            for idx, entry in self.kv.items()
        }
        return replace(self, kv=quantized_kv)

# Copyright (c) 2025, Soda team @ Inria. BSD 3-Clause License.
# Adapted from TabICLv2 and Hachure-AI/Lattice; see ../models/tabicl_v2/LICENSE-TabICL.txt
# and ../models/lattice/NOTICE.
"""Per-layer key/value tensors with batch slicing and device transfers."""

from __future__ import annotations

from collections import UserDict
from collections.abc import Callable, MutableMapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import partial
from typing import NamedTuple

import torch
from torch import Tensor
from torch.utils._pytree import register_dataclass, tree_map_only

from ..compilation import compile_region


# Per-member scaling follows Prior Labs' TabPFN KV cache (see its LICENSE and NOTICE).
MEMBER_KV_DTYPES = {
    "int8_per_member": torch.int8,
    "fp8_per_member": torch.float8_e4m3fn,
}
_SYMMETRIC_FORMATS = ("fp8_per_head", *MEMBER_KV_DTYPES)
KV_CACHE_DTYPES = (
    "native",
    *_SYMMETRIC_FORMATS,
    "fp8_per_head_centered",
    "int8_key_fp8_value",
)
_observed_formats = ContextVar("observed_kv_storage_formats", default=None)


@contextmanager
def record_kv_cache_formats():
    """Collect (site, storage format) pairs written during eager cache building."""
    formats = set()
    token = _observed_formats.set(formats)
    try:
        yield formats
    finally:
        _observed_formats.reset(token)


def record_kv_cache_format(name, site):
    if (
        not torch.compiler.is_compiling()
        and (formats := _observed_formats.get()) is not None
    ):
        formats.add((site, name))


def fp8_head_scale(tensor, *, row_dim):
    limit = torch.finfo(torch.float8_e4m3fn).max
    amax = tensor.abs().amax(dim=(row_dim, -1), keepdim=True)
    return (
        amax.clamp_min_(1e-12)
        .div_(limit)
        .clamp_min_(torch.finfo(tensor.dtype).tiny)
        .float()
    )


class QuantizedProjection(NamedTuple):
    """Quantized projection and its broadcastable scale, including batch/table axes."""

    data: Tensor
    scale: Tensor

    @property
    def shape(self):
        return self.data.shape

    @property
    def storage_format(self):
        return "int8_per_member" if self.data.dtype == torch.int8 else "fp8_per_member"

    def dense(self, dtype):
        data = self.data.to(dtype)
        if self.data.dtype == dtype:
            return data * self.scale.to(dtype)
        return data.mul_(self.scale.to(dtype))

    def __reduce_ex__(self, protocol):
        if self.data.element_size() != 1:
            return type(self), (self.data, self.scale)
        return _restore_projection, (
            type(self),
            self.data.view(torch.uint8),
            self.data.dtype,
            self.scale,
        )


def _restore_projection(cls, bits, dtype, scale):
    return cls(bits.view(dtype), scale)


class FP8PerHeadTensor(QuantizedProjection):
    """E4M3 projection and FP32 scale per head, directly usable by FP8 attention."""

    __slots__ = ()
    storage_format = "fp8_per_head"

    @classmethod
    def pack(cls, tensor, *, row_dim=-3, scale=None):
        # Each ensemble member (and each ECOC table) has its own head ranges.
        limit = torch.finfo(torch.float8_e4m3fn).max
        if scale is None:
            scale = fp8_head_scale(tensor, row_dim=row_dim)
            divisor = scale.to(tensor.dtype)
        else:
            # Replayed calibration can originate in a different precision.
            # Supply exactly the divisor used to quantize Q to the FP8 kernel.
            divisor = scale.to(tensor.dtype).clamp_min(torch.finfo(tensor.dtype).tiny)
            scale = divisor.float()
        data = (tensor / divisor).clamp_(-limit, limit).to(torch.float8_e4m3fn)
        return cls(data, scale)

    def dense(self, dtype):
        # Retain SDM's FP32 multiplication followed by rounding to the output dtype.
        return self.data.to(dtype).mul_(self.scale)


# Centered and mixed formats follow NVIDIA SDM sdm/cache.py (Apache-2.0).
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
class _CenteredFP8(FP8PerHeadTensor):
    __slots__ = ()
    storage_format = "fp8_per_head_centered"


def _center_keys(k, row_dim):
    # Subtracting a per-head/channel offset changes all logits for one query
    # by the same amount. Keep only the centered keys used by attention.
    return k - k.mean(row_dim, keepdim=True, dtype=torch.float32).to(k.dtype)


def _pack_centered(k, v, *, row_dim):
    return (
        _CenteredFP8.pack(_center_keys(k, row_dim), row_dim=row_dim),
        _CenteredFP8.pack(v, row_dim=row_dim),
    )


class _BlockInt8Key(QuantizedProjection):
    __slots__ = ()
    storage_format = "int8_key_fp8_value"
    block_rows = 64

    def dense(self, dtype, *, row_dim):
        scales = self.scale.repeat_interleave(self.block_rows, dim=row_dim)
        scales = scales.narrow(row_dim, 0, self.shape[row_dim])
        return self.data.to(dtype, memory_format=torch.contiguous_format).mul_(scales)


class _ChannelFP8Value(QuantizedProjection):
    __slots__ = ()
    storage_format = "int8_key_fp8_value"

    def dense(self, dtype):
        return self.data.to(dtype, memory_format=torch.contiguous_format).mul_(
            self.scale
        )


def _pack_mixed(k, v, *, row_dim):
    # Reduce a row of peaks rather than padding the full-precision key matrix.
    keys = _center_keys(k.movedim(row_dim, -2).contiguous(), -2)
    n = keys.size(-2)
    block = _BlockInt8Key.block_rows
    peaks = keys.abs().amax(-1).float()
    peaks = torch.nn.functional.pad(peaks, (0, -n % block))
    ks = (peaks.unflatten(-1, (-1, block)).amax(-1, keepdim=True) / 127).clamp_min_(
        1e-12
    )
    row_scales = ks.repeat_interleave(block, dim=-2)[..., :n, :]
    # SDM rounds the scaled key in the source dtype before rounding to INT8.
    key = keys.div_(row_scales).round_().clamp_(-127, 127).to(torch.int8)
    # SDM's mixed format scales each value channel to a maximum of 2.25.
    vs = (v.abs().amax(row_dim, keepdim=True) / 2.25).clamp_min_(
        torch.finfo(v.dtype).tiny
    )
    value = (v / vs).clamp_(-448, 448).to(torch.float8_e4m3fn)
    return (
        _BlockInt8Key(key.movedim(-2, row_dim), ks.movedim(-2, row_dim)),
        _ChannelFP8Value(value, vs.float()),
    )


def _unpack_mixed(k, v, *, dtype, row_dim):
    return k.dense(dtype, row_dim=row_dim), v.dense(dtype)


def _mixed_bytes(rows, heads, head_dim, dtype):
    blocks = (rows + _BlockInt8Key.block_rows - 1) // _BlockInt8Key.block_rows
    return 2 * rows * heads * head_dim + 4 * heads * (blocks + head_dim)


def _restore_fp8(bits, scale):
    # Referenced by pickles written before per-member formats shared the reducer.
    return FP8PerHeadTensor(bits.view(torch.float8_e4m3fn), scale)


def map_projection(fn, value, *others):
    """Apply a layout or batch operation to dense storage or both packed components."""
    if isinstance(value, QuantizedProjection):
        return type(value)(
            fn(value.data, *(p.data for p in others)),
            fn(value.scale, *(p.scale for p in others)),
        )
    return fn(value, *others)


def pack_projection(tensor, storage_format, *, row_dim=-3):
    """Keep independent scales for every leading attention table in a batch."""
    if storage_format == "native":
        return tensor
    if storage_format == "fp8_per_head":
        return FP8PerHeadTensor.pack(tensor, row_dim=row_dim)
    if storage_format not in MEMBER_KV_DTYPES:
        raise ValueError(
            f"Pack K and V together with cache_projections for {storage_format!r}"
        )
    dtype = MEMBER_KV_DTYPES[storage_format]
    limit = 127 if dtype == torch.int8 else torch.finfo(dtype).max
    amax = tensor.abs().amax(dim=(-3, -2, -1), keepdim=True)
    scale = (amax / limit).clamp_min_(torch.finfo(tensor.dtype).tiny)
    scaled = tensor / scale
    if dtype == torch.int8:
        scaled.round_()
    return QuantizedProjection(scaled.clamp_(-limit, limit).to(dtype), scale)


@dataclass(frozen=True)
class _KVFormat:
    pack: Callable
    unpack: Callable
    storage_bytes: Callable
    projection_types: tuple[type, type] | None


_KV_FORMATS = {}


def kv_cache_formats():
    """Registered pair formats, in registration order, including dense storage."""
    return ("native", *_KV_FORMATS)


class RegisteredKVFormats:
    """Expose current codec names on participating family configurations."""

    def __init__(self, *aliases):
        self.aliases = aliases

    def __get__(self, instance, owner):
        return (*kv_cache_formats(), "auto", *self.aliases)


def _dense_pair(k, v, *, dtype, row_dim):
    return k.dense(dtype), v.dense(dtype)


def register_kv_cache_format(
    name, pack, *, storage_bytes, unpack=_dense_pair, projection_types=None
):
    """Register a pair codec before loading configurations or fitted contexts.

    pack(k, v, *, row_dim) returns two QuantizedProjection subclasses with
    storage_format=name. Data keeps the logical shape. Scale keeps the batch
    axes and the logical row/head/channel order. The row axis may index
    blocks; the head axis must be shared or per-head for GQA slicing.
    unpack(k, v, *, dtype, row_dim) restores dense tensors.
    storage_bytes(rows, heads, head_dim, dtype) budgets one K/V pair per table.
    Optionally declare the two concrete projection_types for eager-identical
    compiled inference. Such packers must return fresh, non-aliasing tensors
    and support FakeTensor inputs without inspecting tensor values.
    """
    if (
        not isinstance(name, str)
        or not name.strip()
        or name in (*kv_cache_formats(), "auto", "int8", "fp8", "adaptive")
        or not all(callable(fn) for fn in (pack, unpack, storage_bytes))
    ):
        raise ValueError(f"Invalid or already registered KV cache format: {name!r}")
    if projection_types is not None and (
        not isinstance(projection_types, tuple)
        or len(projection_types) != 2
        or not all(
            isinstance(t, type) and issubclass(t, QuantizedProjection)
            for t in projection_types
        )
    ):
        raise ValueError(
            "projection_types must contain two QuantizedProjection classes"
        )
    _KV_FORMATS[name] = _KVFormat(pack, unpack, storage_bytes, projection_types)


def _pack_builtin(k, v, *, row_dim, name):
    return (
        pack_projection(k, name, row_dim=row_dim),
        pack_projection(v, name, row_dim=row_dim),
    )


def _builtin_bytes(rows, heads, head_dim, dtype, *, per_head):
    return 2 * (rows * heads * head_dim + (heads * 4 if per_head else dtype.itemsize))


for _name in _SYMMETRIC_FORMATS:
    register_kv_cache_format(
        _name,
        partial(_pack_builtin, name=_name),
        storage_bytes=partial(_builtin_bytes, per_head=_name == "fp8_per_head"),
        projection_types=(
            FP8PerHeadTensor if _name == "fp8_per_head" else QuantizedProjection,
        )
        * 2,
    )


register_kv_cache_format(
    "fp8_per_head_centered",
    _pack_centered,
    storage_bytes=partial(_builtin_bytes, per_head=True),
    projection_types=(_CenteredFP8, _CenteredFP8),
)
register_kv_cache_format(
    "int8_key_fp8_value",
    _pack_mixed,
    unpack=_unpack_mixed,
    storage_bytes=_mixed_bytes,
    projection_types=(_BlockInt8Key, _ChannelFP8Value),
)


def kv_pair_bytes(name, rows, heads, head_dim, dtype):
    if name == "native":
        return 2 * rows * heads * head_dim * dtype.itemsize
    return _KV_FORMATS[name].storage_bytes(rows, heads, head_dim, dtype)


def unpack_kv(k, v, *, dtype, row_dim):
    codec = _KV_FORMATS[k.storage_format]
    if codec.projection_types is None:
        return codec.unpack(k, v, dtype=dtype, row_dim=row_dim)
    return _decode_cache(k, v, dtype=dtype, row_dim=row_dim, site=k.storage_format)


@compile_region(row_dim="row_dim")
def _decode_cache(k, v, *, dtype, row_dim, site):
    return _KV_FORMATS[site].unpack(k, v, dtype=dtype, row_dim=row_dim)


def _pack_kv_tensors(
    k: Tensor, v: Tensor, name: str, row_dim: int
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    key, value = _KV_FORMATS[name].pack(k, v, row_dim=row_dim)
    return key.data, key.scale, value.data, value.scale


# Compilers can fuse a scale computation with division in FP32, omitting
# FP16/BF16 rounding before an integer or E4M3 cast. Cache bits must persist
# across execution modes. The same packer also infers fake shapes and strides.
_pack_kv_op = torch.library.custom_op(
    "tabkit::pack_kv", _pack_kv_tensors, mutates_args=()
)
_pack_kv_op.register_fake(_pack_kv_tensors)


def cache_projections(kv, dtype, *, row_dim=-3, site=None):
    if dtype != "native":
        codec = _KV_FORMATS[dtype]
        if (
            torch.compiler.is_compiling()
            and not torch.is_grad_enabled()
            and codec.projection_types is not None
        ):
            kd, ks, vd, vs = _pack_kv_op(*kv, dtype, row_dim)
            kt, vt = codec.projection_types
            k, v = kt(kd, ks), vt(vd, vs)
        else:
            k, v = codec.pack(*kv, row_dim=row_dim)
        if dtype not in KV_CACHE_DTYPES:
            for packed, source in zip((k, v), kv):
                head_axis = -2 if row_dim % source.ndim == source.ndim - 3 else -3
                if (
                    not isinstance(packed, QuantizedProjection)
                    or packed.storage_format != dtype
                    or packed.shape != source.shape
                    or packed.scale.shape[:-3] != source.shape[:-3]
                    or packed.scale.ndim != source.ndim
                    or packed.scale.size(head_axis) not in (1, source.size(head_axis))
                ):
                    raise ValueError(
                        f"Invalid projection or scale layout from KV format {dtype!r}"
                    )
        kv = (k, v)
    record_kv_cache_format(dtype, site)
    return kv


def prepare_context_kv(kv, storage_format, *, query_heads=None, row_dim=-3, site=None):
    """Return (KV for encoding support, KV for serving queries).

    Round the full context once, then retain the requested head prefix with its
    original scales. Both results alias the same pair when all heads are served.
    A None format requests uncached projections and records no storage event.
    """
    if storage_format is not None:
        kv = cache_projections(kv, storage_format, row_dim=row_dim, site=site)
    if query_heads is None:
        return kv, kv
    shape = kv[0].shape
    row_axis = row_dim % len(shape)
    if row_axis not in (len(shape) - 2, len(shape) - 3):
        raise ValueError(
            "Expected K/V with trailing (rows, heads, dim) or (heads, rows, dim)"
        )
    head_dim = -2 if row_axis == len(shape) - 3 else -3
    if query_heads == shape[head_dim]:
        return kv, kv
    if not 0 < query_heads < shape[head_dim]:
        raise ValueError(f"Cannot retain {query_heads} of {shape[head_dim]} KV heads")

    def retain_heads(tensor):
        # Per-member scales broadcast over heads and have no prefix to copy.
        if tensor.size(head_dim) == 1:
            return tensor
        return tensor.narrow(head_dim, 0, query_heads).clone(
            memory_format=torch.contiguous_format
        )

    return kv, tuple(map_projection(retain_heads, p) for p in kv)


@dataclass
class KVCacheEntry:
    """Dense or packed K/V with layout [..., heads, rows, dim] and optional Q scale."""

    key: Tensor | QuantizedProjection | None = None
    value: Tensor | QuantizedProjection | None = None
    query_scale: Tensor | None = None

    def as_tuple(self):
        """Tensor tree for staging and serialization, omitting unused calibration."""
        if self.query_scale is None:
            return self.key, self.value
        return self.key, self.value, self.query_scale

    def is_valid(self) -> bool:
        """Check if this cache entry contains valid data."""
        return self.key is not None and self.value is not None

    def __getitem__(self, indices) -> KVCacheEntry:
        """Slice key/value along batch dimensions.

        Returns a new KVCacheEntry with sliced tensors, or an empty entry
        if this entry is not valid.
        """
        if not self.is_valid():
            return KVCacheEntry()
        return KVCacheEntry(
            *(map_projection(lambda t: t[indices], p) for p in (self.key, self.value)),
            query_scale=None if self.query_scale is None else self.query_scale[indices],
        )

    def __setitem__(self, indices, other: KVCacheEntry):
        """Write a batch slice into this entry."""
        if other.is_valid() and self.is_valid():

            def assign(dst, src):
                dst[indices] = src.to(dst)
                return dst

            map_projection(assign, self.key, other.key)
            map_projection(assign, self.value, other.value)
            if other.query_scale is not None:
                assign(self.query_scale, other.query_scale)

    def to(self, device, dtype=None, non_blocking=False) -> KVCacheEntry:
        """Move this entry to the given device and optionally cast dtype.

        Returns a new KVCacheEntry.
        """
        if not self.is_valid():
            return KVCacheEntry()

        def move(p):
            target = None if isinstance(p, QuantizedProjection) else dtype
            return map_projection(
                lambda t: t.to(device=device, dtype=target, non_blocking=non_blocking),
                p,
            )

        scale = self.query_scale
        if scale is not None:
            scale = scale.to(device=device, non_blocking=non_blocking)
        return KVCacheEntry(move(self.key), move(self.value), scale)

    @staticmethod
    def concat(entries: list[KVCacheEntry], dim: int = 0) -> KVCacheEntry:
        """Concatenate valid batches, preserving an empty entry when none are populated."""
        keys = [e.key for e in entries if e.is_valid()]
        values = [e.value for e in entries if e.is_valid()]
        if not keys:
            return KVCacheEntry()

        def cat(*parts):
            return torch.cat(parts, dim=dim)

        scales = [e.query_scale for e in entries if e.is_valid()]
        if any(s is None for s in scales) and not all(s is None for s in scales):
            raise ValueError("Inconsistent query calibration across cache batches")
        scale = None if scales[0] is None else cat(*scales)
        return KVCacheEntry(
            map_projection(cat, *keys), map_projection(cat, *values), scale
        )


@dataclass
class ReplayedQueryScale(KVCacheEntry):
    """A calibrated query replay whose K/V are projected from layer inputs."""

    rows_normalized: bool = False


class _BatchLayers(UserDict):
    """Route layer assignments to one batch slice and keep only views for local reads."""

    def __init__(self, cache, indices, batch_shape, device):
        super().__init__()
        self.cache = cache
        self.indices = indices
        self.batch_shape = batch_shape
        self.device = device

    def __setitem__(self, index, entry):
        # The first non-padded slice determines the layout of this layer.
        cache = self.cache
        part = type(cache)(kv={index: entry})
        if not part.is_populated():
            return
        if index not in cache.kv:
            cache.preallocate(part, self.batch_shape, device=self.device)
        cache[self.indices] = part
        full = cache.kv[index]
        if isinstance(full, KVCacheEntry):
            self.data[index] = full[self.indices]
        else:
            self.data[index] = {name: t[self.indices] for name, t in full.items()}


@dataclass
class KVCache:
    """Base class for key-value caches used across model components."""

    kv: MutableMapping[int, KVCacheEntry] = field(default_factory=dict)

    def batch_writer(self, indices, batch_shape, *, device) -> KVCache:
        """Return an empty, typed cache that writes each layer into its final slice."""
        return type(self)(kv=_BatchLayers(self, indices, tuple(batch_shape), device))

    @classmethod
    def concat(cls, caches: list[KVCache], dim: int = 0) -> KVCache:
        """Merge member batches, including layers absent from fully padded batches."""
        indices = sorted({i for cache in caches for i in cache.kv})
        return cls(kv={
            i: KVCacheEntry.concat([c.kv[i] for c in caches if i in c.kv], dim=dim)
            for i in indices
        })

    def is_populated(self) -> bool:
        """Check if this cache has valid entries.

        Returns True when the cache contains data (use_cache mode).
        Returns False when the cache is empty (store_cache mode).
        """
        return any(entry.is_valid() for entry in self.kv.values())

    def __getitem__(self, indices) -> KVCache:
        """Slice all entries along batch dimensions.

        Returns a new cache of the same subclass type with sliced entries.
        """
        sliced_kv = {idx: entry[indices] for idx, entry in self.kv.items()}
        return self.__class__(kv=sliced_kv)

    def __setitem__(self, indices, other: KVCache):
        """Write batch-sliced entries into this pre-allocated cache."""
        for idx, other_entry in other.kv.items():
            if idx in self.kv:
                target = self.kv[idx]
                assert target.is_valid(), (
                    f"Cannot write to cache index {idx} because it is not valid."
                )
                target[indices] = other_entry

    def to(self, device, dtype=None, non_blocking=False) -> KVCache:
        """Move all entries to the given device and optionally cast dtype.

        Returns a new cache of the same subclass type.
        """
        moved_kv = {
            idx: entry.to(device, dtype=dtype, non_blocking=non_blocking)
            for idx, entry in self.kv.items()
        }
        return self.__class__(kv=moved_kv)

    def preallocate(
        self, reference: KVCache, batch_shape: tuple, device="cpu", dtype=None
    ):
        """Pre-allocate entries in this cache based on shapes from a reference."""

        def allocate(p):
            target = None if isinstance(p, QuantizedProjection) else dtype
            return map_projection(
                lambda t: t.new_zeros(
                    batch_shape + t.shape[-3:], dtype=target, device=device
                ),
                p,
            )

        for idx, ref_entry in reference.kv.items():
            if ref_entry.is_valid():
                self.kv[idx] = KVCacheEntry(
                    allocate(ref_entry.key),
                    allocate(ref_entry.value),
                    None
                    if ref_entry.query_scale is None
                    else ref_entry.query_scale.new_zeros(
                        batch_shape + ref_entry.query_scale.shape[-3:], device=device
                    ),
                )


def projection_input(rows: Tensor) -> Tensor:
    """Persist the input precision used by the autocast linear projection."""
    device = rows.device.type
    if torch.is_autocast_enabled(device):
        rows = rows.to(torch.get_autocast_dtype(device))
    return rows.contiguous()


class LayerInputCache(KVCache):
    """ICL layer inputs and optional support-derived FP8 query scales, sliced by member."""

    def store(self, index, rows, query_scale=None, *, normalized=False):
        # Keep the format self-describing across slicing, offload and save/load.
        entry = {"normalized_rows" if normalized else "rows": rows}
        if query_scale is not None:
            entry["query_scale"] = query_scale
        self.kv[index] = entry

    def replay(self, index):
        entry = self.kv[index]
        scale = ReplayedQueryScale(
            query_scale=entry.get("query_scale"), rows_normalized="normalized_rows" in entry
        )
        return entry["normalized_rows" if scale.rows_normalized else "rows"], scale

    @classmethod
    def concat(cls, caches, dim=0):
        return cls({
            i: {key: torch.cat([cache.kv[i][key] for cache in caches], dim=dim)
                for key in entry}
            for i, entry in caches[0].kv.items()
        })

    def is_populated(self):
        return bool(self.kv)

    def __getitem__(self, indices):
        return type(self)(tree_map_only(Tensor, lambda t: t[indices], self.kv))

    def __setitem__(self, indices, other):
        for layer, values in other.kv.items():
            for name, tensor in values.items():
                self.kv[layer][name][indices].copy_(tensor)

    def to(self, device, dtype=None, non_blocking=False):
        return type(self)(
            tree_map_only(
                Tensor, lambda t: t.to(device, non_blocking=non_blocking), self.kv
            )
        )

    def preallocate(self, reference, batch_shape, device="cpu", dtype=None):
        def allocate(tensor):
            return tensor.new_empty(
                (*batch_shape, *tensor.shape[len(batch_shape) :]), device=device
            )

        self.kv.update(tree_map_only(Tensor, allocate, reference.kv))


register_dataclass(LayerInputCache)


def context_projections(
    block, rows, ncontext, cache, name, *, dtype="native", site=None
):
    """Record or replay projections of the context prefix for one attention layer."""
    if cache is not None and name in cache:
        return cache[name]
    kv = block.projections(rows[..., :ncontext, :])
    if cache is not None:
        kv, cache[name] = prepare_context_kv(kv, dtype, site=site)
    return kv

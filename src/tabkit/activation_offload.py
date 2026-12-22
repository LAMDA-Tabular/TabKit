# Copyright (c) 2025, Soda team @ Inria. BSD-3-Clause. See models/tabicl_v2/LICENSE-TabICL.txt.
# Includes TabAbax adaptations (c) 2026 TabAbax. See models/tababax/NOTICE.
"""Activation batching, storage and transfer for TabICL, Lattice and TabAbax."""

from __future__ import annotations

import itertools
import math
import os
import uuid
import warnings
import weakref
from collections import OrderedDict
from enum import Enum, auto
from typing import Any, Dict, Iterator, List, Optional, Tuple, Union

import numpy as np
import torch
from torch import Tensor

from .fit_offload import fit_chunk_bytes, host_buffer, offloading_fit


class MemoryEstimator:
    """Estimates peak activation memory requirements for different attention-based components."""

    # Coefficients and intercepts for memory estimation (from profiling)
    coefficients: Dict[str, list] = {
        "tf_col": [1.456149314e-01, 1.94081457e-05, 4.88223400e-03],
        "tf_row": [-2.06831848e-05, 2.27205969e-04, 5.37117114e-03],
        "tf_icl": [-4.03932756e-02, 5.42811085e-07, 1.95312473e-02],
    }
    intercepts: Dict[str, float] = {
        "tf_col": 142.91294659096457,
        "tf_row": 138.53653545318957,
        "tf_icl": 142.84243874417552,
    }

    @staticmethod
    def estimate_peak_mem(
        batch_size: int,
        seq_len: int,
        enc_name: str,
        include_inputs: bool = True,
        in_dim: Optional[int] = None,
    ) -> float:
        """Estimate peak memory usage for a given component with specified batch size and sequence length."""
        coefs = MemoryEstimator.coefficients[enc_name]
        inter = MemoryEstimator.intercepts[enc_name]
        peak_activation_mem = (
            coefs[0] * batch_size
            + coefs[1] * seq_len
            + coefs[2] * batch_size * seq_len
            + inter
        )

        if include_inputs:
            assert in_dim is not None, (
                "Input dimension must be provided for input memory estimation"
            )
            bytes_per_element = 4  # float32
            n_elements = batch_size * seq_len * in_dim
            mem_inputs = n_elements * bytes_per_element / (1024**2)
            peak_activation_mem += mem_inputs

        return peak_activation_mem

    @staticmethod
    def estimate_batch_size(
        seq_len: int,
        target_memory: float,
        enc_name: str,
        include_inputs: bool = True,
        in_dim: Optional[int] = None,
    ) -> int:
        """Estimate the batch size that fits within the target memory budget."""
        if target_memory <= 0:
            return 1
        coefs = MemoryEstimator.coefficients[enc_name]
        intercept = MemoryEstimator.intercepts[enc_name]

        numerator = target_memory - coefs[1] * seq_len - intercept
        denominator = coefs[0] + coefs[2] * seq_len
        if include_inputs and in_dim is not None:
            denominator += seq_len * in_dim * 4 / (1024**2)

        if denominator <= 0:
            return 1

        return max(1, int(numerator / denominator))


class OffloadMode(Enum):
    """Offload mode for intermediate results."""

    GPU = auto()  # Keep everything on GPU (fastest if it fits)
    CPU = auto()  # Offload to CPU pinned memory
    DISK = auto()  # Offload to disk via memory-mapped files


class PinnedBufferPool:
    """Pool of pinned CPU memory buffers for efficient GPU-to-CPU transfers."""

    def __init__(self, max_buffers_per_shape: int = 4):
        self._pool: Dict[Tuple[Tuple[int, ...], torch.dtype], List[Tensor]] = {}
        self._max_per_shape = max_buffers_per_shape

    def get(self, shape: Tuple[int, ...], dtype: torch.dtype) -> Tensor:
        """Get a pinned buffer, creating one if necessary."""
        key = (shape, dtype)
        pool = self._pool.get(key)
        if pool:
            return pool.pop()
        return host_buffer(shape, dtype, pin=True)

    def put(self, buf: Tensor) -> None:
        """Return a buffer to the pool for reuse."""
        if not buf.is_pinned():
            return  # Don't pool non-pinned buffers
        key = (tuple(buf.shape), buf.dtype)
        pool = self._pool.setdefault(key, [])
        if len(pool) < self._max_per_shape:
            pool.append(buf)

    def clear(self) -> None:
        """Clear all pooled buffers."""
        self._pool.clear()


class DiskTensor:
    """A tensor backed by a memory-mapped file on disk."""

    def __init__(
        self,
        shape: Tuple[int, ...],
        dtype: torch.dtype,
        path: str,
        cleanup: bool = True,
    ):
        self.shape = shape
        self.dtype = dtype
        self.path = path
        self._cleanup = cleanup

        # Handle dtype mapping (numpy doesn't support bfloat16)
        self._storage_dtype, self._np_dtype, self._needs_view = self._resolve_dtype(
            dtype
        )

        # Create the memory-mapped file
        os.makedirs(os.path.dirname(path), exist_ok=True)
        nbytes = int(np.dtype(self._np_dtype).itemsize * math.prod(shape))

        # Pre-allocate file
        with open(path, "wb") as f:
            f.truncate(nbytes)

        # Create memmap and torch view
        self._memmap = np.memmap(path, mode="r+", dtype=self._np_dtype, shape=shape)
        self._tensor = torch.from_numpy(self._memmap)

        if self._needs_view:
            # View as the target dtype (e.g., bfloat16)
            self._tensor = self._tensor.view(dtype)

        # Setup cleanup finalizer
        if cleanup:
            self._finalizer = weakref.finalize(self, self._cleanup_file, path)

    @staticmethod
    def _resolve_dtype(dtype: torch.dtype) -> Tuple[torch.dtype, np.dtype, bool]:
        """Resolve torch dtype to numpy dtype for storage."""
        if dtype == torch.bfloat16:
            # Store as uint16, view as bfloat16
            return torch.uint16, np.uint16, True
        elif dtype == torch.float16:
            return torch.float16, np.float16, False
        elif dtype == torch.float32:
            return torch.float32, np.float32, False
        elif dtype == torch.float64:
            return torch.float64, np.float64, False
        elif dtype == torch.int32:
            return torch.int32, np.int32, False
        elif dtype == torch.int64:
            return torch.int64, np.int64, False
        else:
            # Default to float32
            return torch.float32, np.float32, False

    @staticmethod
    def _cleanup_file(path: str) -> None:
        """Cleanup function called by weakref.finalize."""
        try:
            os.remove(path)
        except (FileNotFoundError, OSError):
            pass

    @property
    def tensor(self) -> Tensor:
        """Get the torch tensor view of this disk tensor."""
        return self._tensor

    def __getitem__(self, indices) -> Tensor:
        """Index into the tensor."""
        return self._tensor[indices]

    def __setitem__(self, indices, value: Tensor) -> None:
        """Write to the tensor (automatically persists to disk)."""
        if not value.is_cpu:
            value = value.cpu()
        self._tensor[indices] = value

    def flush(self) -> None:
        """Flush changes to disk."""
        self._memmap.flush()

    @property
    def nbytes(self) -> int:
        """Return total size in bytes."""
        return self._memmap.nbytes


def devices_match(a: torch.device, b: torch.device) -> bool:
    """Return whether two devices refer to the same backend placement.

    ``torch.device("cuda")`` (index ``None``) matches ``cuda:0``, and likewise
    for MPS/XPU. When both sides carry an explicit index they must agree.
    """
    if a.type != b.type:
        return False
    if a.index is None or b.index is None:
        return True
    return a.index == b.index


class AsyncCopyManager:
    """Manages asynchronous device-to-CPU copies using backend streams."""

    def __init__(
        self,
        device: torch.device,
        max_pending: int = 4,
        buffer_pool: Optional[PinnedBufferPool] = None,
    ):
        self.device = device
        self.max_pending = max_pending
        # A fit can visit much larger shapes than subsequent requests. Keep
        # its staging buffers local to this pass, away from the serving pool.
        if offloading_fit():
            buffer_pool = None
        self.buffer_pool = buffer_pool or PinnedBufferPool(max_buffers_per_shape=8)

        backend_name = getattr(device, "type", None)
        self._backend_api = (
            getattr(torch, backend_name, None) if backend_name is not None else None
        )

        is_available = getattr(self._backend_api, "is_available", None)
        backend_available = (
            callable(is_available) and is_available()
            if self._backend_api is not None
            else False
        )

        # Create dedicated copy stream when backend exposes stream/event primitives.
        self._copy_stream: Optional[Any] = None
        stream_ctor = getattr(self._backend_api, "Stream", None)
        if backend_available and callable(stream_ctor):
            try:
                self._copy_stream = stream_ctor(device=device)
            except Exception:
                self._copy_stream = None

        # Pending copies: (pinned_buffer, target, indices, event)
        self._pending: List[Tuple[Tensor, Any, tuple, Optional[Any]]] = []
        self._bytes_written: float = 0.0  # Track bytes in MB for flush control
        self._warned_sync_fallback = False

    def _warn_sync_fallback(self, reason: str) -> None:
        """Warn once per manager when async copy is unavailable for this backend.

        MPS has no stream/event D2H APIs, so the sync fallback is expected and
        stays silent there. Unexpected backends still warn once.
        """
        if self._warned_sync_fallback:
            return

        if self.device.type == "mps":
            return

        warnings.warn(
            f"AsyncCopyManager falling back to synchronous copy on backend '{self.device.type}': {reason}.",
            RuntimeWarning,
            stacklevel=3,
        )
        self._warned_sync_fallback = True

    def _sync_copy(
        self,
        device_tensor: Tensor,
        target: Union[Tensor, DiskTensor],
        indices: tuple,
        reason: Optional[str] = None,
    ) -> None:
        """Fallback synchronous copy path used when async primitives are unavailable."""
        if reason is not None:
            self._warn_sync_fallback(reason)
        if isinstance(target, Tensor):
            target[indices].copy_(device_tensor)
        else:
            target[indices] = device_tensor.cpu()
        self._bytes_written += (
            device_tensor.numel() * device_tensor.element_size() / (1024 * 1024)
        )

    def submit_copy(
        self,
        device_tensor: Tensor,
        target: Union[Tensor, DiskTensor],
        indices: tuple,
    ) -> None:
        """Submit an async copy from the execution device to target storage."""
        if self._copy_stream is None:
            self._sync_copy(
                device_tensor,
                target,
                indices,
                reason="backend does not provide async stream support",
            )
            return

        current_stream_fn = getattr(self._backend_api, "current_stream", None)
        stream_ctx_fn = getattr(self._backend_api, "stream", None)
        event_ctor = getattr(self._backend_api, "Event", None)
        if (
            not callable(current_stream_fn)
            or not callable(stream_ctx_fn)
            or not callable(event_ctor)
            or not hasattr(device_tensor, "record_stream")
        ):
            self._sync_copy(
                device_tensor,
                target,
                indices,
                reason="backend does not provide full async stream/event primitives",
            )
            return

        # Get a pinned buffer
        pinned_buf = self.buffer_pool.get(
            tuple(device_tensor.shape), device_tensor.dtype
        )
        if not pinned_buf.is_pinned():
            self._sync_copy(device_tensor, target, indices)
            return

        # Capture compute stream before switching context
        compute_stream = current_stream_fn(device=self.device)

        # Tell the caching allocator that copy_stream is also using device_tensor's memory,
        # so it won't be reclaimed until the copy completes.
        device_tensor.record_stream(self._copy_stream)

        # Async copy device -> pinned buffer on dedicated stream
        with stream_ctx_fn(self._copy_stream):
            # Wait for compute stream to finish producing device_tensor
            self._copy_stream.wait_stream(compute_stream)
            pinned_buf.copy_(device_tensor, non_blocking=True)
            event = event_ctor()
            event.record(self._copy_stream)

        self._pending.append((pinned_buf, target, indices, event))

        # Drain if too many pending
        while len(self._pending) >= self.max_pending:
            self._drain_one()

    def _drain_one(self) -> float:
        """Complete one pending copy, return bytes written in MB."""
        if not self._pending:
            return 0.0

        pinned_buf, target, indices, event = self._pending.pop(0)
        if event is not None:
            event.synchronize()

        target[indices] = pinned_buf

        bytes_mb = pinned_buf.numel() * pinned_buf.element_size() / (1024 * 1024)
        self._bytes_written += bytes_mb

        # Return buffer to pool
        self.buffer_pool.put(pinned_buf)

        return bytes_mb

    def drain_all(self) -> float:
        """Complete all pending copies, return total bytes written in MB."""
        while self._pending:
            self._drain_one()
        return self._bytes_written

    def get_bytes_written(self) -> float:
        """Get total bytes written so far in MB."""
        return self._bytes_written

    def reset_bytes_counter(self) -> None:
        """Reset the bytes written counter."""
        self._bytes_written = 0.0

    def clear(self) -> None:
        """Clear pending copies without completing them."""
        self._pending.clear()


class ActivationManager:
    """Batch one encoder stage and place its output on the device, host or disk.

    StageRunner supplies the device, budget and cache type.
    """

    cache_type: type

    def __init__(self, enc_name: str, out_dim: int, out_no_seq: bool = False):
        self.enc_name = enc_name
        self.out_dim = out_dim
        self.out_no_seq = out_no_seq
        self._is_configured = False

    def _is_tensor_on_exe_device(self, tensor: Tensor) -> bool:
        """Return whether the tensor is already on the configured execution device."""
        return isinstance(tensor, torch.Tensor) and devices_match(
            tensor.device, self.exe_device
        )

    def _batch_size_for_budget(
        self, target_mem, seq_len, include_inputs, in_dim, max_bs=50_000, min_bs=1
    ):
        """Estimate one stage's batch size in a fixed activation budget (MiB)."""
        estimated_bs = MemoryEstimator.estimate_batch_size(
            seq_len, target_mem, self.enc_name, include_inputs, in_dim
        )

        if estimated_bs > max_bs and self.verbose:
            print(
                f"Warning: Estimated batch size {estimated_bs} exceeds maximum safe limit. "
                f"Capping batch size to {max_bs}."
            )

        safe_bs = min(max(min_bs, estimated_bs), max_bs)
        if offloading_fit() and self.enc_name in ("tf_col", "tf_row"):
            # A column batch writes the host workspace. A row batch reads it.
            width = self.out_dim if self.enc_name == "tf_col" else in_dim
            tile = fit_chunk_bytes(self.exe_device) // max(1, seq_len * (width or 1) * 4)
            safe_bs = min(safe_bs, max(1, tile))
        return safe_bs

    def _allocate_output_buffer(self, mode: OffloadMode, shape, dtype: torch.dtype) -> Tensor | DiskTensor:
        """Allocate the requested storage. Only the stage runner decides when to split."""
        if mode is OffloadMode.GPU:
            return torch.empty(shape, dtype=dtype, device=self.exe_device)
        if mode is OffloadMode.CPU:
            nbytes = math.prod(shape) * dtype.itemsize
            pin = self.exe_device.type == "cuda" and nbytes <= self.max_pinned_memory_mb * (1 << 20)
            return host_buffer(shape, dtype, pin=pin)
        name = f"{self.disk_file_prefix}{self.enc_name}_{uuid.uuid4().hex}.mmap"
        path = os.path.join(self.disk_offload_dir, name)
        return DiskTensor(shape, self.disk_dtype or dtype, path, cleanup=self.disk_cleanup)

    def _to_exe_device(self, tensor: Tensor) -> Tensor:
        """Move tensor to execution device if not already there."""
        if self._is_tensor_on_exe_device(tensor):
            return tensor
        if isinstance(tensor, torch.Tensor):
            return tensor.to(self.exe_device, non_blocking=True)
        return tensor

    def _prepare_inputs(self, inputs: OrderedDict[str, Any]) -> Dict[str, Any]:
        """Move all inputs to execution device.

        Tensors are moved via to_exe_device, populated KVCaches are moved to
        exe_device, empty KVCaches and non-tensor values are passed through.
        """
        prepared: Dict[str, Any] = {}
        for name, value in inputs.items():
            if isinstance(value, torch.Tensor):
                prepared[name] = self._to_exe_device(value)
            elif isinstance(value, self.cache_type):
                prepared[name] = (
                    value.to(self.exe_device) if value.is_populated() else value
                )
            else:
                prepared[name] = value
        return prepared

    @staticmethod
    def compute_split_sizes(batch_dims: Tuple[int, ...], batch_size: int) -> List[int]:
        """Plan how to split batch dimensions based on memory constraints."""
        elements_left = batch_size
        split_sizes: List[int] = []

        for dim_size in batch_dims:
            if elements_left >= dim_size:
                split_sizes.append(dim_size)
                elements_left //= dim_size
            else:
                split_sizes.append(max(1, elements_left))
                elements_left = 1

        return split_sizes

    @staticmethod
    def compute_n_batches(batch_dims: Tuple[int, ...], split_sizes: List[int]) -> int:
        """Compute total number of batches given batch dimensions and split sizes."""
        n = 1
        for dim_size, bs in zip(batch_dims, split_sizes, strict=True):
            n *= math.ceil(dim_size / bs)
        return n

    def cache_outputs(self, inputs):
        """Identify the caches being filled before any batch allocates storage."""
        return {
            name for name, value in inputs.items()
            if isinstance(value, self.cache_type) and not value.is_populated()
        }

    def store_batch(self, inputs, batch, indices, batch_dims, store_cache_keys):
        """Allocate from the first populated batch and write each result into its slice."""
        for key in store_cache_keys:
            part = batch[key]
            if not part.is_populated():
                continue
            dest = inputs[key]
            if not dest.is_populated():
                dest.preallocate(part, tuple(batch_dims), device=self.exe_device)
            dest[indices] = part

    def create_multidim_batches(
        self,
        inputs: OrderedDict[str, Any],
        batch_dims: Tuple[int, ...],
        split_sizes: List[int],
        store_cache_keys: set[str],
    ) -> Iterator[Tuple[Dict[str, Any], Tuple[slice, ...]]]:
        """Slice inputs for one pass using the cache roles fixed before its first batch."""
        slices = [
            [slice(i, min(i + size, dim)) for i in range(0, dim, size)]
            for dim, size in zip(batch_dims, split_sizes, strict=True)
        ]
        for indices in itertools.product(*slices):
            batch = {}
            for name, value in inputs.items():
                if isinstance(value, torch.Tensor):
                    batch[name] = self._to_exe_device(value[indices])
                elif isinstance(value, self.cache_type):
                    # The first write populates the destination. Later writes still
                    # need a fresh cache, even when the destination now has storage.
                    batch[name] = (
                        type(value)()
                        if name in store_cache_keys
                        else value[indices].to(self.exe_device)
                    )
                else:
                    batch[name] = value
            yield batch, indices

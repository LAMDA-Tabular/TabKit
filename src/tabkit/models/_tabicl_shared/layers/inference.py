# Copyright (c) 2025, Soda team @ Inria. BSD-3-Clause. See models/tabicl_v2/LICENSE-TabICL.txt.
from __future__ import annotations

import math
import warnings
from collections import OrderedDict
from contextlib import contextmanager
from typing import Any, Callable, Dict, Literal, Optional, Union

import torch
from torch import Tensor
from tqdm.auto import tqdm

from ....activation_offload import (
    ActivationManager,
    AsyncCopyManager,
    DiskTensor,
    OffloadMode,
    PinnedBufferPool,
)
from ....fit_offload import offloading_fit
from ....modeling_utils import input_grad_enabled
from ....nn.attention import flash_attn3_toggle
from ....nn.kv_cache import KVCache
from .devices import device_uses_unified_host_memory, resolve_torch_device


class InferenceManager(ActivationManager):
    """Manages memory-efficient model inference by automatically batching inputs."""

    cache_type = KVCache

    def configure(
        self,
        min_batch_size: int = 1,
        safety_factor: float = 0.8,
        unified_memory_safety_factor: float = 0.5,
        offload: Union[
            bool, Literal["auto", "gpu", "cpu", "disk"], OffloadMode
        ] = "auto",
        auto_offload_threshold: float = 0.5,
        device: Optional[Union[str, torch.device]] = None,
        use_amp: bool = True,
        use_fa3: bool = True,
        verbose: bool = False,
        # Disk options
        disk_offload_dir: Optional[str] = None,
        disk_min_free_mb: float = 1024.0,
        disk_flush_mb: float = 8192.0,
        disk_cleanup: bool = True,
        disk_file_prefix: str = "",
        disk_dtype: Optional[torch.dtype] = None,
        # CPU options
        cpu_safety_factor: float = 0.85,
        disk_safety_factor: float = 0.95,
        max_pinned_memory_mb: float = 32768.0,  # 32GB
        # Async options
        use_async: bool = True,
        async_depth: int = 4,
    ):
        """Configure inference parameters. Must be called before using InferenceManager."""
        self.min_batch_size = int(min_batch_size)
        self.safety_factor = float(safety_factor)
        self.unified_memory_safety_factor = float(unified_memory_safety_factor)
        self.auto_offload_threshold = float(auto_offload_threshold)
        self.use_amp = bool(use_amp)
        self.use_fa3 = bool(use_fa3)
        self.verbose = bool(verbose)

        # Disk settings
        self.disk_offload_dir = disk_offload_dir
        self.disk_min_free_mb = float(disk_min_free_mb)
        self.disk_flush_mb = float(disk_flush_mb)
        self.disk_cleanup = bool(disk_cleanup)
        self.disk_file_prefix = str(disk_file_prefix)
        self.disk_dtype = disk_dtype

        # Safety factors
        self.cpu_safety_factor = float(cpu_safety_factor)
        self.disk_safety_factor = float(disk_safety_factor)
        self.max_pinned_memory_mb = float(max_pinned_memory_mb)

        # Async settings
        self.use_async = bool(use_async)
        self.async_depth = max(1, int(async_depth))

        # Normalize offload mode
        self.offload_mode = self._normalize_offload(offload)

        # Setup device
        self.exe_device = resolve_torch_device(device)

        self._unified_host = device_uses_unified_host_memory(self.exe_device)

        # Initialize buffer pool
        self._buffer_pool = PinnedBufferPool()

        self._is_configured = True

    @contextmanager
    def _cap_allocator_to_host_memory(self):
        """Limit the device allocator to the usable host RAM."""
        if self.exe_device.type == "mps" or not self._unified_host:
            yield
            return

        backend_api = self._get_device_backend_api()
        get_fraction = getattr(backend_api, "get_per_process_memory_fraction", None)
        set_fraction = getattr(backend_api, "set_per_process_memory_fraction", None)
        if not (callable(get_fraction) and callable(set_fraction)):
            warnings.warn(
                f"torch {torch.__version__} cannot limit {self.exe_device.type} allocations, so "
                "inference on an integrated GPU can exhaust host memory.",
                RuntimeWarning,
                stacklevel=3,
            )
            yield
            return

        total = backend_api.get_device_properties(self.exe_device).total_memory
        host_free = (
            self.get_available_cpu_memory()
            * self.unified_memory_safety_factor
            * 1024
            * 1024
        )
        allowed = backend_api.memory_reserved(self.exe_device) + host_free
        previous = get_fraction(self.exe_device)
        set_fraction(min(previous, allowed / total), self.exe_device)
        try:
            yield
        finally:
            set_fraction(previous, self.exe_device)

    def get_available_gpu_memory(self) -> float:
        """Get available GPU memory in MB.

        When the device may share host RAM, this is also capped by the usable host RAM
        (see ``unified_memory_safety_factor``).
        """
        free_mb = self._device_free_mb()
        if self._unified_host:
            free_mb = min(
                free_mb,
                self.get_available_cpu_memory() * self.unified_memory_safety_factor,
            )
        return max(0.0, free_mb)

    def _device_free_mb(self) -> float:
        """Get the device's own free memory in MB."""
        backend_api = self._get_device_backend_api()
        if backend_api is None:
            return 0.0

        synchronize = getattr(backend_api, "synchronize", None)
        if callable(synchronize):
            synchronize()

        self._empty_backend_cache(backend_api)

        mem_get_info = getattr(backend_api, "mem_get_info", None)
        if callable(mem_get_info):
            try:
                free_mem, _ = mem_get_info(self.exe_device)
            except TypeError:
                # Some backends may expose mem_get_info() without a device argument.
                free_mem, _ = mem_get_info()
            except Exception:
                return 0.0
            return free_mem / (1024 * 1024)

        # MPS (and similar) fallback without mem_get_info.
        recommended = getattr(backend_api, "recommended_max_memory", None)
        current = getattr(backend_api, "current_allocated_memory", None)
        if callable(recommended) and callable(current):
            try:
                free_mem = recommended() - current()
            except Exception:
                return 0.0
            return max(0.0, free_mem) / (1024 * 1024)

        return 0.0

    def _run_forward(
        self, forward_fn: Callable[..., Tensor], inputs: Dict[str, Any]
    ) -> Tensor:
        """Run the stage under the requested gradient and precision settings."""
        # The evaluator can already be inside autocast. The fitted stage owns its precision.
        with (
            torch.set_grad_enabled(input_grad_enabled()),
            flash_attn3_toggle(self.use_fa3),
            torch.autocast(device_type=self.exe_device.type, enabled=self.use_amp),
        ):
            return forward_fn(**inputs)

    def __call__(
        self,
        forward_fn: Callable[..., Tensor],
        inputs: OrderedDict[str, Any],
        auto_batch: bool = True,
        output_repeat: int = 1,
    ) -> Tensor:
        """Execute forward pass with automatic batching and memory management."""
        if not self._is_configured:
            raise RuntimeError(
                "InferenceManager must be configured before running inference. Call configure() first."
            )

        with self._cap_allocator_to_host_memory():
            return self._call(forward_fn, inputs, auto_batch, output_repeat)

    def _call(
        self,
        forward_fn: Callable[..., Tensor],
        inputs: OrderedDict[str, Any],
        auto_batch: bool,
        output_repeat: int,
    ) -> Tensor:
        # Non-batched execution
        if not auto_batch or input_grad_enabled():
            return self._run_forward(forward_fn, self._prepare_inputs(inputs))

        # CPU: no accelerator memory APIs for safe batch sizing; still route
        # through _run_forward so AMP/grad wrapping stays consistent.
        if self.exe_device.type == "cpu":
            return self._run_forward(forward_fn, self._prepare_inputs(inputs))

        # Extract shape/dtype info
        first_value = next(iter(inputs.values()))
        if not isinstance(first_value, torch.Tensor):
            raise ValueError("First input must be a tensor.")
        if first_value.dim() < 3:
            raise ValueError(
                f"First tensor input must have at least 3 dimensions, got {first_value.dim()}"
            )

        *batch_dims, seq_len, in_dim = first_value.shape
        input_dtype = first_value.dtype
        inputs_on_device = self._is_tensor_on_exe_device(first_value)
        total_bs = math.prod(batch_dims)

        # Estimate batch size
        gpu_mem, batch_size = self.estimate_safe_batch_size(
            seq_len, include_inputs=not inputs_on_device, in_dim=in_dim
        )

        if self.verbose:
            print(
                f"\nAvailable GPU memory: {gpu_mem / 1024:.2f}GB, seq_len: {seq_len}, "
                f"estimated batch size for {self.enc_name}: {batch_size}"
            )

        # Calculate output shape
        if self.out_no_seq:
            output_shape = (*batch_dims, self.out_dim)
        else:
            output_shape = (*batch_dims, seq_len, self.out_dim)

        # Estimate output size
        output_mb = self._estimate_tensor_mb(
            tuple(output_shape), input_dtype, repeat=output_repeat
        )
        cpu_free = self.get_available_cpu_memory()
        disk_free = self.get_available_disk_space(self.disk_offload_dir)

        # Resolve offload mode
        mode, reason = self._resolve_offload_mode(
            output_mb, gpu_mem, cpu_free, disk_free
        )

        if self.verbose:
            eff_disk = max(0, disk_free - self.disk_min_free_mb)
            print(
                f"Offload decision: mode={mode.name} (reason={reason})\n"
                f"Output size: {output_mb / 1024:.2f}GB (repeat={output_repeat}), "
                f"CPU free: {cpu_free / 1024:.2f}GB, "
                f"GPU free: {gpu_mem / 1024:.2f}GB, "
                f"Disk free (effective): {eff_disk / 1024:.2f}GB @ {self.disk_offload_dir}"
            )

        store_cache_keys = self.cache_outputs(inputs)

        # Single batch case
        if batch_size >= total_bs:
            try:
                out = self._run_forward(forward_fn, self._prepare_inputs(inputs))
            except torch.OutOfMemoryError:
                for cache_key in store_cache_keys:
                    inputs[cache_key].kv.clear()
                if total_bs <= self.min_batch_size:
                    # The table runtime can still reduce independent query rows.
                    raise
                # Retry in the batched loop below with half the batch size.
                self._empty_backend_cache()
                batch_size = max(self.min_batch_size, total_bs // 2)
            else:
                if mode == OffloadMode.GPU:
                    return out
                if mode == OffloadMode.CPU:
                    return out.cpu()
                # DISK
                outputs, _ = self._allocate_output_buffer(
                    mode, tuple(out.shape), input_dtype
                )
                if isinstance(outputs, DiskTensor):
                    outputs[...] = out.cpu()
                    outputs.flush()
                    return outputs.tensor
                outputs.copy_(out.cpu())
                return outputs

        # Multi-batch execution
        # An AMP column block can narrow FP32 to FP16 and a row block can
        # widen it again. A host tile must match the unsplit stage's output.
        outputs = None
        if not offloading_fit():
            outputs, _ = self._allocate_output_buffer(mode, tuple(output_shape), input_dtype)

        # Setup async copy manager if using async and offloading
        async_copy: Optional[AsyncCopyManager] = None
        if self.use_async and mode != OffloadMode.GPU:
            async_copy = AsyncCopyManager(
                self.exe_device,
                max_pending=self.async_depth,
                buffer_pool=self._buffer_pool,
            )

        # Track in MB for consistency with disk_flush_mb
        bytes_since_flush_mb = 0.0

        # Main inference loop with OOM recovery
        while True:
            try:
                split_sizes = self.compute_split_sizes(batch_dims, batch_size)
                n_batches = self.compute_n_batches(batch_dims, split_sizes)
                batch_iterator = self.create_multidim_batches(
                    inputs, batch_dims, split_sizes, store_cache_keys
                )

                if self.verbose:
                    batch_iterator = tqdm(
                        batch_iterator,
                        total=n_batches,
                        desc=f"Processing {self.enc_name}",
                        unit="batch",
                    )

                for batch_dict, indices in batch_iterator:
                    out = self._run_forward(forward_fn, batch_dict)

                    self.store_batch(inputs, batch_dict, indices, batch_dims, store_cache_keys)

                    if outputs is None:
                        outputs, _ = self._allocate_output_buffer(mode, tuple(output_shape), out.dtype)
                    if mode == OffloadMode.GPU:
                        outputs[indices] = out
                    else:
                        if async_copy is not None:
                            async_copy.submit_copy(out, outputs, indices)
                            # Check if we need to flush (async manager tracks bytes internally)
                            if (
                                isinstance(outputs, DiskTensor)
                                and self.disk_flush_mb > 0
                            ):
                                if async_copy.get_bytes_written() >= self.disk_flush_mb:
                                    outputs.flush()
                                    async_copy.reset_bytes_counter()
                        else:
                            out_cpu = out.cpu()
                            outputs[indices] = out_cpu
                            bytes_since_flush_mb += (
                                out_cpu.numel() * out_cpu.element_size() / (1024 * 1024)
                            )

                            # Periodic flush for disk
                            if (
                                isinstance(outputs, DiskTensor)
                                and self.disk_flush_mb > 0
                            ):
                                if bytes_since_flush_mb >= self.disk_flush_mb:
                                    outputs.flush()
                                    bytes_since_flush_mb = 0.0

                    del out
                    del batch_dict

                # Drain async copies
                if async_copy is not None:
                    async_copy.drain_all()

                # Final flush
                if isinstance(outputs, DiskTensor):
                    outputs.flush()
                    return outputs.tensor

                return outputs

            except torch.OutOfMemoryError:
                if async_copy is not None:
                    async_copy.clear()

                # Clear pre-allocated cache entries before retry
                for cache_key in store_cache_keys:
                    inputs[cache_key].kv.clear()

                if batch_size <= self.min_batch_size:
                    raise

                if self.verbose:
                    print(
                        f"OOM with batch_size={batch_size}, reducing to {max(self.min_batch_size, batch_size // 2)}"
                    )

                self._empty_backend_cache()

                batch_size = max(self.min_batch_size, batch_size // 2)

# Copyright (c) 2025, Soda team @ Inria. BSD-3-Clause. See models/tabicl_v2/LICENSE-TabICL.txt.
"""Batch independent sequences within a TabICL stage. The table runtime owns retries."""

from __future__ import annotations

import math

import torch
from tqdm.auto import tqdm

from ....activation_offload import ActivationManager, AsyncCopyManager, DiskTensor, OffloadMode
from ....fit_offload import offloading_fit
from ....modeling_utils import input_grad_enabled
from ....nn.attention import flash_attn3_toggle
from ....nn.kv_cache import KVCache
from .devices import resolve_torch_device
from .inference_config import MgrConfig, stage_budget_mb


class InferenceManager(ActivationManager):
    """Run a stage once, keeping batch slices and cache writes in the same order."""

    cache_type = KVCache

    def configure(self, **options):
        config = MgrConfig(**options)
        self.exe_device = resolve_torch_device(config.device)
        self.use_amp = config.use_amp
        self.use_fa3 = config.use_fa3
        self.verbose = config.verbose
        self.memory_budget_mb = config.memory_budget_mb or stage_budget_mb(self.exe_device)
        self.offload_mode = self._normalize_offload(config.offload)
        self.max_pinned_memory_mb = config.max_pinned_memory_mb
        self.disk_offload_dir = config.disk_offload_dir
        self.disk_flush_mb = config.disk_flush_mb
        self.disk_cleanup = config.disk_cleanup
        self.disk_file_prefix = config.disk_file_prefix
        self.disk_dtype = config.disk_dtype
        self.use_async = config.use_async
        self.async_depth = config.async_depth
        self._is_configured = True

    def _run_forward(self, forward_fn, inputs):
        # The evaluator can already be inside autocast. The fitted stage owns its precision.
        with (
            torch.set_grad_enabled(input_grad_enabled()),
            flash_attn3_toggle(self.use_fa3),
            torch.autocast(device_type=self.exe_device.type, enabled=self.use_amp),
        ):
            return forward_fn(**inputs)

    def __call__(self, forward_fn, inputs, auto_batch=True, output_repeat=1):
        if not self._is_configured:
            raise RuntimeError("Configure the TabICL stage before running inference")
        if not auto_batch or input_grad_enabled():
            return self._run_forward(forward_fn, self._prepare_inputs(inputs))

        first = next(iter(inputs.values()))
        if not isinstance(first, torch.Tensor) or first.ndim < 3:
            raise ValueError("Expected a stage input with batch, sequence and channel axes")
        *dims, length, width = first.shape
        batch_size = self._batch_size_for_budget(
            self.memory_budget_mb, length, not self._is_tensor_on_exe_device(first), width
        )
        # Explicit fit offload applies only to the column-to-row workspace.
        mode = self.offload_mode
        if self.enc_name == "tf_col" and offloading_fit():
            mode = OffloadMode.CPU
        if self.exe_device.type == "cpu" and mode is OffloadMode.CPU:
            # OffloadMode.GPU denotes the execution device in the shared allocator.
            mode = OffloadMode.GPU

        if batch_size >= math.prod(dims):
            out = self._run_forward(forward_fn, self._prepare_inputs(inputs))
            if mode is OffloadMode.GPU:
                return out
            if mode is OffloadMode.CPU:
                return out.cpu()
            storage, _ = self._allocate_output_buffer(mode, out.shape, out.dtype, allow_fallback=False)
            storage[...] = out
            storage.flush()
            return storage.tensor

        writes = self.cache_outputs(inputs)
        splits = self.compute_split_sizes(dims, batch_size)
        batches = self.create_multidim_batches(inputs, dims, splits, writes)
        if self.verbose:
            batches = tqdm(batches, total=self.compute_n_batches(dims, splits), desc=self.enc_name)
        copies = None
        if self.use_async and mode is not OffloadMode.GPU and self.exe_device.type == "cuda":
            copies = AsyncCopyManager(self.exe_device, max_pending=self.async_depth)

        storage = None
        written = 0
        try:
            for batch, indices in batches:
                out = self._run_forward(forward_fn, batch)
                self.store_batch(inputs, batch, indices, dims, writes)
                if storage is None:
                    # Autocast can change dtype between stages. Match the unsplit forward.
                    shape = (*dims, *out.shape[len(dims):])
                    storage, _ = self._allocate_output_buffer(mode, shape, out.dtype, allow_fallback=False)
                if copies is None:
                    storage[indices] = out
                    written += out.nbytes
                else:
                    copies.submit_copy(out, storage, indices)
                if isinstance(storage, DiskTensor) and self.disk_flush_mb > 0:
                    mb = copies.get_bytes_written() if copies else written / (1 << 20)
                    if mb >= self.disk_flush_mb:
                        storage.flush()
                        written = 0
                        if copies:
                            copies.reset_bytes_counter()
                del batch, out
        finally:
            if copies is not None:
                copies.drain_all()

        if isinstance(storage, DiskTensor):
            storage.flush()
            return storage.tensor
        return storage

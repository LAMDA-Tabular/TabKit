# Copyright (c) 2025, Soda team @ Inria. BSD-3-Clause. See models/tabicl_v2/LICENSE-TabICL.txt.
# Includes Lattice stage handling. See models/lattice/NOTICE and LICENSE.
"""Bounded execution of independent sequences in column, row and ICL encoders."""

from __future__ import annotations

import math
import warnings
from collections.abc import Mapping
from dataclasses import dataclass, field, replace

import torch

from tqdm.auto import tqdm

from .activation_offload import ActivationManager, AsyncCopyManager, DiskTensor, OffloadMode
from .batching import chunk_memory_limit
from .fit_offload import offloading_fit
from .modeling_utils import input_grad_enabled
from .nn.attention import flash_attn3_toggle
from .nn.kv_cache import KVCache


def stage_budget_mb(device):
    """Use TabKit's operation limit on CUDA and the release default elsewhere."""
    return chunk_memory_limit(device) / (1 << 20) if device.type == "cuda" else 1024.0


# Saved estimator options may still contain the former memory heuristics.
_RETIRED = {
    "auto_offload_pct", "min_batch_size", "safety_factor", "unified_memory_safety_factor",
    "auto_offload_threshold", "cpu_safety_factor", "disk_min_free_mb", "disk_safety_factor",
}


def _settings(options):
    values = dict(options)
    retired = _RETIRED.intersection(values)
    if retired:
        warnings.warn(
            f"Stage batching ignores obsolete memory settings {sorted(retired)}. Use memory_budget_mb.",
            DeprecationWarning, stacklevel=3,
        )
        for key in retired:
            del values[key]
    return values


@dataclass
class StageOptions(Mapping):
    """Settings for one encoder. The budget excludes the stage output and fitted cache."""

    device: str | torch.device | None = None
    use_amp: bool = True
    use_fa3: bool = True
    verbose: bool = False
    memory_budget_mb: float | None = None
    max_batch_cells: int = 0
    offload: str | None = None
    max_pinned_memory_mb: float = 32768.0
    disk_offload_dir: str | None = None
    disk_flush_mb: float = 8192.0
    disk_cleanup: bool = True
    disk_file_prefix: str = ""
    disk_dtype: torch.dtype | None = None
    use_async: bool = True
    async_depth: int = 4

    def __post_init__(self):
        if self.device is not None and not isinstance(self.device, (str, torch.device)):
            raise TypeError("device must be a string or torch.device")
        for key in ("use_amp", "use_fa3", "verbose", "disk_cleanup", "use_async"):
            if not isinstance(self[key], bool):
                raise TypeError(f"{key} must be a boolean")
        for key in ("memory_budget_mb", "max_pinned_memory_mb", "disk_flush_mb"):
            value = self[key]
            if key == "memory_budget_mb" and value is None:
                continue
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{key} must be a finite non-negative number")
            if key == "memory_budget_mb" and value == 0:
                raise ValueError("memory_budget_mb must be positive")
        if type(self.max_batch_cells) is not int or self.max_batch_cells < 0:
            raise ValueError("max_batch_cells must be a non-negative integer")
        if type(self.async_depth) is not int or self.async_depth < 1:
            raise ValueError("async_depth must be a positive integer")
        if self.disk_offload_dir is not None and not isinstance(self.disk_offload_dir, str):
            raise TypeError("disk_offload_dir must be a path string")
        if not isinstance(self.disk_file_prefix, str):
            raise TypeError("disk_file_prefix must be a string")
        if self.disk_dtype is not None and not isinstance(self.disk_dtype, torch.dtype):
            raise TypeError("disk_dtype must be a torch.dtype")

        if isinstance(self.offload, bool) or self.offload in ("auto", "gpu"):
            mode = "cpu" if self.offload is True else None
            warnings.warn(
                f"Stage offload={self.offload!r} is deprecated. Use {mode!r}.",
                DeprecationWarning, stacklevel=3,
            )
            self.offload = mode
        if self.offload not in (None, "cpu", "disk"):
            raise ValueError("offload must be None, 'cpu' or 'disk'")
        if self.offload == "disk" and not self.disk_offload_dir:
            raise ValueError("Stage disk offload requires disk_offload_dir")

    def __iter__(self):
        return iter(vars(self))

    def __len__(self):
        return len(vars(self))

    def __getitem__(self, key):
        return vars(self)[key]


@dataclass
class EncoderStages:
    COL_CONFIG: StageOptions = field(default_factory=StageOptions)
    ROW_CONFIG: StageOptions = field(default_factory=StageOptions)
    ICL_CONFIG: StageOptions = field(default_factory=StageOptions)

    def __post_init__(self):
        for name, options in vars(self).items():
            if options is None:
                setattr(self, name, StageOptions())
            elif not isinstance(options, StageOptions):
                setattr(self, name, StageOptions(**_settings(options)))

    @classmethod
    def for_device(cls, device, *, use_amp=True, **options):
        """Set common defaults once, preserving each stage's own workspace limits."""
        stages = cls()
        stages.update_from_dict({
            name: dict(device=device, use_amp=use_amp, **options) for name in vars(stages)
        })
        return stages

    @classmethod
    def for_table(
        cls,
        device,
        shape,
        *,
        use_amp="auto",
        use_fa3="auto",
        offload_mode=None,
        disk_offload_dir=None,
        use_temp_offload=False,
        memory_budget_mb=None,
        verbose=False,
        inference_config=None,
    ):
        """Resolve stage budgets, precision and placement once per fitted table."""
        if inference_config is not None and not isinstance(inference_config, dict):
            return inference_config
        rows, columns = shape
        small = rows < 1024 and columns < 60
        if use_amp == "auto":
            use_amp = device.type != "cpu" and not small
        if use_fa3 == "auto":
            use_fa3 = (
                device.type == "cuda" and not small and (not use_amp or rows >= 10_240)
            )
        defaults = dict(device=device, use_amp=use_amp, use_fa3=use_fa3, verbose=verbose)
        # Resolve once at fit or reload, outside the encoder loops.
        if memory_budget_mb is None:
            memory_budget_mb = stage_budget_mb(device)
        defaults["memory_budget_mb"] = memory_budget_mb
        stages = {
            name: dict(defaults) for name in ("COL_CONFIG", "ROW_CONFIG", "ICL_CONFIG")
        }
        if use_temp_offload and disk_offload_dir is None:
            from tempfile import gettempdir

            disk_offload_dir = gettempdir()  # The stage creates a unique file per spill.
        stages["COL_CONFIG"].update(offload=offload_mode, disk_offload_dir=disk_offload_dir)
        for name, options in (inference_config or {}).items():
            if name not in stages:
                raise KeyError(f"Unknown inference stage {name!r}")
            stages[name].update(options)
        config = cls()
        config.update_from_dict(stages)
        return config

    def update_from_dict(self, config_dict):
        for name, options in config_dict.items():
            if name not in vars(self):
                raise KeyError(f"Unknown inference stage {name!r}")
            setattr(self, name, replace(getattr(self, name), **_settings(options)))


class StageRunner(ActivationManager):
    """Run a stage once, keeping batch slices and cache writes in the same order."""

    cache_type = KVCache

    @staticmethod
    def resolve_device(device):
        return torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

    def configure(self, **options):
        config = StageOptions(**options)
        self.exe_device = self.resolve_device(config.device)
        self.max_batch_cells = config.max_batch_cells
        self.use_amp = config.use_amp
        self.use_fa3 = config.use_fa3
        self.verbose = config.verbose
        self.memory_budget_mb = config.memory_budget_mb or stage_budget_mb(self.exe_device)
        self.offload_mode = {
            None: OffloadMode.GPU, "cpu": OffloadMode.CPU, "disk": OffloadMode.DISK,
        }[config.offload]
        self.max_pinned_memory_mb = config.max_pinned_memory_mb
        self.disk_offload_dir = config.disk_offload_dir
        self.disk_flush_mb = config.disk_flush_mb
        self.disk_cleanup = config.disk_cleanup
        self.disk_file_prefix = config.disk_file_prefix
        self.disk_dtype = config.disk_dtype
        self.use_async = config.use_async
        self.async_depth = config.async_depth
        self._is_configured = True

    def _autocast(self):
        return torch.autocast(device_type=self.exe_device.type, enabled=self.use_amp)

    def _run_forward(self, forward_fn, inputs):
        # The evaluator can already be inside autocast. The fitted stage owns its precision.
        with (
            torch.set_grad_enabled(input_grad_enabled()),
            flash_attn3_toggle(self.use_fa3),
            self._autocast(),
        ):
            return forward_fn(**inputs)

    def __call__(self, forward_fn, inputs, auto_batch=True, *, discard_output=False):
        if not self._is_configured:
            raise RuntimeError("Configure the stage before running inference")
        if not auto_batch or input_grad_enabled():
            out = self._run_forward(forward_fn, self._prepare_inputs(inputs))
            return None if discard_output else out

        first = next(iter(inputs.values()))
        if not isinstance(first, torch.Tensor) or first.ndim < 3:
            raise ValueError("Expected a stage input with batch, sequence and channel axes")
        *dims, length, width = first.shape
        batch_size = self._batch_size_for_budget(
            self.memory_budget_mb, length, not self._is_tensor_on_exe_device(first), width
        )
        if self.max_batch_cells and length:
            batch_size = min(batch_size, max(1, self.max_batch_cells // length))
        # Explicit fit offload applies only to the column-to-row workspace.
        mode = self.offload_mode
        if self.enc_name == "tf_col" and offloading_fit():
            mode = OffloadMode.CPU
        if self.exe_device.type == "cpu" and mode is OffloadMode.CPU:
            # OffloadMode.GPU denotes the execution device in the shared allocator.
            mode = OffloadMode.GPU

        if batch_size >= math.prod(dims):
            out = self._run_forward(forward_fn, self._prepare_inputs(inputs))
            if discard_output:
                return None
            if mode is OffloadMode.GPU:
                return out
            if mode is OffloadMode.CPU:
                return out.cpu()
            storage = self._allocate_output_buffer(mode, out.shape, out.dtype)
            storage[...] = out
            storage.flush()
            return storage.tensor

        writes = self.cache_outputs(inputs)
        splits = self.compute_split_sizes(dims, batch_size)
        batches = self.create_multidim_batches(inputs, dims, splits, writes)
        if self.verbose:
            batches = tqdm(batches, total=self.compute_n_batches(dims, splits), desc=self.enc_name)
        copies = None
        if not discard_output and self.use_async and mode is not OffloadMode.GPU and self.exe_device.type == "cuda":
            copies = AsyncCopyManager(self.exe_device, max_pending=self.async_depth)

        storage = None
        written = 0
        try:
            for batch, indices in batches:
                out = self._run_forward(forward_fn, batch)
                self.store_batch(inputs, batch, indices, dims, writes)
                if discard_output:
                    # Cache-only passes must still commit each slice above.
                    del batch, out
                    continue
                if storage is None:
                    # Autocast can change dtype between stages. Match the unsplit forward.
                    shape = (*dims, *out.shape[len(dims):])
                    storage = self._allocate_output_buffer(mode, shape, out.dtype)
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

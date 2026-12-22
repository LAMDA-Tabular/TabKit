# Copyright (c) 2025, Soda team @ Inria. BSD-3-Clause. See models/tabicl_v2/LICENSE-TabICL.txt.
"""Explicit activation budgets and output placement for the three TabICL stages."""

from __future__ import annotations

import math
import warnings
from collections.abc import Mapping
from dataclasses import dataclass, field, replace

import torch

from ....batching import chunk_memory_limit


def stage_budget_mb(device):
    """Use TabKit's operation limit on CUDA and the release default elsewhere."""
    return chunk_memory_limit(device) / (1 << 20) if device.type == "cuda" else 1024.0


# Saved estimator options may still contain the former memory heuristics.
_RETIRED = {
    "min_batch_size", "safety_factor", "unified_memory_safety_factor",
    "auto_offload_threshold", "cpu_safety_factor", "disk_min_free_mb", "disk_safety_factor",
}


def _settings(options):
    values = dict(options)
    retired = _RETIRED.intersection(values)
    if retired:
        warnings.warn(
            f"TabICL ignores obsolete memory settings {sorted(retired)}. Use memory_budget_mb.",
            DeprecationWarning, stacklevel=3,
        )
        for key in retired:
            del values[key]
    return values


@dataclass
class MgrConfig(Mapping):
    """Settings for one encoder. The budget excludes the stage output and fitted cache."""

    device: str | torch.device | None = None
    use_amp: bool = True
    use_fa3: bool = True
    verbose: bool = False
    memory_budget_mb: float | None = None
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
                f"TabICL offload={self.offload!r} is deprecated. Use {mode!r}.",
                DeprecationWarning, stacklevel=3,
            )
            self.offload = mode
        if self.offload not in (None, "cpu", "disk"):
            raise ValueError("offload must be None, 'cpu' or 'disk'")
        if self.offload == "disk" and not self.disk_offload_dir:
            raise ValueError("TabICL disk offload requires disk_offload_dir")

    def __iter__(self):
        return iter(vars(self))

    def __len__(self):
        return len(vars(self))

    def __getitem__(self, key):
        return vars(self)[key]


@dataclass
class InferenceConfig:
    COL_CONFIG: MgrConfig = field(default_factory=MgrConfig)
    ROW_CONFIG: MgrConfig = field(default_factory=MgrConfig)
    ICL_CONFIG: MgrConfig = field(default_factory=MgrConfig)

    def __post_init__(self):
        for name, options in vars(self).items():
            if options is None:
                setattr(self, name, MgrConfig())
            elif not isinstance(options, MgrConfig):
                setattr(self, name, MgrConfig(**_settings(options)))

    def update_from_dict(self, config_dict):
        for name, options in config_dict.items():
            if name not in vars(self):
                raise KeyError(f"Unknown TabICL inference stage {name!r}")
            setattr(self, name, replace(getattr(self, name), **_settings(options)))

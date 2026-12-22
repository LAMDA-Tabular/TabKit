# Adapted from TabICL v2 (https://github.com/soda-inria/tabicl).
# Copyright (c) 2025 Soda team @ Inria. BSD 3-Clause License.
# See ../NOTICE and LICENSE.

from __future__ import annotations

import os
from dataclasses import dataclass, field

import torch

from ....stage_batching import EncoderStages, StageOptions

#: Default budget, in cells (``batch_items x seq_len``), for one sub-batch of a
#: transformer stage. Peak activation memory scales with this product rather
#: than with the number of columns or rows, so capping it keeps the footprint
#: flat on wide/tall tables. 2M cells at the 128-wide embedding is ~1GB per
#: live activation copy.
DEFAULT_MAX_BATCH_CELLS = 2_000_000


def _default_max_batch_cells() -> int:
    value = os.environ.get("LATTICE_INFER_CHUNK_CELLS")
    try:
        return int(value) if value else DEFAULT_MAX_BATCH_CELLS
    except ValueError:
        return DEFAULT_MAX_BATCH_CELLS


def _cell_stage():
    return StageOptions(max_batch_cells=_default_max_batch_cells())


@dataclass
class InferenceConfig(EncoderStages):
    """Keep the Lattice cell cap on column and row work, independent of ICL rows."""

    COL_CONFIG: StageOptions = field(default_factory=_cell_stage)
    ROW_CONFIG: StageOptions = field(default_factory=_cell_stage)


def stage_config_on_device(config, device: torch.device):
    """Follow the stage input without mutating the fitted stage configuration."""
    if getattr(config, "device", None) == device:
        return config
    return StageOptions(**{**(config or {}), "device": device})

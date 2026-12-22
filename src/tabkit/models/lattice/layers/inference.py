# Adapted from TabICL v2 (https://github.com/soda-inria/tabicl).
# Copyright (c) 2025 Soda team @ Inria. BSD 3-Clause License.
# See ../NOTICE and LICENSE.

"""Lattice follows the enclosing precision outside its CUDA AMP stages."""

from contextlib import nullcontext

import torch

from ....stage_batching import StageRunner


class InferenceManager(StageRunner):
    def _autocast(self):
        if self.use_amp and self.exe_device.type == "cuda":
            return torch.autocast("cuda")
        return nullcontext()

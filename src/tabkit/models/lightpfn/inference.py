"""Published checkpoints and execution settings for LightPFN."""

import os
from functools import partial
from pathlib import Path

from ...inference import InferencePreset
from .._lightpfn_shared.batching import release_members, serving_batch_sizing
from .._lightpfn_shared.weights import readonly_network
from .checkpoint import weights


def checkpoint(task, source=None):
    if source is None and (directory := os.environ.get("LIGHTPFN_WEIGHTS_DIR")):
        source = Path(directory).expanduser()
    return weights.resolve(task, source)


def preset():
    return InferencePreset(
        tensor_input=True,
        checkpoint=checkpoint,
        checkpoint_sidecars=("config.json",),
        member_batch_size="auto",
        member_batch_for_shape=release_members,
        independent_queries=True,
        serving_batch_sizing=partial(serving_batch_sizing, joint_targets=True),
        readonly_support_modules=readonly_network,
        readonly_context_modules=readonly_network,
        cache_devices=("device", "cpu", "cpu_members"),
    )

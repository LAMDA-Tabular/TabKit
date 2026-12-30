"""Release weights and benchmark entry points for both Lattice sizes."""

import os
from functools import partial
from pathlib import Path

from ...batching import MemberBatchBudget, ServingBatchSizing
from ...inference import InferencePreset
from ...weights import HubWeights, release_file


def checkpoint(task, root=None, *, size):
    filename = "cls.ckpt" if task == "classification" else "reg.ckpt"
    if root is not None and not isinstance(root, HubWeights):
        nested = Path(root) / size
        if nested.is_dir():
            root = nested
    repo = "hachure-ai/Lattice-tiny" if size == "tiny" else "hachure-ai/Lattice"
    return release_file(root, repo, filename, "v1.0.1")


def readonly_support_modules(options):
    return ("network",) if options.get("recipe") == "official" else ()


def member_batch_budget(cell_channels):
    """Both Lattice generations scale their row and cell limits with embedding width."""
    scale = max(1, cell_channels / 128)

    def limit(name, default):
        value = int(os.environ.get(name, default))
        return max(1, int(value / scale)) if value > 0 else None

    return MemberBatchBudget(
        rows=limit("LATTICE_MAX_BATCH_ROWS", 49_152),
        cells=limit("LATTICE_MAX_BATCH_CELLS", 8_388_608),
    )


def serving_batch_sizing(head, shape, classes, device):
    from .official_recipe.adaptive_batching import memory_terms

    rows, columns = shape
    net = head.network
    # The release refines this estimate once it knows the encoded feature width.
    work, kv, fixed = memory_terms(net, columns, 2 if device.type == "cuda" else 4)
    work = (3 * work + 1) // 2  # Same activation margin as the release scheduler.
    output = head.config.num_estimators * max(1, classes, net.num_quantiles) * 4
    return ServingBatchSizing(rows * (work + 2 * kv) + 2 * fixed, work, output)


def preset(size):
    return InferencePreset(
        fit_offload=True,
        tensor_input=True,
        checkpoint=partial(checkpoint, size=size),
        readonly_support_modules=readonly_support_modules,
        member_batch_size=4 if size == "tiny" else 8,
        independent_queries=True,
        serving_batch_sizing=serving_batch_sizing,
        cache_devices=("device", "cpu", "cpu_members"),
    )

"""Pinned network parameters and metadata for the two Causilo architectures."""

from functools import partial
from math import ceil
from pathlib import Path

from ...batching import ServingBatchSizing
from ...inference import InferencePreset
from ...weights import release_file


RELEASES = {
    "1.0": ("nums-ai/causilo", "94f2bd91db0737d4da59f347910662905ecb5a09"),
    "1.5": ("nums-ai/causilo-1.5", "4ca2275bae85014a19422e8c18fcf8f24c5c14e1"),
}


def checkpoint(task, source=None, *, version):
    folder = {"classification": "classifier", "regression": "regressor"}[task]
    if isinstance(source, (Path, str)):
        path = Path(source)
        if path.is_file():
            return path
        if (path / "model.safetensors").is_file():
            return path / "model.safetensors"
    repo, revision = RELEASES[version]
    release_file(source, repo, f"{folder}/config.json", revision)
    return release_file(source, repo, f"{folder}/model.safetensors", revision)


def serving_batch_sizing(head, shape, classes, device, *, version):
    rows, columns = shape
    model = head.network
    config = model.config
    if version == "1.0":
        from ..causilo.execution.cached import cache_bytes, query_memory
        from ..causilo.execution.direct import BatchPlanner

        cache = cache_bytes(config, rows, ceil(columns / config.group_size))
        work = BatchPlanner(config, rows, columns).estimate(1, 0, device)
        query = query_memory(config, columns, rows, 1, device, include_fixed=False)
        # Packed forward retains a working copy of the staged member caches.
        fixed = cache + query_memory(config, columns, rows, 0, device)
        outputs = config.outputs
    else:
        from ..causilo_1_5.execution.cache import cache_sizes
        from ..causilo_1_5.execution.memory import estimate_table_workspace_bytes, query_row_workspace_bytes
        from ..causilo_1_5.nn.model_config import NUM_QUANTILES

        cache = sum(cache_sizes(model, rows, columns, device, weighted=True))
        work = estimate_table_workspace_bytes(model, (1, rows, columns), device)
        query = query_row_workspace_bytes(model, columns, device)
        outputs = config.max_classes or NUM_QUANTILES
        fixed = 0
    # Leave room for prefetch and a working copy of the largest member group.
    reduction = head.config.num_estimators * max(classes, outputs) * 3 * 4
    return ServingBatchSizing(work + 2 * cache, query, reduction, fixed)


def preset(version):
    return InferencePreset(
        tensor_input=True,
        checkpoint=partial(checkpoint, version=version),
        checkpoint_sidecars=("config.json",),
        num_estimators=8 if version == "1.0" else 4,
        regression_num_estimators=8,
        reuse_validation_network=True,
        independent_queries=True,
        member_context_option="max_context" if version == "1.5" else None,
        serving_batch_sizing=partial(serving_batch_sizing, version=version),
        member_batch_size=1,
        cache_devices=("device", "cpu", "cpu_members"),
    )

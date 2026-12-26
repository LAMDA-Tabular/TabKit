"""Pinned FTFM-1 release and its default inference settings."""

from pathlib import Path

from ...batching import ServingBatchSizing
from ...inference import InferencePreset
from ...weights import HubWeights, release_file


def serving_batch_sizing(head, shape, classes, device):
    cfg = head.config
    groups = (shape[1] + cfg.feature_group_size - 1) // cfg.feature_group_size
    return ServingBatchSizing.transformer(
        shape[0],
        cfg.num_estimators,
        elements_per_row=(groups + 1) * cfg.dim,
        outputs=classes,
        max_query_rows=cfg.max_query_rows,
    )


def checkpoint(task, source=None):
    if task != "classification":
        raise ValueError("FTFM-1 provides classification weights")
    repo = "josifgrabocka/ftfm"
    revision = "a8362b12392a80d2e4618e91e6ce02b0bed2781d"
    if source is None or isinstance(source, HubWeights):
        release_file(source, repo, "config.json", revision)
    path = release_file(source, repo, "model.safetensors", revision)
    for file in (path, Path(path).with_name("config.json")):
        if not file.is_file():
            raise FileNotFoundError(file)
    return path


def preset():
    return InferencePreset(
        tensor_input=True,
        checkpoint=checkpoint,
        checkpoint_sidecars=("config.json",),
        num_estimators=8,
        query_batch_size=256,
        independent_queries=True,
        serving_batch_sizing=serving_batch_sizing,
        cache_devices=("device", "cpu", "cpu_members"),
    )

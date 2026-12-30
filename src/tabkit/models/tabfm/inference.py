"""Resolve the task-specific TabFM 1.0.0 checkpoint and its SDM inference preset."""

from pathlib import Path

from ...batching import ServingBatchSizing
from ...inference import InferencePreset
from ...weights import HubWeights

REPO = "google/tabfm-1.0.0-pytorch"
REVISION = "77cb9cc1b4fd3a9c77fbb9552c218200bb4dab83"


def serving_batch_sizing(head, shape, classes, device):
    cfg = head.config
    groups = (shape[1] + cfg.group_size - 1) // cfg.group_size
    return ServingBatchSizing.transformer(
        shape[0],
        cfg.num_estimators,
        elements_per_row=groups * cfg.channels + cfg.icl_channels,
        outputs=classes or 1,
    )


def checkpoint(task, root=None, *, accept_license=False):
    filename = f"{task}/model.safetensors"
    if root is not None and not isinstance(root, HubWeights):
        path = Path(root)
        return path / filename if path.is_dir() else path
    source = root or HubWeights()
    if (cached := source.cached_file(REPO, filename, REVISION)) is not None:
        return cached
    if not accept_license and not source.offline:
        raise ValueError(
            "Review the TabFM Non-Commercial v1.0 license at "
            "https://huggingface.co/google/tabfm-1.0.0-pytorch/blob/main/LICENSE "
            "and pass accept_license=True to download, or provide local weights_path."
        )
    return source.download(REPO, filename, REVISION)


def preset():
    return InferencePreset(
        fit_offload=True,
        tensor_input=True,
        checkpoint=checkpoint,
        weight_resolver_options=("accept_license",),
        member_batch_size=1,
        independent_queries=True,
        serving_batch_sizing=serving_batch_sizing,
        cache_devices=("device", "cpu", "cpu_members"),
    )

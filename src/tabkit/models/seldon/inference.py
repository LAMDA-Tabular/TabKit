"""Released Seldon checkpoints, ensemble settings and batch planning."""

import json
from dataclasses import replace
from functools import partial
from pathlib import Path

import pandas as pd

from ...batching import ServingBatchSizing
from ...inference import InferencePreset
from ...preprocessing.columns import categorical_columns as infer_categories
from ...preprocessing.context import DEFAULT_MEMBER_ROWS
from ...tab_tensor import TabTensor
from ...weights import HubWeights

REVISIONS = {
    "seldon": "290b8e3e6f3d5748c02d2414742cc4b4f9ac01d3",
    "seldon-mini": "67d1672fa193a82d9bf5a3b8f921fa5c9587c280",
}


def checkpoint_spec(config_file, task, size, filename=None):
    """Select a task head from a single- or multi-checkpoint v0.2 manifest."""
    spec = json.loads(Path(config_file).read_text())
    if spec.pop("model_version", "0.2") != "0.2":
        raise ValueError("Expected Seldon checkpoint version 0.2")
    heads = spec.pop("checkpoints", None)
    if heads is None:
        filename = filename or "model.safetensors"
    else:
        if filename is None:
            matches = [key for key, head in heads.items() if head["task"] == task]
            if len(matches) != 1:
                raise ValueError(f"No unique {task} checkpoint in {config_file}")
            filename = matches[0] + ".safetensors"
        key = Path(filename).stem
        if key not in heads:
            raise ValueError(f"{filename} is not declared in {config_file}")
        if key.startswith("seldon-") and key.rsplit("-", 1)[0] != size:
            raise ValueError(f"Checkpoint {filename} does not match {size}")
        spec["head"] = heads[key]
    if task is not None and spec["head"]["task"] != task:
        raise ValueError("Seldon checkpoint task and requested task disagree")
    return spec, filename


def checkpoint(task, root=None, *, size, revision=None, token=None, subfolder=None):
    """Resolve both files of a pinned release, or use a local checkpoint directory."""
    if isinstance(root, Path) or (isinstance(root, str) and Path(root).exists()):
        path = Path(root)
        if path.is_file():
            return path
        path = path / (subfolder or "")
        _, filename = checkpoint_spec(path / "config.json", task, size)
        return path / filename

    repo = f"Neuralk-AI/{size}"
    source = (
        root
        if isinstance(root, HubWeights)
        else HubWeights(repo_id=root, revision=revision)
    )
    # Pin the second download to the manifest's snapshot even when a branch moves.
    pinned = REVISIONS[size] if root is None or isinstance(root, HubWeights) else None
    manifest = source.download(
        repo, "config.json", pinned, token=token, subfolder=subfolder
    )
    _, filename = checkpoint_spec(manifest, task, size)
    snapshot = manifest.parent
    if subfolder:
        for _ in Path(subfolder).parts:
            snapshot = snapshot.parent
    source = replace(source, revision=snapshot.name)
    return source.download(repo, filename, token=token, subfolder=subfolder)


def member_batch(rows, columns, count):
    """Maximum members in 400,000 context cells from the packaged recipe."""
    return max(1, min(count, 400_000 // max(rows * columns, 1)))


def release_member_batch(rows, columns, count):
    return member_batch(min(rows, DEFAULT_MEMBER_ROWS), columns, count)


def categorical_columns(frame):
    if isinstance(frame, TabTensor):
        return infer_categories(frame)
    return tuple(
        col
        for col in infer_categories(frame)
        if not (
            pd.api.types.is_datetime64_any_dtype(frame[col].dtype)
            or isinstance(frame[col].dtype, pd.PeriodDtype)
        )
    )


def serving_batch_sizing(head, shape, classes, device):
    arch = head.network.config
    return ServingBatchSizing.row_encoder(
        shape,
        head.config.num_estimators,
        classes or arch.num_quantiles,
        device,
        cell_width=arch.embed_dim,
        row_width=arch.icl_width,
        readouts=arch.row.num_cls,
        inducing_points=arch.num_inducing_points,
        column_layers=arch.col.num_blocks,
        icl_layers=arch.icl.num_blocks,
    )


def preset(size):
    return InferencePreset(
        fit_offload=True,
        tensor_input=True,
        checkpoint=partial(checkpoint, size=size),
        checkpoint_sidecars=("config.json",),
        reuse_validation_network=True,
        num_estimators=8 if size == "seldon" else 4,
        regression_num_estimators=4,
        member_batch_size="auto",
        member_batch_for_shape=release_member_batch,
        independent_queries=True,
        member_context_option="max_context_size",
        benchmark_context_sampling="balanced_permutation",
        serving_batch_sizing=serving_batch_sizing,
        cache_validation=True,
        cache_devices=("device", "cpu", "cpu_members"),
        categorical_columns=categorical_columns,
    )

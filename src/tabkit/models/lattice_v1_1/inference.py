"""Lattice 1.1 releases, local checkpoints and adaptive member sizing."""

import json
from functools import partial
from pathlib import Path

from ...batching import ServingBatchSizing
from ...inference import InferencePreset
from ...weights import HubWeights

RELEASES = {
    "small": ("hachure-ai/Lattice", "c5e091638476696c72d1939ba1a9bf0663482a09"),
    "tiny": ("hachure-ai/Lattice-tiny", "8ca5713576284cfe6676cb3d5d2ea21845dff19e"),
}


def checkpoint(task, root=None, *, size):
    if root is None or isinstance(root, HubWeights):
        hub = root or HubWeights()
        repo, revision = RELEASES[size]
        index = hub.download(repo, "config.json", revision)
        versions = json.loads(index.read_text(encoding="utf-8")).get("versions", {})
        filename = versions.get("1.1", {}).get(task)
        if not isinstance(filename, str) or Path(filename).parent != Path("v1.1") or not filename.endswith(".ckpt"):
            raise ValueError(f"Expected a Lattice 1.1 {task} checkpoint in config.json")
        return hub.download(repo, filename, revision)
    path = Path(root).expanduser()
    if not path.is_dir():
        return path
    nested = path / ("default" if size == "small" else size)
    if nested.is_dir():
        path = nested
    if (path / "v1.1").is_dir():
        path = path / "v1.1"
    return path / ("cls.ckpt" if task == "classification" else "reg.ckpt")


def memory(config, columns, element_bytes):
    groups = (columns + 2) // 3 + config.num_readout_tokens
    cell, icl = config.cell_channels, config.icl_channels
    layers = config.num_icl_layers
    work = 12 * (groups * cell + icl) * element_bytes + 16 * layers * icl
    if config.task == "regression":
        work += 4 * 999
    kv = 2 * layers * icl * element_bytes + 8 * columns
    fixed = 2 * config.num_embedding_layers * groups * config.num_inducing_points * cell * element_bytes
    return (work * 3 + 1) // 2, kv, fixed


def serving_batch_sizing(head, shape, classes, device):
    rows, columns = shape
    work, kv, fixed = memory(head.config, columns, 2 if device.type == "cuda" else 4)
    output = head.config.num_estimators * (classes or 999) * 4
    return ServingBatchSizing(rows * (work + 2 * kv) + 2 * fixed, work, output)


def preset(size):
    return InferencePreset(
        checkpoint=partial(checkpoint, size=size),
        member_batch_size=8,
        reuse_validation_network=True,
        independent_queries=True,
        serving_batch_sizing=serving_batch_sizing,
        cache_devices=("device", "cpu", "cpu_members"),
    )

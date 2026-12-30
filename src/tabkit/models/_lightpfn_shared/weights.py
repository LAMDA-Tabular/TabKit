# Adapted from LightPFN and LightPFN 2.0.1 (Apache-2.0).
# See lightpfn/NOTICE and lightpfn_v2/NOTICE.
"""Shared release layout for LightPFN generations with separate task weights."""

import json
from collections.abc import Mapping
from dataclasses import dataclass, replace
from importlib.resources import files
from pathlib import Path

import torch
from safetensors.torch import load_file

from ...weights import HubWeights


def readonly_network(options):
    return ("network",)


def read_lightpfn_checkpoint(path):
    path = Path(path)
    if path.is_dir():
        path = path / "model.safetensors"
    if path.suffix == ".safetensors":
        config = json.loads(path.with_name("config.json").read_text(encoding="utf-8"))
        return config, load_file(path)
    data = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(data, Mapping) or "config" not in data:
        raise ValueError("Expected a LightPFN config and tensor weights")
    state = data.get("ema", data.get("model"))
    if (
        not isinstance(state, Mapping)
        or not state
        or not all(isinstance(k, str) and isinstance(v, torch.Tensor) for k, v in state.items())
    ):
        raise ValueError("Expected a nonempty LightPFN tensor state dictionary")
    return data["config"], state


@dataclass(frozen=True)
class LightPFNWeights:
    """Bind each generation's network and pinned release to the same loader."""

    package: str
    config_type: type
    network_type: type

    def config(self, values):
        if not isinstance(values, Mapping):
            raise ValueError("Checkpoint config must contain architecture parameters")
        # Released configs include activation checkpointing for pretraining.
        fields = dict(values)
        for key in (
            "grad_checkpoint",
            "train_chunk_cells",
            "ckpt_cells_threshold",
            "ckpt_refine_threshold",
            "ckpt_icl_rows_threshold",
        ):
            fields.pop(key, None)
        for key in ("group_offsets", "icl_hybrid_layers"):
            if key in fields:
                fields[key] = tuple(fields[key])
        return self.config_type(**fields)

    def resolve(self, task, source=None):
        role = {"classification": "classifier", "regression": "regressor"}[task]
        if source is not None and not isinstance(source, HubWeights):
            path = Path(source).expanduser()
            if (path / role).is_dir():
                path = path / role
            return path / "model.safetensors" if path.is_dir() else path
        spec = json.loads(
            files(self.package).joinpath("pretrained.json").read_text(encoding="utf-8")
        )
        hub = source or HubWeights()
        repo, revision = hub.location(spec["repo_id"], spec["revision"])
        if not revision:
            raise ValueError("Provide a revision when using a custom LightPFN repository")
        config = hub.download(repo, f"{role}/config.json", revision)
        # Both files must come from the same snapshot, even for a branch name.
        snapshot = config.parent.parent
        if snapshot.parent.name == "snapshots":
            hub = replace(hub, revision=snapshot.name)
        return hub.download(repo, f"{role}/model.safetensors", revision)

    def load_model(self, path, device="cpu"):
        config, state = read_lightpfn_checkpoint(path)
        model = self.network_type(self.config(config))
        model.load_state_dict(state, strict=True)
        return model.to(device).eval()

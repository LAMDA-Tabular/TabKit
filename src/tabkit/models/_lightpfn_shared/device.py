"""Torch device selection shared by the two LightPFN generations."""

import torch

from ...inference.loading import resolve_device as resolve_execution_device


def resolve_device(device):
    device = torch.device(resolve_execution_device("auto" if device is None else str(device)))
    if device.type not in {"cpu", "cuda", "mps"}:
        raise ValueError(f"Unsupported LightPFN device {device}")
    return str(device)


def kind(device):
    return str(device).partition(":")[0]

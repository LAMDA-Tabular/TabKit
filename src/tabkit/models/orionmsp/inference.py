"""Locate the Orion-MSP v1.5 checkpoint used by TabArena."""

from dataclasses import replace

from ...inference import InferencePreset
from ...weights import HubWeights, release_file

REPO = "Lexsi/Orion-MSP"
REVISION = "8b712f6ff699750f7ac5825f31e89e6f6f161577"
FILENAME = "OrionMSP-classifier-v1.5-202603.ckpt"


def checkpoint_path(path=None, *, allow_auto_download=True):
    if not allow_auto_download and (path is None or isinstance(path, HubWeights)):
        path = replace(path or HubWeights(), local_files_only=True)
    resolved = release_file(path, REPO, FILENAME, REVISION)
    if not resolved.is_file():
        raise FileNotFoundError(f"OrionMSP checkpoint not found: {resolved}")
    return resolved


def _classification_checkpoint(task, root, *, allow_auto_download=True):
    return checkpoint_path(root, allow_auto_download=allow_auto_download)


def preset():
    return InferencePreset(
        tensor_input=True,
        checkpoint=_classification_checkpoint,
        weight_resolver_options=("allow_auto_download",),
        member_batch_size=4,
        cache_devices=("device", "cpu", "cpu_members"),
    )

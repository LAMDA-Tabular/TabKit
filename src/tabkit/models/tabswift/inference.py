"""Resolve the pinned checkpoint shared between both TabSwift tasks."""

from dataclasses import replace

from ...inference import InferencePreset
from ...weights import HubWeights, release_file

REPO = "LAMDA-Tabular/TabSwift"
REVISION = "b829456edb7c41ad93a2851a8df245db362e1c83"
FILENAME = "swift.ckpt"


def checkpoint(task, root=None, *, allow_auto_download=True):
    if not allow_auto_download and (root is None or isinstance(root, HubWeights)):
        root = replace(root or HubWeights(), local_files_only=True)
    resolved = release_file(root, REPO, FILENAME, REVISION)
    if not resolved.is_file():
        raise FileNotFoundError(f"TabSwift checkpoint not found: {resolved}")
    return resolved


def preset():
    return InferencePreset(
        tensor_input=True,
        checkpoint=checkpoint,
        weight_resolver_options=("allow_auto_download",),
        cache_devices=("device", "cpu", "cpu_members"),
        member_batch_size=16,
    )

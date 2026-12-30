from pathlib import Path

from ...inference import InferencePreset
from ...weights import HubWeights, release_file

REPO = "occams/Xiaomi-TabLDM"
REVISION = "0e10427273bc862fb60fe7df84c89e5298e16cc7"


def checkpoint(task, root=None):
    role = {"classification": "clf", "regression": "reg"}[task]
    name = f"{role}_default.ckpt"
    if root is not None and not isinstance(root, HubWeights):
        path = Path(root)
        if path.is_dir() and not (path / "checkpoints" / name).is_file():
            return path / name
    return release_file(root, REPO, f"checkpoints/{name}", REVISION)


def preset():
    return InferencePreset(
        tensor_input=True,
        checkpoint=checkpoint,
        member_batch_size=4,
        cache_devices=("device", "cpu", "cpu_members"),
        reuse_validation_network=True,
    )

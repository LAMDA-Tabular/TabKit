"""Released task weights and EXAONE execution defaults."""

from ...inference import InferencePreset
from ...weights import release_file

REPO = "LG-AI-Research/EXAONE-Tabular"
REVISION = "093ad1c2613e1e95d26df8610451d2e02ed53cbe"


def checkpoint(task, root=None):
    role = {"classification": "classifier", "regression": "regressor"}[task]
    filename = f"exaone-tabular-{role}-v1_default.safetensors"
    return release_file(root, REPO, filename, REVISION)


def preset():
    return InferencePreset(
        tensor_input=True,
        checkpoint=checkpoint,
        member_batch_size=1,
        cache_devices=("device", "cpu", "cpu_members"),
        reuse_validation_network=True,
    )

"""Published checkpoints and execution settings for TabH2O."""

from ...inference import InferencePreset
from ...weights import HubWeights
from .checkpoint import resolve_checkpoint


REPO = "h2oai/tabh2o-v1.1"
REVISION = "7542639fdcae6b76f9107dee27f5d119b6080e4e"


def checkpoint(task, source=None):
    if source is None or isinstance(source, HubWeights):
        hub = source or HubWeights()
        hub.download(REPO, "config.json", REVISION)
        return hub.download(REPO, "model.safetensors", REVISION)
    return resolve_checkpoint(source)[1]


def preset():
    return InferencePreset(
        tensor_input=True,
        checkpoint=checkpoint,
        checkpoint_sidecars=("config.json",),
        cache_devices=("device", "cpu", "cpu_members"),
    )

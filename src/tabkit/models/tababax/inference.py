"""Published checkpoints and execution settings for TabAbax."""

from ...inference import InferencePreset
from ...weights import Checkpoint
from .._tabicl_shared.inference import encoder_sizing, member_batch

REPO = "tababax-ai/TabAbax"
REVISION = "039e4f239d06a4d631e38c15bc23ef195ed8cf79"

checkpoint = Checkpoint(
    {"classification": "tababax-classifier.ckpt", "regression": "tababax-regressor.ckpt"},
    REPO,
    REVISION,
)


def serving_batch_sizing(head, shape, classes, device):
    return encoder_sizing(head.network, shape, head.config.num_estimators, classes, device, column_passes=2)


def preset():
    return InferencePreset(
        tensor_input=True,
        checkpoint=checkpoint,
        num_estimators=8,
        member_batch_size="auto",
        member_batch_for_shape=member_batch,
        independent_queries=True,
        serving_batch_sizing=serving_batch_sizing,
        cache_devices=("device", "cpu", "cpu_members"),
    )

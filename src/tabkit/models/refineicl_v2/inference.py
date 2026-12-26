"""Checkpoint and context policy for the native (non-Thinking) model."""

from dataclasses import replace

import numpy as np

from ...weights import Checkpoint
from ..kumo.inference import preset as kumo_preset


def _context_order(x, y, *, task, seed):
    if task == "regression":
        # The released regressor permutes support once before fitting all members.
        return np.random.default_rng(86420 + seed).permutation(len(x))
    return None


def preset():
    return replace(
        kumo_preset("medium"),
        checkpoint=Checkpoint(
            repo_id="inclusionAI/LingSante-Pulse-RefineICL-2",
            revision="f91ddf9cb99fe7d91e38b8eee359952ea00b6342",
            filename={
                "classification": "weights/classification/model.safetensors",
                "regression": "weights/regression/model.safetensors",
            },
        ),
        context_selector=_context_order,
    )

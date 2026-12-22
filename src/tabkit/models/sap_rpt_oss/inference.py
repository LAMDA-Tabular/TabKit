# SPDX-FileCopyrightText: 2025 SAP SE
# SPDX-License-Identifier: Apache-2.0

"""Release identifiers and shared-layer checkpoint decoding for SAP-RPT-OSS."""

import re

from ...inference import InferencePreset
from ...weights import release_file


REPO = "SAP/sap-rpt-1-oss"
REVISION = "bc2c99cc541eeac9d1e10ae79da192d38b9fb27b"
FILENAME = "2025-11-04_sap-rpt-one-oss.pt"
MINILM_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


def checkpoint(task, source=None):
    if task not in ("classification", "regression"):
        raise ValueError("SAP-RPT-OSS supports classification and regression")
    return release_file(None if source == FILENAME else source, REPO, FILENAME, REVISION)


def network_state(path):
    """The release uses the final encoder block's weights at every depth."""
    import torch

    raw = torch.load(path, map_location="cpu", weights_only=True)
    state = {key.removeprefix("module."): value for key, value in raw.items()}
    pattern = re.compile(r"in_context_encoder\.(\d+)\.")
    last = max(int(match[1]) for key in state if (match := pattern.search(key)))
    prefix = f"in_context_encoder.{last}."
    for key, value in tuple(state.items()):
        if prefix in key:
            for index in range(last):
                state[key.replace(prefix, f"in_context_encoder.{index}.")] = value
    return state


def preset():
    return InferencePreset(checkpoint=checkpoint, num_estimators=8, cache_devices=("device", "cpu", "cpu_members"))

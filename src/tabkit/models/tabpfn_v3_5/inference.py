"""Release checkpoint lookup, shared by the estimator and benchmark entry points."""

import json
from dataclasses import replace
from functools import partial

from ...inference import InferencePreset
from .._tabpfn_shared.inference import resolve_checkpoint, row_encoder_sizing


def checkpoint(task, root=None, *, size):
    version = "v3.5-fast" if size == "fast" else "v3.5"
    name = f"tabpfn-{version}-20260909.safetensors"
    return resolve_checkpoint(task, root, version, name)


def checkpoint_members(path):
    from safetensors import safe_open

    with safe_open(path, framework="pt", device="cpu") as file:
        count = json.loads(file.metadata()["inference_config"])["N_ESTIMATORS"]
    if type(count) is not int or count < 1:
        raise ValueError(
            "Expected a positive N_ESTIMATORS in the TabPFN-3.5 release checkpoint"
        )
    return count


def readonly_support_modules(options):
    return ("network",)


def serving_batch_sizing(head, shape, classes, device):
    cost = row_encoder_sizing(head, shape, classes, device)
    rows, columns = shape
    budget = head.network.estimator_batch_budget
    return replace(
        cost,
        max_group_size=1 if device.type == "mps" else budget.member_limit(rows, columns),
        max_batched_rows=budget.row_limit(columns),
    )


def preset(size):
    return InferencePreset(
        tensor_input=True,
        checkpoint=partial(checkpoint, size=size),
        checkpoint_num_estimators=checkpoint_members,
        readonly_support_modules=readonly_support_modules,
        member_batch_size="auto",
        independent_queries=True,
        serving_batch_sizing=serving_batch_sizing,
        cache_devices=("device", "cpu", "cpu_members"),
    )

"""Select the task checkpoint and resolve the SDK defaults omitted by v3 releases."""

from functools import partial
from math import ceil

from ...inference import InferencePreset
from .._tabpfn_shared.inference import (
    readonly_support_modules,
    resolve_checkpoint,
    row_encoder_sizing,
)


def checkpoint(task, root=None):
    kind = "regressor" if task == "regression" else "classifier"
    return resolve_checkpoint(task, root, "v3", f"tabpfn-v3-{kind}-v3_default.ckpt")


def release_recipe(stored, task):
    recipe = (
        dict(
            N_ESTIMATORS="auto",
            SOFTMAX_TEMPERATURE=0.9,
            AVERAGE_BEFORE_SOFTMAX=False,
            TRANSFORM_DATES=False,
            TRANSFORM_TEXT=False,
            MIN_CARDINALITY_FOR_TEXT=30,
            TEXT_N_COMPONENTS=30,
            MAX_CPU_SAMPLES=5000,
            PASSTHROUGH_INF=False,
        )
        | stored
    )
    if recipe.get("OUTLIER_REMOVAL_STD") == "auto":
        prefix = "REGRESSION" if task == "regression" else "CLASSIFICATION"
        recipe["OUTLIER_REMOVAL_STD"] = recipe[f"_{prefix}_DEFAULT_OUTLIER_REMOVAL_STD"]
    return recipe


def release_member_count(task, columns):
    width = 500 if task == "regression" else 200
    return max(8, min(32, ceil(columns / width)))


def preset():
    return InferencePreset(
        tensor_input=True,
        checkpoint=checkpoint,
        num_estimators_for_features=release_member_count,
        readonly_support_modules=readonly_support_modules,
        member_batch_size=1,
        independent_queries=True,
        serving_batch_sizing=partial(row_encoder_sizing, max_query_rows=150_000),
        cache_devices=("device", "cpu", "cpu_members"),
    )

"""Release artifacts and memory estimates for batched column and context encoders."""

from ...batching import ServingBatchSizing
from ...inference import InferencePreset
from ...preprocessing.columns import categorical_columns
from ...weights import release_file

REPO = "LG-AI-Research/EXAONE-Tabular"
REVISION = "cc9242c2aaec27ebe0aea5cf6016260bd4e976a3"


def checkpoint(task, root=None):
    role = {"classification": "classifier", "regression": "regressor"}[task]
    return release_file(root, REPO, f"v1.5/exaone-tabular-{role}-v1.5_default.safetensors", REVISION)


def serving_batch_sizing(head, shape, classes, device):
    config = head.config
    rows, columns = shape
    rows = min(rows, config.max_context)
    width = min(config.max_features, 2 * columns)
    # The residual stream stays in FP32. Larger feature grids are tiled by row.
    workspace = 4 * (20 * (width + config.row_tokens) * config.width + 12 * config.context_width)
    summaries = config.depth * config.summaries * width * config.width
    context = config.context_depth * rows * config.context_width
    statistics = (1 + 3 * min(rows, 8192)) * width * 4
    cache = (summaries + context) * (2 if device.type == "cuda" else 4) + statistics
    outputs = config.num_estimators * 4 * (classes or config.quantiles)
    groups = 2 if config.num_estimators % 8 == 0 else 1
    return ServingBatchSizing(
        rows * workspace + cache, workspace, outputs,
        query_fixed_per_member=4 * rows * config.context_width,
        max_group_size=config.num_estimators // groups,
    )


def preset():
    return InferencePreset(
        checkpoint=checkpoint, num_estimators=32, member_batch_size=2, query_batch_size=512,
        independent_queries=True, tensor_input=True, fit_offload=True, cache_devices=("device", "cpu", "cpu_members"),
        serving_batch_sizing=serving_batch_sizing, member_context_option="max_context",
        categorical_columns=categorical_columns, reuse_validation_network=True,
    )

"""Released FirePFN weights and per-member memory costs."""

import torch

from ...batching import BatchMemory, ServingBatchSizing
from ...inference import InferencePreset
from ...weights import release_file


def checkpoint(task, source=None):
    filename, revision = {
        "classification": ("fire-pfn.ckpt", "30bb0e95b0b1eb19ba7b746b0951c6f0933be7b6"),
        "regression": ("fire-pfn-regressor.ckpt", "54d50e3b7b3ac57cd9f4931b6035444342b37f7b"),
    }[task]
    return release_file(source, "LUHAI/FirePFN", filename, revision)


def estimate_memory(config, rows, columns, classes, dtype):
    cols = min(columns, config.max_features)
    size = dtype.itemsize
    width = config.width
    encoder = 4 * size * (cols + config.num_readout_tokens) * config.cell_channels
    columns_kv = 2 * size * cols * config.num_inducing_points * config.cell_channels * config.num_embedding_layers
    # Two directions of blockwise FP32 scans, including the affine prefix states.
    scan = 4 * 64 * width
    context = rows * width * size
    projections = context * (3 if config.task == "regression" else 2)
    output = 8 * config.num_estimators * (classes or 999)
    return BatchMemory(rows * max(encoder, scan), columns_kv + context, encoder, output, projections)


def serving_batch_sizing(head, shape, classes, device):
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    cost = estimate_memory(head.config, *shape, classes, dtype)
    return ServingBatchSizing(
        cost.context_work_per_member + cost.kv_per_member, cost.query_work_per_member,
        cost.query_output, cost.query_fixed_per_member,
    )


def preset():
    return InferencePreset(
        checkpoint=checkpoint, num_estimators=2, member_batch_size=2, query_batch_size=512,
        fit_offload=True, reuse_validation_network=True, independent_queries=True,
        cache_devices=("device", "cpu", "cpu_members"),
        estimate_memory=estimate_memory, serving_batch_sizing=serving_batch_sizing,
    )

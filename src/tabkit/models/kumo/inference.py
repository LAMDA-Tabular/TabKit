# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Kumo v1.0.1 inference defaults and workspace estimates for each checkpoint size."""

from functools import partial
from math import ceil, log
from pathlib import Path

import torch

from ...batching import BatchMemory, ServingBatchSizing
from ...inference import InferencePreset
from ...nn.attention import group_setting
from ...nn.kv_cache import kv_pair_bytes
from ...preprocessing.columns import categorical_columns
from ...weights import HubWeights, release_file


def checkpoint(task, weights_dir=None, *, size):
    filename = f"{size}/{'regressor' if task == 'regression' else 'classifier'}.pt"
    if weights_dir is not None and not isinstance(weights_dir, HubWeights):
        path = Path(weights_dir)
        return path if path.is_file() else path / filename
    return release_file(weights_dir, "nvidia/Kumo-Tabular", filename, "v1.0.1")


def _memory_terms(config, rows, columns, classes, dtype):
    # Adapted from NVIDIA SDM's Kumo tabular/batching.py (Apache-2.0).
    # Count-derived columns, ECOC subproblems and both row/column attention caches.
    width = min(2 * columns, config.max_features)
    tasks = max(ceil(classes / 9), 4 * ceil(log(classes, 10))) if classes > 10 else 1
    size = dtype.itemsize
    workspace = (
        tasks
        * size
        * (
            4 * (width + config.num_readout_tokens) * config.cell_channels
            + (15 if size <= 2 else 8) * config.icl_channels
        )
    )
    full_row_kv = tasks * size * 2 * (rows + config.num_task_registers) * config.icl_channels
    cached_columns = width * config.num_embedding_layers
    if config.exchange_readouts:
        cached_columns += config.num_readout_tokens * (config.num_embedding_layers - 1)
    column_kv = (
        tasks
        * size
        * 2
        * cached_columns
        * config.preset.num_inducing_points
        * config.cell_channels
    )
    return workspace, full_row_kv, column_kv


def estimate_memory(config, rows, columns, classes, dtype):
    rows = min(rows, config.max_context)
    workspace, full_row_kv, column_kv = _memory_terms(
        config, rows, columns, classes, dtype
    )
    heads = config.num_icl_heads
    query_heads = config.preset.query_kv_heads or heads
    row_kv = full_row_kv * query_heads // heads * config.num_icl_layers
    width = min(2 * columns, config.max_features)
    # Medium and Large project all heads for the current layer, then clone
    # only the query heads into the KV retained across layers.
    fit_work = rows * workspace + (full_row_kv if query_heads < heads else 0)
    reduction = config.num_estimators * 8 * (8 * width + 4 * (classes or 999))
    decode_work = 0
    icl_format = group_setting(config.kv_cache_format, "icl")
    if icl_format != "native":
        decode_work = row_kv // config.num_icl_layers
        fit_work += 2 * full_row_kv
        head_dim = config.icl_channels // heads
        length = rows + config.num_task_registers
        pair_count = row_kv // kv_pair_bytes("native", length, query_heads, head_dim, dtype)
        row_kv = pair_count * kv_pair_bytes(icl_format, length, query_heads, head_dim, dtype)
    column_format = group_setting(config.kv_cache_format, "row_embedding")
    if column_format != "native":
        column_work = column_kv // config.num_embedding_layers
        fit_work += 2 * column_work
        decode_work = max(decode_work, column_work)
        shape = (config.preset.num_inducing_points, 4, config.cell_channels // 4, dtype)
        pair_count = column_kv // kv_pair_bytes("native", *shape)
        column_kv = pair_count * kv_pair_bytes(column_format, *shape)
    return BatchMemory(fit_work, row_kv + column_kv, workspace, reduction, decode_work)


class KumoBatchSizing(ServingBatchSizing):
    """TabArena's SDM 98f61289 reference costs, in bytes (before the safety margin)."""

    @classmethod
    def from_config(cls, config, rows, columns, classes, dtype):
        rows = min(rows, config.max_context)
        workspace, row_kv, column_kv = _memory_terms(
            config, rows, columns, classes, dtype
        )
        # The published fit estimate budgets full-width KV even for GQA.
        fit = rows * workspace + row_kv * config.num_icl_layers + column_kv
        output = config.num_estimators * 8 * (8 * columns + 4 * (classes or 999))
        return cls(fit, workspace, output)

    @classmethod
    def for_head(cls, head, shape, classes, device):
        dtype = torch.float16 if device.type == "cuda" else torch.float32
        return cls.from_config(head.config, *shape, classes, dtype)


def preset(size):
    return InferencePreset(
        fit_offload=True,
        tensor_input=True,
        reuse_validation_network=True,
        checkpoint=partial(checkpoint, size=size),
        categorical_columns=categorical_columns,
        num_estimators=16 if size == "large" else 8,
        member_batch_size=2,
        query_batch_size=512,
        independent_queries=True,
        member_context_option="max_context",
        benchmark_context_sampling="balanced_permutation",
        cache_devices=("device", "cpu", "cpu_members"),
        estimate_memory=estimate_memory,
        serving_batch_sizing=KumoBatchSizing.for_head,
    )

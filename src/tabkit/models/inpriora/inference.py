"""Released artifact layout and TabArena inference defaults."""

import os
from pathlib import Path

import numpy as np

from ...batching import ServingBatchSizing
from ...inference import InferencePreset
from ...selection import stratified_indices
from ...weights import HubWeights

REPO = "ai-for-data/inpriora"
REVISION = "f8638e834d9cb26d77c007c4125744fc6c88381e"


def checkpoint(task, root=None, *, repo_id=REPO, revision=REVISION, offline=False):
    kind = {"classification": "classifier", "regression": "regressor"}[task]
    source = root if isinstance(root, HubWeights) else None
    if source is None:
        root = root or os.getenv("INPRIORA_WEIGHTS_DIR")
    if root and source is None:
        path = Path(root).expanduser()
        if (path / kind).is_dir():
            path = path / kind
        weights = path if path.suffix == ".safetensors" else path / "model.safetensors"
        for file in (weights, weights.with_name("config.json")):
            if not file.is_file():
                raise FileNotFoundError(file)
        return weights
    from huggingface_hub import snapshot_download

    source = source or HubWeights(
        repo_id=repo_id,
        revision=revision,
        local_files_only=offline
        or os.getenv("INPRIORA_OFFLINE", "").lower() in {"1", "true", "yes", "on"},
    )
    repo, revision = source.location(REPO, REVISION)
    directory = snapshot_download(
        repo,
        revision=revision,
        cache_dir=source.cache_dir,
        local_files_only=source.local_files_only,
        allow_patterns=[f"{kind}/config.json", f"{kind}/model.safetensors"],
    )
    return Path(directory) / kind / "model.safetensors"


def context_indices(x, y, *, task, seed):
    """Cap the support budget, keeping the release's class-grouped draw order."""
    limit = min(150_000, max(1, 15_000_000 // max(1, x.shape[1])))
    if len(x) <= limit:
        return None
    rng = np.random.default_rng(0 if seed is None else seed)
    if task == "regression":
        return rng.choice(len(x), size=limit, replace=False)
    return stratified_indices(y, limit, rng)


def serving_batch_sizing(head, shape, classes, device):
    from .layers.embedding import GroupWindows

    rows, columns = shape
    arch = head.network.config
    embedding = head.network.column_stage.value_embedding
    groups = GroupWindows.count(columns)
    tokens = groups + arch.row_cls_tokens
    # Budget the Fourier phase, sine, cosine and concatenated pair in FP32.
    fourier = 4 * groups * embedding.group_size * 5 * embedding.num_frequencies
    # Rank encoding can promote the residual stream to FP32. Allow for live
    # feature views during refinement, attention and the packed SwiGLU projection.
    token_work = 4 * arch.embed_dim + 3 * arch.hidden_width
    row_work = 4 * (tokens * token_work + 3 * groups * arch.embed_dim)
    icl_work = 4 * (4 * arch.icl_dim + 3 * arch.icl_feedforward)
    work = max(fourier, row_work, icl_work)

    # The column encoder and refiner each retain inducing-point K/V. The ICL
    # stack retains full-width row K/V. Allow for staging a second cache group.
    kv_bytes = 2 * (2 if device.type == "cuda" else 4)
    column_kv = kv_bytes * 2 * arch.column_blocks * groups * arch.column_inducing_points * arch.embed_dim
    row_kv = kv_bytes * arch.icl_blocks * rows * arch.icl_dim
    outputs = max(classes, arch.native_classes or arch.regression_buckets or 1)
    return ServingBatchSizing(
        rows * work + 2 * (column_kv + row_kv), work, 4 * head.config.num_estimators * outputs
    )


def preset():
    return InferencePreset(
        tensor_input=True,
        reuse_validation_network=True,
        checkpoint=checkpoint,
        weight_resolver_options=("repo_id", "revision", "offline"),
        checkpoint_sidecars=("config.json",),
        member_batch_size=8,
        serving_batch_sizing=serving_batch_sizing,
        independent_queries=True,
        context_selector=context_indices,
        cache_devices=("device", "cpu", "cpu_members"),
    )

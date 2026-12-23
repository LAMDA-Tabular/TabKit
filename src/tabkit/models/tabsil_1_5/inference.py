"""TabSil 1.5 multitask checkpoint and serving policy."""

from pathlib import Path

from ...batching import ServingBatchSizing
from ...inference import InferencePreset
from ...weights import release_file

REPO = "aiden-jeon/tabsil-1-5"
REVISION = "dc1cdfafecbb6e0483309c3e7cf05f4b39777778"


def checkpoint(task, source=None):
    if isinstance(source, (Path, str)) and Path(source).is_file():
        return Path(source)
    release_file(source, REPO, "config.json", REVISION)
    return release_file(source, REPO, "model.safetensors", REVISION)


def serving_batch_sizing(head, shape, classes, device):
    rows, cols = shape
    cfg = head.network.config
    width = min(cols, head.config.max_features_per_member)
    # Include a row identifier, possible one-hot expansion and count columns.
    width = 1 + max(cfg.max_features, 2 * width)
    summaries = cfg.column_blocks * width * cfg.n_inducing * cfg.emsize
    kv = 2 * cfg.nlayers * rows * (cfg.icl_dim // cfg.nhead)
    retrieval = rows * (cfg.decoder_heads * cfg.decoder_head_dim + classes)
    cache = 4 * (summaries + kv + retrieval + rows * width)
    work = 4 * (rows * width * cfg.emsize * 3 + rows * cfg.icl_dim * 12)
    query = 4 * (width * cfg.emsize * 16 + cfg.icl_dim * 12 + 5000)
    return ServingBatchSizing(
        work + 2 * cache, query, 4 * head.config.num_estimators * max(classes, 999), 0
    )


def preset():
    return InferencePreset(
        tensor_input=True,
        checkpoint=checkpoint,
        checkpoint_sidecars=("config.json",),
        num_estimators=8,
        reuse_validation_network=True,
        member_context_option="max_context",
        benchmark_context_sampling="shared",
        independent_queries=True,
        serving_batch_sizing=serving_batch_sizing,
        member_batch_size="auto",
        cache_devices=("device", "cpu", "cpu_members"),
    )

"""Reusable fixtures for exercising checkpoint and tensor inference paths."""

import torch

import tabkit as tk
from tabkit.testing import check_query_gradients


def check_offline_classifier(name, checkpoint, cache, release):
    snapshot = cache / f"models--{release.REPO.replace('/', '--')}" / "snapshots" / release.REVISION
    snapshot.mkdir(parents=True)
    (snapshot / release.FILENAME).write_bytes(checkpoint.read_bytes())

    load = tk.AutoModelForTabClassification.from_native_checkpoint
    cached = load(name, weights=tk.HubWeights(cache_dir=cache, local_files_only=True))
    local = load(name, checkpoint)
    torch.testing.assert_close(cached.state_dict(), local.state_dict())


def check_tensor_query(name, task, *, weights=None):
    """Exercise chunk boundaries and target inversion on an explicit two-member recipe."""
    options = {}
    if tk.model_info(name)["native"]["independent_queries"]:
        options["query_batch_size"] = 3
    if task == "regression":
        options["target_transform"] = ("asinh", "standard")
    model = tk.AutoModel.from_name(
        name, task=task, weights=weights, device="cpu", n_jobs=1, num_estimators=2, **options,
    )
    check_query_gradients(model.recipe)

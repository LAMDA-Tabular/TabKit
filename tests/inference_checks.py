"""Behavioral checks shared by synthetic and published checkpoint tests."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch

import tabkit as tk


def check_offline_classifier(name, checkpoint, cache, release):
    snapshot = cache / f"models--{release.REPO.replace('/', '--')}" / "snapshots" / release.REVISION
    snapshot.mkdir(parents=True)
    (snapshot / release.FILENAME).write_bytes(checkpoint.read_bytes())

    load = tk.AutoModelForTabClassification.from_native_checkpoint
    cached = load(name, weights=tk.HubWeights(cache_dir=cache, local_files_only=True))
    local = load(name, checkpoint)
    torch.testing.assert_close(cached.state_dict(), local.state_dict())


def check_inference(name, task, *, weights=None, **options):
    rng = np.random.default_rng(44)
    frame = pd.DataFrame(rng.normal(size=(39, 5)), columns=list("abcde"))
    frame.iloc[2, 0] = np.nan
    frame["b"] = pd.Categorical(["z", "b", "m", None] * 9 + ["new", "z", None])
    frame["c"] = ["d", "a", None] * 13
    frame["e"] = np.arange(len(frame)) % 3
    x, q = frame.iloc[:32], frame.iloc[32:][list("cedab")].copy()
    q["c"] = q.c.astype(object)
    q.iloc[1, 0] = "novel"
    q["b"] = q.b.cat.remove_unused_categories()
    classification = task == "classification"
    y = np.arange(32) % 3 if classification else rng.normal(size=32)

    def fit(cached):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(0)
            return tk.AutoModel.from_name(
                name, task=task, weights=weights, device="cpu", cache_context=cached, **options
            ).fit(x, y)

    def predict(model, data):
        result = model.predict_proba(data) if classification else model.predict(data)
        assert np.isfinite(result).all() and len(result) == len(data)
        return result

    with tk.record_inference() as trace:
        cached = fit(True)
        result = predict(cached, q)
    np.testing.assert_array_equal(result, predict(cached, q))
    capabilities = tk.model_info(name)
    if task in capabilities["native"]["row_embeddings"]:
        rows = cached.get_embeddings(q)
        assert rows.ndim == 2 and len(rows) == len(q) and np.isfinite(rows).all()
    if not classification and capabilities["estimator"]["distribution"]:
        law = cached.predict_distribution(q)
        assert law.sample(2).shape == (2, len(q))
        assert np.isfinite(law.variance()).all()
    info = cached.inference_info()
    for stage in info["query_stages"]:
        prepared = cached.prepare_query(q, stage=stage)
        np.testing.assert_allclose(predict(cached, prepared), result, atol=3e-5, rtol=3e-5)
    assert (info["input_rows"], info["input_features"]) == x.shape
    assert info["context_rows"] == len(cached.context_indices_)
    widths = info["member_features"]
    if widths is not None:
        assert len(widths) == info["effective_members"]
        assert all(width >= 0 for width in widths)
    assert sum(batch["query_rows"] for batch in trace.batches) == len(q)
    for batch in trace.batches:
        for field in ("context_kind", "input_features", "member_features", "effective_members"):
            assert batch[field] == info[field]
    cache = cached.cache_info()
    if cache is not None and cache.managed:
        assert cache.kind == info["context_kind"]
        assert cache.total_bytes == sum(cache.bytes_by_device.values())
    assert trace.metrics()["member_h2d_bytes"] == 0  # CPU-only contract
    with TemporaryDirectory() as directory:
        path = Path(directory) / "fitted.pt"
        cached.save_fitted(path)
        restored = tk.AutoModel.load_fitted(path, trusted=True)
        with np.testing.assert_raises_regex(ValueError, "different fit"):
            predict(restored, prepared)
        np.testing.assert_allclose(predict(restored, q), result, atol=3e-5, rtol=3e-5)
        np.testing.assert_array_equal(restored.context_indices_, cached.context_indices_)
        restored.clear()
    assert info["independent_queries"] == capabilities["native"]["independent_queries"]
    if info["independent_queries"]:
        parts = np.concatenate(
            [predict(cached, q.iloc[:1]), predict(cached, q.iloc[1:])]
        )
        # BF16 matrix kernels may round differently with a different row count.
        atol = 3e-3 if info["weight_dtype"] == "bfloat16" else 3e-5
        np.testing.assert_allclose(parts, result, atol=atol, rtol=atol)
        peers = q.copy()
        peers.iloc[1:, peers.columns.get_loc("c")] = None
        np.testing.assert_allclose(
            predict(cached, peers)[0], result[0], atol=atol, rtol=atol
        )
    del cached
    joint = predict(fit(False), q)
    np.testing.assert_allclose(joint, result, atol=3e-5, rtol=3e-5)


def check_tensor_query(name, task, *, weights=None):
    native = tk.model_info(name)["native"]
    options = {}
    if native["independent_queries"]:
        options["query_batch_size"] = 3
    generator = torch.Generator().manual_seed(6)
    x = torch.randn(32, 5, generator=generator)
    q = torch.randn(5, 5, generator=generator)
    classification = task == "classification"
    if classification:
        y = (torch.arange(len(x)) % 3) * 3 + 5
    else:
        y = torch.randn(len(x), generator=generator)
        options["target_transform"] = ("asinh", "standard")
    model = tk.AutoModel.from_name(
        name, task=task, weights=weights, device="cpu", n_jobs=1,
        num_estimators=2, **options,
    ).recipe.for_tensor_query().build().fit(x, y)
    expected = model.predict_proba(q) if classification else model.predict(q)
    q.requires_grad_()
    with tk.record_inference() as trace:
        result = model.predict_tensor(q)
    assert sum(batch["query_rows"] for batch in trace.batches) == len(q)
    assert all(batch["phase"] == "tensor" for batch in trace.batches)
    if classification:
        assert result.kind == "probabilities"
        np.testing.assert_array_equal(result.classes, model.classes_)
    else:
        assert result.kind == "mean" and result.metadata.target_space == "original"
    np.testing.assert_allclose(result.scores.detach(), expected, atol=3e-5, rtol=3e-5)
    grad, = torch.autograd.grad(result.scores[0].flatten()[0], q)
    assert grad.isfinite().all() and grad[0].abs().max() > 0
    if native["independent_queries"]:
        assert not grad[1:].count_nonzero()
    with torch.no_grad():
        assert not model.predict_tensor(q).scores.requires_grad

"""Offline CPU checks for registered table models and trained exports."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch

import tabkit as tk


def check_model(name: str, task: str, *, pretrained_dir: str | Path | None = None) -> dict:
    """Exercise a registered model on CPU without downloading weights.

    Start from its default architecture or a local TabKit training export.
    Test both the single-member head and the fitted table interface. Raise on
    failure and return the checks performed, including optional capabilities.
    """
    from .auto import task_head_factory
    from .inference.loading import check_head_config

    with torch.random.fork_rng(devices=[]), torch.enable_grad(), TemporaryDirectory() as directory:
        torch.random.default_generator.manual_seed(42)
        factory = task_head_factory(task)
        if pretrained_dir is None:
            head = factory.from_name(name, interface="native", device="cpu")
        else:
            head = factory.from_pretrained(Path(pretrained_dir), interface="native")
            check_head_config(name, task, head.config)
        recipe = getattr(head, "inference_recipe", None)
        if recipe is None:
            recipe = tk.AutoModel.from_name(name, task=task).recipe
        elif recipe.name != tk.model_info(name)["name"]:
            raise ValueError(f"Expected a {name} export, got {recipe.name}")

        checks = []
        if head.supports_dense_tables:
            _check_forward(head, task, checks, update=pretrained_dir is None)
        head.save_pretrained(directory, inference_recipe=recipe)
        restored = factory.from_pretrained(directory)
        torch.testing.assert_close(head.state_dict(), restored.state_dict(), rtol=0, atol=0)
        del head, restored
        estimator = tk.AutoModel.from_pretrained(directory)
        restored_recipe = estimator.recipe
        assert estimator.task == task and restored_recipe.name == recipe.name
        checks.append("save_pretrained")
        options = dict(restored_recipe.options)
        for key in ("device", "cache_device", "cache_context"):
            options.pop(key, None)
        info = check_inference(name, task, **options)
        checks.extend(("predict", "save_fitted"))
        if info["context_kind"] in ("kv", "repr"):
            checks.append("cache_replay")
        if info["independent_queries"]:
            checks.append("query_chunks")
        if task in tk.model_info(name)["native"]["tensor_query"]:
            check_query_gradients(restored_recipe)
            checks.append("tensor_query")
        return {"name": recipe.name, "task": task, "checks": checks, "context_kind": info["context_kind"]}


def _check_forward(head, task, checks, *, update):
    trainable = getattr(head, "supports_training", False)
    head.train(trainable)
    x = torch.randn(1, 24, 5, requires_grad=head.supports_input_grad)
    y = torch.arange(20).remainder(3).view(1, -1) if task == "classification" else torch.randn(1, 20)
    scores = head.forward_tables(x, y)
    assert scores.shape[:2] == (1, 4) and scores.isfinite().all()
    checks.append("forward")
    if trainable or head.supports_input_grad:
        scores.flatten()[0].backward()
        if trainable:
            grads = [p.grad for p in head.parameters() if p.grad is not None]
            assert grads, "No trainable parameter received a gradient"
            assert all(g.isfinite().all() for g in grads), "Non-finite parameter gradient"
            assert any(g.count_nonzero() for g in grads), "All parameter gradients are zero"
            checks.append("parameter_gradients")
            if update:
                # Zero-initialized residual projections can block input gradients
                # until the first update. Never update a supplied checkpoint.
                torch.optim.SGD(head.parameters(), lr=0.01).step()
                checks.append("update")
        if head.supports_input_grad:
            assert x.grad is not None and x.grad.isfinite().all(), "Missing or non-finite input gradient"
            checks.append("input_gradients")
    head.eval()


def check_inference(name, task, *, weights=None, **options):
    """Compare cached and joint predictions, fitted snapshots and independent chunks."""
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
        if classification:
            assert result.shape == (len(data), len(model.classes_))
            np.testing.assert_allclose(result.sum(axis=1), 1, atol=2e-3)
            assert result.min() >= -1e-5 and result.max() <= 1 + 1e-5
        else:
            assert result.shape == (len(data),)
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
    prepared = None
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
        if prepared is not None:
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
    return info


def check_query_gradients(recipe: tk.InferenceRecipe):
    """Compare tensor queries and ordinary predictions for the same recipe."""
    recipe = recipe.for_tensor_query()
    generator = torch.Generator().manual_seed(6)
    x = torch.randn(32, 5, generator=generator)
    q = torch.randn(5, 5, generator=generator)
    classification = recipe.task == "classification"
    if classification:
        y = (torch.arange(len(x)) % 3) * 3 + 5
    else:
        y = torch.randn(len(x), generator=generator)
    model = recipe.build().fit(x, y)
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
    if recipe.execution["independent_queries"]:
        assert not grad[1:].count_nonzero()
    with torch.no_grad():
        assert not model.predict_tensor(q).scores.requires_grad

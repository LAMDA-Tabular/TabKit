"""TabSil 1.5 episodes, member batching and checkpoint I/O."""

import json

import numpy as np
import pandas as pd
import pytest
import torch

import tabkit as tk
from tabkit.models.tabsil_1_5.configuration_tabsil_1_5 import NetworkConfig

MODEL = "TabSil-1.5"


def data(task):
    rng = np.random.default_rng(481)
    x = pd.DataFrame(rng.normal(size=(135, 5)), columns=list("abcde"))
    x.loc[[0, 4, 127, 130], "c"] = np.nan
    x["category"] = rng.choice(["A", "B", "C"], len(x))
    x["code"] = [str(i % 24) for i in range(len(x))]
    x.loc[129, "category"] = "unseen"
    x.loc[111, "category"] = None
    if task == "regression":
        y = rng.normal(size=128)
    else:
        # More classes than target embeddings exercises many-class retrieval.
        y = np.array([f"c{i % 13:02d}" for i in range(128)])
    return x.iloc[:128], y, x.iloc[128:]


def write_checkpoint(path):
    from safetensors.torch import save_file

    config = tk.AutoConfig.for_model(
        MODEL, interface="native", network=vars(NetworkConfig.tiny())
    )
    model = tk.AutoModel.from_config(config)
    state = model.network.state_dict()
    state["borders"] = model.borders
    save_file(state, path / "model.safetensors")
    record = dict(
        task="multitask",
        model_type="column_row_transformer",
        model=config.network,
        inference={"member_kinds": config.member_kinds},
    )
    (path / "config.json").write_text(json.dumps(record))


@pytest.mark.parametrize("task,limit", [("classification", 200_000), ("regression", 73)])
def test_table_roundtrip(task, limit, tmp_path, monkeypatch):
    from tabkit.models.tabsil_1_5 import network

    torch.manual_seed(23)
    write_checkpoint(tmp_path)
    x, y, q = data(task)
    options = dict(task=task, device="cpu", weights_dir=tmp_path, n_estimators=4, max_context=limit)
    support = tk.AutoModel.from_name(
        MODEL, cache_context=False, member_batch_size=1, **options
    ).fit(x, y)
    classify = task == "classification"
    expected = support.predict_proba(q) if classify else support.predict(q)
    # Exercise uneven column tiles across two members and compare against the unsplit pass.
    monkeypatch.setattr(network, "MAX_CHUNK_CELLS", 3 * min(limit, len(x)))
    cached = tk.AutoModel.from_name(
        MODEL,
        cache_device="cpu_members",
        member_batch_size=2,
        query_batch_size=3,
        **options,
    ).fit(x, y)
    assert cached.inference_info()["context_kind"] == "kv"
    assert cached.inference_info()["member_context_rows"] == min(len(x), limit)
    reordered = q[q.columns[::-1]]
    if classify:
        actual = cached.predict_proba(reordered)
        np.testing.assert_array_equal(cached.classes_, np.unique(y))
        np.testing.assert_allclose(actual.sum(1), 1, atol=1e-6)
        np.testing.assert_allclose(
            cached.predict_proba(q.iloc[[4]]), actual[[4]], atol=2e-6
        )
    else:
        actual = cached.predict(reordered)
        dist = cached.predict_distribution(q)
        np.testing.assert_allclose(dist.mean, actual, atol=2e-6)
        assert (np.diff(dist.quantiles, axis=1) >= 0).all()
    np.testing.assert_allclose(actual, expected, atol=2e-6)
    # Preserve the fitted hash, category expansion and numerical transforms.
    a = torch.tensor(q["a"].to_numpy(), requires_grad=True)
    query = tk.TabTensor.from_pandas(reordered).with_numeric_columns({"a": a})
    scores = cached.predict_tensor(query).scores
    np.testing.assert_allclose(scores.detach(), expected, atol=2e-6)
    grad, = torch.autograd.grad(scores[0].flatten()[0], a)
    assert grad.isfinite().all() and grad[0] != 0 and not grad[1:].count_nonzero()
    if classify and len(x) <= limit:
        for layer in ("decoder", "last_icl"):
            weights, positions = cached.get_attention_readout(q, layer=layer)
            np.testing.assert_array_equal(positions, np.arange(len(x)))
            np.testing.assert_allclose(weights.sum(1), 1, atol=1e-6)


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_shared_context_matches_fitting_one_subset(task, tmp_path):
    write_checkpoint(tmp_path)
    x, y, q = data(task)
    # The sampler must run before fitting category vocabularies and target transforms.
    rng = np.random.default_rng(9)
    if task == "classification":
        y = np.repeat([0, 1, 2], [112, 15, 1])
        keep = np.concatenate([
            rng.choice(np.flatnonzero(y == cls), size, replace=False)
            for cls, size in enumerate([64, 8, 1])
        ])
    else:
        keep = rng.choice(len(y), 73, replace=False)
    keep.sort()
    options = dict(task=task, device="cpu", weights_dir=tmp_path, n_estimators=4, seed=9)
    trial = tk.AutoModel.from_name(
        MODEL, max_context=73, member_options={"context_sampling": "shared"}, **options
    ).fit(x, y)
    np.testing.assert_array_equal(trial.context_indices_, keep)
    expected = tk.AutoModel.from_name(MODEL, **options).fit(x.iloc[keep], y[keep])
    method = "predict_proba" if task == "classification" else "predict"
    np.testing.assert_allclose(getattr(trial, method)(q), getattr(expected, method)(q), atol=1e-6)


def test_tensor_checkpoint_and_overrides(tmp_path):
    write_checkpoint(tmp_path)
    factory = tk.AutoModelForTabClassification
    model = factory.from_native_checkpoint(
        MODEL,
        tmp_path,
        attention_backend="sdpa",
        kv_cache_dtype="fp8_per_head",
        rmsnorm_backend="auto",
        layernorm_backend="auto",
        rotary_backend="auto",
        preprocessing={"transforms": ["robust"]},
        postprocessing={"temperature": 0.73},
        num_estimators=2,
    )
    model.save_pretrained(tmp_path / "converted")
    restored = factory.from_pretrained(tmp_path / "converted")
    assert restored.config == model.config
    x = torch.randn(2, 19, 4)
    y = torch.arange(16).repeat(2, 1) % 3
    with tk.record_inference() as trace:
        pred = restored(x, y)
    assert all(trace.operator_backends[op] == {"torch"} for op in ("rmsnorm", "layernorm", "rotary"))
    torch.testing.assert_close(pred, model(x, y))
    assert pred.shape == (2, 3, 3)
    with restored.prepare_context(x[0, :16].numpy(), y[0].numpy()) as ctx:
        probabilities = ctx.predict(x[0, 16:].numpy()).probabilities
        np.testing.assert_allclose(probabilities.sum(1), 1, atol=1e-6)

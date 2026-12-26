"""TabSwift checkpoints, fitted preprocessing and query batching."""

import pickle
from dataclasses import asdict

import numpy as np
import pandas as pd
import pytest
import torch

import tabkit as tk
from tabkit.models.tabswift import modeling_tabswift


def table(classes):
    rng = np.random.default_rng(42)
    features = pd.DataFrame({"a": rng.normal(size=48), "b": rng.normal(size=48)})
    features["c"] = pd.Categorical(["z", "x", "y"] * 16)
    features.loc[1, "a"] = np.nan
    features["constant"] = 1
    y = (
        np.array([f"label-{i:02d}" for i in np.arange(len(features)) % classes])
        if classes
        else (10 + 2 * features.b.to_numpy())
    )
    query = features.iloc[:5].copy()
    query["c"] = pd.Categorical(["x", "unseen", None, "y", "z"])
    return features, y, query[features.columns[::-1]]


@pytest.fixture
def local_weights(tmp_path):
    architecture = modeling_tabswift.TabSwiftConfig(
        architecture={"embed_dim": 16, "icl_num_blocks": 1, "register_tokens": 2}
    ).network_config()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        network = modeling_tabswift.TabSwiftNetwork(architecture)
        for block in network.icl_predictor.tf_icl.blocks:
            torch.nn.init.xavier_uniform_(block.attn.out_proj.weight)
            torch.nn.init.xavier_uniform_(block.linear2.weight)
    path = tmp_path / "swift.ckpt"
    torch.save(
        {"config": asdict(architecture), "state_dict": network.state_dict()}, path
    )
    return path


@pytest.mark.parametrize("classes", [3, 12, 0])
def test_native_round_trip(local_weights, classes, tmp_path, block_model_sdks):
    block_model_sdks("tabarena", "autogluon", "TALENT")
    x, y, q = table(classes)
    factory = (
        tk.AutoModelForTabClassification
        if classes
        else tk.AutoModelForTabRegression
    )
    model = factory.from_name(
        "TabSwift", weights=local_weights, device="cpu", n_estimators=4
    )
    model.fit(x, y)
    head = model.backend_.head
    with head.prepare_support(x, y) as ctx:
        assert ctx.kind == "support"
        if classes:
            actual = ctx.predict(q)
            np.testing.assert_array_equal(actual.classes, model.classes_)
            np.testing.assert_allclose(actual.probabilities.sum(axis=1), 1, atol=1e-6)
            np.testing.assert_allclose(actual.probabilities, model.predict_proba(q))
        else:
            np.testing.assert_allclose(ctx.predict_point(q), model.predict(q))
            assert not tk.model_info("TabSwift")["estimator"]["distribution"]
    head.save_pretrained(tmp_path / "native")
    loaded = factory.from_pretrained(tmp_path / "native")
    inputs = torch.randn(1, 7, 3)
    targets = torch.tensor([[0.0, 1.0, 0.0]])
    with torch.no_grad():
        torch.testing.assert_close(loaded(inputs, targets), head(inputs, targets))


def test_mixed_tensor_path_preserves_support_vocabulary(local_weights, monkeypatch):
    x, y, q = table(3)
    model = tk.AutoModel.from_name(
        "TabSwift", weights=local_weights, device="cpu", num_estimators=2
    )
    expected = model.fit(x, y).predict_proba(q)
    support, query = map(tk.TabTensor.from_pandas, (x, q))
    pd.testing.assert_series_equal(support.series("c").rename("c"), x["c"])
    monkeypatch.setattr(
        tk.TabTensor, "to_pandas", lambda _: pytest.fail("unexpected frame")
    )
    np.testing.assert_array_equal(model.predict_proba(query), expected)
    model.fit(support, y)
    np.testing.assert_array_equal(model.predict_proba(query), expected)
    np.testing.assert_array_equal(model.predict_proba(q), expected)


def test_regression_split_and_retry(local_weights, monkeypatch):
    head = tk.AutoModelForTabRegression.from_native_checkpoint(
        "TabSwift", local_weights
    )
    rows = torch.randn(5, 7, 5)
    targets = torch.randn(5, 4)
    with torch.no_grad():
        expected = head(rows, targets)
        monkeypatch.setattr(modeling_tabswift, "_regression_batch_size", lambda _: 2)
        decoder = head.network.icl_predictor._decode
        tried = []

        def fail_second_batch(rows, targets, regression):
            tried.append(len(rows))
            if len(tried) == 2:
                raise torch.cuda.OutOfMemoryError("injected after first sub-batch")
            return decoder(rows, targets, regression)

        monkeypatch.setattr(head.network.icl_predictor, "_decode", fail_second_batch)
        actual = head(rows, targets)
        assert tried == [2, 2, 1, 1, 1]
        tried.clear()
        with pytest.raises(torch.cuda.OutOfMemoryError, match="injected"):
            head(rows[:3], targets[:3])
        assert tried == [2, 1]
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)


def test_fitted_pca_context_can_move_after_restore(local_weights):
    x, y, q = table(3)
    head = tk.AutoModelForTabClassification.from_native_checkpoint(
        "TabSwift", local_weights
    )
    with head.prepare_context(x, y, pca_dim=2) as context:
        assert context.cache_bytes > 0
        expected = context.predict(q).probabilities
        restored = pickle.loads(pickle.dumps(context))
        with restored:
            restored.move_with_owner("cpu")
            np.testing.assert_array_equal(restored.predict(q).probabilities, expected)
            values = torch.tensor(q.a.to_numpy(), requires_grad=True)
            frame = tk.TabTensor.from_pandas(q).with_numeric_columns({"a": values})
            scores = restored.predict_tensor(frame).scores
            np.testing.assert_allclose(scores.detach(), expected, atol=2e-5)
            grad, = torch.autograd.grad(scores[:, 0].sum(), values)
            assert grad.isfinite().all() and grad[1] == 0


def test_offline_hub_weights(local_weights, tmp_path):
    from inference_checks import check_offline_classifier
    from tabkit.models.tabswift import inference

    check_offline_classifier("TabSwift", local_weights, tmp_path / "hub", inference)


@pytest.mark.parametrize("classes", [3, 0])
def test_quantized_context_and_group_backend(local_weights, classes):
    x, y, query = table(classes)
    task = "classification" if classes else "regression"
    options = dict(task=task, weights=local_weights, num_estimators=3, device="cpu", cache_content="kv")
    ref = tk.AutoModel.from_name("TabSwift", **options).fit(x, y)
    compact = tk.AutoModel.from_name(
        "TabSwift", **options, attention_backend={"icl": "chunked_sdpa"},
        kv_cache_format={"icl": "fp8_per_head"}, attention_chunk_size=3,
    ).fit(x, y)
    attention = compact.backend_.head.network.icl_predictor.tf_icl.blocks[0].attn
    assert attention.attention_chunk_size == 3 and attention.backend == "chunked_sdpa"
    assert compact.cache_info().total_bytes < ref.cache_info().total_bytes
    assert {t.members for t in compact.cache_info().tensors} == {t.members for t in ref.cache_info().tensors}
    assert {i for t in compact.cache_info().tensors for i in t.members} == {0, 1, 2}
    predict = "predict_proba" if classes else "predict"
    np.testing.assert_allclose(getattr(compact, predict)(query), getattr(ref, predict)(query), atol=0.05)

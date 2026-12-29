"""Exercise standalone, streamed, indexed and ensembled context selection."""

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.base import clone

import tabkit as tk


def test_member_contexts_preserve_order_and_bind_recorded_rows(tiny_weights, tmp_path):
    x = pd.DataFrame(np.random.default_rng(7).normal(size=(34, 4)), index=np.arange(34)[::-1])
    y = np.arange(30) % 3
    ids = np.stack([np.arange(2, 20), np.arange(27, 9, -1)])
    model = tk.AutoModel.from_name(
        "Kumo-Small", task="classification", device="cpu", weights=tiny_weights,
        query_batch_size=3, member_batch_size=1,
    )
    model.check_capabilities("member_contexts", "support_embeddings", strict=True)
    model.fit(x[:30], y, member_contexts=ids, support_layer=-1)
    q = x[30:]
    expected = model.predict_proba(q)
    states = model.get_embeddings(data_source="train", return_members=True)
    assert states.shape == (2, 18, 64)
    with pytest.raises(ValueError, match="return_members"):
        model.get_embeddings(data_source="train")
    model.member_context_indices_[0][0] = -1
    np.testing.assert_array_equal(model.member_context_indices_, ids)
    attention, positions = model.get_attention_readout(q, average_over_estimators=False)
    np.testing.assert_array_equal(positions, np.unique(ids))
    for member, rows in zip(attention, ids, strict=True):
        assert not member[:, ~np.isin(positions, rows)].any()
        np.testing.assert_allclose(member.sum(-1), 1, atol=1e-6)
    model.save_fitted(tmp_path / "member.pt")
    restored = tk.AutoModel.load_fitted(tmp_path / "member.pt", trusted=True)
    np.testing.assert_array_equal(restored.member_context_indices_, ids)
    np.testing.assert_allclose(restored.get_embeddings(data_source="train", return_members=True), states)
    task = tk.TabTask(x[:30], y, q)
    np.testing.assert_allclose(model.predict_task(task, member_contexts=ids).probabilities, expected)
    model.fit(x[:30], y, member_contexts=ids)
    np.testing.assert_allclose(model.predict_proba(q), expected)
    with pytest.raises(ValueError, match="support_layer"):
        model.get_embeddings(data_source="train")
    model.fit(x[:30], y, member_contexts=[ids[0], ids[0]], support_layer=-1)
    members = model.get_embeddings(data_source="train", layer=0, return_members=True)
    np.testing.assert_allclose(model.get_embeddings(data_source="train"), members.mean(0))


def test_member_context_validation_and_sampling(tiny_classifier):
    x = np.random.default_rng(10).normal(size=(30, 3))
    y = np.arange(30) % 3
    model = tiny_classifier.set_params(num_estimators=2, max_context=12)
    model.fit(x, y)
    ids = np.stack(model.member_context_indices_)
    assert ids.shape == (2, 12)
    assert not np.array_equal(ids[0], ids[1])
    for invalid, reason in (
        ([ids[0]], "num_estimators"), ([ids[0], ids[1][1:]], "equally sized"),
        ([[0, 1, 2], [0, 1, 3]], "every fitted class"), ([[0, 1, 2], [0, 1, 30]], "in-bounds"),
    ):
        with pytest.raises(ValueError, match=reason):
            model.fit(x, y, member_contexts=invalid)
    np.testing.assert_array_equal(model.member_context_indices_, ids)
    uncached = clone(model).set_params(cache_context=False)
    assert not uncached.check_capabilities("member_contexts")["compatible"]
    with pytest.raises(ValueError, match="cached context"):
        uncached.fit(x, y, member_contexts=ids)


def test_frozen_selector_replays_original_positions(tiny_classifier):
    X = pd.DataFrame({"time": np.arange(30), "n": np.arange(30) ** 2}, index=np.arange(30)[::-1])
    y = np.array(["z", "a", "b"] * 10)
    policy = tk.StratifiedContext(12)
    fixed = policy.fit(X, y, seed=11)
    indices = fixed.select()
    fixed.select()[0] = -1
    model = tiny_classifier.set_params(context_selector=policy, seed=11).fit(X, y)
    np.testing.assert_array_equal(indices, model.context_indices_)
    replay = clone(model).set_params(context_selector=fixed).fit(X, y)
    np.testing.assert_array_equal(indices, replay.context_indices_)
    np.testing.assert_allclose(model.predict_proba(X[:4]), replay.predict_proba(X[:4]))


@pytest.mark.parametrize("policy", [tk.RandomContext(13), tk.StratifiedContext(13)])
@pytest.mark.parametrize("kind", ["numpy", "pandas", "torch", "tabtensor"])
def test_one_pass_sampling_preserves_alignment_and_is_chunk_independent(policy, kind):
    X = np.arange(302, dtype=np.float32).reshape(-1, 2)
    labels = np.array(["a"] * 100 + ["b"] * 50 + ["rare"])

    def chunks(width):
        for start in range(0, len(X), width):
            part = X[start:start + width]
            if kind == "pandas":
                part = pd.DataFrame(part, columns=["id", "v"], index=[1] * len(part))
            if kind in ("torch", "tabtensor"):
                part = torch.from_numpy(part)
                if kind == "tabtensor":
                    part = tk.TabTensor.from_tensor(part)
            yield part, labels[start:start + width]

    result = policy.sample_stream(chunks(9), seed=123)
    assert result.input_rows == len(X)
    assert len(result.indices) == 13 and np.all(np.diff(result.indices) > 0)
    np.testing.assert_array_equal(result.indices, policy.sample_stream(chunks(151), seed=123).indices)
    selected = result.X
    if kind == "tabtensor":
        assert isinstance(selected, tk.TabTensor)
        selected, _ = selected.dense()
    np.testing.assert_array_equal(selected, X[result.indices])
    np.testing.assert_array_equal(result.y, labels[result.indices])
    if isinstance(policy, tk.StratifiedContext):
        np.testing.assert_array_equal(np.unique(result.y, return_counts=True)[1], [8, 4, 1])


def test_stream_checks_schema_budget_and_short_streams():
    frame = pd.DataFrame({"n": [1, 2], "cat": pd.Categorical(["a", "b"])})
    stream = [(frame[:0], []), (frame, ["one", "two"])]
    result = tk.StratifiedContext(4).sample_stream(iter(stream))
    pd.testing.assert_frame_equal(result.X, frame)
    with pytest.raises(ValueError, match="all classes"):
        tk.StratifiedContext(1).sample_stream(stream)
    with pytest.raises(ValueError, match="empty stream"):
        tk.RandomContext(1).sample_stream([])
    with pytest.raises(ValueError, match="columns"):
        tk.RandomContext(1).sample_stream([*stream, (frame.iloc[:, ::-1], [1, 2])])


@pytest.mark.parametrize("tensor", [False, True])
def test_exact_retrieval_blocks_both_axes_and_preserves_ties(tensor, monkeypatch):
    rng = np.random.default_rng(9)
    X = rng.normal(size=(31, 4))
    X[::6] = 0
    X[:, 1] = 1
    q = np.concatenate((X[:1], rng.normal(size=(7, 4))))
    scale = X.std(0)
    scale[scale == 0] = 1
    distances = np.linalg.norm((X[None] - q[:, None]) / scale, axis=2)
    expected = np.sort(np.argsort(distances, axis=1, kind="stable")[:, :4], axis=1)
    original = torch.cdist

    def bounded(a, b, **kwargs):
        assert len(a) <= 3 and len(b) <= 5
        return original(a, b, **kwargs)

    monkeypatch.setattr(torch, "cdist", bounded)
    if tensor:
        X, q = torch.from_numpy(X), torch.from_numpy(q)
    policy = tk.NearestContext(4, batch_size=3, support_batch_size=5)
    fitted = policy.fit(X, np.arange(len(X)), task="regression")
    np.testing.assert_array_equal(fitted.select(q), expected)
    np.testing.assert_array_equal(fitted.select(q[:1]), [[0, 6, 12, 18]])
    with pytest.raises(ValueError, match="finite"):
        policy.fit(np.array([[0.0], [np.nan]]), [0, 1])


def test_external_index_built_once_and_reused(tiny_classifier):
    X = pd.DataFrame({"time": np.arange(18), "f": np.sin(np.arange(18))})
    y = np.array(["a", "c", "b"] * 6)
    q = X.iloc[[3, 1, 3], ::-1]
    built = []

    class Index:
        def __init__(self, features):
            built.append(len(features))

        def search(self, query, k):
            assert query.columns.equals(X.columns) and k == 4
            return [[0, 1, 4, 6] if i == 3 else [2, 5, 8, 11] for i in query.time]

    policy = tk.RetrievalContext(4, index_factory=Index)
    fitted = policy.fit(X, y)
    pred, ids = tiny_classifier.predict_with_context(q, selector=fitted, return_indices=True)
    replay = fitted.predict(tiny_classifier, q.iloc[:1])
    assert built == [len(X)]
    assert ids == fitted.select(q)
    np.testing.assert_allclose(replay.probabilities, pred.probabilities[:1], atol=1e-6)
    np.testing.assert_array_equal(pred.classes, ["a", "b", "c"])
    np.testing.assert_array_equal(pred.probabilities[1], [0, 1, 0])
    assert pred.probabilities[0, 1] == 0
    assert tiny_classifier.backend_ is None
    for invalid in [[1, 1, 2, 3], [0, 1, 2, -1], [0], [1, 2, 3, len(X)]]:
        fitted.index.search = lambda query, k, invalid=invalid: [invalid] * len(query)
        with pytest.raises(ValueError):
            fitted.select(q)


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_context_ensemble_replays_independent_fits(tiny_weights, tmp_path, task):
    rng = np.random.default_rng(15)
    x = rng.normal(size=(36, 3)).astype(np.float32)
    q = rng.normal(size=(5, 3)).astype(np.float32)
    cls = task == "classification"
    y = np.array(["cat", "dog"] * 17 + ["rare"] * 2) if cls else x[:, 1] * 2 + 10
    options = {
        "task": task, "weights": tiny_weights, "device": "cpu", "seed": 15, "num_estimators": 2,
        "feature_transform": "standardize", "target_transform": None if cls else "standard",
    }
    policy = tk.RandomContext(16, seed=33)
    model = tk.AutoModel.from_name("Kumo-Small", **options, context_selector=policy, num_contexts=3)
    assert model.recipe.execution["num_contexts"] == 3
    model.fit(x, y)
    info = model.inference_info()
    assert info["context_rows"] == (16, 16, 16)
    assert info["num_contexts"] == 3 and info["num_estimators"] == 2
    assert len(model.context_estimators_) == 3

    def predict(m):
        return m.predict_proba(q) if cls else m.predict(q)

    parts = []
    for i, positions in enumerate(model.context_indices_):
        control = tk.AutoModel.from_name(
            "Kumo-Small", **options, context_selector=tk.RandomContext(16, seed=33 + i)
        ).fit(x, y)
        np.testing.assert_array_equal(positions, control.context_indices_)
        part = predict(control)
        np.testing.assert_allclose(predict(model.context_estimators_[i]), part)
        parts.append(part)
    expected = np.mean(parts, axis=0)
    np.testing.assert_allclose(predict(model), expected)
    tensor = torch.tensor(q, requires_grad=True)
    output = model.predict_tensor(tensor)
    np.testing.assert_allclose(output.scores.detach(), expected, atol=1e-5)
    gradient, = torch.autograd.grad(output.scores[..., 0].sum(), tensor)
    assert gradient.isfinite().all()
    if cls:
        np.testing.assert_array_equal(model.predict(q), model.classes_[expected.argmax(1)])
    else:
        dist = model.predict_distribution(q, grid_size=7)
        np.testing.assert_allclose(dist.mean, expected, atol=1e-5)
        assert np.all(np.diff(dist.quantiles, axis=-1) >= 0)
        assert dist.distribution_kind == "mixture"
        laws = [part.predict_distribution(q, grid_size=7) for part in model.context_estimators_]
        np.testing.assert_allclose(
            tk.acquisition_scores(dist, best_f=10),
            np.mean([p.expected_improvement(10) for p in laws], axis=0),
        )
    model.save_fitted(tmp_path / "snapshot.pt")
    restored = tk.AutoModel.load_fitted(tmp_path / "snapshot.pt", trusted=True)
    np.testing.assert_allclose(predict(restored), expected)
    model.save_pretrained(tmp_path / "portable")
    reloaded = tk.AutoModel.from_pretrained(tmp_path / "portable", device="cpu").fit(x, y)
    np.testing.assert_allclose(predict(reloaded), expected, atol=1e-5)
    model.clear()
    assert model.backend_ is None


def test_ensemble_rejects_ambiguous_policies(tiny_classifier):
    with pytest.raises(ValueError, match="fit_stream requires"):
        tiny_classifier.fit_stream([])
    with pytest.raises(TypeError, match="predict_with_context"):
        clone(tiny_classifier).set_params(context_selector=tk.NearestContext(2))
    for options in [
        {"num_contexts": 0}, {"num_contexts": True}, {"num_contexts": 2},
        {"num_contexts": 2, "context_selector": tk.RecentContext(4)},
    ]:
        with pytest.raises(ValueError):
            clone(tiny_classifier).set_params(**options).fit(np.ones((6, 2)), [1, 2] * 3)


@pytest.mark.parametrize("tensor", [True, False])
@pytest.mark.parametrize("task", ["classification", "regression"])
def test_fit_stream_shares_one_pass_and_reports_original_positions(tiny_weights, task, tensor, monkeypatch):
    x = pd.DataFrame(np.random.default_rng(5).normal(size=(150, 4)), columns=list("abcd"))
    cls = task == "classification"
    y = np.array(["a"] * 100 + ["b"] * 49 + ["z"]) if cls else x.a.to_numpy()
    policy = tk.StratifiedContext if cls else tk.RandomContext
    model = tk.AutoModel.from_name(
        "Kumo-Small", task=task, weights=tiny_weights, device="cpu",
        context_selector=policy(25), num_contexts=2, num_estimators=1, seed=11,
    )
    def chunks():
        for i in range(0, len(x), 17):
            part = x.iloc[i:i+17]
            yield (tk.TabTensor.from_pandas(part) if tensor else part), y[i:i+17]

    with monkeypatch.context() as patch:
        patch.setattr(tk.TabTensor, "to_pandas", lambda *_: pytest.fail("decoded stream"))
        assert model.fit_stream(chunks()) is model
    info = model.inference_info()
    assert info["streamed"] and info["input_rows"] == 150 and info["context_rows"] == (25, 25)
    predictions = []
    for seed, positions in enumerate(model.context_indices_, 11):
        sample = policy(25, seed=seed).sample_stream([(x, y)])
        np.testing.assert_array_equal(positions, sample.indices)
        control = clone(model).set_params(num_contexts=1, context_selector=tk.IndexContext(positions))
        control.fit(x, y)
        predictions.append(control.predict_proba(x[:3]) if cls else control.predict(x[:3]))
    result = model.predict_proba(x[:3]) if cls else model.predict(x[:3])
    np.testing.assert_allclose(result, np.mean(predictions, axis=0))


def test_stream_draws_one_seed_for_all_contexts(tiny_classifier):
    x = np.arange(90).reshape(30, 3)
    y = np.arange(30) % 2
    rng = np.random.RandomState(7)
    expected = np.random.RandomState(7)
    policy = tk.StratifiedContext(12)
    model = tiny_classifier.set_params(random_state=rng, context_selector=policy, num_contexts=2)
    for _ in range(2):
        seed = expected.randint(np.iinfo(np.int32).max)
        model.fit_stream([(x, y)])
        for offset, (part, rows) in enumerate(zip(model.context_estimators_, model.context_indices_)):
            assert part.inference_info()["seed"] == seed
            np.testing.assert_array_equal(rows, policy.sample_stream([(x, y)], seed=seed + offset).indices)


def test_random_stream_keeps_unsampled_class(tiny_classifier):
    x = np.arange(300).reshape(100, 3)
    y = np.arange(100) % 2
    y[-1] = 2
    model = tiny_classifier.set_params(context_selector=tk.RandomContext(12, seed=2))
    model.fit_stream([(x, y)])
    assert 99 not in model.context_indices_
    np.testing.assert_array_equal(model.classes_, [0, 1, 2])
    np.testing.assert_array_equal(model.predict_proba(x[:2])[:, 2], 0)


def test_custom_selector_ensemble_seeds_and_context_views(tiny_classifier):
    def shifted(X, y, *, task, seed):
        return np.arange(seed, seed + 10)

    x = np.random.default_rng(5).normal(size=(32, 4))
    labels = np.arange(32) % 2
    model = tiny_classifier.set_params(context_selector=shifted, num_contexts=2, seed=7)
    model.fit(x, labels)
    a, b = model.context_estimators_
    np.testing.assert_array_equal(a.context_indices_, np.arange(7, 17))
    np.testing.assert_array_equal(b.context_indices_, np.arange(8, 18))
    np.testing.assert_allclose(a.predict_proba(a.prepare_query(x[:3])), a.predict_proba(x[:3]))
    expected = model.predict_proba(x[:3])
    with model.prepare_context(x, labels) as context:
        np.testing.assert_allclose(context.predict(x[:3]).probabilities, expected)
    view = model.with_output_transform(None)
    model.clear()
    np.testing.assert_allclose(view.predict_proba(x[:3]), expected)


def test_member_context_budget_and_class_coverage():
    from tabkit.preprocessing import member_context_indices

    assert member_context_indices(200_000, 3) is None
    labels = np.zeros(210_000, dtype=int)
    labels[-1] = 1
    positions = member_context_indices(len(labels), 3, labels=labels, seed=13)
    for selected in positions:
        assert len(selected) == 200_000 and np.all(np.diff(selected) > 0)
        assert selected[-1] == len(labels) - 1
    assert not np.array_equal(positions[0], positions[1])
    np.testing.assert_array_equal(
        positions[0], member_context_indices(len(labels), 1, labels=labels, seed=13)[0]
    )
    with pytest.raises(ValueError, match="observed classes"):
        member_context_indices(5, 2, max_context=2, labels=np.arange(5))


def test_balanced_permutation_preserves_draw_order_and_repairs_only_missing_classes():
    from tabkit.preprocessing import member_context_indices

    options = dict(max_context=7, seed=4, strategy="balanced_permutation")
    generator = torch.Generator().manual_seed(4)
    expected = torch.cat([torch.randperm(11, generator=generator) for _ in range(3)])[:28].view(4, 7)
    assert member_context_indices(7, 4, **options) is None
    draws = np.stack(member_context_indices(11, 4, **options))
    np.testing.assert_array_equal(draws, expected.numpy())
    np.testing.assert_array_equal(member_context_indices(11, 2, **options), draws[:2])
    labels = np.zeros(11, dtype=int)
    labels[-1] = 1
    covered = np.stack(member_context_indices(11, 4, labels=labels, **options))
    assert np.all((covered == 10).any(1))
    np.testing.assert_array_equal((covered != draws).sum(1), ~(draws == 10).any(1))


def test_context_sampling_changes_only_member_rows(tiny_classifier):
    x = np.random.default_rng(4).normal(size=(29, 4))
    y = np.arange(len(x)) % 2
    y[-1] = 2
    model = tiny_classifier.set_params(num_estimators=3, max_context=17)
    base = model.recipe
    assert base.processing["context_sampling"] == "independent"
    balanced = base.with_members(context_sampling="balanced_permutation")
    assert balanced.processing["features"] == base.processing["features"]
    trial = balanced.build()
    expected = trial.fit(x, y).predict_proba(x[:3])
    assert not np.allclose(model.fit(x, y).predict_proba(x[:3]), expected)
    other = clone(trial).set_params(member_batch_size=1, cache_context=False)
    np.testing.assert_allclose(other.fit(x, y).predict_proba(x[:3]), expected, atol=1e-6)
    with pytest.raises(ValueError, match="context_sampling"):
        base.with_members(context_sampling="unknown")
    with pytest.raises(ValueError, match="no editable context_sampling"):
        tk.AutoModel.from_name("TabICLv2").recipe.with_members(context_sampling="independent")

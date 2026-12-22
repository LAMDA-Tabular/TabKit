"""TabDPT checkpoints, fitted support and retrieval across all three generations."""

import json
import os
import pickle
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import numpy as np
import pandas as pd
import pytest
import torch
from safetensors.torch import save_file
from tiny_models import task_factory

import tabkit as tk
from tabkit.models._tabdpt_shared.table import fit_categories, frame_matrix
from tabkit.models.tabdpt.configuration_tabdpt import NETWORK_DEFAULTS
from tabkit.models.tabdpt_v1_3.processing_tabdpt_v1_3 import distribution_statistics
from tabkit.models._tabdpt_shared.utils import FAISS
from tabkit.models.tabdpt.ensemble import estimator as tabdpt_estimator
from tabkit.models.tabdpt_turbo.configuration_tabdpt_turbo import NETWORK_DEFAULTS as TURBO
from tabkit.models.tabdpt_v1_3.configuration_tabdpt_v1_3 import NETWORK_DEFAULTS as V13


LEVELS = (0.1, 0.5, 0.9)
RELEASES = ("TabDPT", "TabDPT-Turbo", "TabDPT-1.3")


@pytest.fixture
def checkpoint(tmp_path):
    from tabkit.models.tabdpt.network import TabDPTModel

    model = NETWORK_DEFAULTS["model"]
    network = TabDPTModel(
        dropout=0.0,
        n_out=model["max_num_classes"],
        nhead=model["nhead"],
        nhid=model["emsize"] * model["nhid_factor"],
        ninp=model["emsize"],
        nlayers=model["nlayers"],
        num_features=model["max_num_features"],
        use_flash=False,
        clip_sigma=4.0,
    )
    state = {key: value.detach().contiguous() for key, value in network.state_dict().items()}
    path = tmp_path / "tabdpt1_1.safetensors"
    save_file(state, str(path), metadata={"cfg": json.dumps(NETWORK_DEFAULTS)})
    return path


@pytest.fixture
def table():
    rng = np.random.default_rng(481)
    frame = pd.DataFrame(rng.normal(size=(48, 5)), columns=list("abcde"))
    frame["group"] = ["north", "south", "east", "west"] * 12
    query = frame.iloc[:6].copy()
    query.loc[query.index[0], "group"] = "unseen"
    query = query[frame.columns[::-1]]
    signal = frame["a"] + frame["b"] / 3
    labels = np.asarray(["low", "mid", "high"])[np.digitize(signal, [-0.4, 0.4])]
    return frame, labels, query, signal


def native_head(name, factory, **options):
    directory = os.environ.get("TABDPT_WEIGHTS_DIR")
    if directory:
        return factory.from_native_checkpoint(name, directory, **options)
    return factory.from_name(name, interface="native", **options).eval()


@pytest.mark.parametrize("name", RELEASES)
@pytest.mark.parametrize("task", ["classification", "regression"])
def test_forward_batch_with_narrow_tables(name, task):
    factory = task_factory(task)
    head = native_head(name, factory)
    rng = np.random.default_rng(481)
    episodes = [
        tk.TabTask(
            rng.normal(size=(16, 5)),
            np.arange(16) % 3 if task == "classification" else rng.normal(size=16),
            rng.normal(size=(3, 5)),
        )
        for _ in range(2)
    ]
    with torch.inference_mode():
        batch = tk.TabBatch.from_tasks(episodes, task=task)
        x = torch.stack([e.x for e in batch.episodes])
        y = torch.stack([e.y_context for e in batch.episodes])
        outputs = head.forward_batch(batch)
        torch.testing.assert_close(torch.stack(outputs), head(x, y))
        for episode, output in zip(episodes, outputs, strict=True):
            assert output.shape[0] == 3
            assert torch.isfinite(output).all()
            (single,) = head.forward_batch(tk.TabBatch.from_tasks([episode], task=task))
            torch.testing.assert_close(output, single, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_v13_flash_regression_distribution(table):
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("Requires Ampere or newer for FlashAttention")
    head = native_head(
        "TabDPT-1.3", tk.AutoModelForTabRegression, device="cuda", num_estimators=1,
    )
    frame, _, query, signal = table
    autocast = []
    hook = head.network.register_forward_pre_hook(
        lambda *_: autocast.append(torch.is_autocast_enabled("cuda"))
    )
    try:
        with head.prepare_support(frame, signal, use_flash=True) as support:
            point = support.predict_point(query)
            result = support.predict(query, levels=LEVELS)
    finally:
        hook.remove()
    assert autocast and all(autocast)
    assert result.mean.shape == (len(query),)
    assert result.quantiles.shape == (len(query), len(LEVELS))
    assert result.mean.dtype == result.quantiles.dtype == np.float32
    assert np.isfinite(result.quantiles).all()
    assert (np.diff(result.quantiles, axis=-1) >= 0).all()
    np.testing.assert_allclose(result.mean, point, atol=1e-5, rtol=1e-5)


def test_v13_distribution_under_outer_autocast():
    full = {"logits": torch.tensor([[0.3, 1.2]]), "borders": torch.tensor([0., 1., 2.])}
    expected = distribution_statistics(full, LEVELS)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual = distribution_statistics(full, LEVELS)
    np.testing.assert_array_equal(actual.mean, expected.mean)
    np.testing.assert_array_equal(actual.quantiles, expected.quantiles)


def test_v13_regression_distribution_for_constant_targets(table):
    frame, _, query, _ = table
    head = native_head("TabDPT-1.3", tk.AutoModelForTabRegression, num_estimators=1)
    targets = np.full(len(frame), 1_000_000.0)
    with head.prepare_support(frame, targets) as support:
        result = support.predict(query, levels=LEVELS)
        np.testing.assert_array_equal(result.mean, support.predict_point(query))
    np.testing.assert_array_equal(result.quantiles, np.full((len(query), len(LEVELS)), targets[0]))


@pytest.mark.parametrize("name", RELEASES)
def test_regression_with_one_support_row(name):
    head = native_head(name, tk.AutoModelForTabRegression, num_estimators=1)
    rows = np.random.default_rng(481).normal(size=(4, 5))
    with head.prepare_support(rows[:1], [1.5]) as support:
        np.testing.assert_allclose(support.predict_point(rows[1:]), [1.5] * 3, atol=1e-5, rtol=0)
        if name == "TabDPT-1.3":
            result = support.predict(rows[1:], levels=LEVELS)
            assert np.isfinite(result.mean).all()
            assert np.isfinite(result.quantiles).all()


@pytest.mark.parametrize("name", RELEASES)
def test_legacy_fitted_tabdpt_recipe_retains_category_encoding(name, table):
    head = native_head(name, tk.AutoModelForTabClassification, num_estimators=1)
    frame, labels, query, _ = table
    frame = frame.astype({"group": "category"})
    query = query.loc[:, frame.columns]
    legacy = head.table_backend()
    legacy.categories_ = fit_categories(frame)
    original_matrix = frame_matrix(frame, legacy.categories_, missing_category_code=np.nan)
    encoded_labels = np.unique(labels, return_inverse=True)[1]
    legacy.estimator.fit(X=original_matrix, y=encoded_labels)
    expected = legacy.predict_proba(query)
    if name != "TabDPT":
        legacy.flash_enabled = True
        del legacy.estimator.flash_enabled
        vars(legacy.estimator)["use_flash"] = False

    restored = pickle.loads(pickle.dumps(legacy))
    category = query.columns.get_loc("group")
    assert np.isnan(restored.encode(query)[0, category])
    np.testing.assert_array_equal(restored.predict_proba(query), expected)
    if name != "TabDPT":
        assert restored.estimator.flash_enabled

    restored.fit(frame, labels=encoded_labels)
    assert restored.encode(query)[0, category] == -1


@pytest.mark.parametrize("name", RELEASES)
def test_concurrent_tabdpt_predictions_keep_queries_separate(name, table, monkeypatch):
    head = native_head(name, tk.AutoModelForTabClassification, num_estimators=1)
    frame, labels, query, _ = table
    frame = frame.astype({"group": "category"})
    options = {"context_size": 16, "inf_batch_size": 16}
    if name != "TabDPT":
        options["context_reduction"] = "retrieval"
    recipe = head.table_backend(**options).fit(frame, np.unique(labels, return_inverse=True)[1])
    queries = (query.iloc[:2].loc[:, frame.columns], query.iloc[2:].loc[:, frame.columns])
    expected = tuple(recipe.predict_proba(rows) for rows in queries)

    method = "_preprocess" if name == "TabDPT-1.3" else "_prepare_prediction"
    prepare = getattr(recipe.estimator, method)
    barrier = Barrier(2, timeout=30)

    def prepare_concurrently(*args, **kwargs):
        result = prepare(*args, **kwargs)
        barrier.wait()
        return result

    monkeypatch.setattr(recipe.estimator, method, prepare_concurrently)
    with ThreadPoolExecutor(max_workers=2) as executor:
        actual = tuple(executor.map(recipe.predict_proba, queries))
    for values, reference in zip(actual, expected, strict=True):
        np.testing.assert_allclose(values, reference, rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("count", [1, 3])
def test_tabdpt_reducer_preserves_the_native_retrieval_plan(checkpoint, table, monkeypatch, count):
    from tabkit import postprocessing

    monkeypatch.setattr(postprocessing, "_MEMBER_REDUCERS", {})
    tk.register_member_reducer("last", lambda values: values[-1])
    x, y, query, signal = table
    for task, target in (("classification", y), ("regression", signal)):
        policy = {"average_logits": False, "member_reducer": "last"}
        model = tk.AutoModel.from_name(
            "TabDPT", task=task, device="cpu", weights=checkpoint,
            num_estimators=count, postprocessing=policy,
        ).fit(x, target)
        scores = model.predict_members(query)
        assert scores.values.shape[:2] == (count, len(query))
        assert scores.kind == ("probabilities" if task == "classification" else "mean")
        result = model.predict_proba(query) if task == "classification" else model.predict(query)
        np.testing.assert_allclose(result, scores.values[-1], atol=1e-6)


@pytest.mark.parametrize("num_classes", [3, 12, None])
def test_checkpoint_roundtrip(checkpoint, tmp_path, table, num_classes, block_model_sdks):
    block_model_sdks("tabdpt", "faiss")
    frame, labels, query, signal = table
    factory = tk.AutoModelForTabClassification if num_classes else tk.AutoModelForTabRegression
    if num_classes == 12:
        labels = np.arange(len(frame)) % num_classes
    targets = labels if num_classes else signal
    model = factory.from_name("TabDPT", model_path=checkpoint, n_estimators=2, device="cpu").fit(frame, targets)
    head = factory.from_native_checkpoint("TabDPT", checkpoint, num_estimators=2)
    head.save_pretrained(tmp_path / "saved")
    reloaded = factory.from_pretrained(tmp_path / "saved")
    assert reloaded.config.model_type == "tabdpt"
    torch.testing.assert_close(reloaded.state_dict(), head.state_dict(), rtol=0, atol=0)
    with reloaded.prepare_support(frame, targets) as support:
        if num_classes:
            expected = model.predict_proba(query)
            actual = support.predict(query)
            assert expected.shape == (len(query), num_classes)
            np.testing.assert_allclose(expected.sum(axis=1), 1, atol=2e-3)
            np.testing.assert_array_equal(actual.classes, model.classes_)
            np.testing.assert_allclose(actual.probabilities, expected, rtol=1e-5, atol=1e-6)
            np.testing.assert_array_equal(model.predict(query), model.classes_[expected.argmax(1)])
        else:
            expected = model.predict(query)
            assert expected.shape == (len(query),) and np.isfinite(expected).all()
            np.testing.assert_allclose(support.predict_point(query), expected, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("task", ["classification", "regression"])
@pytest.mark.parametrize("context_size", [None, 16])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_query_batches_use_fitted_categories(checkpoint, table, task, context_size, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    frame, labels, query, signal = table
    frame = frame.assign(constant=1.0)
    frame.iloc[1] = frame.iloc[2]
    query = query.assign(constant=1.0)
    query.iloc[0, query.columns.get_loc("c")] = np.nan
    factory = task_factory(task)
    model = factory.from_name(
        "TabDPT", model_path=checkpoint, device=device,
        n_estimators=2, context_size=context_size, use_flash=False, cuda_autocast=False,
    )
    targets = labels if task == "classification" else signal
    model.fit(frame, targets)
    predict = model.predict_proba if task == "classification" else model.predict
    full = predict(query)
    chunks = np.concatenate([predict(query.iloc[i:i + 2]) for i in range(0, len(query), 2)])
    np.testing.assert_allclose(chunks, full, atol=1e-6, rtol=1e-5)
    head = factory.from_native_checkpoint(
        "TabDPT", checkpoint, device=device, num_estimators=2, context_size=context_size,
    )
    with head.prepare_support(frame, targets) as support:
        _check_support_replay(support, query, full, device, classification=task == "classification")


def _check_support_replay(support, query, expected, device, *, classification):
    assert support.kind == "support"

    def predict(context, rows):
        return context.predict(rows).probabilities if classification else context.predict_point(rows)

    np.testing.assert_allclose(predict(support, query), expected, rtol=1e-5, atol=1e-6)
    partitioned = np.concatenate(
        [predict(support, query.iloc[:2]), predict(support, query.iloc[2:])]
    )
    np.testing.assert_allclose(partitioned, expected, rtol=1e-5, atol=1e-6)
    if device == "cuda":
        support.move_with_owner("cpu")
        support.move_with_owner(device)
        np.testing.assert_allclose(predict(support, query), expected, rtol=1e-5, atol=1e-6)
    else:
        with pickle.loads(pickle.dumps(support)) as restored:
            np.testing.assert_allclose(predict(restored, query), expected, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize(
    ("metric", "expected"),
    [("l2", [[0, 1], [3, 0]]), ("ip", [[1, 0], [3, 1]])],
)
def test_retrieval_ties_match_flat_index(metric, expected, block_model_sdks):
    block_model_sdks("faiss")
    support = np.array(
        [[0, 0, 1], [0, 0, 1], [0, 0, 1], [1, 0, 1], [-1, 0, 1], [0, 2, 1]],
        dtype=np.float32,
    )
    query = support[[0, 3]]
    np.testing.assert_array_equal(FAISS(support, metric).get_knn_indices(query, 2), expected)


def test_l2_retrieval_prefers_exact_match():
    support = np.array([[1.0], [1.0001]], dtype=np.float32)
    np.testing.assert_array_equal(FAISS(support).get_knn_indices(support[1:], 1), [[1]])


@pytest.mark.parametrize("task", ["classification", "regression"])
@pytest.mark.parametrize("cached_chunks", [1, 3])
def test_ensemble_reuses_neighbors_only_within_a_prediction(
    checkpoint, table, task, cached_chunks, monkeypatch,
):
    frame, labels, query, signal = table
    factory = task_factory(task)
    model = factory.from_name(
        "TabDPT", model_path=checkpoint, device="cpu", n_estimators=3,
        context_size=16, inf_batch_size=2,
    ).fit(frame, labels if task == "classification" else signal)
    predict = model.predict_proba if task == "classification" else model.predict
    estimator = model.backend_.context._state.model.backend_.estimator
    lookup = estimator._get_faiss_knn_indices
    calls = []

    def counted(*args, **kwargs):
        calls.append(1)
        return lookup(*args, **kwargs)

    monkeypatch.setattr(estimator, "_get_faiss_knn_indices", counted)
    monkeypatch.setattr(tabdpt_estimator, "_MAX_NEIGHBOR_CACHE_BYTES", 0)
    queries = (query, query.iloc[::-1])
    expected = [predict(rows) for rows in queries]
    assert len(calls) == 18

    bytes_per_chunk = 2 * 16 * np.dtype(np.int64).itemsize
    monkeypatch.setattr(tabdpt_estimator, "_MAX_NEIGHBOR_CACHE_BYTES", cached_chunks * bytes_per_chunk)
    for rows, reference in zip(queries, expected, strict=True):
        calls.clear()
        np.testing.assert_array_equal(predict(rows), reference)
        assert len(calls) == cached_chunks + 3 * (3 - cached_chunks)


@pytest.mark.parametrize("name", ["TabDPT-Turbo", "TabDPT-1.3"])
@pytest.mark.parametrize("classes", [3, 12, None])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_checkpoint_and_fitted_support(name, classes, device, tmp_path, block_model_sdks):
    defaults = TURBO if name == "TabDPT-Turbo" else V13
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    block_model_sdks("tabdpt", "faiss")
    rng = np.random.default_rng(481)
    frame = pd.DataFrame(rng.normal(size=(48, 5)), columns=list("abcde"))
    frame["group"] = np.resize(["north", "east", "south", "west"], len(frame))
    frame["constant"] = 1.0
    frame.iloc[1] = frame.iloc[2]
    query = frame.iloc[:7].loc[:, frame.columns[::-1]].copy()
    query.loc[query.index[0], "group"] = "unknown"
    query.loc[query.index[0], "a"] = np.nan
    factory = tk.AutoModelForTabClassification if classes else tk.AutoModelForTabRegression
    targets = np.arange(len(frame)) % classes if classes else (frame.a + frame.b / 3).to_numpy()
    network = factory.from_name(name, interface="native").network
    checkpoint = tmp_path / "release.safetensors"
    save_file(network.state_dict(), checkpoint, metadata={"cfg": json.dumps(defaults)})
    model = factory.from_name(
        name,
        model_path=checkpoint,
        device=device,
        n_estimators=2,
        # The bare task head below uses the FP32 release path.
        use_flash=False,
        cuda_autocast=False,
        context_size=24,
    ).fit(frame, targets)
    expected = model.predict_proba(query) if classes else model.predict(query)
    assert expected.shape == ((len(query), classes) if classes else (len(query),))
    assert np.isfinite(expected).all()
    if classes:
        np.testing.assert_array_equal(model.classes_, np.arange(classes))
        np.testing.assert_allclose(expected.sum(axis=-1), 1, atol=1e-6)

    head = factory.from_native_checkpoint(
        name,
        checkpoint,
        device=device,
        num_estimators=2,
        context_size=24,
    )
    saved = tmp_path / "saved"
    head.save_pretrained(saved)
    reloaded = factory.from_pretrained(saved, device=device)
    with reloaded.prepare_support(frame, targets) as support:
        _check_support_replay(support, query, expected, device, classification=classes is not None)
    if not classes and name == "TabDPT-1.3":
        distribution = model.predict_distribution(query, levels=(0.1, 0.5, 0.9))
        assert distribution.quantiles.shape == (len(query), 3)
        assert np.isfinite(distribution.mean).all()
        assert (np.diff(distribution.quantiles, axis=-1) >= 0).all()


@pytest.mark.parametrize("name", RELEASES)
def test_training_statistics_exclude_other_queries(name):
    model = tk.AutoModelForTabClassification.from_name(name, interface="native").train()
    x = torch.randn(1, 20, 5)
    y = torch.arange(16).remainder(3)[None]
    first = model.forward_tables(x, y)
    x[:, -1] = 1e6
    second = model.forward_tables(x, y)
    torch.testing.assert_close(first[:, :-1], second[:, :-1])

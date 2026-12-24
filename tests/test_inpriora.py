import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from safetensors.torch import save_file
from tiny_models import small_inpriora_architecture

import tabkit as tk


def test_direct_cache_import_exposes_all_tensors_without_processing():
    # A previous fit in the test process may already have imported the task head.
    import subprocess
    import sys
    from textwrap import dedent

    code = dedent("""
        import torch
        from tabkit.models.inpriora.layers.cache import ContextCache, LayerInputCache, StackCache
        from tabkit import MemberBatchCache

        t = torch.ones(2, 3)
        stack = StackCache(t, t)
        inputs = LayerInputCache()
        inputs.store(0, t)
        cache = MemberBatchCache(stream_from_cpu=True)
        cache.append(ContextCache(stack, stack, t, 3, 2, "kv", icl=inputs))
        assert cache.transfer_bytes == 6 * t.nbytes
    """)
    subprocess.run([sys.executable, "-c", code], check=True)


def _predictions(result):
    if isinstance(result, tk.ClassificationPrediction):
        return result.probabilities
    return np.column_stack((result.mean, result.quantiles))


def test_auto_batch_sizes_follow_table_shape_with_all_members_retained():
    with torch.device("meta"):
        head = tk.InprioraForTabClassification(
            tk.InprioraConfig(task="classification", num_estimators=8)
        )
    sizing = tk.inference_preset("Inpriora").serving_batch_sizing
    device = torch.device("cuda")
    budget = 47 * 2**30
    narrow = sizing(head, (3828, 32), 2, device)
    assert narrow.members(8, budget) == 8
    for rows in (3349, 3828):
        wide = sizing(head, (rows, 1024), 2, device)
        assert wide.members(8, budget) == 2
        assert wide.queries(2, budget) < narrow.queries(2, budget)
    assert head.config.num_estimators == 8


@pytest.fixture
def weights(tmp_path):
    # Use reproducible test checkpoints when comparing cached and uncached rounding.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(0)
        for task, kind in (
            ("classification", "classifier"),
            ("regression", "regressor"),
        ):
            architecture = small_inpriora_architecture()
            if task == "regression":
                architecture["regression_buckets"] = 16
            cfg = tk.InprioraConfig(architecture=architecture, task=task)
            model = tk.InprioraBackbone(cfg)
            directory = tmp_path / kind
            directory.mkdir()
            (directory / "config.json").write_text(json.dumps(cfg.architecture))
            save_file(model.network.state_dict(), str(directory / "model.safetensors"))
    return tmp_path


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_cached_tensor_query(weights, task):
    from inference_checks import check_tensor_query

    check_tensor_query("Inpriora", task, weights=weights)


def test_typed_support_keeps_inpriora_missing_and_unseen_codes(weights, monkeypatch):
    table = pd.DataFrame({
        "x": np.arange(27, dtype=float),
        "cat": pd.Categorical(["a", None, "b"] * 8 + ["b", "new", None]),
    })
    table.loc[::7, "x"] = np.nan
    x, q, y = table[:24], table[24:], np.arange(24) % 3
    model = tk.AutoModelForTabClassification.from_name(
        "Inpriora", weights=weights, device="cpu", num_estimators=2
    )
    expected = model.fit(x, y).predict_proba(q)
    monkeypatch.setattr(tk.TabTensor, "host_array", lambda *_: pytest.fail("decoded raw labels"))
    model.fit(tk.TabTensor.from_pandas(x), y)
    np.testing.assert_allclose(model.predict_proba(tk.TabTensor.from_pandas(q)), expected, atol=1e-5)
    np.testing.assert_allclose(model.predict_proba(q), expected, atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA query")
@pytest.mark.parametrize("task", ["classification", "regression"])
def test_cuda_queries_keep_fitted_views_on_device_across_batches(weights, task):
    x = torch.randn(32, 4, generator=torch.Generator().manual_seed(23))
    model = tk.AutoModel.from_name(
        "Inpriora", task=task, weights=weights, device="cuda", cache_device="cpu_members",
        num_estimators=2, member_batch_size=1, query_batch_size=2,
    ).fit(x, torch.arange(len(x)) % 3)
    predict = model.predict_proba if task == "classification" else model.predict
    expected = predict(x[:5])
    with tk.record_inference() as trace:
        actual = predict(x[:5].cuda())
    np.testing.assert_allclose(actual, expected, atol=1e-3, rtol=1e-3)
    assert not any(route.endswith(("->numpy", "->cpu", "->pandas")) for route in trace.table_conversions)


def test_table_estimator_routes_ensemble_options_to_the_head(weights):
    x = pd.DataFrame({"x": np.arange(16.0), "c": ["a", "b"] * 8})
    y = ["left", "right"] * 8
    predictions = []
    for options in (
        dict(num_estimators=2, seed=17, member_batch_size=1),
        dict(n_estimators=2, random_seed=17, batch_size=1),
    ):
        model = tk.AutoModelForTabClassification.from_name(
            "Inpriora", weights=weights, device="cpu", cache_device="device", **options
        ).fit(x, y)
        info = model.inference_info()
        assert (info["num_estimators"], info["seed"], info["member_batch_size"]) == (2, 17, 1)
        assert (info["device"], info["context_kind"], info["cache_device"]) == ("cpu", "repr", "device")
        predictions.append(model.predict_proba(x.iloc[:3]))
    np.testing.assert_array_equal(*predictions)
    with pytest.raises(ValueError, match="only one of .*seed"):
        tk.AutoModel.from_name("Inpriora", seed=1, random_seed=2, weights="missing").fit(x, y)


def test_observed_power_retains_missing_columns_and_matches_columnwise_scaling(monkeypatch):
    from scipy.stats import yeojohnson
    from sklearn.preprocessing import StandardScaler
    from tabkit.models.inpriora.features.pipeline import FeaturePipeline, UniqueFeatureFilter
    from tabkit.preprocessing.sklearn import BatchedYeoJohnson

    rng = np.random.default_rng(6)
    x = np.asfortranarray(rng.normal(size=(60, 6)))
    x[::5, 1] = np.nan
    x[:, 2] = 1
    x[::2, 2] = np.nan
    x[:, 3] = np.nan
    x[:, 4] = 3
    x[:, 5] = np.arange(len(x)) % 13 == 0
    np.testing.assert_array_equal(
        UniqueFeatureFilter().fit(x).features_to_keep_, [True, True, True, True, False, True]
    )
    monkeypatch.setattr(BatchedYeoJohnson, "_block_cells", 120)
    view = FeaturePipeline("power", yeojohnson_device="cpu").fit(x)
    np.testing.assert_array_equal(view._torch_power_mask, [True, True, False, False, False, True])
    expected = view.standard_scaler_.transform(x)
    for i in np.flatnonzero(view._torch_power_mask):
        observed = np.isfinite(expected[:, i])
        column = yeojohnson(expected[observed, i], view._torch_lambdas[i])
        expected[observed, i] = StandardScaler().fit_transform(column[:, None]).ravel()
    expected = view.outlier_remover_.transform(expected)
    np.testing.assert_allclose(view.X_transformed_, expected, atol=1e-12)
    np.testing.assert_allclose(view.transform(x), expected, atol=1e-12)


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_processing_and_cache_policies(task, weights):
    x = pd.DataFrame({"n": [1.0, 2.0, 3.0, np.inf] * 4, "c": ["p", "q", None, "q"] * 4})
    q = pd.DataFrame({"c": ["new", None, "p"], "n": [0.0, -np.inf, 4.0]})
    y = np.arange(len(x)) % 3
    head, plan = tk.load_inference_head(
        "Inpriora",
        task=task,
        shape=x.shape,
        weights_dir=weights,
        member_batch_size=2,
        cache_traversal="member_first",
        preprocessing={
            "input_encoding": "ordinal",
            "transforms": ["robust", "identity"],
        },
        postprocessing={"temperature": 1.2, "trim_fraction": 0.125},
    )
    assert plan.member_batch_size == 2

    with head.prepare_support(x, y) as ctx:
        ref = _predictions(ctx.predict(q))
        if task == "regression":
            np.testing.assert_allclose(ctx.predict_point(q), ref[:, 0], atol=1e-5)
        assert ctx.kind == "support"
    for mode in ("kv", "repr"):
        with head.prepare_context(x, y, cache_mode=mode, stream_from_cpu=True) as ctx:
            assert ctx.kind == mode and ctx.cache_bytes > 0
            if mode == "kv":
                kv_bytes = ctx.cache_bytes
            else:
                assert ctx.cache_bytes < kv_bytes
                layers = {t.layer for t in ctx.cache_info().tensors if t.component == "row_representation"}
                assert layers == set(range(len(head.network.icl_stage.stack.layers)))
            ctx.offload()
            handle = pickle.loads(pickle.dumps(ctx))
            assert handle.cache_info().status == "offloaded"
            result = np.concatenate(
                [_predictions(handle.predict(part)) for part in (q.iloc[:1], q.iloc[1:])]
            )
            np.testing.assert_allclose(result, ref, atol=1e-5, rtol=1e-5)
            np.testing.assert_allclose(_predictions(handle.predict(q, query_batch_size=1)), ref, atol=1e-5, rtol=1e-5)
            assert not len(_predictions(handle.predict(q.iloc[:0])))
            handle.close()
    if task == "regression":
        with head.prepare_context(x, np.full(len(x), -2.0)) as ctx:
            assert ctx.cache_bytes == 0
            assert (ctx.predict(q).quantiles == -2.0).all()


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_cached_query_batches_stage_each_member_once(task, weights, monkeypatch):
    from tabkit.context import predict_with_context
    from tabkit.member_cache import MemberBatchCache

    x = pd.DataFrame({"first": np.arange(17.0), "second": np.arange(17.0) % 5})
    y = np.arange(len(x)) % 3
    query = x.iloc[-5:]
    head, _ = tk.load_inference_head(
        "Inpriora",
        task=task,
        shape=x.shape,
        weights_dir=weights,
        num_estimators=4,
        member_batch_size=1,
        cache_traversal="member_first",
    )
    original = MemberBatchCache.iter_on
    staged = []

    def count_groups(cache, device):
        for group in original(cache, device):
            staged.append(id(cache))
            yield group

    monkeypatch.setattr(MemberBatchCache, "iter_on", count_groups)
    with head.prepare_context(x, y, stream_from_cpu=True) as ctx:

        def predict(frame, **options):
            result = predict_with_context(
                head,
                ctx,
                None,
                None,
                frame,
                "cpu_members",
                point=task == "regression",
                **options,
            )
            return result if task == "regression" else result.probabilities

        groups = sum(len(cache.batches) for cache in ctx._state.staging_caches())
        assert groups >= 2
        expected = np.concatenate(
            [predict(query.iloc[i : i + 2]) for i in range(0, 5, 2)]
        )
        assert len(staged) == 3 * groups
        staged.clear()
        actual = predict(query, query_batch_size=2)
        np.testing.assert_array_equal(actual, expected)
        assert len(staged) == groups

        if task == "regression":
            parts = [
                ctx.predict(query.iloc[i : i + 2], levels=(0.1, 0.8))
                for i in range(0, 5, 2)
            ]
            dist = ctx.predict(query, levels=(0.1, 0.8), query_batch_size=2)
            assert dist.distribution_kind == "buckets"
            np.testing.assert_allclose(dist.variance(), np.concatenate([p.variance() for p in parts]))
            np.testing.assert_array_equal(
                dist.quantiles, np.concatenate([p.quantiles for p in parts])
            )
            np.testing.assert_array_equal(dist.mean, expected)

        # Two query batches fit the first window, the last row starts a new one.
        monkeypatch.setattr("tabkit.batching.query_window_size", lambda *args, **kwargs: 4)
        staged.clear()
        np.testing.assert_array_equal(predict(query, query_batch_size=2), expected)
        assert len(staged) == 2 * groups


@pytest.mark.parametrize("changed_file", ["config.json", "model.safetensors"])
def test_frozen_parameter_references_and_embedded_export(weights, changed_file):
    from io import BytesIO

    from tabkit.frozen_weights import checkpoint_reductions
    from tabkit.member_cache import dump_with_member_buffers

    options = dict(task="classification", shape=(16, 3), weights_dir=weights)
    head, _ = tk.load_inference_head("Inpriora", reference_weights=True, **options)
    embedded, _ = tk.load_inference_head("Inpriora", **options)
    assert checkpoint_reductions(embedded) is None
    reference = BytesIO()
    dump_with_member_buffers(head, reference, checkpoint_reductions(head))
    standalone = pickle.dumps(embedded)
    assert len(reference.getvalue()) < len(standalone)
    restored = pickle.loads(reference.getvalue())
    assert checkpoint_reductions(restored)
    before = next(head.parameters()).detach().clone()
    with torch.no_grad():
        next(restored.parameters()).add_(1)
    assert checkpoint_reductions(restored) is None
    # A modification to shared storage must not contaminate a later checkpoint reload.
    torch.testing.assert_close(
        next(pickle.loads(reference.getvalue()).parameters()), before
    )

    path = weights / "classifier" / changed_file
    with path.open("ab") as stream:
        stream.write(b" ")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        pickle.loads(reference.getvalue())
    path.unlink()
    with pytest.raises(FileNotFoundError):
        pickle.loads(reference.getvalue())
    torch.testing.assert_close(next(pickle.loads(standalone).parameters()), before)


@pytest.mark.tabarena_cpu
@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize("task", ["binary", "regression"])
def test_tabarena_adapter(weights, cached, task):
    pytest.importorskip("autogluon.tabular")
    pytest.importorskip("tabarena")
    from tabkit.integrations import _tabarena_save
    from tabkit.integrations.tabarena import NativeTabArenaModel
    from benchmarks.tabarena.models import benchmark_model
    from argparse import Namespace

    options = dict.fromkeys(
        (
            "cache_device",
            "memory_budget_gib",
            "model_class",
            "column_types",
            "query_batch_size",
            "validation_query_batch_size",
            "member_batch_size",
            "num_estimators",
            "preprocessing",
            "postprocessing",
        )
    )
    args = Namespace(
        model="Inpriora",
        profile="default",
        backend="native",
        weights_dir=weights,
        no_share_weights=False,
        **options,
    )
    # The runner wraps the model configuration for the TabArena experiment bundle.
    spec = benchmark_model(args)
    hp = spec.manual_configs[0]
    assert (
        hp["cache_context"] is False
        and hp["ag.refit_hyperparameters"]["cache_context"] is True
    )
    assert (hp["cache_device"], hp["num_estimators"], hp["estimator_batch_size"]) == (
        "cpu_members",
        8,
        "auto",
    )
    model = NativeTabArenaModel(
        path=str(weights / "ag"),
        name="Inpriora",
        problem_type=task,
        eval_metric="roc_auc" if task == "binary" else "rmse",
        hyperparameters=dict(
            model_name="Inpriora",
            weights_dir=str(weights),
            cache_context=cached,
            cache_device="cpu_members",
            num_estimators=4,
            estimator_batch_size=2,
        ),
    )
    x = pd.DataFrame({"a": np.arange(12), "c": pd.Categorical(["p", "q"] * 6)})
    y = pd.Series(np.arange(12) % 2) if task == "binary" else x["a"].astype(float)
    model.fit(X=x, y=y, num_cpus=1, num_gpus=0)
    q = x.iloc[:4]
    before = model.predict_proba(q)
    assert before.shape == (4,) and np.isfinite(before).all()
    model.save()
    if _tabarena_save._tensor_pickle is not None and cached:
        sidecar = Path(model.path) / model.model_tensors_file_name
        assert sidecar.stat().st_size >= model.model.context.cache_bytes
    restored = NativeTabArenaModel.load(model.path)
    np.testing.assert_array_equal(restored.predict_proba(q), before)
    standalone = model.save(str(weights / "standalone") + "/", embed_weights=True)
    kind = "classifier" if task == "binary" else "regressor"
    (weights / kind / "model.safetensors").unlink()
    with pytest.raises(FileNotFoundError):
        NativeTabArenaModel.load(model.path)
    np.testing.assert_array_equal(
        NativeTabArenaModel.load(standalone).predict_proba(q), before
    )


def test_tabarena_context_budget():
    from tabkit.inference.runtime import prepare_profile_inputs

    x = pd.DataFrame({"id": np.arange(150_003)})
    y = pd.Series([0] * 150_002 + [1])
    inputs = prepare_profile_inputs("Inpriora", "classification", x, y, {"column_types": "dtype"}, 3)
    sample, labels = inputs.frame, inputs.targets
    np.testing.assert_array_equal(sample.id, inputs.positions)
    assert len(sample) == 150_000 and labels.sum() == 1
    assert sample.index.equals(labels.index)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA"),
        ),
    ],
)
def test_large_icl_stack_offloads_by_layer_and_survives_reload(device):
    from tabkit.member_cache import MemberBatchCache
    from tabkit.models.inpriora.layers.cache import StackCache

    keys = torch.arange(6, device=device).reshape(3, 1, 2)
    values = keys + 10
    small = StackCache(keys, values).for_host_offload()
    assert small.keys is keys and small.values is values
    # Exercise the GiB-sized shape without a multi-GiB allocation in CI.
    wide = StackCache(
        keys.expand(-1, 50_000_000, -1), values.expand(-1, 50_000_000, -1)
    )
    layers = wide.for_host_offload()
    assert isinstance(layers.keys, tuple) and isinstance(layers.values, tuple)
    cache = MemberBatchCache(stream_from_cpu=True)
    cache.append(layers.slice_batch(3, 5))
    restored = pickle.loads(pickle.dumps(cache)).moved(device)
    host = next(restored.resident_batches())
    assert cache.transfer_bytes == sum(t.nbytes for t in (*host.keys, *host.values))
    for tensor in (*host.keys, *host.values):
        assert tensor.device.type == "cpu" and tensor.is_pinned() == (device == "cuda")
    for batch in restored.iter_on(device):
        batch = batch.to(device, torch.float32)
        assert len(batch) == len(wide)
        for i in range(len(batch)):
            torch.testing.assert_close(batch[i].keys, wide[i].keys[3:5].float())
            torch.testing.assert_close(batch[i].values, wide[i].values[3:5].float())


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_release_recipe_streamed_members_and_repr_fallback(task, weights, monkeypatch):
    x = pd.DataFrame(np.random.default_rng(8).normal(size=(16, 8)))
    y = np.arange(len(x)) % 3 if task == "classification" else x[0].to_numpy()
    head, _ = tk.load_inference_head(
        "Inpriora", task=task, shape=x.shape, weights_dir=weights, member_batch_size=2
    )
    query = x.iloc[:3]

    with head.prepare_support(x, y) as context:
        expected = _predictions(context.predict(query))
    with head.prepare_context(x, y, stream_from_cpu=True) as context:
        np.testing.assert_allclose(_predictions(context.predict(query)), expected, atol=2e-5)
    original = head.network.build_cache

    def limit(features, targets, mode, ranks):
        if mode != "row_representation":
            raise torch.OutOfMemoryError("test cache budget")
        return original(features, targets, mode, ranks)

    monkeypatch.setattr(head.network, "build_cache", limit)
    with head.prepare_context(x, y, stream_from_cpu=True) as context:
        assert context.kind == "row_representation"
        np.testing.assert_allclose(_predictions(context.predict(query)), expected, atol=2e-5)
    if task == "classification":
        with head.prepare_context(x, np.arange(len(x)) % 12) as context:
            assert context.kind == "support"
            assert context.predict(query).probabilities.shape == (len(query), 12)


def test_fusion_backends_are_per_head_and_survive_reload(weights, tmp_path, monkeypatch):
    from tabkit.models.inpriora.layers.blocks import FeedForward
    from tabkit.nn import LayerNorm, swiglu

    attempts = []

    def unavailable(packed, *, gate_first, round_silu):
        assert not gate_first and not round_silu
        attempts.append(packed.shape)
        return None

    monkeypatch.setattr(swiglu, "triton_swiglu", unavailable)

    options = dict(task="regression", shape=(16, 3), weights_dir=weights)
    automatic, _ = tk.load_inference_head(
        "Inpriora", swiglu_backend="auto", layernorm_backend="auto", **options
    )
    default, _ = tk.load_inference_head("Inpriora", **options)
    snapshot = tmp_path / "snapshot"
    automatic.save_pretrained(snapshot)
    restored = tk.AutoModelForTabRegression.from_pretrained(snapshot)
    eager = tk.AutoModelForTabRegression.from_pretrained(
        snapshot, swiglu_backend="torch", layernorm_backend="torch"
    )
    for head in (default, automatic, eager, restored):
        layers = [m for m in head.modules() if isinstance(m, FeedForward)]
        assert layers and all(
            m.swiglu_backend == head.config.swiglu_backend for m in layers
        )
        before = len(attempts)
        layer = layers[0]
        with torch.no_grad():
            x = torch.zeros(2, layer.expand.in_features)
            actual = layer(x)
            value, gate = layer.expand(x).chunk(2, -1)
            torch.testing.assert_close(
                actual, layer.contract(value * torch.nn.functional.silu(gate))
            )
        assert len(attempts) - before == int(head.config.swiglu_backend == "auto")

    for head in (default, automatic, eager, restored):
        norms = [m for m in head.modules() if isinstance(m, LayerNorm)]
        assert norms and all(m.layernorm_backend == head.config.layernorm_backend for m in norms)
    assert default.config.layernorm_backend == eager.config.layernorm_backend == "torch"
    assert automatic.config.layernorm_backend == restored.config.layernorm_backend == "auto"
    assert default.config.swiglu_backend == eager.config.swiglu_backend == "torch"
    assert automatic.config.swiglu_backend == restored.config.swiglu_backend == "auto"


@pytest.mark.parametrize("use_ranks", [False, True])
def test_fourier_tiles_preserve_global_frequencies_and_ranks(monkeypatch, use_ranks):
    from tabkit.models.inpriora.layers import embedding

    torch.manual_seed(54)
    layer = embedding.ValueEmbedding(embed_dim=16).eval()
    values = torch.randn(2, 11, 6)
    values[:, ::2, 1] = torch.nan
    values[:, :, 3] = torch.nan
    ranks = values.sigmoid() if use_ranks else None
    frequencies = layer.context_frequencies(values[:, :7])
    reference = layer.encode(values.requires_grad_(), frequencies, ranks)
    reference.sum().backward()
    assert values.grad.isfinite().all()

    monkeypatch.setattr(embedding, "fourier_chunk_rows", lambda *args, **kwargs: 3)
    with torch.no_grad():
        actual = layer.encode(values, frequencies, ranks)
    torch.testing.assert_close(actual, reference)

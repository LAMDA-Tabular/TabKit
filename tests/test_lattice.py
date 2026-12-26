"""Small tests for native Lattice inference and checkpoint interfaces."""

import pickle

import numpy as np
import pandas as pd
import pytest
import torch
from tiny_models import small_icl_architecture

from tabkit import (
    AutoModelForTabClassification,
    AutoModelForTabRegression,
    TabTensor,
    record_inference,
)


@pytest.mark.parametrize("classification", [False, True])
def test_lattice_views_release_support_without_changing_query_features(classification):
    from tabkit.models.lattice.official_recipe.lattice_preprocessing.ensemble import (
        LatticeEnsembleGenerator,
    )

    x = np.random.default_rng(11).normal(size=(300, 6))
    x[:, 0] = 1
    x[::7, 1] = np.nan
    route = np.arange(6) % 2 == 0
    fitted = LatticeEnsembleGenerator(
        n_estimators=8, classification=classification, categorical_mask=route,
        category_route=route, device="cpu",
    ).fit(x, np.arange(len(x)) % 3)
    views = fitted.preprocessors_
    for categorical in (True, False):
        assert views["power", categorical].mean_ is views["rank", categorical].mean_
    assert views["none", False].mean_ is not views["none", True].mean_
    _, (expected,) = next(fitted.iter_transform(x[:5], mode="test"))
    fitted.release_support()
    assert not fitted.numeric_support_ and fitted.y_ is None
    _, (actual,) = next(fitted.iter_transform(x[:5], mode="test"))
    torch.testing.assert_close(actual, expected, equal_nan=True)


def test_release_scheduler_respects_shared_member_limit(monkeypatch):
    from types import SimpleNamespace
    from tabkit.models.lattice.official_recipe import adaptive_batching

    estimator = SimpleNamespace(
        device_=torch.device("cuda"), member_batch_limit=2, _resolve_amp_fa3=lambda: (True, False),
        model_=SimpleNamespace(embed_dim=32, row_num_cls=2, icl_num_blocks=2, col_num_blocks=1,
                               col_num_inds=4, col_feature_group=False, max_classes=10),
        n_classes_=2,
    )
    monkeypatch.setattr(adaptive_batching, "available_bytes", lambda device: 2**40)
    for phase in ("cache_build", "cached_predict", "uncached_predict"):
        group, _ = adaptive_batching.choose_batch(estimator, 8, 100, 10, 8, phase)
        assert group == 2


@torch.inference_mode()
def test_column_replay_preserves_padding_and_dense_inplace_outputs():
    from tabkit.models.lattice.layers.blocks import InducedSelfAttentionBlock, MultiheadAttentionBlock
    from tabkit.models.lattice.layers.kv_cache import KVCache

    block = InducedSelfAttentionBlock(
        MultiheadAttentionBlock, 16, 2, 32, num_inds=3, zero_init=False,
    ).eval()
    x = torch.randn(2, 3, 9, 16)
    cache = KVCache()
    block.forward_with_cache(x[:, :, :5], cache, 0, train_size=5)
    query = x[:, :, 5:].clone()
    expected = block.replay_cached(query, cache.kv[0])
    padded = query.clone()
    padded[0, 1].fill_(block.skip_value)
    block.replay_cached(padded, cache.kv[0], out=padded)
    assert (padded[0, 1] == block.skip_value).all()
    torch.testing.assert_close(padded[1], expected[1])

    block.unpadded_replay = True
    block.replay_cached(query, cache.kv[0], out=query)
    torch.testing.assert_close(query, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA fastpath")
@torch.no_grad()
def test_uncached_fastpath_preserves_column_attention():
    pytest.importorskip("einops")
    pytest.importorskip("triton")
    from tabkit.models.lattice.kernels import fastpath

    torch.manual_seed(167)
    model = AutoModelForTabClassification.from_name(
        "Lattice-tiny",
        interface="native",
        architecture=dict(col_num_blocks=1, row_num_blocks=1, col_num_inds=4, icl_num_blocks=2),
    ).network.eval().cuda()
    block = model.row_interactor.col_blocks[0]
    original = block.forward
    x = torch.randn(1, 3, 8, model.embed_dim, device="cuda")
    with torch.autocast("cuda", dtype=torch.float16):
        joint = block(x, train_size=5)
        support = block(x)

    with record_inference() as checks:
        if not fastpath.install(model, use_amp=True, allow_kv_cache=False):
            pytest.skip("Lattice kernel self-checks declined this device")
    assert not checks.triton_ops
    assert block.forward != original and block.share_kv_projection
    with torch.autocast("cuda", dtype=torch.float16):
        torch.testing.assert_close(block(x, train_size=5), joint)
        torch.testing.assert_close(block(x), support)
    fastpath.uninstall(model)
    assert block.forward == original and not block.share_kv_projection

    # A fit on a small table uses FP32. Reinstall for cache replay without
    # enabling AMP-only shortcuts or applying RoPE twice.
    row = model.row_interactor
    layer = row.row_blocks[0]
    tokens = torch.randn(1, 3, 7, model.embed_dim, device="cuda")
    expected = layer(tokens, rope=row.rope)
    assert fastpath.install(model, use_amp=False, allow_kv_cache=True, unpadded_columns=True)
    assert block.unpadded_replay == fastpath.HAS_FUSED_RMS_NORM
    with record_inference() as trace:
        actual = layer(tokens, rope=row._attention_rope)
    torch.testing.assert_close(actual, expected)
    assert actual.dtype == torch.float32 and block.forward == original
    assert trace.operator_backends["rotary_rmsnorm"] == {"triton"}
    assert fastpath.install(model, use_amp=False, allow_kv_cache=True)
    assert not block.unpadded_replay
    fastpath.uninstall(model)
    assert row._attention_rope is row.rope


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_common_mixed_table_cache_and_reload(task, tmp_path):
    pytest.importorskip("einops")
    torch.manual_seed(173)
    factory = (
        AutoModelForTabClassification
        if task == "classification"
        else AutoModelForTabRegression
    )
    head = factory.from_name(
        "Lattice-tiny",
        interface="native",
        num_estimators=4,
        member_batch_size=2,
        architecture=small_icl_architecture(),
        preprocessing={
            "transforms": ["identity", "robust"],
            "repeat_short_ensemble": True,
        },
        postprocessing={"trim_fraction": 0.2},
    ).eval()
    frame = pd.DataFrame(
        {
            "u": np.sin(np.arange(30)),
            "constant": 4,
            "category": pd.Categorical(np.resize(["z", "a", None], 30)),
            "v": np.arange(30) % 7,
        }
    )
    y = (
        np.resize(["z", "b", "a"], 24)
        if task == "classification"
        else np.cos(np.arange(24))
    )
    support, query = frame.iloc[:24], frame.iloc[24:, ::-1]
    with head.prepare_support(support, y) as ctx:
        pred = ctx.predict(query)
    head.save_pretrained(tmp_path)
    head = factory.from_pretrained(tmp_path)
    with head.prepare_context(support, y, cache_content="kv") as kv:
        assert kv.kind == "kv"
        kv_bytes = kv.cache_bytes
    with head.prepare_context(support, y, stream_from_cpu=True) as ctx:
        assert ctx.kind == "repr" and 0 < ctx.cache_bytes < kv_bytes
        assert {t.layer for t in ctx.cache_info().tensors if t.component == "row_representation"} == {0, 1}
        assert any(t.component == "ecdf" for t in ctx.cache_info().tensors)
        ctx.offload()
        with pickle.loads(pickle.dumps(ctx)) as loaded:
            other = loaded.predict(query)
    if task == "classification":
        np.testing.assert_array_equal(pred.classes, other.classes)
        np.testing.assert_allclose(pred.probabilities, other.probabilities, atol=2e-5)
    else:
        np.testing.assert_allclose(pred.mean, other.mean, atol=2e-5)
        np.testing.assert_allclose(pred.quantiles, other.quantiles, atol=2e-5)


def test_official_many_classes_refit_uses_uncached_hierarchy():
    pytest.importorskip("einops")
    torch.manual_seed(179)
    head = AutoModelForTabClassification.from_name(
        "Lattice-tiny",
        interface="native",
        num_estimators=1,
        architecture=small_icl_architecture(max_classes=3),
    ).eval()
    x = pd.DataFrame({"v": np.sin(np.arange(41)), "category": np.arange(41) % 7})
    y = np.arange(len(x)) % 5
    with head.prepare_context(x, y, recipe="official", stream_from_cpu=True) as ctx:
        assert ctx.kind == "support" and ctx.cache_bytes == 0
        assert ctx.cache_traversal == "query_first"
        assert ctx.max_transfer_group_size is None
        result = ctx.predict(x.iloc[:3])
        np.testing.assert_array_equal(result.classes, np.arange(5))
        np.testing.assert_allclose(result.probabilities.sum(axis=1), 1.0, atol=1e-6)


@pytest.fixture
def lattice_checkpoint(tmp_path):
    pytest.importorskip("einops")
    from tabkit.models.lattice.configuration_lattice import MODEL_IMPL

    head = AutoModelForTabClassification.from_name(
        "Lattice-tiny",
        interface="native",
        # Keep the block counts and row tokens that identify the tiny checkpoint.
        architecture=dict(embed_dim=32, col_num_inds=4, icl_num_blocks=2),
    )
    path = tmp_path / "cls.ckpt"
    torch.save(
        dict(
            model_impl=MODEL_IMPL,
            config=head.config.architecture,
            state_dict=head.network.state_dict(),
        ),
        path,
    )
    return path


def test_lattice_traversal_controls_the_query_loop(lattice_checkpoint):
    x = pd.DataFrame(np.random.default_rng(53).normal(size=(37, 4)))
    recipe = AutoModelForTabClassification.from_name(
        "Lattice-tiny", device="cpu", weights=lattice_checkpoint, num_estimators=2,
        cache_device="cpu_members", query_batch_size=2,
    ).recipe
    results = []
    for order, batches in (("member_first", [2]), ("query_first", [None] * 3)):
        model = recipe.replace(cache_traversal=order).build().fit(x[:32], np.arange(32) % 2)
        assert model.inference_info()["cache_traversal"] == order
        with record_inference() as trace:
            results.append(model.predict_proba(x[32:]))
        assert [b["internal_query_batch_size"] for b in trace.batches] == batches
    np.testing.assert_allclose(*results, atol=1e-6)


def test_lattice_views_with_mixed_column_labels(lattice_checkpoint):
    x = pd.DataFrame(np.random.default_rng(13).normal(size=(29, 5)))
    x["0"] = pd.Categorical(np.arange(len(x)) % 3)
    recipe = AutoModelForTabClassification.from_name(
        "Lattice-tiny", device="cpu", weights=lattice_checkpoint, num_estimators=2,
    ).recipe.replace(lattice_views={"max_features": 3, "transforms": ["none", "rank"]})
    model = recipe.build().fit(x.iloc[:24], np.arange(24) % 2)
    views = model.backend_.context._state.estimator.ensemble_generator_
    assert views.max_features_ == 3 and views.methods == ("none", "rank")
    expected = model.predict_proba(x.iloc[24:])
    np.testing.assert_array_equal(model.predict_proba(x.iloc[24:, ::-1]), expected)
    assert not hasattr(model, "feature_names_in_")


@pytest.mark.parametrize("mixed,backend", [(False, None), (True, None), (True, "torch")])
def test_lattice_tensor_features_stay_encoded(lattice_checkpoint, mixed, backend, monkeypatch):
    x = pd.DataFrame(np.random.default_rng(11).normal(size=(165, 4)))
    x.loc[:8, 0] = np.nan
    x[1] = np.arange(len(x)) % 3
    if mixed:
        x["high"] = pd.Categorical(np.arange(len(x)) % 24)
        x["low"] = pd.Categorical((["b", None, "a", "c"] * 41) + ["unseen"])
        x["flag"] = pd.array([True, False, None] * 55, dtype="boolean")
    y = np.arange(160) % 3
    recipe = AutoModelForTabClassification.from_name(
        "Lattice-tiny", device="cpu", weights=lattice_checkpoint, num_estimators=2,
        **({"preprocessing": {"backend": backend}} if backend else {}),
    ).recipe
    expected = recipe.build().fit(x[:160], y).predict_proba(x[160:])
    support = TabTensor.from_pandas(x[:160])
    query = TabTensor.from_pandas(x.iloc[160:, ::-1])
    for method in ("host_array", "numeric_array", "to_pandas"):
        monkeypatch.setattr(TabTensor, method, lambda *_: pytest.fail("unexpected host conversion"))
    model = recipe.build().fit(support, y)
    np.testing.assert_allclose(model.predict_proba(query), expected, atol=1e-6)


@pytest.mark.parametrize("device,batch_size,placement", [
    ("cpu", "auto", "cpu"), ("cuda", "auto", "pinned"), ("cuda", 2, "pinned"),
    ("cuda", 2, "over_budget"), ("cuda", 2, "allocation_failed"),
])
def test_tabarena_reload_prepares_lattice_network_once(
    tmp_path, lattice_checkpoint, device, batch_size, placement, monkeypatch
):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA")
    pytest.importorskip("autogluon.tabular")
    expect_pin = placement == "pinned"
    if placement == "over_budget":
        monkeypatch.setattr("tabkit._pinned_memory._pin_budget", lambda: 0)
    elif placement == "allocation_failed":
        empty = torch.empty

        def fail_pin(*args, **kwargs):
            if kwargs.get("pin_memory"):
                raise RuntimeError("CUDA error: invalid argument")
            return empty(*args, **kwargs)

        # Request pageable tensors from AutoGluon to exercise TabKit's reload path.
        monkeypatch.setattr("tabkit.integrations.tabarena.loads_pinned_members", lambda *_: False)
        monkeypatch.setattr(torch, "empty", fail_pin)
    from tabkit.integrations.tabarena import NativeTabArenaModel
    from tabkit.member_cache import record_member_transfers

    model = NativeTabArenaModel(
        path=str(tmp_path),
        name="Lattice",
        problem_type="binary",
        eval_metric="roc_auc",
        hyperparameters=dict(
            model_name="Lattice-tiny",
            weights=str(lattice_checkpoint),
            num_estimators=3,
            cache_device="cpu_members",
            cache_context=True,
            context_options={"recipe": "official", "batch_size": batch_size},
        ),
    )
    x = pd.DataFrame({"n": np.arange(24, dtype=float)})
    model.fit(X=x, y=pd.Series(np.arange(24) % 2), num_cpus=1, num_gpus=int(device == "cuda"))
    widths = [3] if batch_size == "auto" else [2, 1]
    if device == "cuda":
        assert model.get_info()["batch_plan"]["transfer_group_size"] == widths[0]
    expected = model.predict_proba(x[:4])
    with record_member_transfers() as preload:
        restored = type(model).load(model.save())
        assert not hasattr(restored.model.context._state.estimator, "model_")
        restored.prepare_for_inference()
    assert preload.groups == 0
    est = restored.model.context._state.estimator
    assert est.fused_backend == "auto"
    caches = est.model_kv_cache_.copy()
    assert caches
    limit = widths[0]
    assert restored.model.context.max_transfer_group_size == limit
    assert restored.model.info()["transfer_group_size"] == (limit if device == "cuda" else None)
    assert all(t.is_cpu and t.is_pinned() == expect_pin
               for cache in caches.values() for t in cache.tensors())
    if device == "cuda" and not expect_pin:
        monkeypatch.setattr("tabkit._pinned_memory._pin_budget", lambda: pytest.fail("Re-pinned on query"))
    network = est.model_
    restored.prepare_for_inference()
    assert all(est.model_kv_cache_[key] is cache for key, cache in caches.items())
    for _ in range(2):
        with record_inference() as trace:
            np.testing.assert_array_equal(restored.predict_proba(x[:4]), expected)
        assert trace.transfers.groups == (len(widths) if device == "cuda" else 0)
        if device == "cuda":
            assert trace.transfers.nbytes == sum(cache.size_bytes() for cache in caches.values())
            assert trace.transfers.pinned_bytes == (trace.transfers.nbytes if expect_pin else 0)
            assert trace.batches[-1]["staged_group_sizes"] == widths
        else:
            assert "staged_group_sizes" not in trace.batches[-1]
    # A short final batch uses the same group and the original batch normalization.
    query = x.iloc[:7]
    baseline = np.concatenate([restored.predict_proba(query.iloc[i:i+3]) for i in range(0, 7, 3)])
    with record_member_transfers() as transfers:
        prediction = restored._predict_proba_batch(query, 3)
    np.testing.assert_allclose(prediction, baseline, atol=2e-6)
    assert transfers.groups == (len(widths) if device == "cuda" else 0)
    assert est.model_ is network
    if device == "cuda" and batch_size == "auto":
        monkeypatch.setenv("LATTICE_MAX_BATCH_ROWS", "1")
        with record_inference() as trace:
            restored.predict_proba(x[:4])
        assert trace.batches[-1]["transfer_group_size"] == limit
        assert trace.batches[-1]["staged_group_sizes"] == [1, 1, 1]


@pytest.mark.parametrize("explicit", [False, True])
def test_official_validation_categorical_fallback_and_reload(tmp_path, lattice_checkpoint, explicit):
    pytest.importorskip("autogluon.tabular")
    from tabkit.integrations.tabarena import NativeTabArenaModel

    x = pd.DataFrame({"binary": np.arange(168) % 2, "continuous": np.arange(168)})
    if explicit:
        x["group"] = pd.Categorical(np.arange(len(x)) % 4)
    y = pd.Series(np.arange(len(x)) % 2)

    def fit_fold(name, train, val):
        model = NativeTabArenaModel(
            path=str(tmp_path),
            name=name,
            problem_type="binary",
            eval_metric="roc_auc",
            hyperparameters=dict(
                model_name="Lattice-tiny",
                weights=str(lattice_checkpoint),
                num_estimators=1,
                cache_context=False,
                cache_device="device",
                column_types="category",
                context_options={"recipe": "official"},
            ),
        )
        model.fit(X=x[train], y=y[train], X_val=x[val], y_val=y[val], num_cpus=1, num_gpus=0)
        return model

    model = fit_fold("fold1", slice(160), slice(160, None))
    estimator = model.model.context._state.estimator
    assert estimator.reuse_network
    assert estimator.model_ is not model.model.head.network
    assert estimator.categorical_indices == ([2] if explicit else None)
    assert estimator.X_encoder_.category_indices_.tolist() == ([2] if explicit else [0])
    expected = model.predict_proba(x[160:])
    restored = type(model).load(model.save())
    np.testing.assert_array_equal(restored.predict_proba(x[160:]), expected)

    network = estimator.model_
    del estimator, model
    model = fit_fold("fold2", slice(8, None), slice(8))
    assert model.model.context._state.estimator.model_ is network
    overlapping = fit_fold("fold3", slice(160), slice(160, None))
    assert overlapping.model.context._state.estimator.model_ is not network
    np.testing.assert_array_equal(overlapping.predict_proba(x[160:]), expected)


def test_layer_cache_keeps_ecdf_precision_when_kv_is_cast():
    from tabkit.models.lattice.layers.kv_cache import KVCache
    from tabkit.nn.kv_cache import KVCacheEntry

    key = torch.arange(12, dtype=torch.float32).reshape(1, 2, 3, 2)
    ranks = torch.tensor([[0.1, 0.9]], dtype=torch.float64)
    source = KVCache({0: KVCacheEntry(key, key + 1)}, ecdf={"ranks": ranks})
    target = KVCache()
    target.preallocate(source, (2,), dtype=torch.float16)
    target[1:2] = source
    selected = target[1:2].to("cpu", dtype=torch.float32)
    torch.testing.assert_close(selected.kv[0].key, key)
    torch.testing.assert_close(selected.kv[0].value, key + 1)
    torch.testing.assert_close(selected.ecdf["ranks"], ranks)


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires a GPU-resident KV cache"
)
def test_official_adaptive_cache_reloads_on_cpu(lattice_checkpoint):
    pytest.importorskip("einops")
    from tabkit.models.lattice.layers.kv_cache import KVCache, LatticeCache
    from tabkit.models.lattice.official_recipe import LatticeEnsemble
    from tabkit.nn.kv_cache import KVCacheEntry

    key = torch.arange(16, dtype=torch.float16, device="cuda").reshape(1, 2, 2, 4)
    entry = KVCacheEntry(key, key + 1)
    cache = LatticeCache(icl_cache=KVCache({0: entry}), train_shape=(1, 2, 1))
    head = AutoModelForTabClassification.from_native_checkpoint("Lattice-tiny", lattice_checkpoint)
    estimator = LatticeEnsemble(head, cached="kv")
    estimator.model_kv_cache_ = {"lattice": cache}

    restored = pickle.loads(pickle.dumps(estimator)).model_kv_cache_["lattice"]
    assert estimator.model_kv_cache_["lattice"] is cache
    for original, loaded in zip(cache.tensors(), restored.tensors(), strict=True):
        assert original.is_cuda and loaded.is_cpu
        torch.testing.assert_close(loaded, original.cpu(), rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA destination")
def test_resident_cache_collects_offloaded_stages():
    from tabkit.models.lattice.layers.kv_cache import LatticeCache
    from tabkit.models.lattice.official_recipe.cache_storage import CacheWriter

    rows = torch.randn(3, 5, 8)
    source = LatticeCache(row_repr=rows, train_shape=(3, 5, 2))
    for width in (2, 3):
        writer = CacheWriter(source.slice_batch(0, width), 3, destination="cuda")
        for start in range(0, 3, width):
            end = min(start + width, 3)
            writer.append(source.slice_batch(start, end), start, end)
        resident = writer.finish().row_repr
        assert resident.is_cuda
        torch.testing.assert_close(resident.cpu(), rows)


def test_lattice_gate_preserves_scores_and_replay_of_normalized_keys():
    from tabkit.models.lattice.layers.gated_attention import GatedMultiheadAttention
    from tabkit.nn import RotaryEmbedding
    from tabkit.nn.kv_cache import KVCacheEntry

    layer = GatedMultiheadAttention(16, 2, qk_norm=True, ssmax=True).eval()
    rope = RotaryEmbedding(8)
    query = torch.randn(3, 4, 16)
    context = torch.randn(3, 7, 16)
    expected, scores = layer(query, context, context, rope=rope, need_weights=True)
    output, key, value = layer(query, context, context, rope=rope, need_kv=True)
    torch.testing.assert_close(output, expected)
    torch.testing.assert_close(layer(query, cached_kv=KVCacheEntry(key, value), rope=rope), output)
    # A researcher can replace the gate with a parameter-free module.
    layer.attn_gate = torch.nn.Identity()
    gated, new_scores = layer(query, context, context, rope=rope, need_weights=True)
    torch.testing.assert_close(new_scores, scores)
    reference = (scores.softmax(-1) @ value).transpose(1, 2).reshape_as(query)
    torch.testing.assert_close(gated, layer.out_proj(reference * query.sigmoid()))


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@torch.inference_mode()
def test_chunked_cache_only_and_explicit_replay(lattice_checkpoint, device):
    from tabkit.models.lattice.processing_lattice import stage_config

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires a CUDA encoder with CPU activations")
    model = AutoModelForTabClassification.from_native_checkpoint(
        "Lattice-tiny", lattice_checkpoint, size="tiny"
    ).network.to(device)
    x = torch.randn(3, 17, 5, device=device)
    y = torch.arange(11, device=device).remainder(3).float().repeat(3, 1)
    config = stage_config(x.device, (11, 5), memory_budget_mb=512)
    expected = model(x, y, inference_config=config)
    config.update_from_dict({
        "COL_CONFIG": {"max_batch_cells": 22, "offload": "cpu"},
        "ROW_CONFIG": {"max_batch_cells": 22},
        "ICL_CONFIG": {"max_batch_cells": 22},
    })
    cache = model.encode_support(x[:, :11], y, inference_config=config)
    # Interleave a different table on the same weights before replaying the first.
    other = model.encode_support(-x[:, :11], y, inference_config=config)
    model.decode_query(-x[:, 11:], other, inference_config=config)
    for _ in range(2):
        actual = model.decode_query(x[:, 11:], cache, inference_config=config)
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)

    # The final group and last query can both be singletons.
    tokens = model.row_interactor.cls_tokens.clone()
    last = model.decode_query(x[:1, -1:], cache.slice_batch(0, 1), inference_config=config)
    torch.testing.assert_close(last, expected[:1, -1:], rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(model.row_interactor.cls_tokens, tokens, rtol=0, atol=0)

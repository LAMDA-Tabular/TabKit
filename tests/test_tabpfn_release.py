"""TabPFN-3 and TabPFN-3.5 preprocessing, inference and context storage."""

import os
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

import tabkit as tk
from tiny_models import small_tabpfn3_architecture, task_factory


def test_tabpfn35_rmsnorm_keeps_half_output_without_overflow():
    from tabkit.models.tabpfn_v3_5.layers import _DtypeMatchingRMSNorm

    assert tk.resolve_inference_profile("TabPFN-3.5")["rmsnorm_backend"] == "torch"
    assert tk.resolve_inference_profile("TabPFN-3.5-Fast", benchmark=True)["rmsnorm_backend"] == "auto"
    layer = _DtypeMatchingRMSNorm(16)
    layer.rmsnorm_backend = "auto"
    x = torch.linspace(-2048, 2048, 48).view(3, 16).half().requires_grad_()
    actual = layer(x)
    torch.testing.assert_close(actual, torch.nn.functional.rms_norm(x.float(), (16,)).half())
    actual[:, 0].sum().backward()
    assert torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0


@pytest.fixture
def table():
    rng = np.random.default_rng(31415)
    frame = pd.DataFrame(
        {
            "value": rng.normal(size=135),
            "category": np.resize(["x", None, "y"], 135),
            "other": rng.standard_t(3, 135),
        }
    )
    frame.loc[2, "value"] = np.nan
    frame.loc[130, "category"] = "unseen"
    return frame.iloc[:128], frame.iloc[128:, ::-1]


def targets(x, task):
    if task == "regression":
        return np.sin(x["other"].to_numpy()) + x["value"].fillna(0).to_numpy()
    return np.array(["cat", "pig", "dog"])[np.arange(len(x)) % 3]


def test_shared_member_rows_keep_fp64_selection_and_hash_across_blocks(monkeypatch):
    pytest.importorskip("skrub")
    from tabkit.models._tabpfn_shared import fingerprints, model_input
    from tabkit.models._tabpfn_shared.official_recipe.members import (
        TabEncoder,
    )
    from tabkit.models.tabpfn_v3_5.processing_tabpfn_v3_5 import TabPFNV35Member

    frame = pd.DataFrame(
        {
            "offset": [1e10, 1e10 + 1, 1e10, 1e10 + 1],
            "group": pd.Categorical(["blue", "red", "blue", "red"]),
            "constant": 5,
        }
    )
    config = dict(
        TRANSFORM_DATES=False,
        TRANSFORM_TEXT=False,
        MIN_CARDINALITY_FOR_TEXT=30,
        TEXT_N_COMPONENTS=30,
        MAX_UNIQUE_FOR_CATEGORICAL_FEATURES=4,
        MIN_UNIQUE_FOR_NUMERICAL_FEATURES=8,
        MIN_NUMBER_SAMPLES_FOR_CATEGORICAL_INFERENCE=100,
        PASSTHROUGH_INF=False,
        FINGERPRINT_FEATURE=True,
        OUTLIER_REMOVAL_STD=None,
    )
    encoder = TabEncoder(config, [1])
    train = encoder.fit_transform(frame, use_float32=TabPFNV35Member.use_float32)
    assert train.dtype == np.float32
    assert np.ptp(train[:, 0]) == 0
    np.testing.assert_array_equal(encoder.nonconstant, [True, True, False])
    typed = TabEncoder(config, [1])
    with tk.record_inference() as trace:
        tensor_train = typed.fit_transform(
            tk.TabTensor.from_pandas(frame), use_float32=TabPFNV35Member.use_float32
        )
    assert trace.table_conversions["cpu->series"] == 1  # Only the declared category.
    np.testing.assert_array_equal(tensor_train, train)
    np.testing.assert_array_equal(typed.nonconstant, encoder.nonconstant)
    assert typed.cats == encoder.cats

    ids = pd.DataFrame({"group": 2**54 + np.arange(3)})
    labels = TabEncoder(config, [0])
    codes = labels.fit_transform(tk.TabTensor.from_pandas(ids))
    np.testing.assert_array_equal(codes[:, 0], [0, 1, 2])
    np.testing.assert_array_equal(labels.transform(ids + 1)[:, 0], [1, 2, -1])

    member = TabPFNV35Member(7, np.arange(3), np.arange(2), None, {})
    member.fit(
        train,
        np.arange(4) % 2,
        (encoder.cats, encoder.nonconstant),
        config=config,
        shift=0,
        task="multiclass",
    )
    assert member.x.base is train and member.x.own.shape == (4, 1)
    query = train[:1]
    values, _ = member.tensors(query, "cpu", config)
    order = np.random.default_rng(member.seed).permutation(3)
    hash_col = np.flatnonzero(order == 2).item()
    assert values[0, hash_col] != values[2, hash_col]
    assert values[0, hash_col] == values[-1, hash_col]
    monkeypatch.setattr(fingerprints, "_HASH_BLOCK_BYTES", 1)
    monkeypatch.setattr(model_input, "_MODEL_INPUT_BLOCK_BYTES", 1)
    chunked, _ = member.tensors(query, "cpu", config)
    torch.testing.assert_close(chunked, values, rtol=0, atol=0)


@pytest.mark.parametrize("threads", [2, 32])
def test_shared_columns_fill_strided_output_in_member_order(monkeypatch, threads):
    from tabkit.models._tabpfn_shared.v2_preprocessing.pipeline_interface import (
        SharedColumnsTable,
    )

    monkeypatch.setattr(torch, "get_num_threads", lambda: threads)
    base = np.asfortranarray(np.arange(1030 * 64, dtype=np.float64).reshape(-1, 64))
    own = -base[:, :2]
    indices = np.arange(64)[::-1]
    expected = base[1:-1, indices]
    table = SharedColumnsTable(base, np.r_[-2, indices, 0, -1], own)
    out = torch.full((len(expected), 69), torch.nan, dtype=torch.float64)
    table.copy_rows_into(1, len(base) - 1, out[:, 1:-1])
    np.testing.assert_array_equal(
        out[:, 1:-1].numpy(),
        np.column_stack((own[1:-1, 1], expected, base[1:-1, 0], own[1:-1, 0])),
    )
    assert torch.isnan(out[:, [0, -1]]).all()


def test_power_scaling_round_trip_with_missing_and_constant_values():
    from tabkit.models._tabpfn_shared.scaling import (
        SafePowerTransformer,
        wrap_with_safe_standard_scaler,
    )

    x = np.array([[-3, 4], [-1, np.nan], [0, 4], [2, 4], [8, 4]])
    pipeline = wrap_with_safe_standard_scaler(SafePowerTransformer(standardize=False))
    z = pipeline.fit_transform(x)
    assert np.isfinite(z).all()
    np.testing.assert_allclose(z[:, 1], 0, atol=1e-12)
    observed = np.isfinite(x)
    np.testing.assert_allclose(pipeline.inverse_transform(z)[observed], x[observed], atol=1e-10)


def test_regression_bucket_remap_preserves_tails_and_collapsed_buckets():
    from tabkit.models._tabpfn_shared.official_recipe.targets import (
        translate_probs_across_borders,
    )

    # Send each bucket's mass separately, including a point exactly on a border.
    probs = translate_probs_across_borders(
        torch.eye(5, dtype=torch.float64).log(),
        frm=torch.tensor([-2, -1, 0, 0, 1, 2]),
        to=torch.tensor([-4, -2, -0.5, 0, 0.5, 2, 4]),
        chunk_budget_elements=1,
    )
    expected = torch.tensor(
        [
            [0.5, 0.5, 0, 0, 0, 0],
            [0, 0.5, 0.5, 0, 0, 0],
            [0, 0, 0, 1, 0, 0],
            [0, 0, 0, 0.5, 0.5, 0],
            [0, 0, 0, 0, 0.5, 0.5],
        ],
        dtype=torch.float64,
    )
    torch.testing.assert_close(probs, expected, rtol=0, atol=1e-14)


def test_regression_excludes_buckets_with_invalid_inverse_borders():
    pytest.importorskip("skrub")
    from sklearn.preprocessing import FunctionTransformer
    from tabkit.models._tabpfn_shared.official_recipe.ensemble import (
        RegressionEnsemble,
    )

    network = torch.nn.Module()
    network.register_buffer("regression_borders", torch.arange(-2.0, 3.0))
    head = SimpleNamespace(
        network=network,
        config=SimpleNamespace(inference_config={}),
        task_type="regression",
        release_member_class=None,
    )
    ensemble = RegressionEnsemble(
        [head], [], device="cpu", n_estimators=1, softmax_temperature=1
    )
    target = FunctionTransformer(inverse_func=lambda x: np.where(x < -1, np.nan, x))
    member = SimpleNamespace(target=target)
    ensemble.members = [member]
    ensemble.constant, ensemble.center, ensemble.scale = None, 0.0, 1.0
    # These two rows only differ in the bucket whose target border is invalid.
    with torch.inference_mode():
        logits = torch.tensor([[100.0, 1.0, 2.0, 0.0], [-100.0, 1.0, 2.0, 0.0]])
    ensemble.outputs = lambda frame: [(member, logits)]
    prediction = ensemble.predict(pd.DataFrame(index=range(2)))
    assert np.isfinite(prediction).all() and prediction[0] == prediction[1]
    # The fitted target transform affects both the translated masses and the axis.
    ensemble.center, ensemble.scale = 0.5, 2.0
    frame = pd.DataFrame(index=range(2))
    dist = ensemble.predict_distribution(frame, (0.25, 0.75))
    assert dist.distribution_kind == "buckets"
    np.testing.assert_allclose(dist.as_distribution().x[0], [-1.5, 0.5, 2.5])
    np.testing.assert_allclose(dist.as_distribution().mean(), ensemble.predict(frame), atol=1e-6)
    np.testing.assert_allclose(dist.cdf(dist.quantiles), [[0.25, 0.75]] * 2, atol=1e-6)
    assert logits[0, 0].item() == 100.0


@pytest.fixture
def tiny_architecture():
    return small_tabpfn3_architecture()


def test_native_transform_override_reaches_cached_and_joint_views(table, tiny_architecture):
    x, q = table
    y = targets(x, "classification")
    head = tk.AutoModelForTabClassification.from_name(
        "TabPFN-3.5-Fast", interface="native", architecture=tiny_architecture,
        num_estimators=3, member_batch_size=3, member_transforms=("rank_gaussian", "power"),
        inference_config={"PREPROCESS_TRANSFORMS": [
            {"max_features_per_estimator": width} for width in (2, 3, 3)
        ]},
    ).eval()
    with head.prepare_support(x, y) as support, head.prepare_context(x, y) as cached:
        # Different numeric transforms can share a forward if their shapes match.
        assert cached.max_query_group_size == 2
        for ctx in (support, cached):
            views = [m.view["name"] for m in ctx._state.estimator.members]
            assert views == ["rank_gaussian", "power", "rank_gaussian"]
        np.testing.assert_allclose(
            cached.predict(q).probabilities, support.predict(q).probabilities, atol=1e-5
        )
    with pytest.raises(ValueError, match="official input recipe"):
        head.prepare_context(x, y, recipe="common")


@pytest.mark.parametrize(
    "budget, group, chunks",
    [
        ({"max_batched_estimator_rows": 256}, 2, [128, 5]),
        # Three features plus the fingerprint column permit only one member.
        ({"max_batched_estimator_cells": 128 * 7}, 1, [133]),
    ],
)
def test_cached_member_budget_applies_to_prefill_and_replay(table, tiny_architecture, budget, group, chunks):
    x, q = table
    q = pd.concat([q] * 19, ignore_index=True)
    head = tk.AutoModelForTabClassification.from_name(
        "TabPFN-3.5", interface="native", architecture=tiny_architecture | budget,
        num_estimators=4, member_batch_size=4,
    ).eval()
    calls = []
    with head.network.register_forward_pre_hook(lambda _, args: calls.append(args[0].shape[:2])):
        with head.prepare_context(x, targets(x, "classification"), stream_from_cpu=True) as ctx:
            assert calls == [(len(x), group)] * (4 // group)
            calls.clear()
            assert np.isfinite(ctx.predict(q).probabilities).all()
            assert calls == [(n, group) for n in chunks] * (4 // group)


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_custom_processing_and_both_cache_formats(table, tiny_architecture, task):
    x, q = table
    y = targets(x, task)
    if task == "regression":
        y += 1e8  # A float32 inverse would lose the variation around the target mean.
    factory = task_factory(task)
    head = factory.from_name(
        "TabPFN-3.5-Fast", interface="native", architecture=tiny_architecture,
        num_estimators=2, member_batch_size=2, preprocessing={"transforms": ["identity", "power"]},
        postprocessing={"temperature": 1.3},
    ).eval()
    def values(context):
        prediction = context.predict(q)
        return prediction.probabilities if task == "classification" else prediction.mean

    with head.prepare_support(x, y) as support:
        assert tuple(support._state.views) == ("identity", "power")
        expected = values(support)
    for mode in ("kv", "repr"):
        with head.prepare_context(x, y, cache_content=mode, stream_from_cpu=True) as cached:
            assert cached.kind == mode
            assert cached.cache_traversal == "query_first"
            actual = values(cached)
            np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)
            result = cached.predict_tensor(tk.TabTensor.from_pandas(q))
            np.testing.assert_allclose(result.scores, actual, rtol=0, atol=1e-6)


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_native_model_and_cache_without_sdk(table, tiny_architecture, task, monkeypatch, tmp_path):
    from safetensors.torch import save_file
    import json

    monkeypatch.setitem(sys.modules, "tabpfn", None)
    x, q = table
    y = targets(x, task)
    arch = tiny_architecture
    factory = task_factory(task)
    head = factory.from_name(
        "TabPFN-3.5-Fast", interface="native", architecture=arch
    ).eval()
    ckpt = tmp_path / "fast.safetensors"
    save_file(
        head.network.state_dict(),
        ckpt,
        metadata={
            "architecture_name": json.dumps("tabpfn_v3_5"),
            "inference_config": json.dumps({"N_ESTIMATORS": 3}),
            "config": json.dumps(arch),
        },
    )
    with pytest.raises(ValueError, match="incompatible"):
        factory.from_native_checkpoint("TabPFN-3.5", ckpt)
    head = factory.from_native_checkpoint(
        "TabPFN-3.5-Fast", ckpt, member_batch_size=2
    )
    assert head.config.num_estimators == 3
    head.save_pretrained(tmp_path / "model")
    head = factory.from_pretrained(tmp_path / "model")
    backbone = tk.AutoModel.from_pretrained(tmp_path / "model")
    rows = torch.randn(13, 2, 3)
    labels = torch.arange(8).remainder(3).float().expand(2, -1).T
    with torch.inference_mode():
        expected_hidden = head.network(
            rows, labels, head.task_type, only_return_standard_out=False
        )["test_embeddings"]

        def unexpected_decoder(*args, **kwargs):
            pytest.fail("A backbone-only forward invoked the task decoder")

        monkeypatch.setattr(backbone.network.heads, "forward", unexpected_decoder)
        torch.testing.assert_close(backbone(rows, labels), expected_hidden)
    expected = head.predict(tk.TabTask(x, y, q))
    attr = "mean" if task == "regression" else "probabilities"
    for mode in ("auto", "repr"):
        with head.prepare_context(x, y, cache_content=mode) as ctx:
            assert ctx.kind == ("kv" if mode == "auto" else "repr") and ctx.cache_bytes > 0
            ctx.offload()
            actual = np.concatenate(
                [getattr(ctx.predict(chunk), attr) for chunk in (q.iloc[:3], q.iloc[3:])]
            )
            np.testing.assert_allclose(actual, getattr(expected, attr), atol=1e-4, rtol=1e-4)
    with head.prepare_context(x, y, stream_from_cpu=True) as ctx:
        assert ctx.max_transfer_group_size == ctx.max_query_group_size == 2
        # Three members in two staged groups, seven queries in three forward batches.
        cache, = ctx.staging_caches()
        visits = []
        original = cache.iter_on

        def record_groups(device):
            for state in original(device):
                visits.append(state["targets"].shape[1])
                yield state

        monkeypatch.setattr(cache, "iter_on", record_groups)
        parts = [ctx.predict(q.iloc[i : i + 3]) for i in range(0, len(q), 3)]
        assert visits == [2, 1] * 3
        visits.clear()
        calls = []
        network, = ctx._state.estimator.models_

        def unexpected_count(*args):
            pytest.fail("Cached prediction re-read the support labels to count classes")

        monkeypatch.setattr(network, "_class_count", unexpected_count)
        with network.register_forward_pre_hook(lambda _, args: calls.append(args[0].shape[:2])):
            actual = ctx.predict(q, query_batch_size=3)
        assert visits == [2, 1]
        assert calls == [(3, 2), (3, 2), (1, 2), (3, 1), (3, 1), (1, 1)]
        np.testing.assert_array_equal(getattr(actual, attr), np.concatenate([getattr(p, attr) for p in parts]))
        if task == "regression":
            np.testing.assert_array_equal(actual.quantiles, np.concatenate([p.quantiles for p in parts]))
            point = ctx.predict_point_batched(q, query_batch_size=3)
            np.testing.assert_array_equal(point, actual.mean)
            assert visits == [2, 1] * 2
    catalog = factory.from_name(
        "TabPFN-3.5-Fast",
        weights=ckpt,
        device="cpu",
        member_batch_size=2,
    ).fit(x, y)
    actual = (
        catalog.predict_distribution(q)
        if task == "regression"
        else catalog.predict_proba(q)
    )
    if task == "regression":
        np.testing.assert_allclose(
            actual.quantiles, expected.quantiles, atol=1e-4, rtol=1e-4
        )
        actual = actual.mean
    np.testing.assert_allclose(actual, getattr(expected, attr), atol=1e-4, rtol=1e-4)
    members, positions = catalog.get_attention_readout(q, layer="last_icl", average_over_estimators=False)
    assert members.shape == (3, len(q), len(x))
    np.testing.assert_array_equal(positions, np.arange(len(x)))
    np.testing.assert_allclose(members.sum(-1), 1, atol=1e-6)
    avg, _ = catalog.get_attention_readout(q, layer="last_icl" if task == "classification" else None)
    np.testing.assert_allclose(avg, members.mean(0), atol=1e-6)


@pytest.mark.parametrize(
    "model_name,variable",
    [
        ("TabPFN-3", "TABPFN3_CHECKPOINT_DIR"),
        ("TabPFN-3.5-Fast", "TABPFN35_FAST_CHECKPOINT"),
    ],
)
def test_official_fold_sharing_and_point_prediction(
    table, tmp_path, model_name, variable
):
    pytest.importorskip("skrub")
    pytest.importorskip("autogluon.tabular")
    from tabkit.integrations.tabarena import NativeTabArenaModel

    path = os.environ.get(variable)
    if not path:
        pytest.skip(f"Set {variable} to the published checkpoint")
    x, q = table
    y = pd.Series(targets(x, "regression"), index=x.index)

    def fit(name, labels):
        model = NativeTabArenaModel(
            path=str(tmp_path),
            name=name,
            problem_type="regression",
            eval_metric="rmse",
            hyperparameters={
                "model_name": model_name,
                "weights": path,
                "cache_context": False,
                "defer_preprocessing": False,
                "context_options": tk.resolve_inference_profile(model_name).get("context_options", {}),
                "torch_threads": "inherit",
            },
        )
        return model.fit(X=x, y=labels, num_cpus=1, num_gpus=0)

    # AutoGluon serves preprocessed frames in their training order.
    q = q[x.columns]
    a, b = fit("first", y), fit("second", y + 10)
    assert a.model.head.network is b.model.head.network
    assert a.model.context is not b.model.context
    expected = a.predict(q)
    np.testing.assert_array_equal(
        a._predict_proba(q), a.model.context.predict(a.preprocess(q)).mean
    )
    other = b.predict(q)
    assert not np.array_equal(other, expected)
    np.testing.assert_array_equal(a.predict(q), expected)
    if torch.cuda.is_available():
        a.set_device("cuda")
        assert a.get_device().startswith("cuda") and b.get_device() == "cpu"
        assert a.model.head.network is not b.model.head.network
        assert a.model.head.network is a.model.context._state.estimator.models_[0]
        assert np.isfinite(a.predict(q)).all()
        a.set_device("cpu")
        np.testing.assert_array_equal(b.predict(q), other)
        np.testing.assert_array_equal(a.predict(q), expected)
    restored = NativeTabArenaModel.load(b.save())
    np.testing.assert_array_equal(restored.predict(q), other)


@pytest.mark.parametrize("version", ["tabpfn_v3", "tabpfn_v3_5"])
def test_icl_backend_receives_context_only_and_replays_quantized_cache(
    version, monkeypatch
):
    from importlib import import_module
    from tabkit.nn import attention
    from tabkit.models._tabpfn_shared.cache import TabPFNCache
    from tabkit.models._tabpfn_shared import attention as pfn_attention
    from tabkit.models._tabpfn_shared.processing import _pack, _unpack

    seen = []

    def backend(q, k, v, **kw):
        seen.append((kw["site"], q.shape[-2], k.shape[-2], k.shape[-3]))
        return attention.chunked_sdpa(q, k, v, **kw)

    monkeypatch.setattr(attention, "_BACKENDS", attention._BACKENDS.copy())
    tk.register_attention_backend("test_pfn", backend)
    kwargs = {} if version == "tabpfn_v3" else {"norm_factory": torch.nn.RMSNorm}
    layer = import_module(f"tabkit.models.{version}.layers").ICLAttention(
        16, 4, 4, num_kv_heads_test=1, **kwargs
    )
    with torch.no_grad():
        layer.out_projection.weight.copy_(torch.eye(16))
        x = torch.randn(2, 11, 16)
        reference, entry = layer(x, 7, return_kv=True)
        cache = TabPFNCache(kv={0: entry.quantize()}, train_shape=(2, 7))
        quantized = _unpack(_pack(cache), type(cache)).kv[0]
        expected, _ = layer(x[:, 7:], 0, cached_kv=quantized)
        cfg = tk.AutoConfig.for_model(
            version, interface="native", attention_backend={"icl": "test_pfn"}, attention_chunk_size=2
        )
        layer.configure_dispatch(cfg)
        # A custom kernel must still see the stored head count when native SDPA
        # would expand grouped keys on this device.
        monkeypatch.setattr(pfn_attention, "gqa_is_supported", lambda *_: False)
        joint, _ = layer(x, 7)
        replay, _ = layer(x[:, 7:], 0, cached_kv=quantized)
    torch.testing.assert_close(joint, reference)
    torch.testing.assert_close(replay, expected)
    site = f"{version}.icl.rows"
    assert seen == [(site, 7, 7, 4), (site, 4, 7, 1), (site, 4, 7, 1)]


@torch.inference_mode()
def test_tabpfn35_calibrates_post_ssmax_support_and_replays_its_scale(monkeypatch):
    from tabkit.nn import attention
    from tabkit.models._tabpfn_shared.cache import KVCacheEntry, TabPFNCache
    from tabkit.models._tabpfn_shared.layers import SoftmaxScalingMLP
    from tabkit.models._tabpfn_shared.processing import _pack, _unpack
    from tabkit.models.tabpfn_v3_5.layers import ICLAttention

    seen = []

    def inspect(q, k, v, *, query_scale, **options):
        seen.append((k.size(1), query_scale.clone()))
        return attention.sdpa(q, k, v, **options)

    monkeypatch.setattr(attention, "_BACKENDS", attention._BACKENDS.copy())
    tk.register_attention_backend(
        "inspect_calibration", inspect, compute_precision="fp8", query_scale_source="support"
    )
    torch.manual_seed(42)
    layer = ICLAttention(
        32,
        4,
        8,
        SoftmaxScalingMLP(4, 8),
        num_kv_heads_test=1,
        norm_factory=torch.nn.RMSNorm,
    ).eval()
    layer.out_projection.weight.copy_(torch.eye(32))
    x = torch.randn(2, 19, 32)
    n = 12
    reference, dense = layer(x, n, return_kv=True)
    q = layer.q_norm(layer.q_projection(x[:, :n]).reshape(2, n, 4, 8))
    expected = attention.support_query_scale(
        layer.softmax_scaling_layer(q, n), n, row_dim=1
    )
    layer.configure_dispatch(tk.TabPFNV35Config(attention_backend="inspect_calibration"))
    joint, _ = layer(x, n)
    _, support = layer(x[:, :n], n, return_kv=True)
    torch.testing.assert_close(joint, reference)
    assert [heads for heads, _ in seen] == [4, 1, 4]
    for _, scale in seen:
        torch.testing.assert_close(scale, expected.transpose(1, 2))
    # A cache can be moved, packed for member staging, and batched across members.
    for fmt in (None, torch.int8, torch.float8_e4m3fn):
        singles = []
        for i in range(2):
            entry = KVCacheEntry(
                support.key[i : i + 1],
                support.value[i : i + 1],
                query_scale=support.query_scale[i : i + 1],
            ).at_storage_dtype(fmt, per_head=fmt == torch.float8_e4m3fn)
            cache = TabPFNCache(kv={0: entry}, train_shape=(1, n)).to("cpu")
            singles.append(_unpack(_pack(cache), TabPFNCache))
        batched = TabPFNCache.concatenate(singles).kv[0]
        seen.clear()
        replay, _ = layer(x[:, n : n + 2], 0, cached_kv=batched)
        torch.testing.assert_close(seen[0][1], expected.transpose(1, 2))
        if fmt is None:
            torch.testing.assert_close(replay, reference[:, n : n + 2])
    # CPU inference and older caches without calibration follow the family SDPA path.
    layer.configure_dispatch(
        tk.TabPFNV35Config(attention_backend="fp8", fp8_min_context=1)
    )
    with attention.record_attention_backends() as calls:
        fallback, _ = layer(x[:, n:], 0, cached_kv=dense)
    assert calls.fallbacks == {("tabpfn_v3_5.icl.rows", "fp8", "sdpa")}
    torch.testing.assert_close(fallback, reference[:, n:])


# Cover head slicing for every codec and the unsliced path with head-specific scales.
@pytest.mark.parametrize("test_heads,fmt", [
    (1, "fp8_per_head"), (1, "fp8_per_member"), (1, "int8_per_member"), (None, "fp8_per_head"),
])
@pytest.mark.parametrize("version", ["tabpfn_v3", "tabpfn_v3_5"])
@torch.inference_mode()
def test_tabpfn_build_and_replay_use_the_same_rounded_kv(test_heads, fmt, version):
    from importlib import import_module
    from tabkit.modeling_outputs import capture_readout
    from tabkit.models._tabpfn_shared.cache import (
        FP8_KV_DTYPE, KVCacheEntry, cache_precision_options,
        context_cache_format,
    )
    from tabkit.models._tabpfn_shared.runtime import PerformanceOptions

    is_35 = version == "tabpfn_v3_5"
    cls = import_module(f"tabkit.models.{version}.layers").ICLAttention
    norm = {"norm_factory": torch.nn.RMSNorm} if is_35 else {}

    torch.manual_seed(41)
    layer = cls(32, 4, 8, num_kv_heads_test=test_heads, **norm).eval()
    layer.out_projection.weight.copy_(torch.eye(32))
    layer.configure_dispatch(
        tk.AutoConfig.for_model(version, interface="native", attention_backend="fp8" if is_35 else "native")
    )
    x = torch.randn(2, 13, 32)
    n = 9
    train = x[:, :n]
    k = layer.k_projection(train).reshape(2, n, 4, 8)
    v = layer.v_projection(train).reshape(2, n, 4, 8)
    q = layer.q_projection(train).reshape(2, n, 4, 8)
    if is_35:
        k, q = layer.k_norm(k), layer.q_norm(q)
    dtype = torch.int8 if fmt == "int8_per_member" else FP8_KV_DTYPE
    all_heads = KVCacheEntry(k, v).quantize(dtype, per_head=fmt == "fp8_per_head")
    expected = layer.attend(q, None, None, quantized_kv=all_heads).flatten(-2)

    options = PerformanceOptions(**cache_precision_options(fmt, "cpu"))
    joint, cache = layer(
        x, n, return_kv=True, kv_cache_format=context_cache_format(options)
    )
    torch.testing.assert_close(joint[:, :n], expected)
    for name in ("key", "value", "key_scale", "value_scale"):
        stored = getattr(cache, name)
        source = getattr(all_heads, name)
        torch.testing.assert_close(
            stored.float(), source[:, :, :test_heads].float(), rtol=0, atol=0
        )
        assert stored.untyped_storage().nbytes() == stored.nbytes
    head = torch.nn.Module()
    head.last = layer
    head.attention_readouts = {"last_icl": "last"}
    with capture_readout(head, (head,), "last_icl", x.size(1) - n, n) as readouts:
        replay, _ = layer(x[:, n:], 0, cached_kv=cache)
    torch.testing.assert_close(joint[:, n:], replay)
    # Give each support row its own one-hot value. The SDPA output is then
    # the attention distribution, independent of the model's value projection.
    query = layer._project_query(x[:, n:]).transpose(1, 2)
    key = cache.dequantize(query.dtype).key.transpose(1, 2).expand(-1, 4, -1, -1)
    identity = torch.eye(n).expand(2, 4, n, n)
    expected_weights = torch.nn.functional.scaled_dot_product_attention(query, key, identity)
    np.testing.assert_allclose(readouts[0], expected_weights.mean(1), atol=1e-6)


@pytest.mark.parametrize("release", ["int8", "fp8", "adaptive"])
@torch.inference_mode()
def test_tabpfn_release_quantizes_only_the_retained_heads(release):
    from tabkit.models._tabpfn_shared.cache import (
        cache_precision_options,
        context_cache_format,
        finish_layer_cache,
    )
    from tabkit.models._tabpfn_shared.runtime import PerformanceOptions
    from tabkit.models.tabpfn_v3_5.layers import ICLAttention

    options = PerformanceOptions(**cache_precision_options(release, "cpu"))
    assert context_cache_format(options) is None
    layer = ICLAttention(32, 4, 8, num_kv_heads_test=1, norm_factory=torch.nn.RMSNorm)
    layer.out_projection.weight.copy_(torch.eye(32))
    x = torch.randn(1, 13, 32)
    expected, _ = layer(x, 9)
    actual, retained = layer(
        x, 9, return_kv=True, kv_cache_format=context_cache_format(options)
    )
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    cache, dtype = finish_layer_cache(retained, options, "test.icl.rows")
    assert retained.key.shape == (1, 9, 1, 8) and dtype == retained.value.dtype
    assert cache.key_scale.ndim == cache.value_scale.ndim == 0
    reference = retained.quantize(options.kv_storage_dtype)
    for name in ("key", "value", "key_scale", "value_scale"):
        torch.testing.assert_close(
            getattr(cache, name).float(),
            getattr(reference, name).float(),
            atol=0,
            rtol=0,
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA FP8 kernel")
@torch.inference_mode()
@pytest.mark.parametrize("version", ["tabpfn_v3", "tabpfn_v3_5"])
def test_tabpfn_fp8_joint_and_packed_replay_on_cuda(version):
    from tabkit.nn import attention
    from tabkit.models._tabpfn_shared.layers import SoftmaxScalingMLP
    from importlib import import_module

    layer_cls = import_module(f"tabkit.models.{version}.layers").ICLAttention
    norm = {"norm_factory": torch.nn.RMSNorm} if version == "tabpfn_v3_5" else {}

    torch.manual_seed(34)
    x = torch.randn(2, 192, 128, device="cuda", dtype=torch.bfloat16)
    n = 143
    if not attention.fp8_eligible(x, n, 1, head_dim=32):
        pytest.skip("device does not support the FP8 kernel")
    layer = (
        layer_cls(
            128,
            4,
            32,
            SoftmaxScalingMLP(4, 32),
            num_kv_heads_test=1,
            **norm,
        )
        .to(x)
        .eval()
    )
    layer.out_projection.weight.copy_(torch.eye(128))
    layer.configure_dispatch(
        tk.AutoConfig.for_model(version, interface="native", attention_backend="fp8", fp8_min_context=1)
    )
    with attention.record_attention_backends() as calls:
        joint, entry = layer(x, n, return_kv=True)
        built, packed = layer(x, n, return_kv=True, fp8_per_head=True)
        cached, _ = layer(x[:, n:], 0, cached_kv=entry)
        replay, _ = layer(x[:, n:], 0, cached_kv=packed)
    assert calls == {(f"{version}.icl.rows", "fp8")} and not calls.fallbacks
    torch.testing.assert_close(built, joint, rtol=0, atol=0)
    torch.testing.assert_close(replay, cached, atol=0, rtol=0)
    torch.testing.assert_close(replay, joint[:, n:], rtol=0.02, atol=0.005)


def test_tabpfn_attention_bounds_batch_times_heads(monkeypatch):
    from tabkit.models._tabpfn_shared.attention import scaled_dot_product_attention
    from tabkit.models._tabpfn_shared.cache import KVCacheEntry
    from tabkit.nn import attention

    groups = []

    def inspect(q, k, v, **options):
        groups.append(q.size(0))
        assert q.size(0) * q.size(1) <= 65_535
        return q

    monkeypatch.setattr(attention, "_BACKENDS", attention._BACKENDS.copy())
    tk.register_attention_backend(
        "inspect_batch", inspect, kv_formats=("int8_per_member",)
    )
    q = torch.zeros(8192, 1, 8, 2)
    k = v = q[:, :, :1]
    for cache in (None, KVCacheEntry(k, v).quantize()):
        groups.clear()
        keys, values = (k, v) if cache is None else (None, None)
        result = scaled_dot_product_attention(
            q, keys, values, quantized_kv=cache, dispatch=("inspect_batch", "test.icl.rows", 1),
        )
        assert result.shape == q.shape and sum(groups) == len(q) and len(groups) == 2


@pytest.mark.parametrize("dtype,expected", [
    ("native", torch.float32), ("int8", torch.int8), ("adaptive", torch.int8),
    ("int8_per_member", torch.int8), ("fp8", torch.float8_e4m3fn),
    ("fp8_per_head", torch.float8_e4m3fn), ("fp8_per_member", torch.float8_e4m3fn),
])
def test_tabpfn_kv_precision_survives_member_staging_and_pickle(table, tiny_architecture, dtype, expected):
    import pickle
    from tabkit.models._tabpfn_shared.processing import _unpack

    x, q = table
    model = tk.AutoModelForTabClassification.from_name(
        "TabPFN-3.5-Fast",
        interface="native",
        num_estimators=2,
        member_batch_size=2,
        kv_cache_format={"icl": dtype},
        architecture=tiny_architecture,
    ).eval()
    with model.prepare_context(
        x, targets(x, "classification"), stream_from_cpu=True
    ) as ctx:
        state = ctx._state.estimator
        first = next(state.member_caches.resident_batches())
        entry = _unpack(first["network"], state.cache_type).kv[0]
        assert entry.key.shape[0] == 2
        assert entry.key.dtype == entry.value.dtype == expected
        if dtype != "native":
            assert entry.key_scale.shape == entry.value_scale.shape == (2, 1, 1, 1)
        with pickle.loads(pickle.dumps(ctx)) as restored:
            np.testing.assert_array_equal(
                ctx.predict(q).probabilities, restored.predict(q).probabilities
            )


@pytest.mark.parametrize("name", ["TabPFN-3", "TabPFN-3.5-Fast"])
@torch.inference_mode()
def test_column_and_row_backoff_preserve_inducing_context(name, monkeypatch):
    from tabkit.models._tabpfn_shared import row_encoder

    torch.manual_seed(42)
    head = tk.AutoModelForTabClassification.from_name(
        name, interface="native", architecture=small_tabpfn3_architecture(nlayers=2),
    ).eval()
    net = head.network
    x = torch.randn(19, 2, 7)
    y = torch.randint(0, 3, (13, 2)).float()

    expected, _ = net(x, y, head.task_type, return_kv_cache=True)

    def check_replay():
        actual, cache = net(x, y, head.task_type, return_kv_cache=True)
        replay = net(x[13:], y, head.task_type, kv_cache=cache, x_is_test_only=True)
        for scores in (actual, replay):
            torch.testing.assert_close(scores, expected, rtol=1e-4, atol=1e-5)

    # A budget applies to this call. Only OOM retries change the stored limits.
    limits = net.inference_chunk_cells, net.inference_col_chunk_size
    with monkeypatch.context() as budget:
        budget.setattr(row_encoder, "transformer_chunk_cells", lambda *args, **kw: 2 * 7 * 4)
        check_replay()
    assert (net.inference_chunk_cells, net.inference_col_chunk_size) == limits

    net.inference_chunk_cells = 2 * 7 * 6
    net.inference_col_chunk_size = 4

    # Both axes have a short tail. Fail once per axis, after a completed tile.
    def fail_second(original):
        calls = 0

        def run(**kwargs):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise torch.OutOfMemoryError("simulated allocation failure")
            return original(**kwargs)

        return run

    for method in ("_process_col_chunk", "_process_row_chunk"):
        monkeypatch.setattr(net, method, fail_second(getattr(net, method)))
    check_replay()
    assert net.inference_col_chunk_size == 2
    assert net.inference_chunk_cells == 2 * 7 * 3

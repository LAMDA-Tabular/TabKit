"""TabICL and TabICLv2 preprocessing, forward passes and cache scheduling."""

import numpy as np
import pandas as pd
import pytest
import torch
from tiny_models import small_icl_architecture, task_factory

import tabkit as tk


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@torch.inference_mode()
def test_column_projection_rounds_before_bias_for_single_column_tail(device):
    from tabkit.models._tabicl_shared.layers.embedding import ColEmbedding

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    dtype = torch.float16 if device == "cuda" else torch.bfloat16
    layer = ColEmbedding.projection_cls(3, 8).to(device)
    # (1 + 2^-7)^2 rounds to 1 + 2^-6 in either dtype. Fusing the bias
    # into the product would leave 2^-14 instead of zero.
    value = 1 + 2**-7
    layer.weight.zero_()
    layer.weight[:, 0] = value
    layer.bias.fill_(-(1 + 2**-6))
    columns = torch.full((2, 13, 5, 3), value, device=device).transpose(1, 2)
    columns[:, 0] = layer.skip_value
    with torch.autocast(device, dtype=dtype):
        full = layer(columns)
        split = torch.cat([layer(chunk) for chunk in columns.split(4, dim=1)], dim=1)
    assert full.dtype == dtype
    assert (full[:, 0] == layer.skip_value).all()
    assert full[:, 1:].count_nonzero() == 0
    torch.testing.assert_close(split, full, rtol=0, atol=0)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@torch.inference_mode()
def test_icl_repr_keeps_the_autocast_projection_input(device):
    from torch.utils._pytree import tree_map_only

    from tabkit._projection import projection_window
    from tabkit.models._tabicl_shared.layers.encoders import Encoder
    from tabkit.nn.kv_cache import KVCache, LayerInputCache

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA autocast required")
    dtype = torch.float16 if device == "cuda" else torch.bfloat16
    encoder = Encoder(2, 32, 4, 64, zero_init=False).to(device).eval()
    encoder.blocks[0].norm1.bias.fill_(0.5)
    rows = torch.randn(2, 19, 32, device=device) + 5
    query = torch.randn(2, 5, 32, device=device)
    inputs, kv = LayerInputCache(), KVCache()

    def predict(cache):
        return encoder.forward_with_cache(query, cache, use_cache=True, store_cache=False)

    with torch.autocast(device, dtype):
        for cache in (inputs, kv):
            encoder.forward_with_cache(rows, cache, train_size=rows.size(1))
        stored, _ = inputs.replay(0)
        assert stored.nbytes == rows.nbytes // 2
        torch.testing.assert_close(stored, encoder.blocks[0].norm1(rows).to(dtype), rtol=0, atol=0)
        expected = predict(kv)
        torch.testing.assert_close(predict(inputs), expected)
        with projection_window():
            torch.testing.assert_close(predict(inputs), expected)

    # A full-precision replay should only have to widen the stored inputs.
    widened = LayerInputCache(tree_map_only(torch.Tensor, torch.Tensor.float, inputs.kv))
    torch.testing.assert_close(predict(inputs), predict(widened))
    full = LayerInputCache()
    encoder.forward_with_cache(rows, full, train_size=rows.size(1))
    assert full.replay(0)[0].dtype == rows.dtype
    expected = predict(full)
    full.store(0, rows)  # Earlier snapshots kept the raw hidden state.
    torch.testing.assert_close(predict(full), expected)


def test_release_scaler_preserves_numpy_reductions():
    from tabkit.preprocessing.sklearn import CustomStandardScaler

    rng = np.random.default_rng(7)
    x = (100 + rng.normal(size=(1025, 7))).astype(np.float32)
    scaler = CustomStandardScaler().fit(x)
    np.testing.assert_array_equal(scaler.mean_, x.mean(axis=0))
    np.testing.assert_array_equal(scaler.scale_, x.std(axis=0) + 1e-6)


@pytest.mark.parametrize("interleaved", [False, True])
def test_row_rope_cuda_autocast(interleaved):
    from tabkit.nn.rotary import RotaryEmbedding

    if not torch.cuda.is_available():
        pytest.skip("CUDA autocast required")
    rope = RotaryEmbedding(16, theta=100_000, interleaved=interleaved).cuda()
    x = torch.randn(2, 129, 3, 16, device="cuda", dtype=torch.float16).transpose(1, 2)
    positions = torch.arange(x.size(-2), device=x.device, dtype=x.dtype).float()
    with torch.autocast("cuda", torch.float16, enabled=not interleaved):
        angles = torch.einsum("i,j->ij", positions, rope.freqs)
    if interleaved:
        angles = angles.repeat_interleave(2, dim=-1)
        rotated = torch.stack((-x[..., 1::2], x[..., ::2]), -1).flatten(-2)
    else:
        angles = torch.cat([angles, angles], -1)
        left, right = x.chunk(2, dim=-1)
        rotated = torch.cat([-right, left], -1)
    expected = (x * angles.cos() + rotated * angles.sin()).to(x.dtype)
    with torch.autocast("cuda", torch.float16):
        for backend in ("torch", "auto"):
            rope.rotary_backend = backend
            with torch.inference_mode():
                result = rope.rotate_queries_or_keys(x)
            torch.testing.assert_close(result, expected, rtol=0, atol=0, check_stride=True)


def test_sdm_rope_keeps_long_positions_in_fp32():
    from tabkit.nn.rotary import RotaryEmbedding

    rope = RotaryEmbedding(16, theta=100_000, interleaved=False)
    rope.sdm_numerics = True
    x = torch.randn(2, 2051, 16, dtype=torch.float16)
    angles = torch.arange(x.size(-2), dtype=torch.float32)[:, None] * rope.freqs
    cos, sin = angles.cos().half(), angles.sin().half()
    left, right = x.chunk(2, -1)
    expected = torch.cat((left * cos - right * sin, right * cos + left * sin), -1)
    torch.testing.assert_close(rope.rotate_queries_or_keys(x), expected, rtol=0, atol=0)


def test_sdm_scaling_projects_tokens_before_transposing_heads():
    from tabkit.models._tabicl_shared.layers.ssmax import QASSMaxMLP

    scaling = QASSMaxMLP(4, 16, elementwise=True).half()
    scaling.sdm_numerics = True
    torch.nn.init.normal_(scaling.query_mlp[-1].weight, std=0.2)
    query = torch.randn(2, 39, 4, 16, dtype=torch.float16)
    scale = scaling.base_mlp(torch.tensor([[37.0]]).log().half()).reshape(4, 16)
    expected = (query * scale) * (1 + scaling.query_mlp(query).tanh())
    actual = scaling(query.transpose(1, 2), 37).transpose(1, 2)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("amp", [False, True])
def test_frozen_icl_projections_match_parameter_leaves(amp):
    from copy import deepcopy
    from tabkit.models._tabicl_shared.layers.blocks import (
        MultiheadAttentionBlock,
    )

    if not torch.cuda.is_available():
        pytest.skip("CUDA projection dispatch required")
    block = (
        MultiheadAttentionBlock(
            128, 4, 256, ssmax="qassmax-mlp-elementwise", zero_init=False
        )
        .cuda()
        .eval()
    )
    # Released checkpoints have active query modulation.
    torch.nn.init.normal_(block.attn.ssmax_layer.query_mlp[-1].weight, std=0.1)
    frozen = deepcopy(block).requires_grad_(False)
    rows = torch.randn(4, 769, 128, device="cuda")
    with torch.no_grad(), torch.autocast("cuda", torch.float16, enabled=amp):
        expected = block(rows, train_size=513)
        torch.testing.assert_close(
            frozen(rows, train_size=513), expected, rtol=0, atol=0
        )


def table(classes):
    rng = np.random.default_rng(311)
    frame = pd.DataFrame(
        {
            "value": rng.standard_t(3, 92),
            "label": pd.Categorical(np.resize(["cat", "dog", None, "bird"], 92)),
            "id": np.arange(92) % 15,
            "constant": 1.0,
        }
    )
    frame.loc[::11, "value"] = np.nan
    x, query = frame.iloc[:79], frame.iloc[79:].copy()
    query["label"] = query.label.cat.add_categories(["unseen"])
    query.loc[query.index[0], "label"] = "unseen"
    y = (
        np.array([f"label-{i % classes}" for i in range(len(x))])
        if classes
        else rng.normal(size=len(x))
    )
    return x, y, query


@pytest.mark.parametrize("numerics", ["sdm", "tabicl"])
def test_v1_common_feature_order_and_checkpoint(tmp_path, block_model_sdks, numerics):
    block_model_sdks("tabicl")
    torch.manual_seed(7)
    config = tk.TabICLConfig(
        architecture=small_icl_architecture(embed_dim=16, icl_num_blocks=1),
        num_estimators=8,
        estimator_batch_size=4,
        seed=42,
        forward_numerics=numerics,
        preprocessing=tk.PreprocessingConfig(
            transforms=("identity",), repeat_short_ensemble=True
        ),
    )
    factory = tk.AutoModelForTabClassification
    head = factory.from_config(config).eval()
    head.save_pretrained(tmp_path)
    restored = factory.from_pretrained(tmp_path).eval()
    x, y, q = table(3)
    with head.prepare_support(x, y) as support, restored.prepare_context(x, y, cache_mode="auto") as cache:
        assert cache.kind == "repr" and cache.cache_bytes > 0
        np.testing.assert_allclose(
            cache.predict(q).probabilities,
            support.predict(q).probabilities,
            atol=2e-5,
            rtol=2e-5,
        )
    weights = tmp_path / "v1.ckpt"
    torch.save(
        {"config": config.architecture, "state_dict": head.network.state_dict()},
        weights,
    )
    estimator = factory.from_name(
        "TabICL",
        model_path=weights,
        device="cpu",
        seed=42,
        num_estimators=8,
        estimator_batch_size=4,
        preprocessing=config.preprocessing,
        forward_numerics=numerics,
        attention_backend="chunked_sdpa",
        query_chunk_size=5,
    ).fit(x, y)
    np.testing.assert_allclose(
        estimator.predict_proba(q),
        restored.predict(tk.TabTask(x, y, q)).probabilities,
        atol=2e-5,
        rtol=2e-5,
    )
    with pytest.raises(ValueError, match="classification"):
        tk.TabICLConfig(task="regression")


def test_v2_view_batching_uses_full_row_width(monkeypatch):
    from types import SimpleNamespace

    from tabkit.models.tabicl_v2 import processing_tabicl_v2 as processing

    monkeypatch.setattr(processing, "workspace_budget", lambda *_: 64 << 30)
    encoder = SimpleNamespace(feature_group=True, embed_dim=128, reserve_cls_tokens=4)
    ctx = SimpleNamespace(
        network=SimpleNamespace(col_embedder=encoder),
        owner=SimpleNamespace(config=SimpleNamespace(num_estimators=8)),
        batch_size=8, device=torch.device("cuda"), shape=(2500, 500),
    )
    can_merge = processing.TabICLV2Context._can_merge_views
    assert can_merge(ctx)
    ctx.shape = (2500, 1774)
    assert not can_merge(ctx)
    ctx.shape = (2500, 35)
    encoder.feature_group = False
    assert not can_merge(ctx)


def _v2_checkpoint(tmp_path, task):
    architecture = small_icl_architecture(embed_dim=16, icl_num_blocks=1, zero_init=False)
    if task == "regression":
        architecture["num_quantiles"] = 19
    config = tk.TabICLV2Config(task=task, architecture=architecture)
    factory = task_factory(task)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        head = factory.from_config(config)
    path = tmp_path / "v2.ckpt"
    torch.save(
        {"config": config.architecture, "state_dict": head.network.state_dict()}, path
    )
    return path


@pytest.mark.tabarena_cpu
@pytest.mark.parametrize("task,cached", [("classification", False), ("regression", True)])
def test_v2_tabarena_network_ownership_and_numerics(tmp_path, task, cached):
    pytest.importorskip("autogluon.tabular")
    from tabkit.integrations.tabarena import NativeTabArenaModel

    classification = task == "classification"
    adapter = NativeTabArenaModel(
        path=str(tmp_path), name="TabICLv2",
        problem_type="binary" if classification else "regression",
        eval_metric="roc_auc" if classification else "root_mean_squared_error",
        hyperparameters={
            "model_name": "TabICLv2", "weights_dir": str(_v2_checkpoint(tmp_path, task)),
            "forward_numerics": "sdm" if cached else "tabicl",
            "cache_device": "cpu_members", "cache_context": cached,
            "num_estimators": 2, "estimator_batch_size": 1,
        },
    )
    x = pd.DataFrame({"value": np.arange(24, dtype=float), "kind": pd.Categorical(["a", "b"] * 12)})
    y = pd.Series(np.arange(len(x)) % 2 if classification else np.sin(x.value))
    adapter.fit(X=x, y=y, num_cpus=2, num_gpus=0)
    head, context = adapter.model.head, adapter.model.context
    assert context.kind == ("repr" if cached else "support")
    assert (context._state.network is head.network) == (not cached)
    with head.prepare_support(x, y) as public:
        assert public._state.network is not head.network
    expected = adapter.predict_proba(x.iloc[:4])
    restored = NativeTabArenaModel.load(adapter.save())
    assert restored.model.head.network.row_interactor.tf_row.rope.sdm_numerics == cached
    np.testing.assert_array_equal(restored.predict_proba(x.iloc[:4]), expected)


def test_v2_estimator_regression_point_and_quantiles(tmp_path):
    path = _v2_checkpoint(tmp_path, "regression")
    x, y, query = table(0)
    model = tk.AutoModelForTabRegression.from_name(
        "TabICLv2", weights=path, device="cpu", n_estimators=2, query_batch_size=5
    ).fit(x, y)
    dist = model.predict_distribution(query[query.columns[::-1]], levels=(0.2, 0.8))
    np.testing.assert_allclose(dist.mean, model.predict(query), atol=1e-5)
    bounds = dist.interval(0.2, 0.8)
    assert bounds.shape == (len(query), 2) and np.isfinite(bounds).all()
    assert np.all(bounds[:, 0] <= bounds[:, 1])
    members = model.predict_members(query)
    assert members.kind == "standardized_quantiles"
    assert members.values.shape == (2, len(query), len(members.metadata.levels))
    np.testing.assert_allclose(members.prediction, dist.mean, atol=1e-5)
    values = torch.tensor(query.value.to_numpy(), requires_grad=True)
    rows = tk.TabTensor.from_pandas(query[query.columns[::-1]])
    scores = model.predict_tensor(rows.with_numeric_columns({"value": values})).scores
    np.testing.assert_allclose(scores.detach(), dist.mean, atol=1e-5)
    grad, = torch.autograd.grad(scores.sum(), values)
    assert grad.isfinite().all() and grad.abs().max() > 0
    assert not grad[values.isnan()].count_nonzero()


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_cached_tabicl_windows_reuse_groups_and_preserve_row_order(tmp_path, task, monkeypatch):
    import pickle

    from tabkit.member_cache import record_member_transfers

    x, y, query = table(3 if task == "classification" else 0)
    options = dict(
        task=task, device="cpu", weights=_v2_checkpoint(tmp_path, task),
        num_estimators=5, member_batch_size=2, query_batch_size=3, cache_device="cpu_members",
    )
    model = tk.AutoModel.from_name("TabICLv2", **options).fit(x, y)
    reference = (model.predict_proba if task == "classification" else model.predict)(query)
    # Split the column and ICL stages inside each member group, including during cache writes.
    model = tk.AutoModel.from_name(
        "TabICLv2", context_options={"memory_budget_mb": 144}, **options,
    ).fit(x, y)
    model = pickle.loads(pickle.dumps(model))
    predict = model.predict_proba if task == "classification" else model.predict
    expected = np.concatenate([predict(query.iloc[i:i + 3]) for i in range(0, len(query), 3)])
    np.testing.assert_allclose(expected, reference, rtol=1e-5, atol=1e-5)
    for width, passes in ((6, 3), (15, 1)):
        monkeypatch.setattr("tabkit.batching.query_window_size", lambda *a, **kw: width)
        with record_member_transfers() as stats:
            actual = predict(query)
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)
        assert stats.reads == passes * model.cache_info().transfer_groups


def test_mixed_tensor_views_keep_support_order_across_fits(tmp_path, monkeypatch):
    x, y, q = table(0)
    model = tk.AutoModelForTabRegression.from_name(
        "TabICLv2", weights=_v2_checkpoint(tmp_path, "regression"), device="cpu",
        num_estimators=2, preprocessing={"backend": "torch", "transforms": ["identity", "rank_gaussian"]},
    )
    expected = model.fit(x, y).predict(q)
    support, query = tk.TabTensor.from_pandas(x), tk.TabTensor.from_pandas(q.iloc[:, ::-1])
    for method in ("host_array", "numeric_array", "to_pandas"):
        monkeypatch.setattr(tk.TabTensor, method, lambda *_: pytest.fail("unexpected host conversion"))
    model.fit(support, y, offload="cpu")
    assert model.inference_info()["largest_fit_buffer_bytes"] > 0
    assert model.recipe.build().recipe.execution["offload"] == "cpu"
    np.testing.assert_allclose(model.predict(query), expected, atol=1e-5)
    np.testing.assert_allclose(model.predict_tensor(query).scores.detach(), expected, atol=1e-5)
    model.fit(support, y)
    assert model.inference_info().get("offload") is None


def test_v2_reuses_only_released_folds_and_batches_cached_views(tmp_path):
    path = _v2_checkpoint(tmp_path, "classification")
    x, y, query = table(3)

    def load(seed, cached=False, batch=8):
        return tk.load_inference_head(
            "TabICLv2", task="classification", shape=x.shape, num_classes=3,
            weights_dir=path, num_estimators=8, member_batch_size=batch, seed=seed,
            reuse_validation_network=True, cached=cached,
        )[0]

    first = load(1)
    tree = first.network
    del first
    second = load(2)
    assert second.network is tree and second.config.seed == 2
    concurrent = load(3)
    assert concurrent.network is not tree
    refit = load(2, cached=True)
    assert refit.network is not tree and refit.network is not concurrent.network
    separate = load(2, cached=True, batch=4)
    with refit.prepare_context(x, y) as merged, separate.prepare_context(x, y) as split:
        assert merged.max_query_group_size == 8 and split.max_query_group_size == 4
        np.testing.assert_allclose(
            merged.predict(query).probabilities, split.predict(query).probabilities,
            atol=2e-5, rtol=2e-5,
        )

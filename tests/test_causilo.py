"""Causilo checkpoints, grouped inference and cached contexts."""

import pickle
import weakref

import numpy as np
import pandas as pd
import pytest
import torch


@torch.inference_mode()
def test_column_attention_releases_update_before_feedforward():
    from tabkit.models.causilo_v1_5.nn.column import ColumnAttention

    layer = ColumnAttention(32, 4, 2, scale_query=False).eval()
    rows, context = torch.randn(2, 13, 32), torch.randn(2, 5, 32)
    updates = []

    def track(_, inputs, output):
        updates.append(weakref.ref(output))

    def check(_, inputs):
        assert updates[-1]() is None

    with layer.attention.output.register_forward_hook(track), layer.feedforward.register_forward_pre_hook(check):
        direct = layer(rows, context)
        encoded, kv = layer.prefill(rows, context)
        replayed = layer.query(rows, kv)
    assert len(updates) == 3
    torch.testing.assert_close(encoded, direct)
    torch.testing.assert_close(replayed, direct)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
def test_large_attention_grid_packs_latents_and_preserves_hooks():
    pytest.importorskip("triton")
    if torch.version.cuda is None or torch.cuda.get_device_capability() < (8, 0):
        pytest.skip("requires NVIDIA compute capability 8.0+")
    from tabkit.models.causilo_v1_5.nn.layers.normalization import attention_input
    from tabkit.nn._backends import fused_kernels
    from tabkit.nn.rmsnorm import record_rmsnorm_backends

    norm = torch.nn.RMSNorm(256, eps=1e-5, device="cuda").eval()
    features = torch.randn(2, 1024, 36, 256, device="cuda")[:, :, 4:]
    columns = features.transpose(1, 2)
    prefix = torch.randn(2, 1024, 4, 256, device="cuda")
    with record_rmsnorm_backends() as seen:
        expected = attention_input(norm, features, prefix=prefix)
        with fused_kernels("auto"):
            assert not seen
            attention_input(norm, columns[..., :-1, :])
            assert not seen
            actual = attention_input(norm, features, prefix=prefix)
            assert seen == {"triton"}
            torch.testing.assert_close(actual, expected)
            seen.clear()
            torch.testing.assert_close(attention_input(norm, columns), norm(columns))
            assert seen == {"triton"}
            seen.clear()
            with norm.register_forward_hook(lambda m, args, out: out.zero_()):
                hooked = attention_input(norm, features, prefix=prefix)
            assert not seen
            assert torch.equal(hooked[..., :4, :], prefix)
            assert not hooked[..., 4:, :].count_nonzero()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
def test_packed_key_normalization_keeps_values_and_replay_layout():
    pytest.importorskip("triton")
    if torch.version.cuda is None or torch.cuda.get_device_capability() < (8, 0):
        pytest.skip("requires NVIDIA compute capability 8.0+")
    from tabkit import record_inference
    from tabkit.models.causilo_v1_5.nn.layers.attention import Attention
    from tabkit.nn._backends import fused_kernels

    with torch.autocast("cuda"), record_inference() as trace:
        for width in (8, 16, 32, 64, 128):
            layer = Attention(4 * width, 4, scale_query=False).cuda().eval()
            rows = torch.randn(2, 19, 4 * width, device="cuda")
            query = rows[:, :3]
            ref_q, ref = layer.project(query, rows)
            with fused_kernels("auto"):
                q, pair = layer.project(query, rows)
                replay = layer.prepare_context(rows, contiguous=True)
            torch.testing.assert_close(q, ref_q)
            for result in (pair, replay):
                assert result.key.untyped_storage().data_ptr() == result.value.untyped_storage().data_ptr()
                torch.testing.assert_close(result.key, ref.key)
                assert torch.equal(result.value, ref.value)
    assert trace.operator_backends["packed_k_norm"] == {"triton"}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("representation", [True, False])
def test_ordered_layer_replay_shares_slots_and_counts_bytes(monkeypatch, representation):
    from tabkit.member_cache import record_member_transfers
    from tabkit.models._causilo_shared.cache import KVPair, LayerInput
    from tabkit.models.causilo_v1_5.execution.chunks import CacheRunner
    from tabkit.models.causilo_v1_5.execution.memory import Stage, Workload
    from tabkit.models.causilo_v1_5.nn.cache import BlockCache

    monkeypatch.setattr("tabkit.models.causilo_v1_5.execution.transfers._MIN_LAYER_BYTES", 1)
    rows = torch.zeros(1, 3, 16, device="cuda")
    workload = Workload(Stage.PREDICTION, 3, 16, 7)
    cache = BlockCache()
    for i in reversed(range(5)):
        state = torch.full((1, 7, 16), float(i), pin_memory=True)
        scale = torch.full((1, 1, 1, 1), float(i + 1), pin_memory=True)
        key = state.unsqueeze(1)
        cache.layers[i] = LayerInput(state, scale) if representation else KVPair(key, -key, scale)

    def consume(query, layers):
        slots = set()
        outputs = []
        for layer in layers:
            assert all(t.is_cuda for t in layer.tensors)
            slots.add(layer.tensors[0].data_ptr())
            outputs.append(torch.stack([t.mean() for t in layer.tensors]))
        assert len(slots) == 2
        return torch.stack(outputs)

    with record_member_transfers() as transfers:
        result = CacheRunner(rows.device).query(consume, rows, cache, workload, stream_layers=True)
    assert transfers.groups == 0
    assert transfers.nbytes == sum(layer.nbytes for layer in cache.layers.values())
    assert transfers.pinned_bytes == sum(
        t.nbytes for layer in cache.layers.values() for t in layer.tensors if t.is_pinned()
    )
    with record_member_transfers() as bounded:
        expected = torch.stack([
            torch.stack([t.mean() for t in layer.tensors])
            for layer in cache.staged(rows.device, prefetch=False)
        ])
    assert bounded == transfers
    torch.testing.assert_close(result, expected)


def test_recompute_retries_only_the_failed_tile(monkeypatch):
    from tabkit.models.causilo_v1_5.execution.recompute import RecomputeRunner

    runner = RecomputeRunner(torch.nn.Linear(1, 1))
    monkeypatch.setattr(runner, "_limit", lambda total, per_item, pending: 4)
    source = torch.arange(9)[None, :]
    calls = []

    def encode(rows):
        calls.append((rows.start, rows.stop))
        if rows.start == 4 and rows.stop > 6:
            raise torch.cuda.OutOfMemoryError
        return source[:, rows]

    output = runner._map(9, 1, encode, pending=0)
    torch.testing.assert_close(output, source)
    assert calls == [(0, 4), (4, 8), (4, 6), (6, 8), (8, 9)]


def test_bf16_output_projections_rebuild_when_unpickled():
    from tabkit.models.causilo_v1_5.nn.layers.feedforward import FeedForward

    layer = FeedForward(32, 2).eval()
    assert pickle.loads(pickle.dumps(layer))._output_weight_bf16 is None
    layer.prepare_bf16_output()
    weight = layer._output_weight_bf16
    artifact = layer.__getstate__()
    assert artifact["_buffers"]["_output_weight_bf16"] is None
    assert artifact["_buffers"]["_output_bias_bf16"] is None
    assert layer._output_weight_bf16 is weight
    restored = pickle.loads(pickle.dumps(layer))
    torch.testing.assert_close(restored._output_weight_bf16, weight, rtol=0, atol=0)
    torch.testing.assert_close(restored._output_bias_bf16, layer._output_bias_bf16, rtol=0, atol=0)
    assert restored.has_current_bf16_output()
    weight.add_(1)
    assert not layer.has_current_bf16_output()
    edited = pickle.loads(pickle.dumps(layer))
    torch.testing.assert_close(edited._output_weight_bf16, weight, rtol=0, atol=0)


def tables(task):
    rng = np.random.default_rng(123)
    x = pd.DataFrame(
        {
            "a": rng.normal(size=47),
            "b": rng.normal(size=47),
            "label": pd.Categorical(np.resize(["red", "blue", None], 47)),
        }
    )
    x.loc[[3, 41], "a"] = np.nan
    q = x.iloc[40:].copy()
    q["label"] = q.label.cat.add_categories(["green"])
    q.loc[40, "label"] = "green"
    y = (
        np.resize(["cat", "dog", "bird"], 40)
        if task == "classification"
        else rng.normal(size=40)
    )
    return x.iloc[:40], y, q


@pytest.mark.parametrize("version", ["1.0", "1.5"])
def test_native_checkpoint_roundtrip_and_cached_context(version, tmp_path, monkeypatch):
    """Exercise raw forward, a grouped cache and persisted configuration without downloads."""
    from tabkit import AutoConfig, AutoModelForTabClassification as Auto

    name = "Causilo" if version == "1.0" else "Causilo-1.5"
    if version == "1.0":
        dimensions = dict(
            task="classification",
            width=16,
            expansion=2,
            group_size=3,
            frequencies=4,
            column_latents=4,
            column_heads=2,
            column_depths=[1, 1],
            row_heads=2,
            row_latents=2,
            row_depths=[1, 1],
            prediction_heads=2,
            prediction_depth=2,
            outputs=10,
        )
    else:
        dimensions = dict(width=16, column_depth=1, prediction_depth=2, max_classes=10)
    head = Auto.from_config(
        AutoConfig.for_model(
            name,
            interface="native",
            network=dimensions,
            num_estimators=2,
            member_batch_size=2,
        )
    ).eval()
    from tabkit.inference import inference_preset

    cost = inference_preset(name).serving_batch_sizing(
        head, (128, 5), 3, torch.device("cpu"),
    )
    assert cost.members(4, 2 * cost.fit_per_member) == 2
    budget = 2 * cost.query_fixed_per_member + 31 * (
        2 * cost.query_per_member_row + cost.query_output_per_row
    )
    assert cost.queries(2, budget) == 31
    if version == "1.0":
        # The retained training context is charged once per member group.
        assert cost.query_fixed_per_member > cost.query_per_member_row
    x, y, q = tables("classification")
    with torch.inference_mode():
        tensor = torch.zeros((2, 9, 4))
        labels = torch.zeros((2, 6))
        expected = head(tensor, labels)
        assert expected.shape == (2, 3, 10) and expected.isfinite().all()
        head.save_pretrained(tmp_path)
        from tabkit.nn import attention

        seen = set()

        def observe(q, k, v, *, query_scale, **options):
            seen.add(options["site"])
            assert query_scale is not None and query_scale.shape == (*q.shape[:2], 1, 1)
            return attention.chunked_sdpa(q, k, v, **options)

        monkeypatch.setattr(attention, "_BACKENDS", attention._BACKENDS.copy())
        attention.register_attention_backend(
            "observe_icl", observe, compute_precision="fp8", query_scale_source="support"
        )
        restored = Auto.from_pretrained(
            tmp_path, attention_backend={"icl": "observe_icl"}, attention_chunk_size=2
        )
        torch.testing.assert_close(restored(tensor, labels), expected)
        assert seen == {f"{head.config.model_type}.icl.rows"}
        _check_tiled_support_calibration(restored.network, version, monkeypatch)
        seen.clear()
        with (
            head.prepare_support(x, y) as support,
            restored.prepare_context(x, y, stream_from_cpu=True) as cached,
            restored.prepare_context(x, y, cache_content="kv", stream_from_cpu=True) as projected,
        ):
            assert cached.kind == "repr" and projected.kind == "kv"
            assert 0 < cached.cache_bytes < projected.cache_bytes
            compact = Auto.from_pretrained(
                tmp_path, attention_backend="observe_icl", kv_cache_format="fp8_per_head_centered"
            )
            with compact.prepare_context(x, y, stream_from_cpu=True) as quantized:
                assert quantized.kind == "kv" and quantized.cache_bytes < projected.cache_bytes
                assert np.isfinite(quantized.predict(q).probabilities).all()
            actual = cached.predict(q).probabilities
            np.testing.assert_allclose(actual, support.predict(q).probabilities, atol=1e-5)
            np.testing.assert_allclose(actual, projected.predict(q).probabilities, atol=1e-5)
            assert seen == {f"{head.config.model_type}.icl.rows"}

    from tabkit import TabTensor

    with head.prepare_context(x, y, stream_from_cpu=True) as fitted:
        numeric = torch.tensor(q["b"].to_numpy(), requires_grad=True)
        query = TabTensor.from_pandas(q).with_numeric_columns({"b": numeric})
        scores = fitted.predict_tensor(query).scores
        np.testing.assert_allclose(scores.detach(), actual, atol=1e-5)
        grad, = torch.autograd.grad(scores[0, 0], numeric)
        assert grad.isfinite().all() and grad[0] != 0 and not grad[1:].count_nonzero()


def _check_tiled_support_calibration(network, version, monkeypatch):
    """Q scales use the full context length and a per-head maximum across all tiles."""
    block = network.prediction.layers[0]
    support = torch.randn(1, 13, block.attention.width)
    expected = block.prepare(support).query_scale
    assert expected is not None
    if version == "1.0":
        from tabkit.models.causilo.execution.recompute import RecomputeRunner

        runner = RecomputeRunner(network, torch.device("cpu"))
        monkeypatch.setattr(runner, "_limit", lambda *a, **kw: 5)
        actual = [runner._context(block, support)]
    else:
        from tabkit.models.causilo_v1_5.execution.recompute import RecomputeRunner

        runner = RecomputeRunner(network)
        runner.context_rows = support.size(1)
        monkeypatch.setattr(runner, "_limit", lambda *a, **kw: 5)
        actual = [runner._prediction_state(block, support, inputs=b) for b in (True, False)]
    for state in actual:
        torch.testing.assert_close(state.query_scale, expected)


@pytest.mark.parametrize("classes", [3, 12])
def test_cached_code_or_member_group_serves_whole_window(classes, monkeypatch):
    from tabkit import AutoConfig, AutoModelForTabClassification as Auto

    head = Auto.from_config(AutoConfig.for_model(
        "Causilo-1.5", interface="native",
        network=dict(width=16, column_depth=1, prediction_depth=1, max_classes=10),
        num_estimators=2, member_batch_size=1,
    )).eval()
    x, _, q = tables("classification")
    with head.prepare_context(x, np.arange(len(x)) % classes, stream_from_cpu=True) as ctx:
        expected = np.concatenate([ctx.predict(q.iloc[i:i+2]).probabilities for i in range(0, len(q), 2)])
        cache, = ctx._state.groups
        original = cache.iter_on
        passes = []

        def counted(device):
            passes.append(device)
            yield from original(device)

        monkeypatch.setattr(cache, "iter_on", counted)
        for _ in range(2):
            actual = ctx.predict(q, query_batch_size=2).probabilities
            np.testing.assert_array_equal(actual, expected)
        assert len(passes) == 2


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_sampled_members_reuse_one_staging_pass_per_window(task, monkeypatch):
    import tabkit as tk
    from tabkit.member_cache import record_member_transfers

    classifier = task == "classification"
    network = dict(width=16, column_depth=1, prediction_depth=2, max_classes=10 if classifier else 0)
    config = tk.AutoConfig.for_model(
        "Causilo-1.5", interface="native", task=task, network=network, num_estimators=4
    )
    factory = tk.AutoModelForTabClassification if classifier else tk.AutoModelForTabRegression
    head = factory.from_config(config).eval()
    x, y, q = tables(task)
    with head.prepare_context(x, y, stream_from_cpu=True, max_context=21) as cache:
        assert cache.uses_query_windows
        expected = cache.predict(q)
        with pickle.loads(pickle.dumps(cache)) as restored:
            for budget, reads in [(64 << 20, 4), (0, 12)]:
                monkeypatch.setattr("tabkit.batching.host_query_budget", lambda: budget)
                with record_member_transfers() as transfers:
                    result = restored.predict(q, query_batch_size=3)
                # Distribution queries evaluate the mean and quantile grids separately.
                assert transfers.reads == reads * (1 if classifier else 2)
                if classifier:
                    np.testing.assert_allclose(result.probabilities, expected.probabilities, atol=1e-5)
                else:
                    np.testing.assert_allclose(result.mean, expected.mean, atol=1e-5)
                    np.testing.assert_allclose(result.quantiles, expected.quantiles, atol=1e-5)

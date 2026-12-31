"""EXAONE 1.5 support replay across cache layouts and uneven groups."""

import numpy as np
import pandas as pd
import pytest
import torch
from tiny_models import mixed_table, small_config, task_factory

import tabkit as tk
from tabkit.batching import query_batch_limit, query_member_limit
from tabkit.member_cache import record_member_transfers
from tabkit.models.exaone_tabular_v1_5 import processing_exaone_tabular_v1_5 as processing


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
def test_fused_cells_match_mixed_columns_and_cached_ranks():
    pytest.importorskip("triton")
    if torch.version.cuda is None or torch.cuda.get_device_capability() < (8, 0):
        pytest.skip("requires NVIDIA compute capability 8.0+")
    from tabkit.models.exaone_tabular_v1_5.layers import CellEncoder, column_statistics

    torch.manual_seed(23)
    config = tk.AutoConfig.for_model("exaone_tabular_v1_5", interface="native")
    x = torch.randn(2, 7, 49, device="cuda").transpose(1, 2)
    x[:, :, 1] = torch.nan
    x[:, ::3, 2] = torch.inf
    x[:, :, 3].round_()
    x[:, 35:, 3] *= 4
    flags = torch.tensor([[True, False, False, True, False, True, False]], device=x.device).expand(2, -1)
    stats = column_statistics(x[:, :35])
    with torch.autocast("cuda"), tk.record_inference() as trace:
        for labels in (1, 10):
            layer = CellEncoder(config, labels).cuda().eval()
            y = torch.randn(2, 35, device=x.device) if labels == 1 else torch.randint(10, (2, 35), device=x.device)
            for rows, target in ((x, y), (x[:, 35:], None)):
                layer.fused_backend = "torch"
                expected = layer(rows, target, flags, stats, 35)
                layer.fused_backend = "auto"
                actual = layer(rows, target, flags, stats, 35)
                torch.testing.assert_close(actual, expected, atol=0.002, rtol=0.002)
    assert trace.operator_backends["cell_embedding"] == {"triton", "torch"}


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_support_and_compact_cache_replay(monkeypatch, task):
    torch.manual_seed(17)
    name = "EXAONE-Tabular-1.5"
    factory = task_factory(task)
    head = factory.from_name(
        name, interface="native", num_estimators=3, member_batch_size=2,
        cache_traversal="member_first", **small_config(name),
    ).eval()
    x, y, query = mixed_table(task)
    if task == "classification":
        y = np.arange(len(x)) % 12

    def predict(context):
        output = context.predict(query)
        if task == "classification":
            np.testing.assert_array_equal(output.classes, np.arange(12))
            np.testing.assert_allclose(output.probabilities.sum(1), 1, atol=1e-6)
            return output.probabilities
        return output

    with head.prepare_support(x, y) as support:
        expected = predict(support)
    sizes = []
    for budget in (1 << 30, 1):
        monkeypatch.setattr(processing, "host_memory_budget", lambda budget=budget: budget)
        with head.prepare_context(x, y, stream_from_cpu=True) as cache, query_batch_limit(3):
            sizes.append(cache.cache_bytes)
            a = torch.tensor(query["a"].values, requires_grad=True)
            table = tk.TabTensor.from_pandas(query).with_numeric_columns({"a": a})
            scores = cache.predict_tensor(table).scores
            np.testing.assert_allclose(scores.detach(), expected, rtol=2e-5, atol=2e-5)
            grad, = torch.autograd.grad(scores.flatten()[0], a)
            assert grad.isfinite().all() and grad[0] != 0
            np.testing.assert_allclose(predict(cache), expected, rtol=2e-5, atol=2e-5)
    assert 0 < sizes[1] < sizes[0]


def test_early_layer_readout_skips_recomputed_support(monkeypatch):
    from tabkit.modeling_outputs import capture_readout

    name = "EXAONE-Tabular-1.5"
    head = tk.AutoModelForTabClassification.from_name(
        name, interface="native", member_transforms=("robust",), **small_config(name),
    ).eval()
    x, y, query = mixed_table("classification")
    parts = []
    for budget in (1 << 30, 1):
        monkeypatch.setattr(processing, "host_memory_budget", lambda budget=budget: budget)
        with head.prepare_context(x, y) as cache, capture_readout(
            head, (head,), 0, len(query), len(x)
        ) as captured:
            cache.predict(query)
            parts.append(np.concatenate(captured))
    np.testing.assert_allclose(parts[0], parts[1], atol=1e-6)


def test_mixed_tensor_features_match_fitted_dataframe(monkeypatch):
    from tabkit.models.exaone_tabular_v1_5.inference import preset
    from tabkit.models.exaone_tabular_v1_5.recipe import FeatureMap
    from tabkit.task import TabSchema

    frame = pd.DataFrame({
        "numeric": np.linspace(1, 2, 160),
        "low": [0.0, 1.0, 2.0, np.nan] * 40,
        "single": [0.0, np.nan] * 80,
        "id": pd.Categorical([f"k{i % 60}" for i in range(160)]),
    })
    query = pd.DataFrame({
        "numeric": [1.5, np.nan, 0.1], "low": [2, 0, 4],
        "single": [np.nan, 0, 1], "id": ["k2", None, "new"],
    })
    monkeypatch.setattr(tk.TabTensor, "to_pandas", lambda *_: pytest.fail("unexpected DataFrame"))
    monkeypatch.setattr(tk.TabTensor, "numeric_array", lambda *_: pytest.fail("unexpected host array"))

    def features(support, rows):
        categorical = preset().categorical_columns(support)
        assert categorical == ("single", "id")
        schema, _ = TabSchema.fit(support, categorical, preserve_tensor=True)
        mapping = FeatureMap(support, schema)
        return mapping.apply(support, "cpu", fit=True), mapping.apply(rows, "cpu")

    expected = features(frame, query)
    actual = features(tk.TabTensor.from_pandas(frame), tk.TabTensor.from_pandas(query))
    torch.testing.assert_close(actual, expected, equal_nan=True)


def test_custom_feature_views_keep_the_member_cache():
    name = "EXAONE-Tabular-1.5"
    head = tk.AutoModelForTabClassification.from_name(
        name, interface="native", num_estimators=2, **small_config(name),
        preprocessing=tk.PreprocessingConfig(transforms=("identity", "robust")),
    ).eval()
    x, y, query = mixed_table("classification")
    with head.prepare_context(x, y, stream_from_cpu=True) as cached, head.prepare_support(x, y) as support:
        assert cached.kind == "repr" and cached.cache_bytes > 0
        np.testing.assert_allclose(
            cached.predict(query).probabilities, support.predict(query).probabilities, atol=2e-5,
        )


@pytest.mark.parametrize("compact", [False, True])
def test_shared_projections_end_at_group_and_request_boundaries(monkeypatch, compact):
    name = "EXAONE-Tabular-1.5"
    head = tk.AutoModelForTabClassification.from_name(
        name, interface="native", num_estimators=5, member_batch_size=3,
        cache_traversal="member_first", **small_config(name),
    ).eval()
    x, y, query = mixed_table("classification")
    monkeypatch.setattr(processing, "host_memory_budget", lambda: 1 if compact else 1 << 30)
    with head.prepare_context(x, y, stream_from_cpu=True) as context:
        expected = context.predict(query).probabilities
        before = context.cache_bytes
        calls = []

        def track(block):
            project = block.project_kv

            def counted(rows):
                calls.append(block.site)
                return project(rows)

            monkeypatch.setattr(block, "project_kv", counted)

        track(head.network.context[0])
        track(head.network.column[0].spread)
        with query_member_limit(2):
            for _ in range(2):
                calls.clear()
                with record_member_transfers() as transfers:
                    result = context.predict(query, query_batch_size=1)
                assert transfers.reads == 2
                np.testing.assert_allclose(result.probabilities, expected, atol=2e-5)
                # Two transfers (3 + 2), three compute groups (2 + 1 + 2), four query slices.
                assert calls.count(head.network.context[0].site) == 3
                assert calls.count(head.network.column[0].spread.site) == 3
                assert context.cache_bytes == before


@pytest.mark.parametrize("batch", [1, 2])
def test_tiled_forward_and_offloaded_replay_match_differentiable_forward(monkeypatch, batch):
    import tabkit.fit_offload as staging
    from tabkit.models.exaone_tabular_v1_5 import layers, modeling_exaone_tabular_v1_5 as modeling

    torch.manual_seed(44)
    name = "EXAONE-Tabular-1.5"
    head = tk.AutoModelForTabClassification.from_name(
        name, interface="native", fused_backend="auto", rmsnorm_backend="auto", **small_config(name),
    ).eval()
    x = torch.randn(batch, 17, 7, requires_grad=True)
    original = x.detach().clone()
    flags = torch.rand(batch, 7) > 0.5
    y = torch.randint(3, (batch, 11))
    expected = head(x, y, flags)
    # Exercise partial tiles, including one crossing the support/query boundary.
    monkeypatch.setattr(layers, "CELL_TILE_SIZE", 64)
    monkeypatch.setattr(modeling, "COLUMN_TILE_SIZE", 101)
    monkeypatch.setattr(modeling, "ROW_TILE_SIZE", 60)
    monkeypatch.setattr(staging, "fit_chunk_bytes", lambda _: 4096)
    with torch.no_grad():
        actual = head(x, y, flags)
        with staging.fit_offload("cpu", x.device) as info:
            state = head.encode_support(x[:, :11], y, flags)
        replay = head.decode_query(x[:, 11:], state)
    assert info["largest_fit_buffer_bytes"] > 4096
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(replay, expected, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(x, original)
    expected[..., 0].sum().backward()
    assert torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0

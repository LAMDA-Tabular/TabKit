"""Budget, precision and cache replay for the shared encoder runner."""

import weakref

import numpy as np
import pytest
import torch

from tabkit.activation_offload import MemoryEstimator
from tabkit.fit_offload import fit_offload
from tabkit.nn.kv_cache import KVCache, KVCacheEntry, LayerInputCache, cache_projections
from tabkit.stage_batching import EncoderStages, StageRunner


@pytest.mark.parametrize("cache_type", [KVCache, LayerInputCache])
def test_stage_replays_uneven_cache_writes_with_a_different_batch_size(cache_type):
    stage = StageRunner("tf_icl", out_dim=3)
    rows = torch.arange(30.0).reshape(2, 5, 1, 3)
    inputs = {"rows": rows, "context": cache_type()}

    def store(rows, context):
        assert not context.is_populated()
        # A layer may release its temporary projection before the next layer runs.
        for index in range(2):
            part = rows + index
            ref = weakref.ref(part)
            if isinstance(context, LayerInputCache):
                context.store(index, part, normalized=True)
            else:
                context.kv[index] = KVCacheEntry(part.unsqueeze(-3), -part.unsqueeze(-3))
            del part
            assert ref() is None
        return rows

    def replay(rows, context):
        if isinstance(context, LayerInputCache):
            assert context.replay(0)[1].rows_normalized
            torch.testing.assert_close(context.replay(1)[0], rows + 1)
            return context.replay(0)[0]
        torch.testing.assert_close(context.kv[1].value.squeeze(-3), -(rows + 1))
        return context.kv[0].key.squeeze(-3)

    stage.configure(device="cpu", max_batch_cells=4)
    assert stage(store, inputs, discard_output=True) is None
    stage.configure(device="cpu", max_batch_cells=1)
    torch.testing.assert_close(stage(replay, inputs), rows)


def test_packed_layer_first_written_after_padded_columns():
    stage = StageRunner("tf_col", out_dim=4)
    stage.configure(device="cpu", max_batch_cells=6)
    rows = torch.arange(60.0).view(5, 3, 4)
    cache = KVCache()

    def project(rows):
        key = rows.unsqueeze(-3)
        pair = cache_projections((key, -key), "fp8_per_head", row_dim=-2)
        return KVCacheEntry(*pair, query_scale=key[..., :1, :1])

    def store(rows, context):
        context.kv[0] = KVCacheEntry(rows.unsqueeze(-3), rows.unsqueeze(-3))
        if rows[0, 0, 0] > 0:  # The first two columns have no second layer.
            context.kv[1] = project(rows)
        return rows

    stage(store, {"rows": rows, "context": cache})
    assert not cache.kv[1].key.data[:2].view(torch.uint8).any()
    expected = project(rows[2:])
    actual = cache[2:].kv[1]
    for found, reference in ((actual.key, expected.key), (actual.value, expected.value)):
        assert type(found) is type(reference)
        torch.testing.assert_close(found.data.view(torch.uint8), reference.data.view(torch.uint8))
        torch.testing.assert_close(found.scale, reference.scale)
    torch.testing.assert_close(actual.query_scale, expected.query_scale)


def test_stage_controls_precision_inside_outer_autocast():
    stage = StageRunner("tf_icl", out_dim=4)
    stage.configure(device="cpu", use_amp=False)
    x = torch.ones(2, 4, 4)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        assert (x @ x).dtype == torch.bfloat16
        assert stage(lambda x: x @ x, {"x": x}).dtype == torch.float32


def test_stage_budget_and_explicit_output_placement(tmp_path):
    values = torch.randn(5, 7, 4)
    # A budget between two and three columns forces an uneven last batch.
    budget = np.mean([
        MemoryEstimator.estimate_peak_mem(n, 7, "tf_col", include_inputs=False)
        for n in (2, 3)
    ]).item()
    config = EncoderStages.for_table(
        values.device, (7, 5), memory_budget_mb=512,
        offload_mode="disk", disk_offload_dir=str(tmp_path),
        inference_config={"COL_CONFIG": {"memory_budget_mb": budget, "disk_cleanup": False}},
    )
    assert config.ROW_CONFIG.memory_budget_mb == config.ICL_CONFIG.memory_budget_mb == 512
    assert config.ROW_CONFIG.offload is config.ICL_CONFIG.offload is None
    manager = StageRunner("tf_col", out_dim=4)
    manager.configure(**config.COL_CONFIG)
    calls = []

    def project(x):
        calls.append(len(x))
        return x.half()

    result = manager(project, inputs={"x": values})
    assert calls == [2, 2, 1]
    torch.testing.assert_close(result, values.half())
    assert next(tmp_path.glob("*.mmap")).stat().st_size == result.nbytes
    with pytest.raises(ValueError, match="offload"):
        manager.configure(device="cpu", offload="auto")
    with pytest.raises(TypeError, match="safety_factor"):
        config.update_from_dict({"ROW_CONFIG": {"safety_factor": 0.5}})
    with pytest.raises(ValueError, match="disk_offload_dir"):
        manager.configure(device="cpu", offload="disk")
    with pytest.raises(ValueError, match="memory_budget_mb"):
        manager.configure(device="cpu", memory_budget_mb=0)


def test_stage_propagates_allocation_failure_without_retry(monkeypatch):
    manager = StageRunner("tf_col", out_dim=4)
    manager.configure(device="cpu", use_amp=False, memory_budget_mb=144)
    values = torch.randn(20, 10, 4)
    calls = []

    def allocate(*args, **kwargs):
        calls.append(kwargs["device"])
        raise torch.OutOfMemoryError("stage allocation")

    cache = KVCache()

    def store(x, context):
        context.kv[0] = KVCacheEntry(x.unsqueeze(-3), x.unsqueeze(-3))
        return x

    monkeypatch.setattr(torch, "empty", allocate)
    with pytest.raises(torch.OutOfMemoryError, match="stage allocation"):
        manager(store, inputs={"x": values, "context": cache})
    assert calls == [values.device]
    assert not cache.is_populated()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA activation staging")
def test_fit_offload_keeps_stage_output_precision_on_cuda(monkeypatch):
    manager = StageRunner("tf_col", out_dim=4)
    manager.configure(device="cuda")
    monkeypatch.setattr("tabkit.activation_offload.fit_chunk_bytes", lambda _: 128)
    values = torch.randn(3, 5, 7, 4, device="cuda")
    with fit_offload("cpu", values.device):
        result = manager(lambda x: x.half(), inputs={"x": values})
    torch.testing.assert_close(result, values.half().cpu())

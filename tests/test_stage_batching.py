"""Budget, precision and cache replay for the shared encoder runner."""

import numpy as np
import pytest
import torch

from tabkit.activation_offload import MemoryEstimator
from tabkit.fit_offload import fit_offload
from tabkit.nn.kv_cache import KVCache, KVCacheEntry, LayerInputCache
from tabkit.stage_batching import EncoderStages, StageRunner


@pytest.mark.parametrize("cache_type", [KVCache, LayerInputCache])
def test_stage_replays_uneven_cache_writes_with_a_different_batch_size(cache_type):
    stage = StageRunner("tf_icl", out_dim=3)
    rows = torch.arange(30.0).reshape(2, 5, 1, 3)
    inputs = {"rows": rows, "context": cache_type()}

    def store(rows, context):
        assert not context.is_populated()
        if isinstance(context, LayerInputCache):
            context.store(0, rows)
        else:
            kv = rows.unsqueeze(-3)
            context.kv[0] = KVCacheEntry(kv, -kv)
        return rows

    def replay(rows, context):
        if isinstance(context, LayerInputCache):
            return context.replay(0)[0]
        torch.testing.assert_close(context.kv[0].value.squeeze(-3), -rows)
        return context.kv[0].key.squeeze(-3)

    stage.configure(device="cpu", max_batch_cells=4)
    assert stage(store, inputs, discard_output=True) is None
    stage.configure(device="cpu", max_batch_cells=1)
    torch.testing.assert_close(stage(replay, inputs), rows)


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

    monkeypatch.setattr(torch, "empty", allocate)
    with pytest.raises(torch.OutOfMemoryError, match="stage allocation"):
        manager(lambda x: x, inputs={"x": values})
    assert calls == [values.device]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA activation staging")
def test_fit_offload_keeps_stage_output_precision_on_cuda(monkeypatch):
    manager = StageRunner("tf_col", out_dim=4)
    manager.configure(device="cuda")
    monkeypatch.setattr("tabkit.activation_offload.fit_chunk_bytes", lambda _: 128)
    values = torch.randn(3, 5, 7, 4, device="cuda")
    with fit_offload("cpu", values.device):
        result = manager(lambda x: x.half(), inputs={"x": values})
    torch.testing.assert_close(result, values.half().cpu())

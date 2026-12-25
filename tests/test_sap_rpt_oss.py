"""SAP-RPT-OSS input handling, attention, text cache and checkpoint tests."""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from tabkit import (
    AutoModelForTabClassification,
    AutoModelForTabRegression,
    SAPRPTOSSConfig,
    TabTask,
)


FACTORIES = {
    "classification": AutoModelForTabClassification,
    "regression": AutoModelForTabRegression,
}


@pytest.mark.parametrize(
    "task,name", [("classification", "risk_level"), ("regression", "blood_pressure")]
)
def test_sap_fit_passes_series_name_to_backend(monkeypatch, task, name):
    from tabkit.inference.table import TabInference

    frame = pd.DataFrame(
        {"age": [23, 56], "TARGET": ["a", "b"], "TARGET_": [1, 2]}, index=[3, 9]
    )
    model = FACTORIES[task].from_name("SAP-RPT-OSS")
    values, expected = (
        (["low", "high"], [1, 0])
        if task == "classification"
        else ([104, 128], [104, 128])
    )
    received = []

    def capture(self, x, y):
        # The semantic encoder consumes column names and resets indices itself.
        pd.testing.assert_frame_equal(x, frame)
        if isinstance(y, pd.Series):
            pd.testing.assert_index_equal(x.index, y.index)
        received.append(y)

    monkeypatch.setattr(TabInference, "fit", capture)

    model.fit(frame, pd.Series(values, index=frame.index, name=name))
    model.fit(frame, np.asarray(values))

    assert received[0].name == name
    np.testing.assert_array_equal(received[0].to_numpy(), expected)
    assert isinstance(received[1], np.ndarray)
    np.testing.assert_array_equal(received[1], expected)


def test_text_caches_evict_independently():
    from tabkit.models.sap_rpt_oss.utils.lru_cache import LRU_Cache

    first = LRU_Cache(max_size=2)
    second = LRU_Cache(max_size=1)
    first["a"] = 1
    first["b"] = 2
    second["a"] = 3
    assert first["a"] == 1
    assert second["a"] == 3
    first["c"] = 4
    second["d"] = 5
    assert first["b"] is None
    assert first["a"] == 1
    assert second["a"] is None
    assert second["d"] == 5


@torch.inference_mode()
def test_small_cuda_batches_preserve_sap_attention(monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required to exercise the SAP inference batch limit")
    transformers = pytest.importorskip("transformers")
    from tabkit.models.sap_rpt_oss.layers.attention import TwoDimensionalAttentionLayer

    config = transformers.RobertaConfig(hidden_size=32, num_attention_heads=4, intermediate_size=64)
    layer = TwoDimensionalAttentionLayer(config).cuda().eval()
    values = torch.randn(11, 7, 32, generator=torch.Generator().manual_seed(9)).cuda()
    mask = torch.zeros((11, 11), device=values.device)
    mask[:, 7:] = -torch.inf
    expected = layer(values, mask)
    monkeypatch.setattr(layer, "MAX_INFERENCE_CELLS", 22)
    torch.testing.assert_close(layer(values, mask), expected, atol=2e-5, rtol=2e-4)


def local_weights(name):
    value = os.getenv(name)
    if not value:
        pytest.skip(f"Set {name} to run the SAP-RPT-OSS comparison")
    path = Path(value)
    assert path.exists(), path
    return path


def table(task):
    rng = np.random.default_rng(17)
    frame = pd.DataFrame({
        "hours per week": rng.normal(size=31),
        "account type": ["retail", "business", "public"] * 10 + ["new"],
        "start date": pd.date_range("2025-01-01", periods=31),
    })
    frame.loc[[1, 26], "hours per week"] = np.nan
    train, query = frame.iloc[:24], frame.iloc[24:].reset_index(drop=True)
    if task == "regression":
        y = pd.Series(150 + 5 * rng.normal(size=len(train)), name="monthly total")
    else:
        y = pd.Series(["gold", "silver", "bronze"] * 8, name="customer segment")
    return train, y, query


@pytest.mark.parametrize("task", tuple(FACTORIES))
def test_initialized_structure_and_reload_without_sdk(task, monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "sap_rpt_oss", None)
    text = local_weights("SAP_MINILM_DIR")
    factory = FACTORIES[task]
    config = SAPRPTOSSConfig(task=task, size="tiny", num_estimators=1, text_encoder_path=str(text))
    model = factory.from_config(config).eval()
    train, targets, query = table(task)
    episode = TabTask(train, targets, query)
    result = model.predict(episode)
    numeric = train.select_dtypes(include="number")
    with model.prepare_context(numeric, targets, stream_from_cpu=True, query_chunk_size=2) as context:
        features = query[numeric.columns].copy()
        expected = context.predict(features)
        if task == "classification":
            expected = expected.probabilities
        q = torch.tensor(features.to_numpy(), dtype=torch.float64, requires_grad=True)
        actual = context.predict_tensor(q)
        np.testing.assert_allclose(actual.scores.detach(), expected, atol=2e-5, rtol=2e-5)
        grad, = torch.autograd.grad(actual.scores.flatten()[0], q)
        assert grad.isfinite().all() and grad[0].abs().max() > 0
    model.save_pretrained(tmp_path)
    new = factory.from_pretrained(tmp_path).predict(episode)
    if task == "classification":
        np.testing.assert_array_equal(new.classes, result.classes)
        result, new = result.probabilities, new.probabilities
        np.testing.assert_allclose(result.sum(axis=1), 1, atol=1e-6)
    assert np.isfinite(result).all()
    np.testing.assert_allclose(new, result, atol=1e-6, rtol=1e-6)

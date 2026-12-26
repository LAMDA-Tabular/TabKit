"""Nori transforms and independent fitted contexts."""

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from tabkit import AutoConfig, AutoModelForTabRegression


NAMES = ("Nori", "Nori-30M")


def test_custom_members_determine_ensemble_size(tmp_path):
    members = [{}, {}]
    path = tmp_path / "members.json"
    path.write_text(json.dumps(members))
    native = AutoConfig.for_model("Nori", interface="native", inference_members=members)
    assert native.num_estimators == 2
    config = AutoConfig.for_model("Nori", interface="estimator", inference_members=path)
    assert config.options == {"inference_members": members, "num_estimators": 2}
    model = AutoModelForTabRegression.from_name("Nori", **config.options)
    assert model.recipe.execution["num_estimators"] == 2
    assert model.set_params(inference_members=[{}]).recipe.execution["num_estimators"] == 1
    with pytest.raises(ValueError, match="number of inference_members"):
        model.set_params(num_estimators=2)
    with pytest.raises(ValueError, match="Use inference_members"):
        model.set_params(inference_config=members)


@torch.inference_mode()
def test_swiglu_tiled_rows_match_dense(monkeypatch):
    from tabkit.models.nori.layers.layer import SwiGLUMLP

    ff = SwiGLUMLP(16, 48, 16, True, device=None, dtype=None).eval()
    values = torch.randn(2, 5, 7, 16, generator=torch.Generator().manual_seed(9)).transpose(1, 2)
    expected = ff(values)
    # Force two rows per chunk and a shorter final chunk.
    monkeypatch.setattr(ff, "MAX_INFERENCE_PROJECTION_BYTES", 2 * 2 * 5 * 32 * 4)
    torch.testing.assert_close(ff._inference_forward(values), expected)


@pytest.fixture(params=NAMES)
def release(request):
    root = os.getenv("NORI_WEIGHTS_DIR")
    if not root:
        pytest.skip("Set NORI_WEIGHTS_DIR to the directory with both sized checkpoints")
    path = Path(root) / request.param / "nori.pt"
    assert path.is_file(), path
    return request.param, path


def tables():
    rng = np.random.default_rng(71)
    values = rng.normal(size=(46, 5)).astype(np.float32)
    targets = 120 + 15 * (values[:40, 0] - 0.4 * values[:40, 1] + values[:40, 4])
    values[0, 0] = np.nan
    values[43, 3] = np.nan
    values[:, 2] = 1.0
    values[:, 4] = 1 + (values[:, 4] > 0)
    values[-1, 4] = 0
    return values[:40], targets, values[40:]


def test_save_reload_and_isolated_support_without_sdk(release, monkeypatch, tmp_path):
    name, path = release
    monkeypatch.setitem(sys.modules, "synthefy_nori", None)
    monkeypatch.setitem(sys.modules, "synthefy", None)
    train, targets, query = tables()
    factory = AutoModelForTabRegression
    model = factory.from_native_checkpoint(name, path, num_estimators=1)
    with model.prepare_support(train, targets) as first, model.prepare_support(train, targets + 73) as second:
        expected = first.predict_point(query)
        second.predict_point(query)
        isolated = first.predict_point(query)
        print(f"{name} support isolation maximum absolute error: {np.max(np.abs(isolated - expected)):.3g}")
        np.testing.assert_allclose(isolated, expected, atol=2e-5, rtol=2e-5)
    model.save_pretrained(tmp_path)
    restored = factory.from_pretrained(tmp_path)
    with restored.prepare_support(train, targets) as context:
        reloaded = context.predict_point(query)
        print(f"{name} save/reload maximum absolute error: {np.max(np.abs(reloaded - expected)):.3g}")
        np.testing.assert_allclose(reloaded, expected, atol=2e-5, rtol=2e-5)


@torch.inference_mode()
def test_context_cache_reuses_support_only_statistics():
    from tiny_models import small_nori_architecture

    model = AutoModelForTabRegression.from_name(
        "Nori", interface="native", architecture=small_nori_architecture("Nori"), seed=37
    ).eval()
    support, labels, query = (torch.as_tensor(t)[None] for t in tables())
    state = model.encode_support(support, labels)
    expected = model.decode_query(query, state)
    chunks = [model.decode_query(part, state) for part in query.split(2, dim=1)]
    torch.testing.assert_close(torch.cat(chunks, dim=1), expected, atol=1e-5, rtol=1e-5)

    model.network.preprocess_config_x["normalize_on_train_only"] = False
    assert not model.can_cache_support()
    with pytest.raises(ValueError, match="uncached"):
        model.encode_support(support, labels)


def test_dense_evaluation_replays_feature_positions_across_reload(tmp_path):
    from tiny_models import small_nori_architecture

    import tabkit as tk

    model = AutoModelForTabRegression.from_name(
        "Nori", interface="native", architecture=small_nori_architecture("Nori"), seed=37
    ).eval()
    table = next(iter(tk.GaussianPrior(task="regression", raw=True, num_rows=16)))
    trainer = tk.Trainer(model, output_decoder=tk.TabOutputDecoder())
    trainer.save_model(tmp_path)
    state = torch.get_rng_state()
    result = trainer.predict([table])
    assert torch.equal(torch.get_rng_state(), state)
    loaded = AutoModelForTabRegression.from_pretrained(tmp_path)
    torch.testing.assert_close(tk.Trainer(loaded).predict([table]).predictions, result.predictions)

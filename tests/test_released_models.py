"""Native context placement and checkpoint tests for TabAbax, TabH2O and LightPFN."""

import os
from pathlib import Path

import numpy as np
import pytest

from tiny_models import mixed_table, small_config

MODELS = ("TabAbax", "TabH2O", "LightPFN")
LEVELS = (0.1, 0.5, 0.9)


def _checkpoint(root, model, task):
    role = "classifier" if task == "classification" else "regressor"
    if model == "LightPFN":
        return root / model / role
    if model == "TabAbax":
        return root / model / f"tababax-{role}.ckpt"
    return root / model


def test_tababax_both_column_passes_survive_batched_refit():
    import tabkit as tk
    from tabkit.batching import query_batch_limit

    x, y, query = mixed_table("classification")
    head = tk.AutoModelForTabClassification.from_name(
        "TabAbax", interface="native", num_estimators=3, estimator_batch_size=2, **small_config("TabAbax")
    ).eval()
    options = dict(memory_budget_mb=128, norm_methods=["none"])
    with head.prepare_support(x, y, **options) as support:
        expected = support.predict(query).probabilities
    with head.prepare_context(x, y, **options) as fitted:
        tensors = fitted.cache_info().tensors
        assert {t.component for t in tensors} == {"column_attention", "second_column_attention", "icl_attention"}
        assert {t.members for t in tensors} == {(0, 1), (2,)}
        with query_batch_limit(3):
            actual = fitted.predict(query).probabilities
        np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(fitted.predict(query.iloc[:2]).probabilities, actual[:2], atol=1e-5)


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("task", ["classification", "regression"])
def test_released_context_device_roundtrip_preserves_fit(model, task, monkeypatch):
    import torch

    from tabkit import AutoModelForTabClassification, AutoModelForTabRegression
    from tabkit.models._released_table import _ReleasedTabEstimator

    root = os.environ.get("RELEASED_MODELS_WEIGHTS")
    device = os.environ.get("RELEASED_MODELS_DEVICE", "cpu")
    if not root or not device.startswith("cuda") or not torch.cuda.is_available():
        pytest.skip("Requires released weights and RELEASED_MODELS_DEVICE=cuda")
    checkpoint = _checkpoint(Path(root), model, task)
    if not checkpoint.exists():
        pytest.skip(f"Official checkpoint unavailable: {checkpoint}")
    X, y, query = mixed_table(task)
    classification = task == "classification"
    auto = AutoModelForTabClassification if classification else AutoModelForTabRegression
    head = auto.from_native_checkpoint(model, checkpoint, device="cuda")
    options = {"cache_context": True} if model == "LightPFN" else {}

    def predict(context):
        if classification:
            result = context.predict(query)
            np.testing.assert_array_equal(result.classes, classes)
            return result.probabilities
        result = context.predict(query, levels=LEVELS)
        return np.column_stack([result.mean, result.quantiles])

    def refit(*args, **kwargs):
        pytest.fail("Device migration must not fit the table again")

    classes = np.unique(y) if classification else None
    with head.prepare_support(X, y, **options) as context:
        expected = predict(context)
        y[:] = np.roll(y, 7)
        X.loc[:, "a"] = 1000
        np.testing.assert_array_equal(predict(context), expected)
        monkeypatch.setattr(_ReleasedTabEstimator, "fit", refit)
        context.move_with_owner("cpu")
        assert head.device.type == "cpu"
        assert np.isfinite(predict(context)).all()
        context.move_with_owner("cuda")
        assert head.device.type == "cuda"
        np.testing.assert_allclose(predict(context), expected, rtol=2e-5, atol=2e-5)


def test_lightpfn_many_class_table():
    from tabkit import AutoModelForTabClassification

    root = os.environ.get("RELEASED_MODELS_WEIGHTS")
    if not root:
        pytest.skip("Set RELEASED_MODELS_WEIGHTS")
    checkpoint = _checkpoint(Path(root), "LightPFN", "classification")
    if not checkpoint.exists():
        pytest.skip(f"Official checkpoint unavailable: {checkpoint}")
    device = os.environ.get("RELEASED_MODELS_DEVICE", "cpu")
    X, _, query = mixed_table("classification")
    y = np.asarray([f"class-{i:02d}" for i in np.arange(len(X)) % 12])
    head = AutoModelForTabClassification.from_native_checkpoint(
        "LightPFN", checkpoint, device=device, num_estimators=1,
    )
    with head.prepare_support(X, y) as support:
        result = support.predict(query)
    np.testing.assert_array_equal(result.classes, np.unique(y))
    np.testing.assert_allclose(result.probabilities.sum(axis=1), 1.0)
    assert np.isfinite(result.probabilities).all()


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_tabh2o_checkpoint_structure(task, tmp_path, block_model_sdks):
    """Exercise the local loader with synthetic tensors, independently of Hub access."""
    from dataclasses import asdict
    import json

    import torch
    from safetensors.torch import save_file

    from tabkit import AutoModelForTabClassification, AutoModelForTabRegression
    from tabkit.models.tabh2o.layers.config import TabH2OConfig

    block_model_sdks("h2ofm")
    config = TabH2OConfig(
        max_classes=3, num_quantiles=9, embed_dim=8, ff_factor=2,
        col_num_blocks=1, col_nhead=2, col_num_inds=4, col_feature_group_size=3,
        row_num_blocks=1, row_nhead=2, row_num_cls=2, icl_num_blocks=1, icl_nhead=2,
    )
    auto = AutoModelForTabClassification if task == "classification" else AutoModelForTabRegression
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(71)
        network = auto.from_name("TabH2O", interface="native", network=asdict(config)).network.eval()
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "tabh2o", **asdict(config)}))
    save_file(network.state_dict(), tmp_path / "model.safetensors")
    X, y, query = mixed_table(task)
    head = auto.from_native_checkpoint("TabH2O", tmp_path)
    catalog = auto.from_name("TabH2O", weights=tmp_path, device="cpu", seed=head.config.seed).fit(X, y)
    with head.prepare_context(X, y, recipe="official") as context:
        result = context.predict(query)
    if task == "classification":
        np.testing.assert_array_equal(result.classes, catalog.classes_)
        np.testing.assert_allclose(result.probabilities, catalog.predict_proba(query))
        assert np.isfinite(result.probabilities).all()
    else:
        np.testing.assert_allclose(result.mean, catalog.predict(query), atol=2 * np.finfo(np.float32).eps)
        assert np.isfinite(result.quantiles).all()
        distribution = catalog.predict_distribution(query)
        assert distribution.as_distribution().x.shape == (len(query), config.num_quantiles)
        sparse = catalog.predict_distribution(query, levels=(0.5,), grid_size=3)
        assert sparse.as_distribution().x.shape == (len(query), 3)

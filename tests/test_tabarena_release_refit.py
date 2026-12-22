"""Compare the public table API with TabArena refit on installed release weights."""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tabkit import list_models, model_info
from tabkit.nn._backends import FUSION_OPTIONS


def release_refit_cases():
    selected = os.getenv("TABKIT_REFIT_MODELS")
    if selected:
        names = list_models() if selected == "all" else selected.split(",")
        for name in names:
            for task in model_info(name)["tasks"]:
                yield name, task, None
        return
    for name, variables in (
        ("Kumo-Small", ("KUMO_CLASSIFIER", "KUMO_REGRESSOR")),
        ("TabICLv2", ("TABICL_CLASSIFIER", "TABICL_REGRESSOR")),
        ("TabPFN-3.5-Fast", ("TABPFN35_FAST_CHECKPOINT",) * 2),
    ):
        for task, variable in zip(("classification", "regression"), variables, strict=True):
            if path := os.getenv(variable):
                yield name, task, Path(path)
    if root := os.getenv("RELEASED_MODELS_WEIGHTS"):
        for name in ("TabAbax", "TabH2O", "LightPFN"):
            for task in model_info(name)["tasks"]:
                yield name, task, Path(root) / name


@pytest.mark.parametrize("name,task,weights", list(release_refit_cases()))
def test_refit_matches_table_estimator(arena_model, tmp_path, name, task, weights):
    from tabkit import AutoModel

    classification = task == "classification"
    device = os.getenv("TEST_TAB_DEVICE", os.getenv("RELEASED_MODELS_DEVICE", "cpu"))
    rng = np.random.default_rng(311)
    frame = pd.DataFrame({
        "value": rng.normal(size=83),
        "kind": pd.Categorical(np.resize(["a", None, "b", "c"], 83)),
        "other": rng.normal(size=83),
        "flag": rng.integers(2, size=83).astype(bool),
    })
    frame.loc[::11, "value"] = np.nan
    train, query = frame.iloc[:71], frame.iloc[71:].copy()
    query["kind"] = query["kind"].cat.add_categories(["unseen"])
    query.loc[query.index[0], "kind"] = "unseen"
    labels = pd.Series(np.arange(len(train)) % 3 if classification else train.other ** 2)
    config = arena_model(name, weights_dir=weights)
    hp = config.manual_configs[0].copy()
    refit = hp.pop("ag.refit_hyperparameters")
    if hp["column_types"] == "category_codes":
        query["kind"] = query["kind"].cat.reorder_categories(["unseen", "c", "b", "a"])

    def roundtrip(phase, params, **fit_options):
        adapter = config.model_cls(
            path=str(tmp_path), name=phase, problem_type="multiclass" if classification else "regression",
            eval_metric="log_loss" if classification else "root_mean_squared_error", hyperparameters=params,
        )
        adapter.fit(X=train, y=labels, num_cpus=2, num_gpus=int(device.startswith("cuda")), **fit_options)
        assert adapter._validation_fold == (phase == "validation")
        predict = "predict_proba" if classification else "predict"
        expected = getattr(adapter, predict)(query)
        assert expected.shape == ((len(query), 3) if classification else (len(query),))
        assert np.isfinite(expected).all()
        seed = adapter.random_seed
        path = adapter.save()
        del adapter
        restored = config.model_cls.load(path)
        np.testing.assert_allclose(getattr(restored, predict)(query), expected, rtol=2e-5, atol=2e-5)
        return seed, expected

    if name in ("TabAbax", "TabH2O", "LightPFN"):
        roundtrip("validation", hp.copy(), X_val=query, y_val=labels.iloc[:len(query)])
    hp.update(refit)
    seed, expected = roundtrip("refit", hp.copy())
    # Compare the two interfaces with the same operator precision. Daily
    # inference defaults to torch, while the benchmark selects fused kernels.
    operators = {key: hp[key] for key in FUSION_OPTIONS if key in hp}
    model = AutoModel.from_name(
        name, task=task, weights_dir=weights, device=device, seed=seed, n_jobs=2,
        **operators,
    )
    public_labels = labels.map({0: "alpha", 1: "delta", 2: "omega"}) if classification else labels
    model.fit(train, public_labels)
    assert model.inference_info()["profile"] == "default"
    if classification:
        np.testing.assert_array_equal(model.classes_, ["alpha", "delta", "omega"])
        actual = model.predict_proba(query.iloc[:, ::-1])
    else:
        actual = model.predict(query.iloc[:, ::-1])
        if model.supports_distribution:
            distribution = model.predict_distribution(query, levels=(0.2, 0.8))
            assert distribution.levels == (0.2, 0.8)
            assert distribution.quantiles.shape == (len(query), 2)
            assert np.isfinite(distribution.quantiles).all()
    np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-5)

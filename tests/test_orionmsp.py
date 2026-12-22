"""Check Orion-MSP's public table entry point and checkpoint compatibility."""

import numpy as np
import pandas as pd
import pytest
import torch


def table(classes, width, named):
    rng = np.random.default_rng(17)
    x = rng.normal(size=(36, width)).astype(np.float32)
    q = rng.normal(size=(9, width)).astype(np.float32)
    y = np.array([f"k{i % classes:02d}" for i in range(len(x))])
    if named:
        x = pd.DataFrame(x, columns=[f"f{i}" for i in range(width)])
        q = pd.DataFrame(q, columns=x.columns)
        x["genre"] = pd.Categorical(np.where(x["f0"] > 0, "a", "b"))
        q["genre"] = pd.Categorical(np.where(q["f0"] > 0, "a", "c"))
        x.loc[1, "f1"] = np.nan
    return x, y, q


@pytest.fixture
def checkpoint(tmp_path):
    from tabkit import OrionMSPBackbone, OrionMSPConfig

    options = {
        "embed_dim": 16,
        "col_num_blocks": 1,
        "col_nhead": 2,
        "col_num_inds": 8,
        "row_num_blocks": 1,
        "row_nhead": 2,
        "row_num_cls": 2,
        "icl_num_blocks": 1,
        "icl_nhead": 2,
        "perc_num_latents": 8,
        "perc_layers": 1,
        "num_memory_heads": 2,
    }
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        model = OrionMSPBackbone(OrionMSPConfig(architecture=options))
    path = tmp_path / "orionmsp.ckpt"
    torch.save({"config": options, "state_dict": model.state_dict()}, path)
    return path


@pytest.mark.parametrize(
    "classes,width,members,named,source",
    [(2, 1, 1, False, "weights"), (3, 5, 7, False, "model_path"), (12, 7, 9, True, "weights")],
)
def test_native_classifier(checkpoint, classes, width, members, named, source):
    from tabkit import AutoModelForTabClassification

    x, y, q = table(classes, width, named)
    model = AutoModelForTabClassification.from_name(
        "OrionMSP",
        **{source: checkpoint},
        device="cpu",
        n_estimators=members,
        norm_methods=["none", "power"],
        inference_config={"COL_CONFIG": {"max_batch_cells": 72}, "ROW_CONFIG": {"max_batch_cells": 128}},
        n_jobs=2,
    ).fit(x, y)
    result = model.predict_proba(q)
    assert result.shape == (len(q), classes)
    np.testing.assert_array_equal(model.classes_, np.unique(y))
    np.testing.assert_allclose(result.sum(axis=1), 1.0, atol=2 * np.finfo(result.dtype).eps)
    if named:
        np.testing.assert_array_equal(model.predict_proba(q[q.columns[::-1]]), result)


def test_offline_hub_weights(checkpoint, tmp_path):
    from inference_checks import check_offline_classifier
    from tabkit.models.orionmsp import inference

    check_offline_classifier("OrionMSP", checkpoint, tmp_path / "hub", inference)

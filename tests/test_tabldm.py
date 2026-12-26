"""Xiaomi release checkpoints and its cached / uncached ICL interfaces."""

import numpy as np
import pandas as pd
import pytest
import torch
from tiny_models import small_config, task_factory

import tabkit as tk


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_tabldm_cached_predictions_and_checkpoint(task, tmp_path):
    torch.manual_seed(1)
    config = tk.TabLDMConfig(task=task, num_estimators=2, **small_config("Xiaomi-TabLDM", task))
    factory = task_factory(task)
    head = factory.from_config(config).eval()
    x = torch.randn(1, 16, 4)
    y = torch.arange(12).remainder(3).float()[None]
    path = tmp_path / "release.ckpt"
    torch.save(
        {"config": config.architecture, "state_dict": head.network.state_dict()}, path
    )
    loaded = factory.from_native_checkpoint("Xiaomi-TabLDM", path, num_estimators=2)
    with torch.no_grad():
        torch.testing.assert_close(loaded(x, y), head(x, y))
    data = pd.DataFrame(x[0].numpy())
    for options, kind in [({"cache_content": "auto"}, "repr"), ({"cache_content": "kv"}, "kv"),
                          ({"cache": "repr"}, "row_representation")]:
        with (
            loaded.prepare_context(data[:12], y[0], **options) as cached,
            loaded.prepare_support(data[:12], y[0]) as plain,
        ):
            assert cached.kind == kind
            if task == "classification":
                actual, expected = [
                    ctx.predict(data[12:]).probabilities for ctx in (cached, plain)
                ]
            else:
                actual, expected = [
                    ctx.predict_point(data[12:]) for ctx in (cached, plain)
                ]
            np.testing.assert_allclose(actual, expected, atol=2e-6, rtol=2e-5)
            if task == "classification" and kind == "repr":
                query = data[12:].copy()
                query.iloc[:, 1] = np.nan
                np.testing.assert_allclose(cached.predict(query).probabilities,
                                           plain.predict(query).probabilities, atol=2e-6)

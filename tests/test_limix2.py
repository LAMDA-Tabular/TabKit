import numpy as np
import pandas as pd
import pytest
import torch
from tiny_models import small_config, task_factory

import tabkit as tk


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_native_table_context_and_snapshot(task, tmp_path):
    factory = task_factory(task)
    config = tk.AutoConfig.for_model(
        "LimiX-2-1016",
        interface="native",
        task=task,
        **small_config("LimiX-2-1016", task),
        num_estimators=3,
        estimator_batch_size=2,
        query_chunk_size=2,
    )
    head = factory.from_config(config).eval()
    rng = np.random.default_rng(203)
    x = pd.DataFrame({"n": rng.normal(size=12), "cat": ["a", "b", "c"] * 4})
    x.loc[2, "n"] = np.nan
    query = x.iloc[-3:].copy()
    query.loc[query.index[-1], "cat"] = "unseen"
    y = (
        ["red", "blue", "green"] * 4
        if task == "classification"
        else rng.normal(size=12)
    )
    with head.prepare_context(x, y) as ctx, head.prepare_support(x, y) as support:
        assert ctx.kind == "kv" and ctx.cache_bytes > 0
        assert support.kind == "support" and support.cache_bytes == 0
        answer = ctx.predict(query)
        joint = support.predict(query)
        cached = answer.probabilities if task == "classification" else answer.mean
        expected = joint.probabilities if task == "classification" else joint.mean
        np.testing.assert_allclose(cached, expected, atol=1e-5)
        tensor = ctx.predict_tensor(tk.TabTensor.from_pandas(query)).scores
        assert tensor.numpy().dtype == cached.dtype
        np.testing.assert_allclose(tensor, cached, atol=1e-5)
        single = ctx.predict(query.iloc[-1:, ::-1])
        empty = ctx.predict(query.iloc[:0])
        if task == "classification":
            assert list(answer.classes) == ["blue", "green", "red"]
            np.testing.assert_allclose(answer.probabilities.sum(1), 1, atol=1e-6)
            np.testing.assert_allclose(
                single.probabilities, answer.probabilities[-1:], atol=1e-6
            )
            assert empty.probabilities.shape == (0, 3)
        else:
            np.testing.assert_allclose(single.mean, answer.mean[-1:], atol=1e-5)
            np.testing.assert_allclose(answer.quantiles, joint.quantiles, atol=1e-5)
            np.testing.assert_allclose(ctx.predict_point(query), answer.mean, atol=1e-6)
            assert np.isfinite(answer.quantiles).all()
            assert (np.diff(answer.quantiles, axis=1) >= 0).all()
            assert empty.mean.shape == (0,)
    head.save_pretrained(tmp_path)
    restored = factory.from_pretrained(tmp_path)
    features = torch.randn(2, 9, 3)
    targets = torch.arange(5).remainder(3).repeat(2, 1)
    expected = head(features, targets)
    torch.testing.assert_close(restored(features, targets), expected)
    torch.testing.assert_close(head(features[:1], targets[:1]), expected[:1])
    # Query rows are independent, also across independently prepared episodes.
    torch.testing.assert_close(head(features[:, :6], targets), expected[:, :1])
    with pytest.raises(ValueError, match="support row"):
        head(features, targets[:, :0])


def test_many_class_common_support_with_positional_input():
    model = tk.AutoModelForTabClassification.from_config(
        tk.LimiX2Config(width=16, heads=2, layers=1, target_tokens=2, ffn_width=32)
    ).eval()
    x = np.random.default_rng(14).normal(size=(55, 3))
    labels = np.arange(len(x)) % 11
    with model.prepare_support(x, labels) as context:
        result = context.predict(x[:3])
    np.testing.assert_array_equal(result.classes, np.arange(11))
    assert result.probabilities.shape == (3, 11)
    np.testing.assert_allclose(result.probabilities.sum(1), 1, atol=1e-5)

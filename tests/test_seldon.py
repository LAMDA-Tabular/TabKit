"""Native Seldon decoding and serialization."""

import numpy as np
import pandas as pd
import pytest
import torch
from tiny_models import small_seldon_architecture

from tabkit import (
    AutoModelForTabClassification,
    AutoModelForTabRegression,
    SeldonConfig,
    TabTask,
    inference_preset,
)


def example(num_classes):
    rng = np.random.default_rng(39)
    x = pd.DataFrame(
        {
            "a": rng.normal(size=180),
            "b": rng.choice(["bird", "night", "cat", None], 180),
            "c": pd.Categorical(np.arange(180) % 70),
            "constant": 0.0,
        }
    )
    x.loc[::25, "a"] = np.nan
    y = (
        np.array([f"label-{i}" for i in range(num_classes)])[
            np.arange(161) % num_classes
        ]
        if num_classes
        else rng.normal(size=161)
    )
    query = x.iloc[161:].copy()
    query.loc[query.index[0], "b"] = "unknown"
    return x.iloc[:161], y, query


def test_single_head_checkpoint_without_a_release_manifest(tmp_path):
    from tabkit.models.seldon.inference import checkpoint

    (tmp_path / "config.json").write_text('{"head": {"task": "regression"}}')
    assert checkpoint("regression", tmp_path, size="seldon") == tmp_path / "model.safetensors"
    with pytest.raises(ValueError, match="task"):
        checkpoint("classification", tmp_path, size="seldon")


def test_seldon_preset():
    full, mini = (inference_preset(name) for name in ("Seldon", "Seldon-Mini"))
    assert (full.num_estimators, full.regression_num_estimators) == (8, 4)
    assert (mini.num_estimators, mini.regression_num_estimators) == (4, 4)
    assert mini.cache_validation
    assert [full.member_batch_for_shape(n, 10, 8) for n in (1000, 20000, 100000)] == [
        8,
        2,
        1,
    ]


@pytest.mark.parametrize("num_classes", [5, 0])
def test_seldon_cache_and_snapshot(tmp_path, num_classes, monkeypatch, block_model_sdks):
    block_model_sdks("sdm", "neuralk_oss")
    import pickle
    from dataclasses import replace

    x, y, query = example(num_classes)
    factory = (
        AutoModelForTabClassification
        if num_classes
        else AutoModelForTabRegression
    )
    task = "classification" if num_classes else "regression"
    config = SeldonConfig(
        task=task,
        size="seldon",
        num_estimators=3,
        estimator_batch_size=2,
        max_context_size=100,
        cache_traversal="member_first",
        architecture=small_seldon_architecture(task),
    )
    torch.manual_seed(41)
    head = factory.from_config(config).eval()
    head.save_pretrained(tmp_path)
    from tabkit.nn import attention

    calls = []

    def record_attention(q, k, v, **options):
        calls.append((q.shape, k.shape, options["site"]))
        return attention.chunked_sdpa(q, k, v, **options)

    monkeypatch.setattr(attention, "_BACKENDS", dict(attention._BACKENDS))
    attention.register_attention_backend("test_seldon", record_attention)
    restored = factory.from_pretrained(
        tmp_path, attention_backend="test_seldon", query_chunk_size=16
    )
    with head.prepare_context(x, y) as ctx:
        expected = ctx.predict(query)
        assert ctx.cache_bytes > 0
    joint = head.predict(TabTask(x, y, query))
    if num_classes:
        np.testing.assert_allclose(
            expected.probabilities, joint.probabilities, atol=1e-6
        )
    else:
        np.testing.assert_allclose(expected.mean, joint.mean, atol=1e-6)
        np.testing.assert_allclose(expected.quantiles, joint.quantiles, atol=1e-6)
    with head.prepare_context(x, y, cache_mode="kv", stream_from_cpu=True) as ctx:
        assert ctx.kind == "kv" and ctx.cache_bytes > 0
        reloaded = pickle.loads(pickle.dumps(ctx))
        from tabkit.member_cache import record_member_transfers

        with record_member_transfers() as stats:
            result = reloaded.predict(query, query_batch_size=6)
        assert stats.reads == 2
        if num_classes:
            np.testing.assert_allclose(expected.probabilities, result.probabilities, atol=1e-6)
        else:
            np.testing.assert_allclose(expected.mean, result.mean, atol=1e-6)

    with head.prepare_context(x, y, cache_mode="kv", max_cache_gb=0) as limited:
        assert limited.kind == "support"
        actual = limited.predict(query)
        if num_classes:
            np.testing.assert_allclose(actual.probabilities, expected.probabilities, atol=1e-6)
        else:
            np.testing.assert_allclose(actual.mean, expected.mean, atol=1e-6)

    # A zero encoding budget keeps raw contexts and re-encodes each group.
    restored.config = replace(restored.config, max_cache_gb=0)
    with restored.prepare_context(x, y, stream_from_cpu=True) as ctx:
        ctx.offload()
        ctx = pickle.loads(pickle.dumps(ctx))
        actual = ctx.predict(query[query.columns[::-1]])
        if num_classes:
            np.testing.assert_array_equal(expected.classes, actual.classes)
            np.testing.assert_allclose(
                expected.probabilities, actual.probabilities, atol=1e-6
            )
        else:
            np.testing.assert_allclose(expected.mean, actual.mean, atol=1e-6)
            np.testing.assert_allclose(expected.quantiles, actual.quantiles, atol=1e-6)

    assert calls and all(
        k[-2] == 100 and site == "seldon.icl.rows" for _, k, site in calls
    )
    assert any(q[-3] == 2 and k[-3] == 1 for q, k, _ in calls)

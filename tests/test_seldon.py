"""Native Seldon decoding and serialization."""

import pickle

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
    resolve_inference_profile,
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
    assert resolve_inference_profile("Seldon")["num_estimators"] == {"classification": 8, "regression": 4}
    assert resolve_inference_profile("Seldon-Mini")["num_estimators"] == 4
    assert mini.cache_validation
    assert [full.member_batch_for_shape(n, 10, 8) for n in (1000, 20000, 100000)] == [
        8,
        2,
        1,
    ]

    model = AutoModelForTabClassification.from_name(
        "Seldon-Mini", query_batch_size=128, max_query_rows=64, attention_chunk_size=16
    )
    execution = model.recipe.execution
    assert execution["query_batch_size"] == 128
    assert execution["max_query_rows"] == 64
    assert execution["attention_chunk_size"] == 16


@pytest.mark.parametrize("num_classes", [5, 0])
def test_seldon_cache_and_snapshot(tmp_path, num_classes, monkeypatch, block_model_sdks):
    block_model_sdks("sdm", "neuralk_oss")
    from tabkit.member_cache import record_member_transfers
    from tabkit.models.seldon import modeling_seldon
    from tabkit.nn import attention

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
        member_batch_size=2,
        max_context_size=100,
        cache_traversal="member_first",
        architecture=small_seldon_architecture(task),
    )
    torch.manual_seed(41)
    head = factory.from_config(config).eval()
    head.save_pretrained(tmp_path)

    calls = []

    def record_attention(q, k, v, **options):
        assert options["chunk_size"] == 16
        calls.append((q.shape, k.shape, options["site"]))
        return attention.chunked_sdpa(q, k, v, **options)

    monkeypatch.setattr(attention, "_BACKENDS", dict(attention._BACKENDS))
    attention.register_attention_backend("test_seldon", record_attention)
    restored = factory.from_pretrained(
        tmp_path, attention_backend="test_seldon", attention_chunk_size=16
    )
    assert restored.config.max_query_rows == config.max_query_rows
    with head.prepare_context(x, y) as ctx:
        expected = ctx.predict(query)
        assert ctx.cache_bytes > 0

    def check(actual):
        if num_classes:
            np.testing.assert_array_equal(actual.classes, expected.classes)
            np.testing.assert_allclose(actual.probabilities, expected.probabilities, atol=1e-6)
        else:
            np.testing.assert_allclose(actual.mean, expected.mean, atol=1e-6)
            np.testing.assert_allclose(actual.quantiles, expected.quantiles, atol=1e-6)

    check(head.predict(TabTask(x, y, query)))
    with head.prepare_context(x, y, cache_content="kv", stream_from_cpu=True) as ctx:
        assert ctx.kind == "kv" and ctx.cache_bytes > 0
        # Use smaller Fourier tiles than the reference for both replay paths.
        monkeypatch.setattr(modeling_seldon, "fourier_chunk_rows", lambda *args, **kwargs: 3)
        with pickle.loads(pickle.dumps(ctx)) as reloaded, record_member_transfers() as stats:
            check(reloaded.predict(query, query_batch_size=6))
        assert stats.reads == 2

    with restored.prepare_context(x, y, max_cache_gb=0, stream_from_cpu=True) as ctx:
        assert ctx.kind == "support"
        ctx.offload()
        with pickle.loads(pickle.dumps(ctx)) as replay:
            check(replay.predict(query[query.columns[::-1]]))

    assert calls and all(
        k[-2] == 100 and site == "seldon.icl.rows" for _, k, site in calls
    )
    assert any(q[-3] == 2 and k[-3] == 1 for q, k, _ in calls)

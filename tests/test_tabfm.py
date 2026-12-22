import numpy as np
import pytest
import torch
from tiny_models import small_tabfm_architecture

import tabkit as tk


def config(task, **kwargs):
    return tk.TabFMConfig(
        task=task,
        **small_tabfm_architecture(),
        num_estimators=3,
        estimator_batch_size=2,
        **kwargs,
    )


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_tabfm_public_context_and_reload(task, tmp_path):
    factory = (
        tk.AutoModelForTabClassification
        if task == "classification"
        else tk.AutoModelForTabRegression
    )
    cfg = config(task, attention_backend="chunked_sdpa", query_chunk_size=2)
    model = factory.from_config(cfg).eval()
    features = np.arange(24, dtype=np.float32).reshape(12, 2)
    target = np.arange(12) % 3 if task == "classification" else np.linspace(-2, 5, 12)
    query = features[:4] + 0.5
    episode = tk.TabTask(features, target, query, y_query=target[:4])
    loss = model.batch_loss(tk.TabBatch.from_tasks([episode], task=task))
    loss.backward()
    assert (
        torch.isfinite(loss)
        and model.network.icl_block.head[-1].weight.grad is not None
    )
    reference = model.predict(episode)
    model.save_pretrained(tmp_path)
    loaded = factory.from_pretrained(tmp_path, cache_traversal="member_first", query_batch_size=2)
    with loaded.prepare_context(features, target) as ctx:
        ctx.offload()
        result = ctx.predict(query)
        empty = ctx.predict(query[:0])
    if task == "classification":
        np.testing.assert_allclose(
            result.probabilities, reference.probabilities, atol=2e-6
        )
        assert empty.probabilities.shape == (0, 3)
    else:
        np.testing.assert_allclose(result.mean, reference.mean, atol=2e-6)
        assert result.levels == () and empty.mean.shape == (0,)


def test_google_forward_survives_view_and_pooling_changes(tiny_weights):
    import pandas as pd
    from tabkit.models.tabfm.official import GoogleTabFMSupport

    recipe = (
        tk.ProcessingRecipe()
        .with_features(input_encoding="ordinal")
        .with_features(transforms=("identity",))
        .with_members(feature_shuffle="latin")
        .with_output(average_logits=False)
    )
    model = tk.AutoModel.from_name(
        "TabFM", weights=tiny_weights, device="cpu", num_estimators=2, processing=recipe
    )
    frame = pd.DataFrame({"x": np.arange(13), "kind": list("abcabcabcabcz")})
    model.fit(frame[:10], np.arange(10) % 2)
    state = model.backend_.context._state
    assert isinstance(state, GoogleTabFMSupport)
    assert state.head.config.forward_numerics == "google"
    assert state.head.config.feature_shuffle == "latin"
    assert state.head.config.preprocessing.input_encoding == "ordinal"
    assert tuple(state.views) == ("identity",)
    query = frame[10:]
    members = model.predict_members(query)
    assert members.kind == "probabilities"
    np.testing.assert_allclose(members.values.mean(0), model.predict_proba(query), atol=1e-6)
    with pytest.raises(ValueError, match="explicit preprocessing"):
        tk.resolve_inference_profile("TabFM", processing=recipe.with_members(transforms=("none",)))


@pytest.mark.parametrize("numerics", ["sdm", "google"])
def test_tabfm_cell_outputs_exclude_context_and_readout_tokens(numerics):
    head = tk.TabFMForTabClassification(config("classification", forward_numerics=numerics)).eval()
    x = torch.randn(2, 12, 19)
    y = torch.arange(8)[None].repeat(2, 1) % 2
    mask = torch.zeros(2, 19, dtype=torch.bool)
    with torch.no_grad():
        reference = head.forward_tables(x, y, mask)
        result = head.forward_tables(x, y, mask, output_feature_embeddings=True)
    assert result.feature_axis == "columns"
    assert result.feature_embeddings.shape == (2, 4, 19, head.config.channels)
    torch.testing.assert_close(result.scores, reference)


def test_tabfm_class_limit_and_constant_columns():
    model = tk.TabFMForTabClassification(config("classification")).eval()
    x = np.ones((12, 3))
    with pytest.raises(ValueError, match="up to 10"):
        model.prepare_context(x, range(12))
    with model.prepare_context(x, np.arange(12) % 2) as ctx:
        assert np.isfinite(ctx.predict(x[:3]).probabilities).all()


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_google_release_predictions_with_and_without_context_cache(task):
    import pandas as pd

    cls = (
        tk.TabFMForTabClassification if task == "classification" else tk.TabFMForTabRegression
    )
    head = cls(config(task, forward_numerics="google", cache_traversal="member_first")).eval()
    x = pd.DataFrame({"value": np.arange(13), "kind": list("abcabcabcabcz")})
    target = np.arange(10) % 3 if task == "classification" else np.arange(10)
    label_rows = []
    if task == "regression":
        # The published BF16 regression projections receive both support and query rows.
        def record_rows(module, args):
            label_rows.append(args[0].shape[1])

        for block in (head.network.row_embedding, head.network.icl_block):
            block.y_mlp.register_forward_pre_hook(record_rows)
    with head.prepare_support(x[:10], target) as support:
        assert support.kind == "support"
        pred = support.predict(x[10:])
        if task == "classification":
            assert pred.probabilities.shape == (3, 3)
            np.testing.assert_allclose(pred.probabilities.sum(1), 1, atol=1e-6)
        else:
            assert pred.mean.shape == (3,) and np.isfinite(pred.mean).all()
            assert label_rows == [len(x)] * (2 * head.config.num_estimators)

    label_rows.clear()
    with head.prepare_context(x[:10], target, stream_from_cpu=True) as cache:
        assert cache.kind == "repr"
        cached = cache.predict(x[10:], query_batch_size=2)
        if task == "regression":
            assert label_rows == [10] * (2 * head.config.num_estimators)
            np.testing.assert_allclose(cached.mean, pred.mean, atol=0.03, rtol=0.01)
        else:
            np.testing.assert_allclose(cached.probabilities, pred.probabilities, atol=0.01)


@pytest.mark.parametrize("numerics", ["sdm", "google"])
@torch.inference_mode()
def test_tabfm_calibrates_icl_from_support_across_query_batches(numerics, monkeypatch):
    from dataclasses import replace
    from tabkit.nn import attention

    scales = []

    def eligible(tensor, rows, threshold, mask, dropout, *, head_dim):
        return rows >= threshold

    def backend(q, k, v, *, query_scale, **options):
        assert query_scale is not None and options["mask"] is None
        if numerics == "google" and q.shape[-2] >= len(x):
            # Calibrate during prefill, then reuse these scales for query-only calls.
            expected = attention.support_query_scale(q, len(x), row_dim=-2)
            torch.testing.assert_close(query_scale, expected, atol=0, rtol=0)
        scales.append(query_scale.clone())
        return attention.sdpa(q, k, v, **options)

    monkeypatch.setattr(attention, "_BACKENDS", attention._BACKENDS.copy())
    tk.register_attention_backend("check_scale", backend, fp8_query_scale=eligible)
    cfg = replace(
        config("classification", forward_numerics=numerics),
        attention_backend="check_scale",
        fp8_min_context=1,
        num_estimators=1,
    )
    head = tk.AutoModelForTabClassification.from_config(cfg).eval()
    x = np.random.default_rng(24).normal(size=(18, 4))
    y = np.arange(len(x)) % 3
    query = x[:6].copy()
    query[-1] *= 100
    with head.prepare_context(x, y) as ctx:
        if numerics == "sdm":
            assert scales  # Non-final ICL layers also attend while building the cache.
        scales.clear()
        whole = ctx.predict(query).probabilities
        reference_scales = scales.copy()
        assert len(reference_scales) == cfg.num_icl_layers
        if numerics == "google":
            assert ctx.predict(query[:3]).probabilities.shape == (3, 3)
            # Google's BF16 forward can round differently at another batch size.
            # Vary the other queries at fixed shape to check their independence.
            other = query.copy()
            other[3:] *= -1
        else:
            other = query[:3]
        scales.clear()
        partial = ctx.predict(other).probabilities[:3]
        for expected, actual in zip(reference_scales, scales, strict=True):
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-8)
        np.testing.assert_allclose(partial, whole[:3], atol=2e-6)

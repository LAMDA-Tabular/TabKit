"""Native CAST episodes, checkpoint round-trip and published table recipes."""

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

import tabkit as tk


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_exaone_interfaces_and_saved_weights(task, tmp_path):
    factory = (
        tk.AutoModelForTabClassification
        if task == "classification"
        else tk.AutoModelForTabRegression
    )
    dimensions = dict(
        width=32,
        head_count=2,
        block_count=2,
        feedforward_widths=48,
        feature_summary_count=4,
        item_summary_count=2,
        quantile_count=9,
        decoder_hidden_width=32,
        num_estimators=2,
    )
    config = tk.EXAONETabularConfig(task=task, **dimensions)
    head = factory.from_config(config).eval()
    x = torch.randn(1, 20, 3)
    y = torch.arange(16).remainder(3).reshape(1, -1).float()
    path = tmp_path / "release.safetensors"
    save_file(head.network.state_dict(), str(path))
    restored = factory.from_native_checkpoint("EXAONE-Tabular", path, **dimensions)
    with torch.no_grad():
        raw = head(x, y)
        with pytest.raises(ValueError, match="forward_tables"):
            head.encode_support(torch.zeros_like(x[:, :16]), y)
        isolated = head.network.for_replay()
        isolated.transformer.layers[0].item_attention._cached_key = x
        assert head.network.transformer.layers[0].item_attention._cached_key is None
        first = head.encode_support(x[:, :16], y)
        second = head.encode_support(-x[:, :16], y)
        assert not head.network.transformer.has_cached_support
        torch.testing.assert_close(head.decode_query(x[:, 16:], first), raw, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(head.decode_query(-x[:, 16:], second), head(-x, y), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(restored(x, y), raw)
        assert tk.AutoModel.from_config(config)(x, y).shape == (1, 4, 32)
    head.save_pretrained(tmp_path)
    with torch.no_grad():
        torch.testing.assert_close(factory.from_pretrained(tmp_path)(x, y), raw)
        swapped = factory.from_pretrained(
            tmp_path, attention_backend={"icl": "chunked_sdpa"}, query_chunk_size=3
        )
        result = swapped.forward_tables(x, y, output_row_embeddings=True)
        torch.testing.assert_close(result.scores, raw, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(result.row_embeddings, head._episode(x, y, embeddings=True),
                                   atol=1e-5, rtol=1e-5)
    support, query = x[0, :16].numpy(), x[0, 16:].numpy()
    labels = y.flatten().numpy()
    for recipe in ("common", "official"):
        with head.prepare_support(support, labels, recipe=recipe) as fitted:
            if task == "classification":
                probs = fitted.predict(query)
                np.testing.assert_array_equal(probs.classes, [0, 1, 2])
                np.testing.assert_allclose(
                    fitted.predict(query).probabilities, probs.probabilities
                )
                np.testing.assert_allclose(probs.probabilities.sum(1), 1, atol=1e-6)
            else:
                preds = fitted.predict_point(query)
                assert preds.shape == (4,) and np.isfinite(preds).all()
                np.testing.assert_allclose(fitted.predict_point(query), preds)

    # A constant coordinate on the support can become active when a query arrives.
    for features, expected_kind in [(support, "kv"), (support * [1, 1, 0], "support")]:
        with head.prepare_context(features, labels, stream_from_cpu=True) as ctx:
            assert ctx.kind == expected_kind
            with head.prepare_support(features, labels, recipe="common") as joint:
                if task == "classification":
                    expected = joint.predict(query).probabilities
                    actual = ctx.predict(query).probabilities
                else:
                    expected = joint.predict_point(query)
                    actual = ctx.predict_point(query)
            np.testing.assert_allclose(actual, expected, atol=1e-5)
            rows = torch.tensor(query, requires_grad=True)
            scores = ctx.predict_tensor(rows).scores
            np.testing.assert_allclose(scores.detach(), expected, atol=1e-5)
            grad, = torch.autograd.grad(scores.flatten()[0], rows)
            assert grad.isfinite().all()


def test_numeric_schedule_keeps_release_permutations_and_safe_cache_prefix():
    from tabkit.models.exaone_tabular.official_recipe.ensemble import (
        EnsemblePlan, build_ensemble_inputs,
    )

    x = torch.arange(36).float()
    data = torch.stack((x, x.remainder(5), x.square()), dim=1)
    data[34, 0] = torch.nan
    labels = torch.arange(32) % 3

    def build(cycle, *, cache=False):
        plan = EnsemblePlan(members=8, seed=7, transforms=cycle)
        return build_ensemble_inputs(data[:32], labels, data[32:], plan, for_cache=cache)

    original, targets, _, reference = build(None)
    for cycle in (("identity",), ("rank_gaussian", "power")):
        support, shifted, _, changed = build(cycle)
        assert not torch.equal(support, original)
        torch.testing.assert_close(shifted, targets)
        torch.testing.assert_close(changed.feature_permutations, reference.feature_permutations)
        torch.testing.assert_close(changed.class_permutations, reference.class_permutations)
    assert build(("rank_gaussian", "power"), cache=True) is None
    assert build(("identity",), cache=True)[-1].members == 3


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_cached_members_preserve_official_draws_for_each_query(task):
    rng = np.random.default_rng(44)
    x = rng.normal(size=(39, 4)).astype(np.float32)
    x[34:36, 0] = np.nan
    labels = np.arange(32) % 3 if task == "classification" else rng.normal(size=32)
    head = (
        tk.AutoModelForTabClassification if task == "classification"
        else tk.AutoModelForTabRegression
    ).from_config(tk.EXAONETabularConfig(
        task=task, width=16, head_count=2, block_count=1, feedforward_widths=32,
        feature_summary_count=2, item_summary_count=2, num_estimators=8,
    )).eval()
    with (
        head.prepare_context(x[:32], labels, recipe="official", stream_from_cpu=True) as cached,
        head.prepare_support(x[:32], labels, recipe="official") as joint,
    ):
        assert cached.kind == "mixed"
        for query in (x[32:], x[32:33], x[34:36]):
            if task == "classification":
                observed = cached.predict(query).probabilities
                reference = joint.predict(query).probabilities
            else:
                observed = cached.predict_point(query)
                reference = joint.predict_point(query)
            np.testing.assert_allclose(observed, reference, atol=1e-5, rtol=1e-5)


def test_exaone_official_wide_classification():
    config = tk.EXAONETabularConfig(
        task="classification", width=16, head_count=2, block_count=1,
        feedforward_widths=32, feature_summary_count=2, num_estimators=1,
    )
    head = tk.AutoModelForTabClassification.from_config(config).eval()
    rng = np.random.default_rng(19)
    x = rng.normal(size=(22, 103)).astype(np.float32)
    y = np.arange(20) % 2
    with head.prepare_support(x[:20], y, recipe="official") as fitted:
        selected = fitted._state.recipe._state()["selected_columns"]
        assert selected.shape == (100,) and (np.diff(selected) > 0).all()
        probabilities = fitted.predict(x[20:]).probabilities
        other = x[20:].copy()
        other[:, np.setdiff1d(np.arange(x.shape[1]), selected)] = 1e3
        np.testing.assert_array_equal(fitted.predict(other).probabilities, probabilities)
        np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, atol=1e-6)


@torch.inference_mode()
def test_exaone_encoded_tiles_keep_member_and_query_order():
    from tabkit.models.exaone_tabular.configuration_exaone_tabular import InferenceManifest, RuntimeConfig
    from tabkit.models.exaone_tabular.execution import _CudaExecutionPlan, _InferenceExecutor

    config = tk.EXAONETabularConfig(
        task="classification", width=16, head_count=2, block_count=2, feedforward_widths=32,
        feature_summary_count=2, item_summary_count=2, num_estimators=3,
    )
    net = tk.AutoModelForTabClassification.from_config(config).eval().network
    runtime = RuntimeConfig(3, "float32", 42, 100, 100)
    executor = _InferenceExecutor(InferenceManifest(config, runtime, None), device="cpu", max_vram_bytes=None)
    x, q = torch.randn(3, 12, 5), torch.randn(3, 7, 5)
    y = torch.arange(12).remainder(3).expand(3, -1).float()
    reference = net(x, y, q, feedforward_token_chunk=128)
    for options in ({}, {"support_only_cache": True}, {"query_cache": True, "compact_cache": True}):
        plan = _CudaExecutionPlan(ensemble_step=2, query_step=3, feedforward_token_chunk=128, **options)
        actual = executor._run_execution_plan(net, x, y, q, plan)
        torch.testing.assert_close(actual, reference, atol=1e-5, rtol=1e-5)

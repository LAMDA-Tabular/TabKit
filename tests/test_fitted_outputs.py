"""Distribution semantics and representations from the actual fitted query path."""

import numpy as np
import pandas as pd
import pytest
import torch
from scipy.special import ndtri, softmax

import tabkit as tk
from tabkit.task import concatenate_predictions


@pytest.mark.parametrize("average", [True, False])
def test_aligned_logits_can_be_repooled_without_prediction(tiny_classifier, average, monkeypatch):
    x = np.random.default_rng(7).normal(size=(29, 4))
    q = x[24:]
    model = tiny_classifier.set_params(
        num_estimators=3, query_batch_size=2, member_batch_size=2,
        postprocessing={"average_logits": average, "temperature": 0.7},
    )
    model.check_capabilities("logits", "member_scores", strict=True)
    model.fit(x[:24], ["z", "a", "b"] * 8)
    raw = model.predict_raw_logits(q)
    assert raw.shape == (3, 5, 3)
    np.testing.assert_allclose(model.predict_logits(q), raw.mean(0), atol=1e-6)
    tensor = model.predict_logits_tensor(torch.as_tensor(q).float())
    np.testing.assert_allclose(tensor.detach(), raw.mean(0), atol=1e-6)
    expected = model.predict_proba(q)
    monkeypatch.setattr(model.backend_.fitted, "predict", lambda *a, **kw: pytest.fail("unexpected forward"))
    np.testing.assert_allclose(model.logits_to_probabilities(raw), expected, atol=1e-6)
    for pool in (False, True):
        values = model.logits_to_probabilities(raw, average_logits=pool, temperature=0.8)
        target = softmax(raw.mean(0) / 0.8, -1) if pool else softmax(raw / 0.8, -1).mean(0)
        np.testing.assert_allclose(values, target, atol=1e-6)
    with pytest.raises(ValueError, match="temperature"):
        model.logits_to_probabilities(raw, temperature=0)
    with pytest.raises(ValueError, match="classes"):
        model.logits_to_probabilities(raw[..., :2])


def test_task_prediction_keeps_existing_fit_and_ignores_query_labels(tiny_classifier):
    x = np.random.default_rng(7).normal(size=(29, 4))
    model = tiny_classifier.fit(x[:18], ["first", "second"] * 9)
    q = x[24:]
    before = model.predict_proba(q)
    task = tk.TabTask(x[:24], ["z", "a", "b"] * 8, q, y_query=object())
    result = model.predict_task(task)
    np.testing.assert_array_equal(result.classes, ["a", "b", "z"])
    np.testing.assert_array_equal(result.point, result.classes[result.probabilities.argmax(-1)])
    np.testing.assert_allclose(model.predict_proba(q), before)
    np.testing.assert_array_equal(model.classes_, ["first", "second"])


@pytest.mark.parametrize("name", ["Kumo-Small", "TabFM"])
def test_regression_task_prediction(tiny_weights, name):
    x = np.random.default_rng(7).normal(size=(28, 4))
    model = tk.AutoModel.from_name(name, task="regression", device="cpu", weights=tiny_weights, num_estimators=1)
    task = tk.TabTask(x[:24], x[:24, 0], x[24:])
    result = model.predict_task(task)
    assert result.point.shape == (4,)
    assert model.backend_ is None
    if name == "TabFM":
        assert result.distribution_kind is None
        with pytest.raises(ValueError, match="point estimates"):
            result.median()
    else:
        np.testing.assert_allclose(result.median(), result.quantile(0.5))
        np.testing.assert_allclose(result.std()**2, result.variance())
        assert np.isfinite(result.mode()).all()


def test_bucket_masses_survive_batching_and_tail_integration():
    def predict(center):
        edges = np.array([-2, -1, 1, 2]) + center
        law = tk.PredictiveDistribution.from_buckets(edges, [[1, 2, 1]])
        return tk.RegressionPrediction(law.mean(), law.quantile([0.5]), (0.5,), law)

    result = concatenate_predictions([predict(0), predict(10)])
    assert result.distribution_kind == "buckets"
    midpoint = np.array([0.0, 10.0])
    np.testing.assert_allclose(result.mean, midpoint)
    np.testing.assert_allclose(result.mode(), midpoint)
    np.testing.assert_allclose(result.log_prob(midpoint), np.log(0.25))
    levels = [1e-4, 0.25, 0.6, 0.75, 0.9999]
    np.testing.assert_allclose(result.cdf(result.quantile(levels)), [levels, levels])
    sigma = 1 / ndtri(0.75)
    tail = sigma * np.sqrt(2 / np.pi)
    np.testing.assert_allclose(result.variance(), (1 + 2 * tail + sigma**2) / 2 + 1 / 6)
    np.testing.assert_allclose(
        result.expected_improvement(midpoint), 0.25 * (1 + tail) + 0.125
    )
    np.testing.assert_allclose(
        result.expected_improvement(3) - result.expected_improvement(3, maximize=False),
        midpoint - 3,
    )
    draws = result.sample(50000, random_state=7)
    assert draws.shape == (50000, 2)
    np.testing.assert_allclose(draws.mean(0), midpoint, atol=0.03)
    np.testing.assert_allclose(draws.var(0), result.variance(), rtol=0.025)


def test_quantile_interpolation_crossings_and_point_masses():
    law = tk.PredictiveDistribution.from_quantiles(
        [0.75, 0.25, 0.5], [[2, 0, 1], [5, 5, 5], [1, 2, 0]]
    )
    np.testing.assert_allclose(law.mean(), [1, 5, 1])
    np.testing.assert_allclose(law.variance(), [8 / 3, 0, 8 / 3])
    np.testing.assert_allclose(law.quantile(0.375), [0.5, 5, 0.5])
    np.testing.assert_allclose(law.cdf([0.5, 5, 1]), [0.375, 1, 0.5])
    np.testing.assert_allclose(law.log_prob([1, 5, 3]), [-np.log(4), 0, -np.log(4) - 1])
    np.testing.assert_allclose(law.expected_improvement(1), [0.625, 4, 0.625])
    assert np.isneginf(law.log_prob(0)[1])
    assert not law.sample(10, random_state=12)[:, 1].std()
    np.testing.assert_array_equal(
        law.sample(3, random_state=12), law.sample(3, random_state=12)
    )
    with pytest.raises(ValueError, match="distinct"):
        tk.PredictiveDistribution.from_quantiles([0.3, 0.3], [[2, 3]])
    with pytest.raises(ValueError, match="column"):
        tk.PredictiveDistribution.from_quantiles([0.3, 0.5], [[2]])
    with pytest.raises(ValueError, match="positive"):
        tk.PredictiveDistribution.from_buckets([0, 1, 2], [[0, 0]])


def test_improvement_excludes_ties_and_keeps_small_tail_probabilities():
    law = tk.PredictiveDistribution.from_quantiles(
        [0.2, 0.4, 0.6, 0.8], [[-1, 0, 0, 1], [1, 1, 1, 1], [1, 1, 2, 3]]
    )
    best = np.array([0, 1, 1])
    np.testing.assert_allclose(law.cdf(best), [0.6, 1, 0.4])
    np.testing.assert_allclose(law.mode(), [0, 1, 1])
    np.testing.assert_allclose(law.cdf(best, side="left"), [0.4, 0, 0])
    np.testing.assert_allclose(law.probability_of_improvement(best), [0.4, 0, 0.6])
    np.testing.assert_allclose(
        tk.acquisition_scores(law, kind="pi", best_f=best, maximize=False), [0.4, 0, 0]
    )
    assert law.cdf(51)[0] == 1
    np.testing.assert_allclose(law.probability_of_improvement(51)[0], 0.2 * np.exp(-50))
    with pytest.raises(ValueError, match="best_f"):
        tk.acquisition_scores(law, kind="ei")
    with pytest.raises(ValueError, match="kappa"):
        tk.acquisition_scores(law, kind="ucb", kappa=-1)
    categorical = tk.ClassificationPrediction(np.array([[0.2, 0.8]]), np.array([0, 1]))
    with pytest.raises(TypeError, match="regression"):
        tk.acquisition_scores(categorical, kind="ucb")


def test_acquisition_scores_keep_mixture_moments_across_batches():
    def pooled(center):
        atom = tk.PredictiveDistribution.from_quantiles([0.25, 0.75], [[center, center]])
        smooth = tk.PredictiveDistribution.from_buckets(np.array([-2, -1, 1, 2]) + center, [[1, 2, 1]])
        law = tk.mix_distributions([atom, smooth])
        # Point predictions need not equal the integrated mean.
        return tk.RegressionPrediction(np.array([99.0]), law.quantile([0.5]), (0.5,), law)

    prediction = concatenate_predictions([pooled(0), pooled(3)])
    assert prediction.distribution_kind == "mixture"
    np.testing.assert_allclose(prediction.mode(), [0, 3])
    for maximize in [True, False]:
        best = np.array([0.0, 3.0])
        np.testing.assert_allclose(
            tk.acquisition_scores(prediction, kind="pi", best_f=best, maximize=maximize), [0.25, 0.25]
        )
        sign = 1 if maximize else -1
        scores = tk.acquisition_scores(prediction, kind="ucb", maximize=maximize, kappa=0.5)
        np.testing.assert_allclose(scores, sign * best + 0.5 * np.sqrt(prediction.variance()))
        assert scores.argmax() == int(maximize)


def test_regression_levels_preserve_reported_values_and_interpolate_only_new_levels():
    values = np.array([[4, 0, 1]], dtype=np.float32)
    prediction = tk.RegressionPrediction(np.array([2.0]), values, (0.75, 0.25, 0.5))
    reported = prediction.interval(0.25, 0.75)
    np.testing.assert_array_equal(reported, [[0, 4]])
    assert reported.dtype == values.dtype
    np.testing.assert_allclose(prediction.quantile([0.75, 0.375, 0.5, 0.75]), [[4, 0.5, 1, 4]])


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_fitted_rows_reuse_context_and_preserve_member_and_query_order(
    tiny_weights, task, tmp_path
):
    x = pd.DataFrame(
        np.random.default_rng(5).normal(size=(23, 4)), columns=list("abcd")
    )
    y = np.arange(18) % 3 if task == "classification" else x.a[:18].to_numpy()
    q = x.iloc[18:]
    model = tk.AutoModel.from_name(
        "Kumo-Small",
        task=task,
        device="cpu",
        weights=tiny_weights,
        num_estimators=3,
        member_batch_size=2,
        query_batch_size=2,
        n_jobs=1,
    ).fit(x.iloc[:18], y)
    backend = model.backend_
    context = backend.context
    assert context is not None
    rows = model.get_embeddings(q[list("dcba")], return_members=True)
    assert rows.shape == (3, 5, 64) and rows.dtype == np.float32
    np.testing.assert_allclose(model.get_embeddings(q), rows.mean(0))
    # Compare with an ordinary forward on individual rows. Capture the inputs to
    # the readout before aggregation, independent of the fitted-row collector.
    observed = []

    def readout(module, args, output):
        observed.append(args[0].detach().cpu().numpy().reshape(-1, 64).copy())

    with backend.head.network.head.register_forward_hook(readout):
        for index in range(len(q)):
            model.predict(q.iloc[[index]])
    np.testing.assert_allclose(
        np.concatenate(observed).reshape(5, 3, 64).transpose(1, 0, 2),
        rows,
        atol=1e-5,
        rtol=1e-5,
    )
    hidden = model.get_embeddings(q, layer=-1)
    assert hidden.shape == (5, 64)
    with pytest.raises(IndexError, match="layer"):
        model.get_embeddings(q, layer=1)
    with pytest.raises(ValueError, match="query row"):
        model.get_embeddings(q.iloc[:0])
    assert backend.context is context
    assert not any(m._forward_hooks for m in backend.head.modules())
    model.save_fitted(tmp_path / "table.pt")
    restored = tk.AutoModel.load_fitted(tmp_path / "table.pt", trusted=True)
    np.testing.assert_allclose(restored.get_embeddings(q, layer=0), hidden)
    np.testing.assert_allclose(restored.get_embeddings(q, return_members=True), rows)

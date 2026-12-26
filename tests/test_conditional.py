"""Column prediction, distribution pooling and scoped network reuse on CPU."""

import numpy as np
import pandas as pd
import pytest
import torch

import tabkit as tk


def test_conditional_randomization_uses_an_observed_rank_and_counts_ties():
    draws = iter([[1, 0], [1, 1], [0, 0]])
    result = tk.conditional_randomization_test(
        [1, 0], lambda rng: next(draws), np.sum, n_resamples=3
    )
    assert result.statistic == 1 and result.pvalue == 3 / 4
    np.testing.assert_array_equal(result.null_distribution, [1, 2, 0])
    with pytest.raises(ValueError, match="per evaluation row"):
        tk.conditional_randomization_test([1, 0], lambda rng: [1], np.sum)
    with pytest.raises(ValueError, match="finite scalar"):
        tk.conditional_randomization_test([1, 0], lambda rng: [1, 0], lambda v: np.nan)


def test_resample_categorical_column_without_refitting_or_changing_labels():
    conditional = tk.ClassificationPrediction(
        np.array([[0.5, 0.5], [1, 0]]), np.array(["red", "blue"])
    )
    observed = pd.Series(["red", "blue"], index=[11, 4])

    def statistic(values):
        assert set(values) <= {"red", "blue"}
        return np.sum(values == "red")

    def run():
        return tk.conditional_randomization_test(
            observed, conditional, statistic, n_resamples=12, alternative="less", random_state=42
        )

    result = run()
    np.testing.assert_array_equal(result.null_distribution, run().null_distribution)
    assert result.pvalue == (1 + (result.null_distribution <= 1).sum()) / 13
    assert observed.tolist() == ["red", "blue"]


def test_categorical_distribution_aligns_original_labels_and_samples_by_row():
    a = tk.ClassificationPrediction(np.array([[1, 0], [0.1, 0.9]]), np.array(["b", "a"]))
    b = tk.ClassificationPrediction(np.array([[1, 0], [0, 1]]), np.array(["a", "c"]))
    pooled = tk.mix_distributions([a, b], weights=[3, 1])
    np.testing.assert_array_equal(pooled.classes, ["b", "a", "c"])
    np.testing.assert_allclose(np.exp(pooled.log_prob(["a", "b"])), [0.25, 0.075])
    np.testing.assert_allclose(np.exp(pooled.log_prob([["c", "a"]])), [[0, 0.25], [0.25, 0.675]])
    assert np.isneginf(pooled.log_prob("absent")).all()
    samples = pooled.sample(5000, random_state=12)
    assert samples.shape == (5000, 2)
    np.testing.assert_allclose((samples == "a").mean(0), [0.25, 0.675], atol=0.025)
    cold = pooled.sample(20, random_state=12, temperature=0.01)
    assert (cold == ["b", "a"]).all()
    np.testing.assert_array_equal(pooled.sample(5000, random_state=12), samples)
    rounded = tk.ClassificationPrediction(np.full((1, 3), 1 / 3, np.float16), pooled.classes)
    np.testing.assert_allclose(tk.mix_distributions([rounded]).probabilities, [[1 / 3] * 3])


def test_numerical_mixture_keeps_mass_separate_from_density_and_respects_temperature():
    a = tk.PredictiveDistribution.from_quantiles([0.25, 0.75], [[0, 0], [1, 1]])
    b = tk.PredictiveDistribution.from_buckets([-2, -1, 1, 2], [[1, 2, 1], [1, 2, 1]])
    mix = tk.mix_distributions([a, b], weights=[1, 3])
    np.testing.assert_allclose(np.exp(mix.log_prob([0, 1])), [0.25, 0.25])
    np.testing.assert_allclose(np.exp(mix.log_prob(0.5)), [0.75 / 4] * 2)
    np.testing.assert_allclose(mix.cdf(0), [0.625, 0.375])
    np.testing.assert_allclose(mix.quantile(0.5), [0, 2 / 3], atol=1e-12)
    levels = [0.05, 0.95]
    np.testing.assert_allclose(mix.cdf(mix.quantile(levels)), [levels, levels])
    np.testing.assert_allclose(mix.mean(), [0, 0.25])
    draws = mix.sample(30000, random_state=7)
    np.testing.assert_allclose(draws.var(0), mix.variance(), rtol=0.04)
    np.testing.assert_allclose(draws.mean(0), mix.mean(), atol=0.025)
    np.testing.assert_allclose(
        np.maximum(draws, 0).mean(0), mix.expected_improvement(0), atol=0.025
    )
    assert (np.abs(b.sample(100, random_state=7, temperature=0.01)) <= 1).all()
    grid = tk.PredictiveDistribution.from_quantiles([0.25, 0.75], [[-1, 1]])
    assert (
        grid.sample(300, random_state=7, temperature=0.2).std()
        < grid.sample(300, random_state=7).std()
    )
    for law in (grid, mix, tk.ClassificationPrediction(np.ones((1, 1)), np.array([7]))):
        with pytest.raises(ValueError, match="temperature"):
            law.sample(temperature=0)
    with pytest.raises(ValueError, match="rows"):
        tk.mix_distributions([a, grid])
    with pytest.raises(TypeError, match="classification"):
        tk.mix_distributions([grid, tk.ClassificationPrediction(np.ones((1, 1)), np.array([7]))])


def test_switching_targets_reuses_only_released_networks(tiny_weights, monkeypatch):
    from tabkit import frozen_weights

    rng = np.random.default_rng(11)
    reference = pd.DataFrame(rng.normal(size=(26, 3)), columns=["a", "b", "c"])
    reference["label"] = ["one", "two"] * 13
    query = reference.iloc[:4].copy()
    reference.loc[0, "a"] = np.nan
    options = dict(weights=tiny_weights, device="cpu", n_jobs=1, num_estimators=2)
    nets = []
    original = frozen_weights.validation_network

    def record(*args, **kwargs):
        net = original(*args, **kwargs)
        nets.append(net)
        return net

    monkeypatch.setattr(frozen_weights, "validation_network", record)
    table = tk.TabConditionalPredictor.from_name("Kumo-Small", reference, **options)
    expected = tk.AutoModel.from_name(
        "Kumo-Small", task="regression", cache_context=False, **options
    ).fit(reference.loc[1:, ["c", "b"]], reference.loc[1:, "a"])
    with table.prepare_context("a", given=["c", "b"]) as ctx:
        assert ctx.rows == 25
        before = ctx.predict(query[["c", "b"]])
        np.testing.assert_allclose(before.mean, expected.predict(query[["c", "b"]]), atol=1e-6)
        table.predict(query, target="b", given=["c"])
        assert nets[0] is not nets[1]
        np.testing.assert_array_equal(ctx.predict(query[["c", "b"]]).mean, before.mean)
    after = table.predict_distribution(query, target="a", given=["c", "b"])
    assert nets[1] is nets[2]
    np.testing.assert_array_equal(after.mean, before.mean)
    pooled = tk.mix_distributions([before, after])
    np.testing.assert_allclose(pooled.log_prob(query.a), after.log_prob(query.a))
    categorical = table.predict_distribution(query, target="label")
    assert isinstance(categorical, tk.ClassificationPrediction)
    np.testing.assert_array_equal(table.predict(query, target="label"), categorical.labels)
    assert nets[-1] is nets[-2] and nets[-1] is not nets[2]


def test_conditional_table_guards_against_leakage_and_preserves_fitted_model(tiny_weights):
    frame = pd.DataFrame({"x": np.arange(20.0), "label": [2, 7] * 10, "missing": np.nan})
    model = tk.AutoModel.from_name(
        "Kumo-Small",
        task="classification",
        device="cpu",
        weights=tiny_weights,
        num_estimators=2,
        n_jobs=1,
    ).fit(frame[["x"]], frame.label)
    pred = model.predict_distribution(frame[["x"]])
    fitted = model.backend_
    table = tk.TabConditionalPredictor(frame, classifier=model, categorical_columns=["label", "missing"])
    frame["label"] = 100
    actual = table.predict_distribution(frame, target="label", given=["x"])
    np.testing.assert_allclose(pred.probabilities, actual.probabilities)
    np.testing.assert_array_equal(actual.classes, [2, 7])
    assert model.backend_ is fitted
    with pytest.raises(ValueError, match="target cannot"):
        table.prepare_context("label", given=["label", "x"])
    with pytest.raises(ValueError, match="No observed"):
        table.prepare_context("missing")
    with pytest.raises(ValueError, match="regressor"):
        table.prepare_context("x")


def test_conditional_custom_estimator_accepts_only_observed_columns(test_estimator_name):
    frame = pd.DataFrame({"x": [1, 2, 3], "group": ["a", "a", "b"], "y": [2, 3, 4]})
    table = tk.TabConditionalPredictor.from_name(test_estimator_name, frame)
    query = tk.TabTensor.from_pandas(frame[["x"]])
    law = table.predict_distribution(query, target="group", given="x")
    np.testing.assert_allclose(np.exp(law.log_prob("a")), [2 / 3] * 3)
    np.testing.assert_array_equal(table.predict(query, target="y", given="x"), [3] * 3)
    with pytest.raises(ValueError, match="no predictive distribution"):
        table.predict_distribution(query, target="y", given="x")


def test_conditional_positional_columns_resolve_weights_once_per_task(tiny_weights, monkeypatch):
    from dataclasses import replace

    preset = tk.inference_preset("Kumo-Small")
    calls = []

    def resolve(task, source):
        calls.append(task)
        return preset.checkpoint(task, source)

    instrumented = replace(preset, checkpoint=resolve)
    for module in ("conditional", "inference.loading"):
        monkeypatch.setattr(f"tabkit.{module}.inference_preset", lambda name: instrumented)
    x = np.random.default_rng(5).normal(size=(22, 3))
    x[:, 1] = np.arange(len(x)) % 2
    table = tk.TabConditionalPredictor.from_name(
        "Kumo-Small",
        x[:16],
        categorical_columns=[1],
        weights_dir=tiny_weights,
        device="cpu",
        n_jobs=1,
        num_estimators=2,
    )
    for target in [0, 1, 2, 0]:
        prediction = table.predict_distribution(x[16:], target=target)
        assert np.isfinite(prediction.log_prob(x[16:, target])).all()
    assert calls == ["regression", "classification"]


def test_tensor_reference_decodes_only_the_conditional_target(tiny_weights, monkeypatch):
    values = torch.arange(72.0).reshape(24, 3)
    values[2, 2] = torch.nan
    table = tk.TabTensor.from_tensor(values, columns=("a", "b", "target"))
    monkeypatch.setattr(tk.TabTensor, "to_pandas", lambda *_: pytest.fail("full table decoded"))
    with tk.record_inference() as trace:
        reference = tk.TabConditionalPredictor.from_name(
            "Kumo-Small", table, device="cpu", weights=tiny_weights, num_estimators=1
        )
        with reference.prepare_context("target") as context:
            assert context.rows == 23
            p = context.predict_point(table[:3].select_columns(["b", "a"]))
        assert trace.table_conversions["cpu->series"] == 1
    assert p.shape == (3,) and np.isfinite(p).all()

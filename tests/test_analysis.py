"""The public analysis interface on real estimator paths and stored predictions."""

import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LinearRegression, LogisticRegression

import tabkit as tk
from tabkit.explain import partial_dependence


def test_one_prediction_for_metrics_permutation_baseline_and_row(monkeypatch):
    X = pd.DataFrame({"a": [0, 1, 2, 3], "b": [1, 0, 1, 0]}, index=[9, 2, 6, 3])
    y = pd.Series([4, 4, 8, 8], index=X.index)
    model = LogisticRegression().fit(X, y)
    proba = model.predict_proba
    calls = []

    def count(data):
        calls.append(len(data))
        return proba(data)

    monkeypatch.setattr(model, "predict_proba", count)
    analysis = tk.analyze(model, X, class_label=4)
    assert not calls
    pred = analysis.predictions
    expected = proba(X)
    np.testing.assert_allclose(pred.probabilities, expected)
    loss = analysis.uncertainty(y).metrics["log_loss"]
    assert loss == pytest.approx(-pred.log_prob(y).mean())
    assert analysis.label_quality(y).index.equals(X.index)
    np.testing.assert_allclose(analysis.row(2).predictions.probabilities, expected[2:3])
    assert calls == [4]
    with pytest.raises(ValueError, match="index"):
        analysis.uncertainty(y[::-1])
    report = analysis.feature_importance(y, n_repeats=2, random_state=4)
    assert report.baseline_score == pytest.approx(-loss)
    assert list(report.to_frame().index) == ["a", "b"]
    assert calls == [4] * 5
    np.testing.assert_array_equal(pred.probabilities, expected)
    reversed_pred = tk.ClassificationPrediction(expected[:, ::-1], model.classes_[::-1])
    comparison = tk.paired_comparison(
        y, pred, reversed_pred, classes=[8, 4], metric="brier", n_resamples=10
    )
    assert comparison.difference == 0
    analysis.clear_cache()
    np.testing.assert_allclose(analysis.predictions.probabilities, expected)
    assert len(calls) == 6


def test_label_is_not_a_column_position_and_context_uses_the_same_target():
    X = pd.DataFrame({11: [0, 1, 2, 3, 4, 5], 42: [1, 0] * 3})
    y = np.array([1, 2, 3, 1, 2, 3])
    model = LogisticRegression().fit(X, y)
    q = X.iloc[[5, 2]]
    with pytest.raises(ValueError, match="class_label"):
        tk.analyze(model, q).partial_dependence(11)
    analysis = tk.analyze(model, q, class_label=1)
    curve = analysis.feature_response(11, values=[0.5, 3])
    changed = q.copy()
    changed[11] = 0.5
    np.testing.assert_allclose(curve.individual[:, 0], model.predict_proba(changed)[:, 0])
    np.testing.assert_allclose(curve.average, curve.individual.mean(0))
    assert curve.to_frame().index.equals(q.index)
    effect = analysis.context_influence(X, y, positions=[0])
    np.testing.assert_allclose(effect.baseline, model.predict_proba(q)[:, 0])
    single = analysis.row(1).context_influence(X, y, positions=[0])
    assert single.query_position.tolist() == [1]
    np.testing.assert_allclose(single.change, effect.change.iloc[1:])
    with pytest.raises(ValueError, match="class_label"):
        tk.analyze(model, q, class_label=0)
    with pytest.raises(IndexError):
        analysis.row(-1)


def test_regression_and_categorical_curves_preserve_input():
    X = np.arange(6).reshape(-1, 1)
    model = LinearRegression().fit(X, X[:, 0])
    np.testing.assert_allclose(partial_dependence(model, X, 0, values=[1.5]).average, [1.5])
    with pytest.raises(ValueError, match="class_label"):
        tk.analyze(model, X, class_label=0)

    class CategoryRegressor:
        def predict(self, data):
            return data.segment.cat.codes.to_numpy()

    frame = pd.DataFrame({"segment": pd.Categorical(["b", "a"])})
    curve = (
        tk.analyze(CategoryRegressor(), frame).row(1).feature_response("segment", values=["a", "b"])
    )
    np.testing.assert_array_equal(curve.individual, [[0, 1]])
    assert frame.segment.tolist() == ["b", "a"]


def test_cached_native_readouts_keep_fit_positions_and_refit_invalidates(
    tiny_classifier, monkeypatch
):
    X = np.random.default_rng(0).normal(size=(32, 4))
    y = np.arange(32) % 2
    model = tiny_classifier.set_params(num_estimators=2, cache_context=True).fit(X, y)
    batch = tk.analyze(model, X[:3])
    members = batch.members()
    attention = batch.attention(layer="last_icl")
    embeddings = batch.embeddings(return_members=True)
    assert batch.member_disagreement().disagreement.shape == (3,)

    def unexpected(*args, **kwargs):
        pytest.fail("A cached request should not trigger another forward")

    with monkeypatch.context() as patch:
        for name in ["predict_proba", "get_embeddings", "get_attention_readout", "predict_members"]:
            patch.setattr(model, name, unexpected)
        single = batch.row(2)
        np.testing.assert_allclose(single.predictions.probabilities, members.prediction[2:3])
        np.testing.assert_allclose(single.embeddings(return_members=True), embeddings[:, 2:3])
        np.testing.assert_allclose(single.members().values, members.values[:, 2:3])
        top = single.support_attention(layer="last_icl", top_k=3)
        expected = np.argsort(-attention.weights[2], kind="stable")[:3]
        np.testing.assert_array_equal(top.context_position, attention.context_positions[expected])
        assert top.index.tolist() == [2] * 3
        assert top.query_position.tolist() == [2] * 3
    model.fit(X, y)
    with pytest.raises(NotFittedError, match="refit"):
        _ = batch.predictions


def test_single_regression_row_keeps_mixture_and_point_metrics(tiny_weights):
    X = np.random.default_rng(1).normal(size=(40, 3))
    model = tk.AutoModel.from_name(
        "Kumo-Small",
        task="regression",
        weights=tiny_weights,
        device="cpu",
        num_estimators=1,
        num_contexts=2,
        context_selector=tk.RandomContext(20, seed=4),
    ).fit(X, X[:, 0])
    batch = tk.analyze(model, X[:4])
    pred = batch.predictions
    row = batch.row(2).predictions
    assert row.distribution_kind == "mixture"
    np.testing.assert_allclose(row.cdf(0), pred.cdf(0)[2:3])
    metrics = tk.uncertainty_report(X[:4, 0], pred).metrics
    assert metrics["mae"] == pytest.approx(abs(X[:4, 0] - pred.mean).mean())
    assert tk.label_quality(X[:4, 0], pred).shape[0] == 4


def test_internal_member_spread_preserves_scale_and_class_probabilities():
    metadata = tk.OutputMetadata("standardized", levels=np.array([0.25, 0.75]))
    quantiles = tk.MemberOutput(
        np.array([[[0, 0]], [[2, 2]]]), "standardized_quantiles", metadata=metadata
    )
    spread = tk.member_disagreement(quantiles)
    assert spread.metadata is metadata
    np.testing.assert_allclose(spread.standard_deviation, [1])
    logits = tk.MemberOutput(
        np.array([[[0, -np.inf]], [[-np.inf, 0]]]), "logits", classes=np.arange(2)
    )
    np.testing.assert_allclose(tk.member_disagreement(logits).disagreement, [np.log(2)])


def test_fitted_ensemble_reuses_weighted_predictions(monkeypatch):
    from tabkit.ensemble import FittedClassifierEnsemble

    X = np.arange(6).reshape(-1, 1)
    a = LogisticRegression().fit(X, [0, 0, 0, 1, 1, 1])
    b = LogisticRegression().fit(X, [0, 1, 0, 1, 0, 1])
    ensemble = FittedClassifierEnsemble([a, b], weights=[1, 3])
    batch = tk.analyze(ensemble, X)
    report = batch.member_disagreement()
    np.testing.assert_allclose(report.probabilities, ensemble.predict_proba(X))
    monkeypatch.setattr(a, "predict_proba", lambda X: pytest.fail("unexpected prediction"))
    np.testing.assert_allclose(batch.predictions.probabilities, report.probabilities)
    assert batch.member_disagreement() is report


def test_shapley_output_uses_first_binary_label():
    pytest.importorskip("shapiq")
    X = pd.DataFrame(np.random.default_rng(0).normal(size=(20, 3)), columns=list("abc"))
    model = LogisticRegression().fit(X, np.where(X.a > 0, "red", "blue"))
    batch = tk.analyze(model, X.iloc[16:], class_label="blue")
    out = batch.row(2).shapley(background=X.iloc[:16], budget=8)
    assert out.class_label == "blue"
    assert out.to_frame().index.tolist() == [18]
    np.testing.assert_allclose(
        out.base_values + out.values.sum(1), model.predict_proba(X.iloc[[18]])[:, 0]
    )
    pytest.importorskip("shap")
    np.testing.assert_array_equal(out.to_shap().values, out.values)

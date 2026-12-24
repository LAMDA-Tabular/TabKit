"""Check held-out multiclass decisions against direct grid evaluation."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from tiny_models import Member

import tabkit as tk
from tabkit.decisions import MulticlassDecisionThreshold
from tabkit.ensemble import FittedClassifierEnsemble

STRATEGIES = ("ovr", "joint", "regularized", "constrained")


def fixed():
    return Member(
        np.array([[0.5, 0.5, 0], [0.6, 0.4, 0], [0.2, 0, 0.8]]),
        np.array(["z", "a", "b"]),
    )


def test_manual_thresholds_are_relative_and_defensively_copied():
    member = fixed()
    X = range(3)
    rule = MulticlassDecisionThreshold(member)
    np.testing.assert_array_equal(rule.predict(X), ["z", "z", "b"])
    rule.tune(X, member.classes_)
    assert rule.best_score_ is not None
    thresholds = pd.Series({"b": 1.0, "a": 0.5, "z": 1.0})
    rule.thresholds = thresholds
    thresholds[:] = 9
    rule.thresholds_[0] = 7
    assert rule.best_score_ is None
    np.testing.assert_array_equal(rule.thresholds, [1, 0.5, 1])
    np.testing.assert_array_equal(rule.predict(X), ["a", "a", "b"])
    np.testing.assert_array_equal(rule.predict_proba(X), member.values)


def test_ovr_matches_binary_f1_grid_with_plateaus():
    rng = np.random.default_rng(14)
    p = rng.multinomial(10, [0.7, 0.2, 0.1], size=57) / 10
    y = np.repeat([0, 1, 2], [45, 11, 1])
    rule = MulticlassDecisionThreshold(Member(p, np.arange(3))).tune(range(len(y)), y)
    grid = np.linspace(0.01, 0.99, 198)
    for k, threshold in enumerate(rule.thresholds_):
        scores = np.array([f1_score(y == k, p[:, k] >= t) for t in grid])
        left = right = scores.argmax()
        while left and scores[left - 1] >= scores.max() - 0.002:
            left -= 1
        while right + 1 < len(grid) and scores[right + 1] >= scores.max() - 0.002:
            right += 1
        mid = (left + right) // 2
        assert threshold == grid[1 if mid == 0 and right else mid]


@pytest.mark.parametrize("strategy", STRATEGIES[1:])
@pytest.mark.parametrize("classes", [3, 7])
def test_joint_objective_against_all_one_class_moves(strategy, classes):
    rng = np.random.default_rng(73)
    y = rng.permutation(np.arange(99) % classes)
    p = rng.multinomial(20, np.full(classes, 1 / classes), size=len(y)) / 20
    model = Member(p, np.arange(classes))
    rule = MulticlassDecisionThreshold(model).tune(range(len(y)), y, strategy=strategy)
    assert model.calls == 1
    t = rule.thresholds_
    baseline = (p.argmax(1) == y).mean()

    def objective(values):
        pred = (p / values).argmax(1)
        if strategy == "constrained" and (y == pred).mean() < baseline - 0.005:
            return -np.inf
        score = f1_score(y, pred, average="macro")
        if strategy == "regularized":
            score -= 0.02 * np.mean(np.log(values) ** 2)
        return score

    actual = f1_score(y, rule.predict(range(len(y))), average="macro")
    assert rule.best_score_ == pytest.approx(actual)
    best = objective(t)
    assert best >= objective(np.ones(classes)) - 1e-12
    for k in range(classes):
        candidate = t.copy()
        for cutoff in np.exp2(np.arange(-32, 33) / 16):
            candidate[k] = cutoff
            assert objective(candidate) <= best + 1e-12


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_oof_aligns_columns_and_uses_no_in_sample_predictions(strategy):
    model = fixed()
    rule = MulticlassDecisionThreshold(model)
    index = pd.Index([4, 9, 7])
    y = pd.Series(model.classes_, index=index)
    values = pd.DataFrame(model.values, columns=model.classes_, index=index)
    result = tk.OOFResult(
        values.iloc[:, ::-1], np.arange(3), ["a", "b", "z"], None, None, index
    )
    rule.tune(result, y, strategy=strategy)
    assert model.calls == 0
    before = rule.thresholds_
    score = rule.best_score_
    rule.tune(values, y, strategy=strategy)
    assert model.calls == 1
    np.testing.assert_array_equal(rule.thresholds_, before)
    assert rule.best_score_ == score
    for bad in (
        replace(result, fold_ids=[0, 1, -1]),
        replace(result, fold_ids=[1, 1, 1]),
        replace(result, index=index[::-1]),
        replace(result, predictions=values.iloc[::-1]),
        replace(result, classes=None),
        replace(result, classes=["a", "b", "other"]),
    ):
        with pytest.raises(ValueError):
            rule.tune(bad, y, strategy=strategy)
    assert model.calls == 1
    np.testing.assert_array_equal(rule.thresholds_, before)
    assert rule.best_score_ == score


def test_real_grouped_oof_and_refit():
    rng = np.random.default_rng(77)
    X = pd.DataFrame(rng.normal(size=(120, 4)))
    y = pd.Series(np.tile([-9, 6, 19], 40))
    groups = np.repeat(np.arange(20), 6)
    result = tk.oof_predict(LogisticRegression(), X, y, groups=groups, cv=4, refit=True)
    for group in np.unique(groups):
        assert len(np.unique(result.fold_ids[groups == group])) == 1
    rule = MulticlassDecisionThreshold(result.estimator).tune(result, y, strategy="joint")
    expected = result.classes[(result.predictions / rule.thresholds_).argmax(1)]
    assert rule.best_score_ == pytest.approx(f1_score(y, expected, average="macro"))
    with pytest.raises(ValueError, match="indices"):
        rule.tune(result, y.iloc[::-1])


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_native_and_ensemble_preserve_probabilities(tiny_classifier, strategy):
    X = pd.DataFrame(np.random.default_rng(42).normal(size=(48, 3)))
    y = np.tile(["c", "b", "a"], 16)
    m = tiny_classifier.fit(X[:24], y[:24])
    other = LogisticRegression().fit(X[:24], y[:24])
    for model in (m, FittedClassifierEnsemble([m, other])):
        before = model.predict_proba(X[36:])
        rule = MulticlassDecisionThreshold(model)
        rule.tune(X[24:36], y[24:36], strategy=strategy)
        np.testing.assert_array_equal(rule.predict_proba(X[36:]), before)
        expected = model.classes_[(before / rule.thresholds_).argmax(axis=1)]
        np.testing.assert_array_equal(rule.predict(X[36:]), expected)
    m.fit(X[:24], y[:24])
    with pytest.raises(NotFittedError):
        rule.predict(X[36:])


@pytest.mark.parametrize("value", [True, -1, 0, np.nan, np.inf, "1", 2j, None, 1e-320])
def test_invalid_thresholds(value):
    with pytest.raises(ValueError):
        MulticlassDecisionThreshold(fixed(), thresholds=[1, 1, value])


@pytest.mark.parametrize("values", [1, [1, 2], [[1, 1, 1]], pd.Series([1, 2, 3])])
def test_thresholds_require_one_value_per_class(values):
    with pytest.raises(ValueError):
        MulticlassDecisionThreshold(fixed(), thresholds=values)


@pytest.mark.parametrize("options", [
    {"strategy": "other"}, {"strategy": []}, {"regularization": 0},
    {"strategy": "regularized", "regularization": -1},
    {"strategy": "regularized", "regularization": True},
    {"strategy": "regularized", "regularization": np.inf},
    {"strategy": "joint", "max_accuracy_drop": 0},
    {"strategy": "constrained", "max_accuracy_drop": np.nan},
    {"strategy": "constrained", "max_accuracy_drop": 1.1},
])
def test_invalid_options_do_not_query_the_classifier(options):
    model = fixed()
    with pytest.raises(ValueError):
        MulticlassDecisionThreshold(model).tune(range(3), model.classes_, **options)
    assert model.calls == 0


def test_invalid_labels_and_split_fail_before_prediction():
    model = fixed()
    rule = MulticlassDecisionThreshold(model)
    X = pd.DataFrame({"x": [1, 2, 3]})
    for y in ([], ["a"], ["a", "b", "a"], ["z", "b", "c"], ["a", "b", np.nan],
              [["a"], ["b"], ["z"]], pd.Series(model.classes_, index=[1, 2, 3])):
        with pytest.raises(ValueError):
            rule.tune(X, y)
    with pytest.raises(ValueError, match="suffix"):
        rule.tune(tk.TabTensor.from_pandas(X, support_rows=2), model.classes_)
    assert model.calls == 0


def test_estimator_guards():
    with pytest.raises(NotFittedError):
        MulticlassDecisionThreshold(LogisticRegression())
    with pytest.raises(TypeError):
        MulticlassDecisionThreshold(object())
    with pytest.raises(ValueError, match="three classes"):
        MulticlassDecisionThreshold(Member([[0, 1]], [0, 1]))
    m = fixed()
    rule = MulticlassDecisionThreshold(m)
    m.classes_ = m.classes_[::-1]
    with pytest.raises(ValueError, match="order"):
        rule.predict([0])
    assert m.calls == 0


@pytest.mark.parametrize(
    "bad", [np.eye(2), np.zeros((3, 3)), np.eye(3) * np.nan, [[0, 0, 1]]]
)
def test_failed_retune_preserves_prior_state(bad):
    m = fixed()
    rule = MulticlassDecisionThreshold(m).tune(range(3), m.classes_)
    thresholds = rule.thresholds_
    score = rule.best_score_
    m.values = bad
    with pytest.raises(ValueError):
        rule.tune(range(3), m.classes_, strategy="regularized")
    np.testing.assert_array_equal(rule.thresholds_, thresholds)
    assert rule.best_score_ == score


def test_custom_constraints_and_regularization():
    rng = np.random.default_rng(12)
    p = rng.dirichlet([7, 2, 1], size=400)
    y = rng.permutation(np.repeat([0, 1, 2], [330, 60, 10]))
    X = range(len(y))
    rule = MulticlassDecisionThreshold(Member(p, np.arange(3)))
    rule.tune(X, y, strategy="joint")
    joint = rule.thresholds_
    rule.tune(X, y, strategy="regularized", regularization=0)
    np.testing.assert_array_equal(rule.thresholds_, joint)
    rule.tune(X, y, strategy="constrained", max_accuracy_drop=1)
    np.testing.assert_array_equal(rule.thresholds_, joint)
    for drop in (0, 0.005, 0.05):
        rule.tune(X, y, strategy="constrained", max_accuracy_drop=drop)
        loss = (p.argmax(1) == y).sum() - (rule.predict(X) == y).sum()
        assert loss <= drop * len(y)
    rule.tune(X, y, strategy="regularized", regularization=1e308)
    np.testing.assert_array_equal(rule.thresholds_, np.ones(3))


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_same_input_probabilities_give_same_cutoffs_at_grid_boundaries(strategy):
    p = np.eye(3)
    cutoff = np.linspace(0.01, 0.99, 198)[10]
    p[0] = [cutoff, 1 - cutoff + 1e-6, 0]
    order = np.arange(3)
    oof = tk.OOFResult(p, order, order, None, None)
    rule = MulticlassDecisionThreshold(Member(p, order))
    rule.tune(range(3), order, strategy=strategy)
    thresholds = rule.thresholds_
    rule.tune(oof, order, strategy=strategy)
    np.testing.assert_array_equal(rule.thresholds_, thresholds)


def test_dataframe_outputs_and_class_reordering():
    X = pd.DataFrame({"feature": [2, 3, 1]}, index=[90, 60, 20])
    model = fixed()
    expected = model.values.copy()
    model.values = pd.DataFrame(
        expected, columns=model.classes_, index=X.index
    ).iloc[:, ::-1]
    rule = MulticlassDecisionThreshold(model)
    np.testing.assert_array_equal(rule.predict_proba(X), expected)
    with pytest.raises(ValueError, match="index"):
        rule.predict(X.iloc[::-1])
    model.values.columns = ["b", "a", "other"]
    with pytest.raises(ValueError, match="columns"):
        rule.predict(X)
    result = tk.OOFResult(expected, [0, 1, 2], model.classes_, None, None)
    model.classes_ = model.classes_[::-1]
    with pytest.raises(ValueError, match="order"):
        rule.tune(result, result.classes)


def test_missing_class_in_oof_and_misaligned_tensor_index():
    model = fixed()
    rule = MulticlassDecisionThreshold(model)
    result = tk.OOFResult(model.values, [0, 1, 2], model.classes_, None, None)
    with pytest.raises(ValueError, match="every fitted class"):
        rule.tune(result, ["z", "a", "a"])
    X = pd.DataFrame({"feature": [1, 2, 3]}, index=[3, 4, 5])
    with pytest.raises(ValueError, match="index"):
        rule.tune(tk.TabTensor.from_pandas(X), pd.Series(model.classes_))
    assert model.calls == 0


def test_constrained_accepts_exact_whole_row_budget():
    # (3 / 47) * 47 rounds below three. Moving the first five predictions
    # from class 0 to class 1 loses four correct labels and gains one.
    p = np.eye(3)[[0] * 6 + [2] * 40 + [0]]
    p[:5] = [0.51, 0.49, 0]
    y = np.zeros(47, dtype=int)
    y[4], y[-1] = 1, 2
    rule = MulticlassDecisionThreshold(Member(p, np.arange(3)))
    for limit, expected in [(3 / 47, 2), (np.nextafter(3 / 47, 0), 5)]:
        rule.tune(range(47), y, strategy="constrained", max_accuracy_drop=limit)
        assert (rule.predict(range(47)) == y).sum() == expected


def test_masked_cutoffs_do_not_overwrite_tuned_state():
    model = fixed()
    rule = MulticlassDecisionThreshold(model).tune(range(3), model.classes_)
    before, score = rule.thresholds_, rule.best_score_
    with pytest.raises(ValueError, match="masked"):
        rule.thresholds = np.ma.array([1, 2, 3], mask=[True, False, False])
    np.testing.assert_array_equal(rule.thresholds_, before)
    assert rule.best_score_ == score


def test_oof_masks_and_bad_metadata_rejected_before_query():
    model = fixed()
    rule = MulticlassDecisionThreshold(model)
    y = model.classes_
    result = tk.OOFResult(model.values, [0, 1, 2], y, None, None)
    mask = [False, True, False]
    for bad in (
        replace(result, predictions=np.ma.array(model.values, mask=np.eye(3))),
        replace(result, classes=np.ma.array(y, mask=mask)),
        replace(result, fold_ids=np.ma.array(result.fold_ids, mask=mask)),
        replace(result, index=[1, 2, 3]),
    ):
        with pytest.raises(ValueError):
            rule.tune(bad, y)
    with pytest.raises(ValueError):
        rule.tune(result, None)
    assert model.calls == 0


def test_joint_move_limit_returns_last_feasible_decisions():
    # Each pair needs a separate move. One of 65 pairs must stay unresolved
    # when the search returns after the documented 64 improving steps.
    labels = np.arange(130)
    p = np.eye(len(labels))
    odds = labels[1::2]
    p[odds, odds - 1] = 0.51
    p[odds, odds] = 0.49
    rule = MulticlassDecisionThreshold(Member(p, labels))
    rule.tune(labels, labels, strategy="constrained", max_accuracy_drop=0)
    actual = rule.predict(labels)
    assert (actual != labels).sum() == 1
    assert rule.best_score_ == pytest.approx(f1_score(labels, actual, average="macro"))

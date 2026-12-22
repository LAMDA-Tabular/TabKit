"""Public contracts for label review, uncertainty summaries and teacher outputs."""

import pickle

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator
from sklearn.cluster import KMeans
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import TimeSeriesSplit
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from tiny_models import mixed_table

import tabkit as tk
from tabkit.uncertainty import interval_metrics, prediction_set_metrics


def test_margin_and_self_confidence_preserve_rows_and_class_order():
    p = pd.DataFrame(
        [[0.7, 0.2, 0.1], [0.3, 0.3, 0.4], [0.0, 1.0, 0.0]],
        index=[14, 4, 1],
        columns=["c", "a", "b"],
    )
    before = p.copy()
    y = pd.Series(["a", "b", "c"], index=p.index)
    r = tk.label_quality(y, p)
    np.testing.assert_allclose(r.margin, [-0.5, 0.1, -1])
    np.testing.assert_allclose(r.quality, [0.25, 0.55, 0])
    assert r.prediction.tolist() == ["c", "b", "a"]
    assert r.nsmallest(1, "quality").index.tolist() == [1]
    other = tk.label_quality(
        y, p.iloc[:, ::-1], classes=p.columns, method="self_confidence"
    )
    np.testing.assert_allclose(other.quality, [0.2, 0.4, 0])
    pd.testing.assert_frame_equal(p, before)


@pytest.mark.parametrize("method", ["self_confidence", "margin"])
def test_binary_ranking_with_boolean_labels(method):
    p = pd.DataFrame([[0.8, 0.2], [0.1, 0.9]], columns=[True, False])
    r = tk.label_quality([True, True], p, classes=[False, True], method=method)
    np.testing.assert_allclose(r.quality, [0.8, 0.1])


def test_regression_ranking_handles_zero_and_changes_of_units():
    y = np.array([10.0, 11.0, 12.0, 13.0])
    p = y + np.array([0.0, -2.0, 6.0, 3.0])
    r = tk.label_quality(y, p)
    np.testing.assert_allclose(r.quality, [1, 0.6, 1 / 3, 0.5])
    np.testing.assert_allclose(r.absolute_error, [0, 2, 6, 3])
    np.testing.assert_allclose(tk.label_quality(y * 20, p * 20).quality, r.quality)
    assert (tk.label_quality(y, y).quality == 1).all()


def test_invalid_quality_method():
    with pytest.raises(ValueError, match="margin"):
        tk.label_quality([1], [[0.3, 0.7]], classes=[0, 1], method="residual")
    with pytest.raises(ValueError, match="residual"):
        tk.label_quality([1], [1], method="margin")


@pytest.mark.parametrize(
    "bad,classes",
    [
        ([[0, 1]], None),
        ([[0, 1]], [0, 0]),
        ([[0, 1]], [1, 2]),
        ([[0, 1]], [0, None]),
        ([[0, 1]], [0]),
        ([[0.6, 0.3]], [0, 1]),
        ([[-0.1, 1.1]], [0, 1]),
        ([[1, np.nan]], [0, 1]),
        ([[1, 0], [0, 1]], [0, 1]),
        ([1.0, 2.0], None),
        ([np.inf], None),
        ([1], [0, 1]),
    ],
)
def test_invalid_outputs(bad, classes):
    with pytest.raises(ValueError):
        tk.label_quality([0], bad, classes=classes)


@pytest.mark.parametrize("classes", [[0, 1], [0, 2], [0, 1, 2]])
def test_bad_probability_columns(classes):
    p = pd.DataFrame([[0.1, 0.9]], columns=[0, 0] if classes == [0, 1] else [0, 1])
    with pytest.raises(ValueError, match="column"):
        tk.uncertainty_report([0], p, classes=classes)


def test_probabilities_empty_bins_and_exact_boundaries():
    p = np.array([[1.0, 0.0], [0.5, 0.5], [0.4, 0.6], [0.0, 1.0]])
    saved = p.copy()
    y = [0, 1, 1, 0]
    r = tk.uncertainty_report(y, p, classes=[0, 1], n_bins=10)
    assert isinstance(r, tk.UncertaintyReport)
    assert r.metrics["accuracy"] == 0.5
    assert r.metrics["log_loss"] == pytest.approx(log_loss(y, p))
    assert r.metrics["brier"] == pytest.approx((0.5 + 0.32 + 2) / 4)
    assert r.reliability["count"].tolist() == [0, 0, 0, 0, 0, 1, 1, 0, 0, 2]
    assert r.reliability.iloc[:5].gap.isna().all()
    assert r.metrics["ece"] == pytest.approx((0.5 + 0.4 + 1) / 4)
    assert r.metrics["mce"] == pytest.approx(0.5)
    assert r.coverage is None
    np.testing.assert_array_equal(p, saved)


def test_multiclass_coverage_strata_and_empty_sets():
    y = ["red", "blue", "red", "blue"]
    p = pd.DataFrame([[0.8, 0.1, 0.1]] * 4, columns=["red", "blue", "green"])
    sets = [["red"], ["red"], [], ["red", "blue"]]
    r = tk.uncertainty_report(y, p, prediction_sets=sets)
    for key, value in vars(prediction_set_metrics(y, sets)).items():
        assert r.metrics[key] == pytest.approx(value)
    assert r.coverage["size"].tolist() == [0, 1, 2]
    np.testing.assert_allclose(r.coverage.coverage, [0, 0.5, 1])
    assert r.metrics["accuracy"] == 0.5
    with pytest.raises(ValueError, match="unknown class"):
        tk.uncertainty_report(y, p, prediction_sets=[["unknown"]] * 4)


@pytest.mark.parametrize("bins", [1, 2, 10])
def test_interval_report_keeps_tied_widths_together(bins):
    bounds = np.array([[1, 1], [0, 2], [1, 3], [1, 3], [3, 7]])
    y = np.array([1, 0, 4, 3, 2])
    p = np.array([2, 2, 4, 0, 2])
    r = tk.uncertainty_report(y, p, intervals=bounds, n_bins=bins)
    assert r.reliability is None
    assert r.metrics["mae"] == pytest.approx(1.2)
    assert r.metrics["rmse"] == pytest.approx(np.sqrt(14 / 5))
    for key, value in vars(interval_metrics(y, bounds)).items():
        assert r.metrics[key] == pytest.approx(value)
    c = r.coverage
    assert c["count"].sum() == len(y)
    assert np.all(c.min_width.to_numpy()[1:] > c.max_width.to_numpy()[:-1])
    assert np.average(c.coverage, weights=c["count"]) == pytest.approx(0.6)


@pytest.mark.parametrize("bins", [False, 0, -1, 2.5, 1001])
def test_bad_bins(bins):
    with pytest.raises(ValueError, match="n_bins"):
        tk.uncertainty_report([0], [0.0], n_bins=bins)


def test_report_rejects_incompatible_predictions():
    with pytest.raises(ValueError, match="Intervals"):
        tk.uncertainty_report([0], [[1, 0]], classes=[0, 1], intervals=[[0, 1]])
    with pytest.raises(ValueError, match="sets"):
        tk.uncertainty_report([0], [1], prediction_sets=[[0]])
    with pytest.raises(ValueError, match="Lower"):
        tk.uncertainty_report([0], [0.0], intervals=[[1, 0]])
    with pytest.raises(ValueError, match="indices"):
        tk.uncertainty_report(
            pd.Series([0, 1]),
            [0.0, 1.0],
            intervals=pd.DataFrame([[0, 0], [1, 1]], index=[1, 0]),
        )


def test_extreme_point_errors():
    limit = np.finfo(float).max
    r = tk.uncertainty_report([0.0, 0.0], [limit, -limit])
    assert r.metrics["rmse"] == limit == r.metrics["mae"]
    with pytest.raises(ValueError, match="float64"):
        tk.label_quality([-limit], [limit])


@pytest.mark.parametrize("regression", [False, True])
def test_indexed_oof_results_reject_misaligned_labels_and_student_rows(regression):
    X = pd.DataFrame({"x": range(20)}, index=range(50, 70))
    y = X.x % 2
    base = DummyRegressor() if regression else DummyClassifier()
    o = tk.oof_predict(base, X, y, cv=2)
    assert tk.label_quality(y, o).index.equals(X.index)
    with pytest.raises(ValueError, match="indices"):
        tk.label_quality(y.iloc[::-1], o)
    with pytest.raises(ValueError, match="indices"):
        tk.uncertainty_report(y.iloc[::-1], o)
    with pytest.raises(ValueError, match="indices"):
        tk.distill(base, X.iloc[::-1], y.to_numpy(), o)
    with pytest.raises(ValueError, match="already"):
        tk.label_quality(y, o, classes=[0, 1])


def test_partial_oof_cannot_be_used_implicitly():
    X = np.arange(12)[:, None]
    y = X[:, 0]
    m = DummyRegressor()
    o = tk.oof_predict(m, X, y, cv=TimeSeriesSplit(3), allow_partial=True)
    for fn in (tk.label_quality, tk.uncertainty_report):
        with pytest.raises(ValueError, match="cover"):
            fn(y, o)
    with pytest.raises(ValueError, match="cover"):
        tk.distill(m, X, y, o)


@pytest.mark.parametrize("alpha", [0, 0.35, 1])
def test_soft_targets_match_analytic_probabilities(alpha):
    X = np.repeat([[0.0], [1.0]], 4, axis=0)
    y = np.array(["b", "b", "b", "a", "a", "a", "a", "b"])
    p = pd.DataFrame([[0.4, 0.6]] * 4 + [[0.8, 0.2]] * 4, columns=["b", "a"])
    saved = p.copy()
    student = DecisionTreeClassifier(max_depth=1, random_state=5)
    fitted = tk.distill(student, X, y, p, alpha=alpha)
    expected = (1 - alpha) * np.array([0.75, 0.25]) + alpha * np.array([0.4, 0.8])
    np.testing.assert_array_equal(fitted.classes_, ["a", "b"])
    np.testing.assert_allclose(fitted.predict_proba([[0], [1]])[:, 1], expected)
    assert not hasattr(student, "classes_")
    pd.testing.assert_frame_equal(p, saved)
    copy = pickle.loads(pickle.dumps(fitted))
    np.testing.assert_array_equal(copy.predict(X), fitted.predict(X))


def test_multiclass_soft_targets_and_original_student_is_unchanged():
    X = np.ones((9, 1))
    y = np.array([8, 4, 2] * 3)
    p = np.tile([0.2, 0.7, 0.1], (9, 1))
    original = DummyClassifier().fit(X, y)
    student = tk.distill(original, X, y, p, classes=[8, 4, 2], alpha=1)
    np.testing.assert_allclose(student.predict_proba(X[:1]), [[0.1, 0.7, 0.2]])
    np.testing.assert_allclose(original.predict_proba(X[:1]), np.ones((1, 3)) / 3)


def test_student_receives_blended_regression_targets():
    X = np.arange(12)[:, None]
    y = X[:, 0] * 2
    model = tk.distill(LinearRegression(), X, y, 4 * y, alpha=0.25)
    np.testing.assert_allclose(model.predict(X), 1.75 * y, atol=1e-10)


@pytest.mark.parametrize("alpha", [-1, 1.01, np.inf, np.nan, True, "0"])
def test_distill_rejects_bad_alpha(alpha):
    with pytest.raises(ValueError, match="alpha"):
        tk.distill(LinearRegression(), [[1]], [1], [2], alpha=alpha)


def test_distill_rejects_unsupported_tasks_and_row_counts():
    X = np.arange(2)[:, None]
    p = pd.DataFrame([[0.8, 0.2], [0.2, 0.8]])
    for student in [KNeighborsClassifier(), LinearRegression()]:
        with pytest.raises(TypeError, match="sample_weight"):
            tk.distill(student, X, [0, 1], p)
    with pytest.raises(TypeError, match="regression"):
        tk.distill(LogisticRegression(), X, [0, 1], [0.2, 0.5])
    with pytest.raises(ValueError, match="row"):
        tk.distill(DummyClassifier(), X[:1], [0, 1], p)
    with pytest.raises(ValueError, match="cover"):
        tk.distill(DummyClassifier(), X, [0, 0], p)
    with pytest.raises(ValueError, match="positive"):
        tk.distill(
            DummyClassifier(), X, [0, 1], [[0, 1], [0, 1]], classes=[0, 1], alpha=1
        )
    for limit in [0, False, 3, 2.1]:
        with pytest.raises(ValueError, match="max_expanded_rows"):
            tk.distill(DummyClassifier(), X, [0, 1], p, max_expanded_rows=limit)


def test_distill_rejects_a_student_that_drops_a_class():
    class Bad(BaseEstimator):
        def fit(self, X, y, sample_weight=None):
            self.classes_ = np.array([0])
            return self

    with pytest.raises(ValueError, match="preserve"):
        tk.distill(Bad(), [[0], [1]], [0, 1], np.eye(2), classes=[0, 1])


def test_distill_rejects_frozen_student():
    frozen = pytest.importorskip("sklearn.frozen")
    f = frozen.FrozenEstimator(DummyRegressor().fit([[1]], [1]))
    with pytest.raises(ValueError, match="clone"):
        tk.distill(f, [[1]], [1], [0.5])


@pytest.mark.parametrize("name", ["Kumo-Small", "TabFM"])
@pytest.mark.parametrize("task", ["classification", "regression"])
def test_oof_teacher_and_standalone_student(name, task, tiny_weights):
    X, y, q = mixed_table(task)
    teacher = tk.AutoModel.from_name(
        name, task=task, weights=tiny_weights, device="cpu", num_estimators=1, seed=7
    )
    o = tk.oof_predict(teacher, X, y, cv=2, categorical_columns=["category"])
    before = o.predictions.copy()
    quality = tk.label_quality(y, o)
    assert quality.quality.between(0, 1).all()
    assert np.isfinite(list(tk.uncertainty_report(y, o).metrics.values())).all()
    student = LogisticRegression() if task == "classification" else LinearRegression()
    features = X[["a", "b"]].fillna(0)
    fitted = tk.distill(student, features, y, o)
    np.testing.assert_array_equal(o.predictions, before)
    assert len(fitted.predict(q[["a", "b"]].fillna(0))) == len(q)
    assert fitted is not student


def test_oof_preserves_target_index_for_array_features():
    X = np.arange(12)[:, None]
    y = pd.Series(X[:, 0], index=range(30, 42))
    result = tk.oof_predict(DummyRegressor(), X, y, cv=3)
    assert result.index.equals(y.index)
    with pytest.raises(ValueError, match="indices"):
        tk.distill(LinearRegression(), X, y.iloc[::-1], result)


@pytest.mark.parametrize("n_classes", [2, 3, 9])
def test_calibration_statistics_against_direct_definitions(n_classes):
    rng = np.random.default_rng(19)
    y = rng.integers(0, n_classes, 113)
    p = rng.dirichlet(np.ones(n_classes), size=len(y))
    report = tk.uncertainty_report(y, p, classes=np.arange(n_classes), n_bins=7)
    confidence = np.max(p, axis=1)
    correct = p.argmax(axis=1) == y
    ece = 0
    for j in range(7):
        selected = (confidence >= j / 7) & (confidence < (j + 1) / 7)
        if selected.any():
            ece += abs((confidence[selected] - correct[selected]).sum()) / len(y)
    assert report.metrics["ece"] == pytest.approx(ece)
    assert report.metrics["log_loss"] == pytest.approx(
        log_loss(y, p, labels=np.arange(n_classes))
    )
    assert report.metrics["brier"] == pytest.approx(
        np.mean(np.sum((np.eye(n_classes)[y] - p) ** 2, axis=1))
    )


def test_distilled_logistic_loss_has_expected_soft_target_gradient():
    rng = np.random.default_rng(4)
    X = rng.normal(size=(60, 3))
    y = np.tile([0, 1], 30)
    p = rng.dirichlet([1, 1], size=len(X))
    alpha = 0.65
    m = tk.distill(
        LogisticRegression(C=1.0, tol=1e-11, max_iter=500),
        X,
        y,
        p,
        classes=[0, 1],
        alpha=alpha,
    )
    error = m.predict_proba(X)[:, 1] - ((1 - alpha) * y + alpha * p[:, 1])
    np.testing.assert_allclose(X.T @ error + m.coef_[0], 0.0, atol=1e-5)
    assert abs(error.sum()) < 1e-5


def test_released_student_does_not_retain_teacher_state():
    X = np.arange(16)[:, None]
    y = X[:, 0] % 2
    teacher = tk.oof_predict(DummyClassifier(), X, y, cv=2, refit=True)
    student = tk.distill(LogisticRegression(), X, y, teacher)
    initial = student.predict_proba(X)
    teacher.predictions[:] = np.nan
    teacher.estimator.fit(X, 1 - y)
    np.testing.assert_allclose(
        pickle.loads(pickle.dumps(student)).predict_proba(X), initial
    )


def test_constant_radius_roundoff_does_not_create_width_groups():
    points = np.array([0.0, 1.0, 4.0, 17.0, 37.0, 41.0, 100.0])
    bounds = np.column_stack((points - 0.1, points + 0.1))
    r = tk.uncertainty_report(points, points, intervals=bounds, n_bins=5)
    assert r.coverage["count"].tolist() == [len(points)]
    assert r.coverage["coverage"].tolist() == [1.0]


@pytest.mark.parametrize("as_list", [False, True])
def test_binary_inclusion_mask_cannot_pass_as_label_sets(as_list):
    mask = np.array([[False, True], [True, False]])
    sets = mask.tolist() if as_list else mask
    with pytest.raises(ValueError, match="predict_sets"):
        tk.uncertainty_report([0, 1], np.eye(2), classes=[0, 1], prediction_sets=sets)


def test_prediction_sets_accept_boolean_labels_and_dataframe_rows():
    y = [False, True]
    r = tk.uncertainty_report(
        y, np.eye(2), classes=y, prediction_sets=[[True], [False]]
    )
    assert r.metrics["coverage"] == 0
    sets = pd.DataFrame([["a"], ["b"]])
    assert prediction_set_metrics(["a", "b"], sets).coverage == 1


def test_bin_count_does_not_overflow_narrow_integer():
    r = tk.uncertainty_report([0, 1], np.eye(2), classes=[0, 1], n_bins=np.int8(127))
    assert len(r.reliability) == 127
    assert r.reliability.iloc[-1]["count"] == 2


@pytest.mark.parametrize("tool", [tk.label_quality, tk.uncertainty_report])
def test_interval_columns_need_exact_class_labels(tool):
    columns = pd.IntervalIndex.from_breaks([0, 1, 2])
    p = pd.DataFrame([[0.5, 0.5]], columns=columns)
    with pytest.raises(ValueError, match="columns"):
        tool([0.1], p, classes=[0.1, 0.2])
    tool([columns[0]], p)


def test_oof_payload_indices_and_fold_count():
    y = pd.Series([0, 1])
    p = pd.DataFrame(np.eye(2), index=[1, 0])
    folds = np.array([0, 1])
    oof = tk.OOFResult(p, folds, folds, None, None)
    with pytest.raises(ValueError, match="indices"):
        tk.label_quality(y, oof)
    with pytest.raises(ValueError, match="indices"):
        tk.distill(DummyClassifier(), y.to_frame(), y, oof)
    oof = tk.OOFResult(np.eye(2), pd.Series(folds, index=[1, 0]), folds, None, None)
    with pytest.raises(ValueError, match="indices"):
        tk.uncertainty_report(y, oof)
    oof = tk.OOFResult(np.eye(2), np.zeros(2, dtype=int), folds, None, None)
    with pytest.raises(ValueError, match="two folds"):
        tk.label_quality(y, oof)


def test_oof_rejects_reversed_series_index_before_fitting():
    x = pd.Series(range(6))
    with pytest.raises(ValueError, match="index"):
        tk.oof_predict(DummyRegressor(), x, x.iloc[::-1], cv=2)


@pytest.mark.parametrize("model", [StandardScaler(), KMeans(n_clusters=2)])
def test_regression_student_must_predict_targets(model):
    with pytest.raises(TypeError, match="regression"):
        tk.distill(model, [[1], [2]], [0, 1], [0.2, 0.9])


@pytest.mark.parametrize("frame", [False, True])
def test_in_place_regression_student_does_not_modify_features(frame):
    X = np.arange(8.0)[:, None]
    if frame:
        X = pd.DataFrame(X)
    original = X.copy()
    y = np.arange(8.0)
    fitted = tk.distill(LinearRegression(copy_X=False), X, y, y)
    np.testing.assert_array_equal(X, original)
    np.testing.assert_allclose(fitted.predict(X), y, atol=1e-12)


def test_datetime_and_nat_are_not_point_predictions():
    dates = np.array(["NaT", "2026-01-01"], dtype="datetime64[D]")
    with pytest.raises(ValueError, match="finite"):
        tk.uncertainty_report([0, 1], dates)


def test_regression_student_cannot_mutate_list_rows():
    class Student(BaseEstimator):
        def fit(self, X, y):
            X[0][0] = 0
            self.mean_ = np.mean(y)
            return self

        def predict(self, X):
            return np.full(len(X), self.mean_)

    X = [[1.0], [2.0]]
    model = tk.distill(Student(), X, [1, 2], [2, 3])
    assert X == [[1.0], [2.0]]
    np.testing.assert_allclose(model.predict(X), [2, 2])


def test_expanded_list_rows_are_independent():
    class Student(DummyClassifier):
        def fit(self, X, y, sample_weight=None):
            X[0][0] = 0
            assert X[1][0] == 1
            return super().fit(X, y, sample_weight=sample_weight)

    X = [[1.0], [2.0]]
    tk.distill(Student(), X, [0, 1], [[0.8, 0.2], [0.1, 0.9]], classes=[0, 1])
    assert X == [[1.0], [2.0]]


@pytest.mark.parametrize("classification", [False, True])
def test_grouped_nested_predictions_survive_reload_and_query_batching(classification):
    rng = np.random.default_rng(23)
    X = pd.DataFrame(rng.normal(size=(84, 3)), index=rng.permutation(84))
    train, query = X.iloc[:72], X.iloc[72:]
    groups = pd.Series(np.repeat(np.arange(12), 6), index=train.index)
    if classification:
        y = pd.Series(np.tile(["red", "blue", "green"], 24), index=train.index)
        calibrated = tk.CalibratedClassifier(LogisticRegression(), cv=2)
        teacher = tk.OOFClassifierEnsemble([calibrated, DummyClassifier()], cv=2)
        student = LogisticRegression()
        method = "predict_proba"
    else:
        y = train[0] + 0.1 * train[1]
        teacher = tk.OOFRegressorEnsemble([LinearRegression(), DummyRegressor()], cv=2)
        student = LinearRegression()
        method = "predict"

    result = tk.oof_predict(teacher, train, y, cv=3, groups=groups, refit=True)
    held_out = result.fold_ids == 0
    changed = y.copy()
    changed.iloc[held_out] = np.roll(y.iloc[held_out], 1)
    other = tk.oof_predict(teacher, train, changed, cv=3, groups=groups)
    np.testing.assert_allclose(
        result.predictions[held_out], other.predictions[held_out]
    )
    assert tk.label_quality(y, result).index.equals(train.index)
    report = tk.uncertainty_report(y, result)
    assert np.isfinite(list(report.metrics.values())).all()

    fitted = tk.distill(student, train, y, result)
    for model in (result.estimator, fitted):
        expected = getattr(model, method)(query)
        predict = getattr(pickle.loads(pickle.dumps(model)), method)
        actual = np.concatenate([predict(query.iloc[:5]), predict(query.iloc[5:])])
        np.testing.assert_allclose(actual, expected, atol=1e-10)
        np.testing.assert_allclose(
            predict(query.iloc[::-1]), expected[::-1], atol=1e-10
        )

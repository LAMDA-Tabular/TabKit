"""Out-of-fold prediction, calibration and shared-split ensemble contracts."""

import pickle

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.datasets import load_iris
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import (
    KFold,
    StratifiedKFold,
    TimeSeriesSplit,
    cross_val_predict,
)
from sklearn.tree import DecisionTreeClassifier
from tiny_models import mixed_table

import tabkit as tk


class Probe(ClassifierMixin, BaseEstimator):
    """Expose a reversed label order and fail if queried about a training row."""

    def fit(self, X, y, *, categorical_columns=None):
        self.seen_ = set(X.index)
        self.classes_ = np.unique(y)[::-1]
        self.columns_ = categorical_columns
        return self

    def predict_proba(self, X):
        assert self.seen_.isdisjoint(X.index)
        return pd.DataFrame({0: 1 - X["p"], 1: X["p"]}, index=X.index)

    def get_embeddings(self, X):
        assert self.seen_.isdisjoint(X.index)
        return X[["p"]].to_numpy()


def test_row_isolation_label_order_and_embedding_refit():
    X = pd.DataFrame({"p": np.linspace(0.1, 0.9, 12)}, index=np.arange(41, 29, -1))
    base = Probe()
    cv = KFold(4, shuffle=True, random_state=44)
    result = tk.oof_predict(
        base,
        X,
        np.arange(12) % 2,
        cv=cv,
        refit=True,
        return_embeddings=True,
        categorical_columns=["p"],
    )
    assert not hasattr(base, "seen_")
    np.testing.assert_array_equal(result.classes, [0, 1])
    np.testing.assert_allclose(result.predictions[:, 1], X.p)
    np.testing.assert_allclose(result.embeddings[:, 0], X.p)
    assert result.estimator.seen_ == set(X.index)
    assert result.estimator.columns_ == ["p"]
    for i, (_, test) in enumerate(cv.split(X)):
        assert (result.fold_ids[test] == i).all()


@pytest.mark.parametrize("classification", [True, False])
def test_agrees_with_sklearn(classification):
    X, y = load_iris(return_X_y=True, as_frame=True)
    if classification:
        model = LogisticRegression(max_iter=500)
        y = y.map({0: "z", 1: "b", 2: "a"})
        cv = StratifiedKFold(3, shuffle=True, random_state=4)
        method = "predict_proba"
    else:
        model = LinearRegression()
        cv = KFold(3, shuffle=True, random_state=4)
        method = "predict"
    res = tk.oof_predict(model, X, y, cv=3, random_state=4)
    assert res.estimator is None and res.embeddings is None
    expected = cross_val_predict(model, X, y, cv=cv, method=method)
    np.testing.assert_allclose(res.predictions, expected)
    if classification:
        np.testing.assert_array_equal(res.classes, ["a", "b", "z"])


def test_group_and_time_splits():
    X = np.arange(24).reshape(-1, 1)
    y = np.arange(24)
    groups = np.repeat(["a", "b", "c", "d"], 6)
    r = tk.oof_predict(DummyRegressor(), X, y, cv=4, groups=groups)
    for group in np.unique(groups):
        assert len(set(r.fold_ids[groups == group])) == 1
        np.testing.assert_allclose(
            r.predictions[groups == group], y[groups != group].mean()
        )
    with pytest.raises(ValueError, match="group"):
        tk.oof_predict(
            DummyRegressor(), X, y, cv=list(KFold(3).split(X)), groups=groups
        )
    t = TimeSeriesSplit(3, gap=1)
    with pytest.raises(ValueError, match="cover"):
        tk.oof_predict(DummyRegressor(), X, y, cv=t)
    r = tk.oof_predict(DummyRegressor(), X, y, cv=t, allow_partial=True)
    assert np.isnan(r.predictions[r.fold_ids == -1]).all()
    for tr, va in t.split(X):
        np.testing.assert_allclose(r.predictions[va], y[tr].mean())


@pytest.mark.parametrize(
    "folds",
    [
        [([0, 1], [1, 2])],
        [([0, 0], [1, 2])],
        [([0], [1, 1])],
        [([0], [1]), ([2], [1])],
        [([-1], [0])],
        [([0], [3])],
        [([0.1], [1])],
        [([True], [1])],
        [],
        [([], [0])],
        [([0], [])],
    ],
)
def test_reject_invalid_splits(folds):
    with pytest.raises(ValueError):
        tk.oof_predict(
            DummyRegressor(),
            np.ones((3, 1)),
            np.arange(3),
            cv=folds,
            allow_partial=True,
        )


def test_masks_and_rare_class():
    X = np.arange(12).reshape(6, 2)
    mask = np.arange(6) % 2 == 0
    folds = [(mask, ~mask), (~mask, mask)]
    p = tk.oof_predict(DummyRegressor(), X, np.arange(6), cv=folds)
    np.testing.assert_array_equal(p.fold_ids, mask.astype(int))
    with pytest.raises(ValueError, match="all classes"):
        tk.oof_predict(DummyClassifier(), X, mask, cv=folds)


def test_index_and_target_guards():
    X, y = load_iris(return_X_y=True, as_frame=True)
    with pytest.raises(ValueError, match="index"):
        tk.oof_predict(DummyClassifier(), X, y.iloc[::-1])
    with pytest.raises(ValueError, match="index"):
        tk.oof_predict(DummyClassifier(), X, y, groups=y.iloc[::-1])
    with pytest.raises(ValueError, match="finite"):
        tk.oof_predict(DummyRegressor(), X, y.replace(0, np.inf))
    with pytest.raises(TypeError, match="get_embeddings"):
        tk.oof_predict(DummyClassifier(), X, y, return_embeddings=True)


@pytest.mark.parametrize("method", ["temperature", "platt"])
def test_probability_calibration_matches_known_scale_and_survives_pickle(method):
    p = np.repeat([[0.9, 0.1], [0.1, 0.9]], 20, axis=0)
    y = np.r_[np.arange(20) < 5, np.arange(20) < 15].astype(int)
    data = pd.DataFrame(p, columns=[0, 1])
    m = tk.ProbabilityCalibrator(method).fit(data, y)
    assert m.scale_ == pytest.approx(0.5, abs=1e-6)
    if method == "temperature":
        assert m.temperature_ == pytest.approx(2.0, abs=1e-5)
    np.testing.assert_allclose(
        pickle.loads(pickle.dumps(m)).transform(data[[1, 0]])[:, 1],
        np.repeat([0.25, 0.75], 20),
        atol=1e-7,
    )
    assert log_loss(y, m.transform(p)) < log_loss(y, p)
    with pytest.raises(ValueError):
        m.fit(data, np.zeros(40))
    with pytest.raises(NotFittedError):
        m.transform(data)


def test_platt_intercept_and_nonstandard_labels():
    p = np.full((10, 2), 0.5)
    c = tk.ProbabilityCalibrator("platt").fit(
        p, ["yes"] * 7 + ["no"] * 3, classes=["yes", "no"]
    )
    np.testing.assert_allclose(c.transform(p)[:, 0], 0.7, atol=1e-6)
    assert c.intercept_ == pytest.approx(np.log(3 / 7), abs=1e-6)
    with pytest.raises(ValueError, match="columns"):
        c.transform(pd.DataFrame(p))


@pytest.mark.parametrize(
    "bad",
    [
        [[0.1, 0.2]],
        [[np.inf, 0]],
        [[1.1, -0.1]],
        [[0, np.nan]],
        [[1.0, 0.0, 0.0]],
        [[0.0, 0.0]],
    ],
)
def test_invalid_probability_input(bad):
    cal = tk.ProbabilityCalibrator().fit([[0.0, 1.0], [1.0, 0.0]], [0, 1])
    assert np.isfinite(cal.transform([[0.0, 1.0]])).all()
    with pytest.raises(ValueError):
        cal.transform(bad)


def test_multiclass_calibration_uses_only_oof_predictions():
    X, y = load_iris(return_X_y=True)
    model = DecisionTreeClassifier(max_depth=3, random_state=0)
    clf = tk.CalibratedClassifier(model, cv=3).fit(X, y)
    result = tk.oof_predict(model, X, y, cv=3, refit=True)
    direct = tk.ProbabilityCalibrator().fit(result.predictions, y)
    expected = direct.transform(result.estimator.predict_proba(X))
    np.testing.assert_allclose(clf.predict_proba(X), expected)
    np.testing.assert_array_equal(clf.predict(X), result.estimator.predict(X))
    with pytest.raises(ValueError, match="binary"):
        tk.ProbabilityCalibrator("platt").fit(result.predictions, y)
    with pytest.raises(ValueError, match="cover"):
        tk.ProbabilityCalibrator().fit(
            result.predictions[:100], y[:100], classes=[0, 1, 2]
        )
    clf.set_params(estimator__max_depth=1)
    with pytest.raises(NotFittedError):
        clf.predict(X)


def test_oof_weighted_regression_matches_closed_form():
    X = np.arange(30)[:, None]
    y = np.full(30, 1.5)
    models = [DummyRegressor(strategy="constant", constant=v) for v in [0, 2]]
    m = tk.OOFRegressorEnsemble(models, cv=3, regularization=0).fit(X, y)
    np.testing.assert_allclose(m.weights_, [0.25, 0.75], atol=1e-7)
    np.testing.assert_allclose(m.predict(X), y)
    assert m.oof_predictions_.shape == (30, 2)
    assert m.weight_result_.fitted_loss < 1e-10
    assert not hasattr(models[0], "constant_")
    with pytest.raises(NotFittedError):
        clone(m).predict(X)


def test_ensemble_shared_generator_alignment_and_refit():
    X = pd.DataFrame({"p": np.linspace(0.1, 0.9, 30)}, index=np.arange(50, 80))
    y = (X.p > 0.5).astype(int)
    folds = StratifiedKFold(3).split(X, y)
    m = tk.OOFClassifierEnsemble(
        [Probe(), DummyClassifier()], cv=folds, regularization=0
    ).fit(X, y)
    query = pd.DataFrame({"p": [0.1, 0.9]}, index=[90, 91])
    np.testing.assert_allclose(m.weights_, [1.0, 0.0], atol=1e-7)
    np.testing.assert_allclose(m.oof_predictions_[:, 0, 1], X.p)
    np.testing.assert_array_equal(m.predict(query), [0, 1])
    np.testing.assert_allclose(m.predict_proba(query)[:, 1], query.p)
    assert m.oof_predictions_.shape == (30, 2, 2)
    with pytest.raises(ValueError):
        m.fit(X, y * 0)
    with pytest.raises(NotFittedError):
        m.predict(query)


@pytest.mark.parametrize("name", ["Kumo-Small", "TabFM"])
@pytest.mark.parametrize("task", ["classification", "regression"])
def test_native_oof_and_ensemble(name, task, tiny_weights):
    X, y, q = mixed_table(task)
    est = tk.AutoModel.from_name(
        name, task=task, weights=tiny_weights, device="cpu", num_estimators=1, seed=7
    )
    options = {"categorical_columns": ["category"]}
    clf = task == "classification"
    cls = tk.OOFClassifierEnsemble if clf else tk.OOFRegressorEnsemble
    model = cls([est], cv=2).fit(X, y, **options)
    r = tk.oof_predict(
        est, X, y, cv=2, refit=True, return_embeddings=name == "Kumo-Small", **options
    )
    np.testing.assert_allclose(model.oof_predictions_[:, 0], r.predictions)
    np.testing.assert_array_equal(model.fold_ids_, r.fold_ids)
    if name == "Kumo-Small":
        assert len(r.embeddings) == len(X) and np.isfinite(r.embeddings).all()
    if clf:
        np.testing.assert_allclose(
            model.predict_proba(q), r.estimator.predict_proba(q), atol=1e-6
        )
    else:
        np.testing.assert_allclose(model.predict(q), r.estimator.predict(q), atol=1e-6)
    model.estimators_[0].fit(X, y, **options)
    with pytest.raises(NotFittedError):
        model.predict(q)


def test_splitter_receives_original_group_values():
    class Sites:
        def split(self, X, y, groups):
            for site in ["left", "right"]:
                yield groups != site, groups == site

    X = np.arange(8).reshape(-1, 1)
    y = np.arange(8)
    groups = ["left", "right"] * 4
    result = tk.oof_predict(DummyRegressor(), X, y, cv=Sites(), groups=groups)
    np.testing.assert_array_equal(result.fold_ids, [0, 1] * 4)


def test_calibration_rejects_stale_model(tiny_weights):
    X, y, q = mixed_table("classification")
    estimator = tk.AutoModel.from_name(
        "Kumo-Small",
        task="classification",
        weights=tiny_weights,
        device="cpu",
        num_estimators=1,
        seed=0,
    )
    m = tk.CalibratedClassifier(estimator, cv=2).fit(X, y)
    np.testing.assert_allclose(m.predict_proba(q).sum(1), 1)
    m.estimator_.fit(X, y)
    with pytest.raises(NotFittedError):
        m.predict_proba(q)


def test_prior_regularization_on_identical_oof_members():
    X = np.arange(30)[:, None]
    y = np.arange(30) % 3
    base = DummyClassifier()
    m = tk.OOFClassifierEnsemble([base, base], cv=3, prior_weights=[1, 3]).fit(X, y)
    np.testing.assert_allclose(m.weights_, [0.25, 0.75])
    np.testing.assert_allclose(
        pickle.loads(pickle.dumps(m)).predict_proba(X), m.predict_proba(X)
    )
    m.set_params(cv=2)
    with pytest.raises(NotFittedError):
        m.predict_proba(X)


def test_fold_prediction_ignores_its_own_targets():
    X = np.arange(24)[:, None]
    y = np.arange(24, dtype=float)
    splits = list(KFold(3).split(X))
    a = tk.oof_predict(LinearRegression(), X, y, cv=splits)
    y[splits[1][1]] += 1000
    b = tk.oof_predict(LinearRegression(), X, y, cv=splits)
    mask = a.fold_ids == 1
    np.testing.assert_array_equal(a.predictions[mask], b.predictions[mask])
    assert not np.allclose(a.predictions[~mask], b.predictions[~mask])


@pytest.mark.parametrize("pipeline", [False, True])
def test_frozen_estimator_cannot_supply_in_sample_predictions(pipeline):
    from sklearn.pipeline import make_pipeline

    frozen = pytest.importorskip("sklearn.frozen")
    X = np.arange(24)[:, None]
    y = np.arange(24) % 2
    tree = DecisionTreeClassifier().fit(X, y)
    member = frozen.FrozenEstimator(tree)
    if pipeline:
        member = make_pipeline(member)
    with pytest.raises(ValueError, match="clone"):
        tk.oof_predict(member, X, y, cv=3)
    with pytest.raises(ValueError, match="clone"):
        tk.CalibratedClassifier(member, cv=3).fit(X, y)
    with pytest.raises(ValueError, match="clone"):
        tk.OOFClassifierEnsemble([member], cv=3).fit(X, y)
    np.testing.assert_array_equal(tree.predict(X), y)


def test_fitted_template_is_cloned_without_its_training_rows():
    X = np.arange(24)[:, None]
    y = np.arange(24) % 2
    tree = DecisionTreeClassifier().fit(X, y)
    result = tk.oof_predict(tree, X, y, cv=KFold(3), refit=True)
    assert result.estimator is not tree
    assert (result.predictions.argmax(1) == y).mean() < 1
    np.testing.assert_array_equal(tree.predict(X), y)


@pytest.mark.parametrize("method", ["temperature", "platt"])
def test_boolean_probability_columns_use_labels_not_masks(method):
    p = pd.DataFrame([[0.9, 0.1], [0.3, 0.7], [0.1, 0.9]], columns=[True, False])
    y = [True, False, True]
    model = tk.ProbabilityCalibrator(method).fit(p, y)
    np.testing.assert_array_equal(model.classes_, [True, False])
    np.testing.assert_allclose(
        model.transform(p.iloc[:, ::-1]), model.transform(p.to_numpy())
    )


def test_misaligned_boolean_split_is_rejected():
    X = pd.DataFrame({"x": range(6)}, index=range(10, 16))
    mask = (X.x < 3).iloc[::-1]
    with pytest.raises(ValueError, match="index"):
        tk.oof_predict(DummyRegressor(), X, X.x, cv=[(mask, ~mask), (~mask, mask)])


def test_group_missing_value_cannot_become_a_string():
    X = np.arange(6)[:, None]
    groups = ["a", "b", np.nan, "a", "b", "c"]
    with pytest.raises(ValueError, match="group"):
        tk.oof_predict(DummyRegressor(), X, X[:, 0], cv=2, groups=groups)


def test_mutated_class_order_cannot_silently_relabel_predictions():
    X, y = load_iris(return_X_y=True)
    for model in (
        tk.CalibratedClassifier(DummyClassifier(), cv=3),
        tk.OOFClassifierEnsemble([DummyClassifier()], cv=3),
    ):
        model.fit(X, y)
        model.classes_ = model.classes_[::-1]
        with pytest.raises(ValueError, match="class order"):
            model.predict(X)


@pytest.mark.parametrize("bad", [True, 0.5, "cv"])
def test_invalid_fold_count(bad):
    X = np.arange(8)[:, None]
    with pytest.raises((TypeError, ValueError)):
        tk.oof_predict(DummyRegressor(), X, X[:, 0], cv=bad)


@pytest.mark.parametrize("option", ["allow_partial", "refit", "return_embeddings"])
def test_oof_flags_must_be_boolean(option):
    X = np.arange(8)[:, None]
    with pytest.raises(TypeError, match="booleans"):
        tk.oof_predict(DummyRegressor(), X, X[:, 0], **{option: "False"})


def test_invalid_targets_and_unrecognized_task():
    X = np.arange(8)[:, None]
    with pytest.raises(ValueError, match="task"):
        tk.oof_predict(BaseEstimator(), X, X[:, 0])
    with pytest.raises(ValueError, match="one regression"):
        tk.oof_predict(DummyRegressor(), X, np.ones((8, 2)))
    with pytest.raises(ValueError, match="identities"):
        tk.oof_predict(DummyClassifier(), X, [0, "0", 1, "1"] * 2)


def test_reject_missing_fitted_label():
    class DroppedClass(DummyClassifier):
        def fit(self, X, y):
            return super().fit(X, np.zeros_like(y))

    X = np.arange(12)[:, None]
    with pytest.raises(ValueError, match="training labels"):
        tk.oof_predict(DroppedClass(), X, X[:, 0] % 2, cv=2)


@pytest.mark.parametrize("width", [0, None])
def test_bad_embedding_width(width):
    class BadEmbedding(DummyRegressor):
        def get_embeddings(self, X):
            return np.ones((len(X), len(X) if width is None else width))

    X = np.arange(7)[:, None]
    with pytest.raises(ValueError, match="[Ee]mbedding"):
        tk.oof_predict(BadEmbedding(), X, X[:, 0], cv=3, return_embeddings=True)


def test_embedding_precision_can_increase_across_folds():
    class Embedding(DummyRegressor):
        def get_embeddings(self, X):
            if X[0, 0] == 0:
                return X.astype(np.float32)
            return X.astype(float) + 1e-10

    X = np.arange(8)[:, None]
    r = tk.oof_predict(Embedding(), X, X[:, 0], cv=KFold(2), return_embeddings=True)
    np.testing.assert_array_equal(r.embeddings[4:], X[4:] + 1e-10)


def test_calibration_rejects_invalid_method_and_classes():
    p = [[0.8, 0.2], [0.3, 0.7]]
    with pytest.raises(ValueError, match="method"):
        tk.ProbabilityCalibrator("other").fit(p, [0, 1])
    for classes in ([0, 0], [0, None], [[0, 1]]):
        with pytest.raises(ValueError, match="distinct"):
            tk.ProbabilityCalibrator().fit(p, [0, 1], classes=classes)


def test_calibration_failure_clears_previous_fit(monkeypatch):
    from types import SimpleNamespace

    p = [[0.8, 0.2], [0.3, 0.7]]
    model = tk.ProbabilityCalibrator().fit(p, [0, 1])
    failed = SimpleNamespace(success=False, message="did not converge")
    monkeypatch.setattr("tabkit.ensemble.calibration.minimize", lambda *a, **kw: failed)
    with pytest.raises(RuntimeError, match="converge"):
        model.fit(p, [0, 1])
    with pytest.raises(NotFittedError):
        model.transform(p)


def test_regression_rejects_overflowing_residuals():
    limit = np.finfo(float).max
    member = DummyRegressor(strategy="constant", constant=limit)
    with pytest.raises(ValueError, match="residual"), np.errstate(over="raise"):
        tk.OOFRegressorEnsemble([member], cv=2).fit(
            np.arange(8)[:, None], np.full(8, -limit)
        )


@pytest.mark.parametrize("seed", [0, 13, 99])
def test_grouped_pipeline_agrees_with_cross_val_predict(seed):
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(60, 4)), index=rng.permutation(60))
    y = np.tile(["red", "green", "blue"], 20)
    groups = np.repeat(np.arange(10), 6)
    model = make_pipeline(StandardScaler(), LogisticRegression())
    expected = cross_val_predict(
        model, X, y, cv=GroupKFold(5), groups=groups, method="predict_proba"
    )
    result = tk.oof_predict(model, X, y, cv=5, groups=groups)
    np.testing.assert_allclose(result.predictions, expected)
    np.testing.assert_array_equal(result.classes, np.unique(y))


@pytest.mark.parametrize("frame", [False, True])
def test_full_refits_do_not_center_inputs_or_change_later_members(frame):
    X = np.arange(24.0)[:, None]
    y = 2 * X[:, 0] + 3
    if frame:
        X = pd.DataFrame(X)
    original = X.copy()
    first = LinearRegression(copy_X=False)
    result = tk.oof_predict(first, X, y, cv=3, refit=True)
    np.testing.assert_array_equal(X, original)
    np.testing.assert_allclose(result.estimator.predict(X), y)
    blend = tk.OOFRegressorEnsemble([first, LinearRegression()], cv=3).fit(X, y)
    np.testing.assert_array_equal(X, original)
    for member in blend.estimators_:
        np.testing.assert_allclose(member.predict(X), y)


@pytest.mark.parametrize("wrapper", ["predict", "ensemble", "calibration"])
@pytest.mark.parametrize("split", ["group", "mask"])
def test_array_features_still_check_indexed_fold_inputs(wrapper, split):
    X = np.arange(24)[:, None]
    y = pd.Series(np.arange(24) % 2, index=np.arange(50, 74))
    groups = pd.Series(np.repeat(np.arange(6), 4), index=y.index)
    cv = 3
    if split == "group":
        groups = groups.sort_index(ascending=False)
    else:
        mask = (groups < 3).iloc[::-1]
        cv = [(mask, ~mask), (~mask, mask)]
    base = DummyClassifier()
    with pytest.raises(ValueError, match="index"):
        if wrapper == "predict":
            tk.oof_predict(base, X, y, groups=groups, cv=cv)
        elif wrapper == "ensemble":
            tk.OOFClassifierEnsemble([base], cv=cv).fit(X, y, groups=groups)
        else:
            tk.CalibratedClassifier(base, cv=cv).fit(X, y, groups=groups)


def test_nested_calibration_keeps_groups_in_inner_training_and_refit():
    class GroupProbe(DummyClassifier):
        def fit(self, X, y, *, groups=None):
            np.testing.assert_array_equal(groups, X["site"])
            self.sites_ = set(groups)
            return super().fit(X, y)

        def predict_proba(self, X):
            assert self.sites_.isdisjoint(X["site"])
            return super().predict_proba(X)

    X = pd.DataFrame({"site": np.repeat(np.arange(9), 4)}, index=range(36, 72))
    y = np.arange(len(X)) % 2
    inner = tk.CalibratedClassifier(GroupProbe(), cv=2)
    outer = tk.OOFClassifierEnsemble([inner], cv=3).fit(X, y, groups=X.site)
    for folds in [outer.fold_ids_, outer.estimators_[0].fold_ids_]:
        assert all(len(set(folds[X.site == i])) == 1 for i in X.site.unique())
    np.testing.assert_allclose(outer.oof_predictions_, 0.5)


@pytest.mark.parametrize("operation", ["fit", "transform", "oof"])
def test_interval_membership_cannot_replace_exact_probability_columns(operation):
    columns = pd.IntervalIndex.from_breaks([-1, 0.5, 2])
    p = pd.DataFrame([[0.9, 0.1], [0.1, 0.9]], columns=columns)

    class BadColumns(DummyClassifier):
        def predict_proba(self, X):
            return pd.DataFrame(super().predict_proba(X), columns=columns)

    with pytest.raises(ValueError, match="column"):
        if operation == "fit":
            tk.ProbabilityCalibrator().fit(p, [0, 1], classes=[0, 1])
        elif operation == "transform":
            tk.ProbabilityCalibrator().fit(np.eye(2), [0, 1]).transform(p)
        else:
            tk.oof_predict(BadColumns(), np.arange(8)[:, None], [0, 1] * 4, cv=2)


@pytest.mark.parametrize("value", [-1.0, 21.0, 1.0])
def test_calibration_rejects_false_solver_success(monkeypatch, value):
    from types import SimpleNamespace

    cal = tk.ProbabilityCalibrator().fit(np.eye(2), [0, 1])
    result = SimpleNamespace(success=True, x=np.array([value]), fun=0.0, message="ok")
    monkeypatch.setattr("tabkit.ensemble.calibration.minimize", lambda *a, **kw: result)
    with pytest.raises(RuntimeError, match="Calibration"):
        cal.fit([[0.8, 0.2], [0.2, 0.8]], [0, 1])
    with pytest.raises(NotFittedError):
        cal.transform(np.eye(2))


def test_regression_ensemble_rejects_cluster_assignments():
    from sklearn.cluster import KMeans

    X = np.arange(20)[:, None]
    model = tk.OOFRegressorEnsemble([KMeans(2, random_state=0)], cv=2)
    with pytest.raises(TypeError, match="regression"):
        model.fit(X, X[:, 0])


def test_integer_positions_cannot_contain_boolean_mask_entries():
    X = np.arange(6)[:, None]
    with pytest.raises(ValueError, match="positions"):
        tk.oof_predict(
            DummyRegressor(), X, X[:, 0], cv=[([False, 1], [2, 3])], allow_partial=True
        )


def test_fitted_interval_classes_cannot_replace_integer_targets():
    class BadClasses(DummyClassifier):
        def fit(self, X, y):
            super().fit(X, y)
            self.classes_ = pd.IntervalIndex.from_breaks([-1, 0.5, 2]).to_numpy()
            return self

    with pytest.raises(ValueError, match="training labels"):
        tk.oof_predict(BadClasses(), np.arange(8)[:, None], [0, 1] * 4, cv=2)


def test_platt_rejects_changed_label_order_after_fit():
    p = np.full((8, 2), 0.5)
    cal = tk.ProbabilityCalibrator("platt").fit(p, [0] * 6 + [1] * 2)
    cal.classes_[:] = cal.classes_[::-1]
    with pytest.raises(ValueError, match="class order"):
        cal.transform(p)


@pytest.mark.parametrize("source", ["labels", "groups", "positions", "query"])
def test_oof_rejects_hidden_training_inputs(source):
    y = np.arange(12) % 3
    X = pd.DataFrame({"x": y})
    options = {"cv": 2}
    if source == "labels":
        y = np.ma.array(y, mask=y == 1)
    if source == "groups":
        options["groups"] = np.ma.array(np.arange(12), mask=y == 1)
    if source == "positions":
        train = np.ma.array(np.arange(6), mask=[True] + [False] * 5)
        options["cv"] = [(train, np.arange(6, 12)), (np.arange(6, 12), np.arange(6))]
    if source == "query":
        X = tk.TabTensor.from_pandas(X, support_rows=8)
    with pytest.raises(ValueError, match="masked|query"):
        tk.oof_predict(DummyClassifier(), X, y, **options)

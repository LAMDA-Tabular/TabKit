"""Monotone wrappers on fixed training grids and independent queries."""

import pickle

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin, clone
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

import tabkit as tk


class Wavy(RegressorMixin, BaseEstimator):
    def fit(self, X, y):
        self.support_ = X.copy()
        return self

    def predict(self, X):
        x, y, z = np.asarray(X).T
        return x - y + z + 0.8 * np.sin(7 * x - 3 * y + z)


class Reverse(ClassifierMixin, BaseEstimator):
    def fit(self, X, y):
        self.classes_ = np.unique(y)[::-1]
        return self

    def predict_proba(self, X):
        p = 1 / (1 + np.exp(-Wavy().predict(X)))
        return np.column_stack([p, 1 - p])


def table():
    return np.random.default_rng(8).uniform(-2, 2, (60, 3))


@pytest.mark.parametrize("classification", [False, True])
@pytest.mark.parametrize("grid_size", [2, 7, 12])
def test_joint_constraints_hold_for_each_fixed_slice(classification, grid_size):
    X = table()
    if classification:
        wrapper, estimator = tk.MonotoneClassifier, Reverse()
        y = np.where(X[:, 0] > 0, "yes", "no")
    else:
        wrapper, estimator = tk.MonotoneRegressor, Wavy()
        y = X[:, 0]
    model = wrapper(estimator, [1, -1, 0], grid_size=grid_size, batch_size=2).fit(X, y)
    restored = pickle.loads(pickle.dumps(model))
    assert not hasattr(estimator, "support_")
    for pos, sign in enumerate([1, -1]):
        query = np.repeat(X[:5], 101, axis=0)
        query[:, pos] = np.tile(np.linspace(-4, 4, 101), 5)
        before = query.copy()
        order = np.random.default_rng(17).permutation(len(query))
        if classification:
            p = model.predict_proba(query)
            np.testing.assert_allclose(p.sum(1), 1)
            np.testing.assert_array_equal(model.classes_, ["no", "yes"])
            np.testing.assert_array_equal(model.predict(query), model.classes_[p.argmax(1)])
            scores = p[:, 1]
            replay = restored.predict_proba(query[order])[:, 1]
        else:
            scores = model.predict(query)
            replay = restored.predict(query[order])
        np.testing.assert_allclose(scores[order], replay)
        np.testing.assert_array_equal(query, before)
        delta = sign * np.diff(scores.reshape(5, -1))
        assert (delta >= 0).all() and (delta > 0).any()
        assert (delta[:, [0, -1]] == 0).all()


def test_linear_interpolation_and_constant_extrapolation():
    X = np.arange(9.)[:, None]
    model = tk.MonotoneRegressor(LinearRegression(), {0: 1}, grid_size=3)
    model.fit(X, 3 * X[:, 0] + 1)
    query = [[-5], [0], [1.5], [4], [7.5], [10]]
    np.testing.assert_allclose(model.predict(query), [1, 1, 5.5, 13, 23.5, 25])
    model.set_params(monotone_constraints=[-1])
    with pytest.raises(NotFittedError):
        model.predict(query)
    model.fit(X, 3 * X[:, 0] + 1)
    np.testing.assert_allclose(model.predict(query), 13)


def test_training_only_grid_and_schema():
    X = pd.DataFrame(table(), columns=list("abc"), index=[7] * 60)
    orig = X.copy()
    model = tk.MonotoneRegressor(Wavy(), {"a": 1, 1: -1}).fit(X, X.a)
    q = X.iloc[:4].copy()
    ref = model.predict(q)
    q.loc[100] = [2e4, -2e4, 8e4]
    np.testing.assert_allclose(ref, model.predict(q[list("cba")])[:4])
    pd.testing.assert_frame_equal(orig, X)
    for i, grid in model.grids_.items():
        np.testing.assert_allclose(grid[[0, -1]], [X.iloc[:, i].min(), X.iloc[:, i].max()])
    with pytest.raises(ValueError, match="column"):
        model.predict(q.rename(columns={"a": "x"}))
    with pytest.raises(ValueError, match="finite"):
        model.predict(q.assign(a=np.nan))
    with pytest.raises(ValueError, match="query"):
        model.predict(q.iloc[:0])


@pytest.mark.parametrize("tensor", [False, True])
@pytest.mark.parametrize("task", ["classification", "regression"])
def test_native_support_and_mixed_columns(tensor, task, tiny_weights):
    X = pd.DataFrame({"a": np.arange(20.), "cat": pd.Categorical(["a", "b"] * 10)})
    q = pd.DataFrame({"a": np.arange(8.), "cat": pd.Categorical(["new"] * 8)})
    if tensor:
        X = tk.TabTensor.from_pandas(X)
        q = tk.TabTensor.from_pandas(q)
    base = tk.AutoModel.from_name(
        "Kumo-Small", task=task, device="cpu", weights=tiny_weights, num_estimators=1
    )
    if task == "classification":
        model = tk.MonotoneClassifier(base, {"a": 1}).fit(X, np.arange(20) % 2)
        values = model.predict_proba(q)[:, 1]
    else:
        model = tk.MonotoneRegressor(base, {"a": 1}).fit(X, np.arange(20))
        values = model.predict(q)
    assert np.isfinite(values).all() and (np.diff(values) >= 0).all()


@pytest.mark.parametrize(
    "constraints",
    [{}, [0, 0, 0], [1], [1, -2, 0], [True, 0, 1], {"z": 1}, {3: 1},
     {"a": 1, 0: -1}, {0: 1.0}, {False: 1}, None],
)
def test_invalid_constraints(constraints):
    X = pd.DataFrame(table(), columns=list("abc"))
    with pytest.raises(ValueError):
        tk.MonotoneRegressor(Wavy(), constraints).fit(X, X.a)


def test_input_boundaries_and_failed_refit():
    X = pd.DataFrame(table(), columns=list("abc"))
    y = X.a.copy()
    model = tk.MonotoneRegressor(Wavy(), {"a": 1})
    model.fit(X, y)
    with pytest.raises(ValueError, match="index"):
        model.fit(X, y.iloc[::-1])
    with pytest.raises(NotFittedError):
        model.predict(X)
    with pytest.raises(ValueError, match="query rows"):
        model.fit(tk.TabTensor.from_pandas(X, support_rows=50), y)
    with pytest.raises(ValueError, match="group"):
        model.fit(X, y, groups=[1, 2])
    with pytest.raises(ValueError, match="numeric"):
        model.fit(X, y, categorical_columns=["a"])
    with pytest.raises(ValueError, match="vary"):
        model.fit(X.assign(a=1), y)
    for bad in [np.inf, -np.inf, np.nan]:
        with pytest.raises(ValueError, match="finite"):
            model.fit(X.assign(a=bad), y)
    for kwargs in [dict(grid_size=1), dict(grid_size=True), dict(batch_size=0)]:
        with pytest.raises(ValueError):
            clone(model).set_params(**kwargs).fit(X, y)


def test_classifier_contract_and_oof():
    X = table()
    y = (X[:, 0] > 0).astype(int)
    model = tk.MonotoneClassifier(make_pipeline(StandardScaler(), LogisticRegression()), {0: 1})
    result = tk.oof_predict(model, X, y, cv=3)
    np.testing.assert_allclose(result.predictions.sum(1), 1)
    with pytest.raises(ValueError, match="binary"):
        model.fit(X, np.arange(len(X)) % 3)
    with pytest.raises(TypeError, match="predict_proba"):
        model.set_params(estimator=LinearSVC()).fit(X, y)
    with pytest.raises(TypeError, match="regressor"):
        tk.MonotoneRegressor(LogisticRegression(), [1, 0, 0]).fit(X, y)


def test_bad_query_types_and_extreme_range():
    X = pd.DataFrame(table(), columns=list("abc"))
    model = tk.MonotoneRegressor(Wavy(), {"a": 1}).fit(X, X.a)
    for value in [True, "invalid"]:
        with pytest.raises(ValueError, match="numeric"):
            model.predict(X.assign(a=value))
    X.loc[:1, "a"] = [-1e308, 1e308]
    with pytest.raises(ValueError, match="Rescale"):
        model.fit(X, X.b)


def test_multifeature_reference_preserves_additive_effects():
    X = table()
    y = 3 * X[:, 0] - 2 * X[:, 1] + 4 * X[:, 2]
    model = tk.MonotoneRegressor(LinearRegression(), [1, -1, 0])
    model.fit(X, y)
    np.testing.assert_allclose(model.predict(X), y, atol=1e-12)
    for i in range(4):
        np.testing.assert_allclose(model.predict(X[i:i + 1]), y[i:i + 1])


def test_held_out_values_do_not_enter_reference_grid():
    X = table()
    y = X[:, 0].copy()
    train, test = np.arange(40), np.arange(40, 60)
    model = tk.MonotoneRegressor(Wavy(), {0: 1})
    expected = clone(model).fit(X[train], y[train]).predict(X[test[:1]])
    X[test[1:]] = 1e5
    y[test] = -1e6
    result = tk.oof_predict(model, X, y, cv=[(train, test)], allow_partial=True)
    np.testing.assert_allclose(result.predictions[test[:1]], expected)
    assert np.isnan(result.predictions[train]).all()


@pytest.mark.parametrize("method", ["recursive", "isotonic"])
def test_adaptive_knots_include_frequent_levels_and_endpoints(method):
    x = np.repeat([1, 3, 7, 14, 28, 56, 90], [1, 8, 1, 1, 100, 4, 1])
    model = tk.MonotoneRegressor(LinearRegression(), [1], grid_size=5, method=method)
    model.fit(x[:, None], x)
    np.testing.assert_array_equal(model.grids_[0], [1, 3, 28, 56, 90])
    model.set_params(grid_size=20).fit(x[:, None], x)
    np.testing.assert_array_equal(model.grids_[0], np.unique(x))
    np.testing.assert_allclose(model.predict(x[:, None]), x)
    with pytest.raises(ValueError, match="method"):
        model.set_params(method="invalid").fit(x[:, None], x)


def _full_curve(raw, lower=-np.inf, upper=np.inf):
    """Independent dense construction for checking lazy path evaluation."""
    if not len(raw):
        return []
    mid = len(raw) // 2
    value = np.clip(raw[mid], lower, upper)
    before = _full_curve(raw[:mid], lower, value)
    after = _full_curve(raw[mid + 1:], value, upper)
    return before + [value] + after


@pytest.mark.parametrize("sign", [1, -1])
def test_recursive_matches_dense_curve_on_uneven_grids(sign):
    X = table()
    for size in [2, 3, 4, 5, 8, 9, 15, 16, 17, 33]:
        model = tk.MonotoneRegressor(Wavy(), {0: sign}, grid_size=size)
        model.fit(X, X[:, 0])
        grid = model.grids_[0]
        query = np.repeat(X[:1], len(grid), axis=0)
        query[:, 0] = grid
        raw = model.estimator_.predict(query)
        curve = sign * np.array(_full_curve(sign * raw))
        points = np.concatenate([grid, (grid[1:] + grid[:-1]) / 2, [-5., 5.]])
        q = np.repeat(X[:1], len(points), axis=0)
        q[:, 0] = points
        expected = np.interp(points, grid, curve)
        np.testing.assert_allclose(model.predict(q), expected, atol=1e-12)
        # Mix a shared reference with distinct ones in the same call.
        mixed = np.vstack([X[1:3], q, X[3:6]])
        np.testing.assert_allclose(model.predict(mixed)[2:-3], expected, atol=1e-12)
        single = np.array([model.predict(row[None, :])[0] for row in q])
        np.testing.assert_allclose(single, expected, atol=1e-12)


def test_fixed_probe_count_across_queries_and_no_cache_between_calls():
    class Probe(Wavy):
        def predict(self, X):
            self.last_ = X.copy()
            return super().predict(X)

    X = table()
    model = tk.MonotoneRegressor(Probe(), [1, -1, 0]).fit(X, X[:, 0])
    q = X[:10].copy()
    for value in [-3, 0.1, 3]:
        q[:, 0] = value
        model.predict(q)
        probes = model.estimator_.last_
        assert len(probes) == 7 * len(q)
        np.testing.assert_array_equal(np.unique(probes[:, 2]), np.unique(q[:, 2]))
    model.set_params(method="isotonic").fit(X, X[:, 0])
    model.predict(q)
    assert len(model.estimator_.last_) == 17 * len(q)


def test_reference_stays_in_one_batch_even_if_query_is_long():
    class BatchSensitive(Wavy):
        def predict(self, X):
            self.calls_ = getattr(self, "calls_", 0) + 1
            return np.full(len(X), -self.calls_, dtype=float)

    X = table()
    model = tk.MonotoneRegressor(BatchSensitive(), [1, 0, 0], batch_size=2)
    model.fit(X, X[:, 0])
    query = np.tile(X[:5], (19, 1))
    query[:, 0] = np.repeat(np.linspace(-2, 2, 19), 5)
    p = model.predict(query).reshape(-1, 5)
    assert model.estimator_.calls_ == 3
    assert (np.diff(p, axis=0) == 0).all()


@pytest.mark.parametrize("method", ["recursive", "isotonic"])
def test_multiple_constraints_with_shuffled_and_duplicate_queries(method):
    X = table()
    model = tk.MonotoneRegressor(Wavy(), {0: 1, 1: -1}, method=method, batch_size=3)
    model.fit(X, X[:, 0])
    query = np.repeat(X[:8], 16, axis=0)
    query[:, 1] = np.tile(np.linspace(-3, 3, 16), 8)
    scores = model.predict(query)
    assert (np.diff(scores.reshape(8, -1)) <= 0).all()
    order = np.random.default_rng(1).permutation(len(query))
    np.testing.assert_allclose(model.predict(query[order]), scores[order])


@pytest.mark.parametrize("method", ["recursive", "isotonic", "ispline"])
@pytest.mark.parametrize("reference", ["fixed", "conditional"])
@pytest.mark.parametrize("classification", [True, False])
def test_reference_and_curve_combinations(method, reference, classification):
    X = table()
    X[:, 0] += 5 * X[:, 2]
    X[:, 1] -= 4 * X[:, 2]
    if classification:
        wrapper, base, y = tk.MonotoneClassifier, Reverse(), np.where(X[:, 0] > 0, "y", "n")
    else:
        wrapper, base, y = tk.MonotoneRegressor, Wavy(), X[:, 0]
    model = wrapper(
        base, [1, -1, 0], reference=reference, method=method, batch_size=3, random_state=4
    ).fit(X, y)
    if reference == "conditional":
        assert model.reference_.selected.all()
    restored = pickle.loads(pickle.dumps(model))

    def score(estimator, query):
        if classification:
            p = estimator.predict_proba(query)
            np.testing.assert_allclose(p.sum(1), 1)
            return p[:, 1]
        return estimator.predict(query)

    for pos, sign in enumerate([1, -1]):
        q = np.repeat(X[:7], 33, axis=0)
        q[:, pos] = np.tile(np.linspace(-20, 20, 33), 7)
        scores = score(model, q)
        assert np.all(sign * np.diff(scores.reshape(7, -1)) >= 0)
        np.testing.assert_allclose(score(restored, q[::-1])[::-1], scores, atol=1e-12)
        np.testing.assert_allclose(score(model, q[::33]), scores[::33], atol=1e-12)


@pytest.mark.parametrize("size", [2, 3, 7, 16])
def test_spline_without_free_features_and_small_grids(size):
    X = np.arange(9.)[:, None]
    model = tk.MonotoneRegressor(
        LinearRegression(), [1], reference="conditional", method="ispline", grid_size=size
    ).fit(X, X[:, 0] ** 2)
    assert model.reference_.ridge is None
    np.testing.assert_array_equal(model.reference_.medians, [4.])
    query = np.arange(-1., 10.)[:, None]
    scores = model.predict(query)
    assert (np.diff(scores) >= 0).all()
    if size == 7:
        # Upstream's nonnegative spline recovers this line including its end slopes.
        np.testing.assert_allclose(scores, model.estimator_.predict(query), atol=1e-10)


def test_reference_encoding_uses_only_observed_training_levels():
    from sklearn.dummy import DummyRegressor

    X = pd.DataFrame({
        "x": [1., 10.] * 60,
        "city": pd.Categorical(["a", "b"] * 60, categories=["a", "b", "held"]),
        "free": [np.nan, 2., 1.] * 40,
    })
    model = tk.MonotoneRegressor(
        DummyRegressor(), {"x": 1}, reference="conditional", method="ispline"
    ).fit(X, X.x)
    assert model.reference_.selected.item()
    assert list(model.reference_.ridge.design.levels["city"]) == ["a", "b"]
    q = pd.DataFrame({"city": ["held", None, "a"], "free": np.nan, "x": [1., 1., 1.]})
    before = q.copy()
    values = model.predict(q)
    assert np.isfinite(values).all()
    np.testing.assert_allclose(values[0], values[1])
    pd.testing.assert_frame_equal(q, before)
    q["x"] = 100.
    assert np.all(model.predict(q) >= values)


def test_reference_fallback_and_invalid_parameters():
    from sklearn.dummy import DummyRegressor

    model = tk.MonotoneRegressor(DummyRegressor(), {"x": 1}, reference="conditional")
    X = pd.DataFrame({"x": np.arange(300.), "id": [f"k{i}" for i in range(300)]})
    with pytest.warns(UserWarning, match="255"):
        model.fit(X, X.x)
    assert model.reference_.ridge is None
    assert model.reference_.medians[0] == 149.5
    for kwargs in ({"reference": "other"}, {"random_state": -1}, {"random_state": True}):
        with pytest.raises(ValueError):
            clone(model).set_params(**kwargs).fit(X, X.x)
    model.fit(X.iloc[:2], X.x.iloc[:2])
    assert model.reference_.ridge is None
    with pytest.raises(ValueError):
        model.fit(X.assign(x=np.nan), X.x)
    with pytest.raises(NotFittedError):
        model.predict(X)
    assert not hasattr(model, "reference_")


def test_spline_and_reference_are_fold_local():
    X = table()
    X[:, 0] += 10 * X[:, 2]
    train, held = np.arange(40), np.arange(40, 60)
    model = tk.MonotoneRegressor(Wavy(), [1, -1, 0], reference="conditional", method="ispline")
    y = X[:, 0].copy()
    direct = clone(model).fit(X[train], y[train])
    np.testing.assert_array_equal(direct.reference_.selected, [True, False])
    expected = direct.predict(X[held[:1]])
    X[held[1:]] = 1e4
    y[held] = -1e4
    result = tk.oof_predict(model, X, y, cv=[(train, held)], allow_partial=True)
    np.testing.assert_allclose(result.predictions[held[:1]], expected, atol=1e-12)
    assert np.isnan(result.predictions[train]).all()


def test_reference_with_missing_design_half_and_unseen_levels():
    from sklearn.dummy import DummyRegressor

    half = np.random.default_rng(0).permutation(20) < 10
    X = pd.DataFrame({"x": np.arange(20.), "city": np.where(half, None, "unseen")})
    model = tk.MonotoneRegressor(
        DummyRegressor(), {"x": 1}, reference="conditional", method="ispline"
    ).fit(X, X.x)
    assert model.reference_.ridge is None
    assert np.isfinite(model.predict(X)).all()


def test_spline_rejects_subnormal_spacing_at_fit():
    X = np.array([[0.], [np.nextafter(0., 1.)]])
    with pytest.raises(ValueError, match="Rescale"):
        tk.MonotoneRegressor(LinearRegression(), [1], method="ispline").fit(X, [0, 1])


@pytest.mark.parametrize("method", ["recursive", "isotonic", "ispline"])
def test_missing_free_values_share_one_curve(method):
    class BatchSensitive(Wavy):
        def predict(self, X):
            self.calls_ = getattr(self, "calls_", 0) + 1
            return np.full(len(X), -self.calls_, dtype=float)

    X = np.arange(18.).reshape(9, 2)
    query = X.copy()
    query[:, 1] = np.nan
    model = tk.MonotoneRegressor(
        BatchSensitive(), [1, 0], batch_size=2, method=method
    ).fit(X, X[:, 0])
    scores = model.predict(query)
    assert model.estimator_.calls_ == 1
    assert (np.diff(scores) >= 0).all()

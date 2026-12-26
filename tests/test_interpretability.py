import json

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import KFold

import tabkit as tk
from tabkit.explain import (
    class_vote,
    feature_selection,
    get_decoder_readout,
    get_shapiq_explainer,
    partial_dependence_plots,
    plot_decoder_readout,
    shapiq_to_shap_explanation,
)


@pytest.fixture
def data():
    return pd.DataFrame(
        np.random.default_rng(4).normal(size=(40, 3)), columns=list("abc")
    )


@pytest.mark.parametrize("direction, classifier", [("forward", True), ("backward", False)])
def test_selector_and_reused_cv(data, direction, classifier):
    y = (data.b > 0).astype(int) if classifier else 3 * data.b
    model = LogisticRegression() if classifier else LinearRegression()
    folds = KFold(4).split(data)
    res = feature_selection(model, data, y, 1, direction=direction, cv=folds)
    assert res.selected_indices == [1] and res.selected_names == ["b"]
    np.testing.assert_array_equal(res.support_mask, [False, True, False])
    assert res.selected_score_mean > 0.85 and np.isfinite(res.baseline_score_std)
    assert not hasattr(model, "coef_")


def test_bad_selection(data):
    with pytest.raises(ValueError, match="index"):
        feature_selection(LinearRegression(), data, data.b[::-1], 1)
    with pytest.raises(ValueError, match="unique"):
        feature_selection(LinearRegression(), data, data.b, 1, ["a"] * 3)


def test_native_selection_and_decoder_guard(data, tiny_classifier):
    m = tiny_classifier
    y = np.arange(len(data)) % 2
    assert len(feature_selection(m, data, y, 1, cv=2).selected_indices) == 1
    with pytest.raises(NotFittedError):
        get_decoder_readout(m, data)
    m.fit(data, y)
    with pytest.raises(NotImplementedError):
        get_decoder_readout(m, data[:2])


@pytest.mark.parametrize("clf", [False, True])
def test_partial_dependence(data, clf):
    plt = pytest.importorskip("matplotlib.pyplot")
    model = (
        LogisticRegression().fit(data, data.b > 0)
        if clf
        else LinearRegression().fit(data, data.b)
    )
    display = partial_dependence_plots(model, data, [1], grid_resolution=5, kind="both")
    assert display.pd_results[0].individual.shape == (1, len(data), 5)
    plt.close(display.figure_)
    if clf:
        with pytest.raises(ValueError, match="Binary"):
            partial_dependence_plots(model, data, [1], class_label=False)


def test_votes_and_class_order():
    votes, labels = class_vote(
        [[0.3, 0.6, 0.1], [0.1, 0.7, 0.2]], ["a", "b", "a"], ["b", "a"]
    )
    np.testing.assert_allclose(votes, [[0.6, 0.4], [0.7, 0.3]])
    np.testing.assert_array_equal(labels, ["b", "a"])


@pytest.mark.parametrize(
    "w,y,c",
    [
        ([[0.4, 0.4]], [0, 1], None),
        ([[1, -1, 1]], [1, 1, 0], None),
        ([[np.nan, 1]], [1, 2], None),
        ([[0.5, 0.5]], [1], None),
        ([[0.5, 0.5]], [0, 1], [0, 0]),
        ([[0.5, 0.5]], [0, 1], [0, 2]),
        ([[0.5, 0.5]], [0, None], None),
        ([0.5, 0.5], [0, 1], None),
    ],
)
def test_reject_invalid_votes(w, y, c):
    with pytest.raises(ValueError):
        class_vote(w, y, c)


def test_readout_plot(data):
    plt = pytest.importorskip("matplotlib.pyplot")
    weights = np.full((2, len(data)), 1 / len(data))
    fig = plot_decoder_readout(
        weights, [0, 1], data, data[:2], np.arange(len(data)) % 3
    )
    assert len(fig.axes) == 2
    plt.close(fig)
    with pytest.raises(ValueError):
        plot_decoder_readout(weights, [2], data, data[:2], np.arange(len(data)) % 3)


def test_real_decoder_and_hook_cleanup(data, tmp_path, monkeypatch):
    pytest.importorskip("skrub")
    from safetensors.torch import save_file

    arch = {
        "embed_dim": 16,
        "dist_embed_num_blocks": 1,
        "dist_embed_num_heads": 2,
        "dist_embed_num_inducing_points": 4,
        "feat_agg_num_blocks": 1,
        "feat_agg_num_heads": 2,
        "feat_agg_num_cls_tokens": 2,
        "nlayers": 8,
        "icl_num_heads": 4,
        "max_num_classes": 8,
        "num_buckets": 32,
        "decoder_num_heads": 2,
        "decoder_head_dim": 8,
    }
    factory = tk.AutoModelForTabClassification
    head = factory.from_name(
        "TabPFN-3.5-Fast", interface="native", architecture=arch
    ).eval()
    path = tmp_path / "tiny.safetensors"
    save_file(
        head.network.state_dict(),
        path,
        metadata={
            "architecture_name": json.dumps("tabpfn_v3_5"),
            "inference_config": json.dumps(
                {
                    "N_ESTIMATORS": 2,
                    "SOFTMAX_TEMPERATURE": 1.0,
                    "AVERAGE_BEFORE_SOFTMAX": False,
                }
            ),
            "config": json.dumps(arch),
        },
    )
    y = np.arange(len(data)) % 3
    m = factory.from_name(
        "TabPFN-3.5-Fast",
        weights=path,
        device="cpu",
        num_estimators=2,
        member_batch_size=2,
        query_batch_size=2,
    ).fit(data, y)
    q = data[:4]
    p = m.predict_proba(q)
    w, idx = get_decoder_readout(m, q)
    stack, _ = get_decoder_readout(m, q, average_over_estimators=False)
    assert stack.shape == (2, len(q), len(idx))
    np.testing.assert_allclose(w, stack.mean(0))
    np.testing.assert_allclose(w.sum(1), 1, atol=1e-6)
    vote, _ = class_vote(w, y[idx], m.classes_)
    np.testing.assert_allclose(vote, p, atol=1e-4)
    with m.backend_.context._embedding_networks() as networks:
        decoder = next(
            t
            for n in networks
            for t in n.modules()
            if type(t).__name__ == "ManyClassDecoder"
        )

    def fail(*args):
        raise RuntimeError("hook failure")

    with monkeypatch.context() as patch:
        patch.setattr(decoder, "attention_weights", fail)
        with pytest.raises(RuntimeError, match="hook failure"):
            get_decoder_readout(m, q)
    assert not decoder._forward_pre_hooks
    # The readout also follows the actual query windows and returns fit positions.
    direct, positions = m.get_attention_readout(q)
    np.testing.assert_array_equal(positions, idx)
    np.testing.assert_allclose(direct, w)
    with pytest.raises(NotImplementedError, match="readout"):
        m.get_attention_readout(q, layer="unknown")
    assert not decoder._forward_hooks
    np.testing.assert_allclose(m.predict_proba(q), p)


@pytest.mark.parametrize("mode", ["baseline", "marginal", "refit"])
@pytest.mark.parametrize("clf", [True, False])
def test_shapiq_and_shap_local_accuracy(data, mode, clf):
    pytest.importorskip("shapiq")
    pytest.importorskip("shap")
    y = (data.b > 0).astype(int) if clf else data.a + 2 * data.c
    model = (LogisticRegression() if clf else LinearRegression()).fit(data, y)
    orig = model.coef_.copy()
    explain = get_shapiq_explainer(model, data, imputer=mode, labels=y)
    result = shapiq_to_shap_explanation(explain, data.iloc[:2], budget=8)
    assert result.values.shape == (2, 3) and list(result.feature_names) == list(
        data.columns
    )
    actual = model.predict_proba(data[:2])[:, 1] if clf else model.predict(data[:2])
    np.testing.assert_allclose(
        result.values.sum(1) + result.base_values, actual, atol=1e-5
    )
    np.testing.assert_array_equal(orig, model.coef_)
    assert not hasattr(model, "_shapiq_predict_function")


def test_pairwise_and_infinity_mask(data):
    pytest.importorskip("shapiq")

    class Product(BaseEstimator):
        def fit(self, X, y):
            self.fitted_ = True
            return self

        def predict(self, X):
            x = np.where(np.isinf(X), 0, X)
            return x[:, 0] * x[:, 1]

    e = get_shapiq_explainer(
        Product().fit(data, None), data, imputer="infinity", index="k-SII", max_order=2
    )
    r = e.explain(x=np.array([2.0, 3.0, 1.0]), budget=8)
    assert r[(0, 1)] == pytest.approx(6, abs=1e-5)


def test_multiclass_and_invalid_class(data):
    pytest.importorskip("shapiq")
    model = LogisticRegression().fit(data, 10 + np.arange(len(data)) % 3)
    for label in (None, 0, 3, -1):
        with pytest.raises(ValueError, match="class_label"):
            get_shapiq_explainer(model, data, class_label=label)
    with pytest.raises(ValueError, match="aligned labels"):
        get_shapiq_explainer(model, data, imputer="refit", class_label=11)
    e = get_shapiq_explainer(model, data, class_label=10)
    result = e.explain(x=data.iloc[0].values, budget=8)
    assert result.get_n_order_values(1).sum() + result.baseline_value == pytest.approx(
        model.predict_proba(data[:1])[0, 0], abs=1e-5
    )


def test_shap_column_order_and_budget(data):
    pytest.importorskip("shapiq")
    pytest.importorskip("shap")
    model = LinearRegression().fit(data, data.b)
    e = get_shapiq_explainer(model, data)
    with pytest.raises(ValueError, match="columns"):
        shapiq_to_shap_explanation(e, data.iloc[:, ::-1], budget=8)
    for bad in [True, 0, 2.5]:
        with pytest.raises(ValueError, match="budget"):
            shapiq_to_shap_explanation(e, data, budget=bad)


def test_native_shapley(data, tiny_classifier):
    pytest.importorskip("shapiq")
    pytest.importorskip("shap")
    m = tiny_classifier.fit(data, np.arange(len(data)) % 2)
    expected = m.predict_proba(data[:2])[:, 1]
    explain = get_shapiq_explainer(m, data)
    result = shapiq_to_shap_explanation(explain, data.iloc[:2], budget=8)
    np.testing.assert_allclose(
        result.values.sum(1) + result.base_values, expected, atol=1e-5
    )


@pytest.mark.parametrize(
    "train,test",
    [
        ([0, 1, 2, -1], [38, 39]),
        ([1, 2, 3], [39, 40]),
        ([0, 1, 2, 3], [3, 4]),
        ([1, 2, 3], []),
        ([True, False], [1, 2]),
        ([1.0, 2.0], [3, 4]),
    ],
)
def test_invalid_fold_positions_do_not_reach_estimator(data, train, test):
    with pytest.raises(ValueError, match="fold|overlapping"):
        feature_selection(LinearRegression(), data, data.b, 1, cv=[(train, test)])


def test_complementary_boolean_masks_are_disjoint(data):
    mask = np.arange(len(data)) < 30
    result = feature_selection(LinearRegression(), data, data.b, 1, cv=[(mask, ~mask)])
    assert result.selected_names == ["b"]


def test_shap_bridge_rejects_higher_order_attributions(data):
    pytest.importorskip("shapiq")
    pytest.importorskip("shap")
    model = LinearRegression().fit(data, data.b)
    e = get_shapiq_explainer(model, data, index="k-SII", max_order=2)
    with pytest.raises(ValueError, match="first-order"):
        shapiq_to_shap_explanation(e, data[:1], budget=8)


def test_invalid_explainer_options(data):
    pytest.importorskip("shapiq")
    model = LinearRegression().fit(data, data.b)
    for invalid in [
        data.iloc[:0],
        data.assign(a=np.inf),
        data.set_axis(["x", "x", "z"], axis=1),
    ]:
        with pytest.raises(ValueError):
            get_shapiq_explainer(model, invalid)
    for options in [{"class_label": 0}, {"imputer": "unknown"}]:
        with pytest.raises(ValueError):
            get_shapiq_explainer(model, data, **options)


def test_invalid_explanations_and_names(data):
    pytest.importorskip("shap")

    class Fake:
        baseline_value = 0.0

        def explain(self, x, budget):
            return self

        def get_n_order_values(self, order):
            return np.full(3, np.nan)

    with pytest.raises(ValueError, match="Shapley"):
        shapiq_to_shap_explanation(Fake(), data.to_numpy(), budget=8)
    with pytest.raises(ValueError, match="feature name"):
        shapiq_to_shap_explanation(Fake(), data, budget=8, feature_names=["a"])


def test_decoder_rejects_invalid_inputs(data, tiny_weights):
    with pytest.raises(ValueError, match="query"):
        get_decoder_readout(None, data[:0])
    with pytest.raises(TypeError, match="Boolean"):
        get_decoder_readout(None, data, average_over_estimators=1)
    reg = tk.AutoModel.from_name(
        "Kumo-Small",
        task="regression",
        device="cpu",
        num_estimators=1,
        weights=tiny_weights,
    ).fit(data, data.b)
    with pytest.raises(ValueError, match="classifier"):
        get_decoder_readout(reg, data[:2])


def test_bad_subset_shape_and_nonfinite_score(data):
    with pytest.raises(ValueError, match="target"):
        feature_selection(LinearRegression(), data.to_numpy(), data.b[:10], 1)
    with pytest.raises(ValueError, match="finite"):
        feature_selection(
            LinearRegression(),
            data.to_numpy(),
            data.b,
            1,
            cv=2,
            scoring=lambda m, x, y: np.nan,
        )


def test_refit_rejects_unknown_class_labels(data):
    pytest.importorskip("shapiq")
    model = LogisticRegression().fit(data, np.arange(len(data)) % 2)
    with pytest.raises(ValueError, match="class order"):
        get_shapiq_explainer(
            model, data, imputer="refit", labels=np.arange(len(data)) % 3
        )


def test_named_multiclass_plot_and_bad_projection(data):
    plt = pytest.importorskip("matplotlib.pyplot")
    labels = np.array(["amber", "blue", "red"])[np.arange(len(data)) % 3]
    model = LogisticRegression().fit(data, labels)
    view = partial_dependence_plots(
        model, data, [1], class_label="red", grid_resolution=3
    )
    assert view.target_idx == 2
    plt.close(view.figure_)
    with pytest.raises(ValueError, match="aligned tables"):
        plot_decoder_readout(
            np.ones((2, len(data))) / len(data), [0], data, data[:1], labels
        )


def test_refit_tracks_class_label_when_feature_subset_changes_order(data):
    pytest.importorskip("shapiq")

    class Reordered(BaseEstimator):
        def fit(self, X, y):
            self.classes_ = np.unique(y)
            if X.shape[1] == 1:
                self.classes_ = self.classes_[::-1]
            return self

        def predict_proba(self, X):
            return np.tile(np.where(self.classes_ == 1, 0.8, 0.2), (len(X), 1))

    y = np.arange(len(data)) % 2
    model = Reordered().fit(data, y)
    explainer = get_shapiq_explainer(model, data, imputer="refit", labels=y)
    imputer = explainer.imputer.fit(data.to_numpy()[0])
    subsets = np.array([[True, False, False], [True, True, False]])
    np.testing.assert_allclose(imputer.value_function(subsets), [0.8, 0.8])


def test_refit_rejects_missing_class_in_subset(data):
    pytest.importorskip("shapiq")

    class Missing(BaseEstimator):
        def fit(self, X, y):
            self.classes_ = np.unique(y)[: X.shape[1]]
            return self

        def predict_proba(self, X):
            n = len(self.classes_)
            return np.full((len(X), n), 1.0 / n)

    y = np.arange(len(data)) % 2
    explainer = get_shapiq_explainer(
        Missing().fit(data, y), data, imputer="refit", labels=y
    )
    imputer = explainer.imputer.fit(data.to_numpy()[0])
    with pytest.raises(ValueError, match="class set"):
        imputer.value_function(np.array([[False, True, False]]))


def test_refit_rejects_lossy_label_coercion(data):
    pytest.importorskip("shapiq")
    labels = ["0", "1"] * (len(data) // 2)
    model = LogisticRegression().fit(data, labels)
    labels[0] = 0
    with pytest.raises(ValueError, match="class order"):
        get_shapiq_explainer(model, data, imputer="refit", labels=labels)

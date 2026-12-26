"""Checks for paired, out-of-fold pretraining evaluation without OpenML downloads."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_iris

from benchmarks import pretrain
from examples.training._tracking import tracking_options
from examples.training.pretrain import parse_args


def test_support_preprocessing_ignores_query_levels_and_constants():
    support = pd.DataFrame({"n": [1, 3, np.nan], "c": ["b", "b", "a"], "constant": 1})
    query = pd.DataFrame({"n": [100, np.nan], "c": ["z", "a"], "constant": [2, 3]})
    a, b = pretrain._encode(support, query)
    np.testing.assert_array_equal(a, [[1, 1], [3, 1], [2, 0]])
    np.testing.assert_array_equal(b, [[100, 1], [2, 0]])


def test_folds_are_fixed_and_subsampled():
    x = pd.DataFrame(np.random.default_rng(4).normal(size=(1200, 120)))
    y = np.arange(1200) % 3
    splits = list(pretrain.folds(x, y, "classification", 11))
    assert len(splits) == 5
    for (split, truth), (other, labels) in zip(
        splits, pretrain.folds(x, y, "classification", 11), strict=True
    ):
        assert split.x_context.shape == (800, 100) and split.x_query.shape == (200, 100)
        assert split.y_query is None
        np.testing.assert_array_equal(split.x_query, other.x_query)
        np.testing.assert_array_equal(truth, labels)


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_rf_and_model_share_folds_and_rf_is_reused(monkeypatch, tmp_path, task):
    x, y = load_iris(return_X_y=True, as_frame=True)
    monkeypatch.setattr(pretrain, "datasets", lambda *_: [("iris", x, y.to_numpy())])
    estimator = (
        pretrain.RandomForestClassifier
        if task == "classification"
        else pretrain.RandomForestRegressor
    )
    fits = []

    class Forest(estimator):
        def fit(self, x, y):
            fits.append((x, y))
            return super().fit(x, y)

    monkeypatch.setattr(pretrain, estimator.__name__, Forest)
    evaluation = pretrain.ForestBenchmark(task, "local", tmp_path)

    def predict(split):
        support, labels = fits[predict.index % 5]
        assert split.x_context is support and split.y_context is labels
        predict.index += 1
        if task == "classification":
            p = np.full((len(split.x_query), 3), 1 / 3)
            return SimpleNamespace(probabilities=p, classes=np.arange(3))
        return SimpleNamespace(mean=np.full(len(split.x_query), 1.0))

    predict.index = 0
    head = SimpleNamespace(task=task, predict=predict)
    first = evaluation(head, 0)
    assert first == evaluation(head, 2)
    assert len(fits) == 5 and predict.index == 10
    assert pd.read_csv(tmp_path / "evaluation.csv").step.tolist() == [0, 2]
    if task == "classification":
        assert first["model/roc_auc"] == 0.5
        assert first["gap/roc_auc"] == pytest.approx(0.5 - first["rf/roc_auc"])
    else:
        assert first["model/r2"] == pytest.approx(0)
        assert first["model/nrmse"] == pytest.approx(1)


def test_tracking_options_respect_cli_and_enable_each_reporter_once():
    args = parse_args(["--no-trackio", "--log-jsonl"])
    assert tracking_options(args, report_to=("trackio",))["report_to"] == ("jsonl",)
    options = tracking_options(parse_args(["--run-name", "test"]), report_to=("trackio", "jsonl"))
    assert options["report_to"] == ("trackio", "jsonl")
    assert options["run_name"] == "test"

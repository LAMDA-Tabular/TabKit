"""Shared validation and failure behavior for fitted decision rules."""

import numpy as np
import pandas as pd
import pytest
from tiny_models import Member

from tabkit import TabTensor
from tabkit.decisions import BinaryDecisionThreshold, MulticlassDecisionThreshold


@pytest.fixture(params=[2, 3])
def decision(request):
    n = request.param
    member = Member(np.eye(n), np.arange(n))
    cls = BinaryDecisionThreshold if n == 2 else MulticlassDecisionThreshold
    return cls(member)


def test_query_suffix_and_reordered_labels_never_reach_model(decision):
    model = decision.classifier
    y = pd.Series(model.classes_)
    X = y.to_frame("feature")
    joint = TabTensor.from_pandas(X, support_rows=len(y) - 1)
    with pytest.raises(ValueError, match="query"):
        decision.tune(joint, y)
    for features in (X, X.feature, TabTensor.from_pandas(X)):
        with pytest.raises(ValueError, match="index"):
            decision.tune(features, y.iloc[::-1])
    assert model.calls == 0


def test_indexed_probabilities_must_match_labels_with_positional_features(decision):
    model = decision.classifier
    y = pd.Series(model.classes_, index=model.classes_ + 10)
    X = np.arange(len(y))[:, None]
    model.values = pd.DataFrame(model.values, index=y.index)
    decision.tune(X, y)
    assert decision.best_score_ == 1
    model.values = model.values.iloc[::-1]
    with pytest.raises(ValueError, match="index"):
        decision.tune(X, y)
    assert decision.best_score_ == 1


def test_masked_labels_and_predictions_cannot_be_used_for_tuning(decision):
    m = decision.classifier
    y = m.classes_
    X = np.arange(len(y))
    with pytest.raises(ValueError, match="masked"):
        decision.tune(X, np.ma.array(y, mask=y == 0))
    assert m.calls == 0
    decision.tune(X, np.ma.array(y, mask=False))
    m.values = np.ma.array(m.values, mask=m.values == 1)
    with pytest.raises(ValueError, match="masked"):
        decision.tune(X, y)
    with pytest.raises(ValueError, match="masked"):
        decision.predict(X)
    assert decision.best_score_ == 1


def test_masked_classes_rejected_on_wrap_and_reuse(decision):
    model = decision.classifier
    model.classes_ = np.ma.array(model.classes_, mask=model.classes_ == 0)
    with pytest.raises(ValueError, match="masked"):
        type(decision)(model)
    with pytest.raises(ValueError, match="order"):
        decision.predict(range(len(model.classes_)))
    assert model.calls == 0


def test_validation_never_calls_fit_or_uses_test_labels(decision):
    # Member has no fit method. Final queries use different rows and sizes.
    m = decision.classifier
    n = len(m.classes_)
    rule = decision.tune(range(n), m.classes_)
    assert m.calls == 1
    m.values = np.eye(n)[[0, n - 1, 0, 0]]
    np.testing.assert_array_equal(rule.predict(range(4)), [0, n - 1, 0, 0])
    assert m.calls == 2 and rule.best_score_ == 1

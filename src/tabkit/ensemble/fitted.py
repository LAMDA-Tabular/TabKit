"""Weighted averages of predictions from already fitted estimators."""

# Copyright 2026 Hachure-AI
# SPDX-License-Identifier: Apache-2.0
# Adapted from Lattice's ensemble/ensembles.py for a shared class set,
# refit checks on TabEstimator members, and point-only regression.
# License and attribution: ../models/lattice/LICENSE and NOTICE.

from numbers import Integral

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.exceptions import NotFittedError
from sklearn.utils.validation import check_is_fitted

from ..estimator import TabEstimator
from ..task import class_probabilities
from ._validation import _check_rows, _normalize_weights, _numbers, _probability_order
from .adaptive import AdaptivePrediction, _adaptive
from .disagreement import (
    ClassificationDisagreement,
    RegressionDisagreement,
    _classification,
    _regression,
)


def _members(estimators, weights, task):
    models = tuple(estimators)
    raw = np.ones(len(models)) if weights is None else np.asarray(weights)
    w = _normalize_weights(raw, len(models))
    method = "predict_proba" if task == "classification" else "predict"
    members = []
    for model, weight in zip(models, w, strict=True):
        if weight == 0:
            continue
        schema = None
        if isinstance(model, TabEstimator):
            if model.task != task:
                raise ValueError(f"Expected a {task} estimator.")
            if model.backend_ is None:
                raise NotFittedError(
                    "Fit each estimator before constructing the ensemble."
                )
            # A new fit replaces the schema. Avoid retaining the previous cache.
            schema = model.schema_
        if not callable(getattr(model, method, None)):
            raise TypeError(f"Each {task} estimator must implement {method}.")
        if task == "regression" and isinstance(model, BaseEstimator):
            check_is_fitted(model)
        if task == "regression" and getattr(model, "classes_", None) is not None:
            raise ValueError("Expected a regression estimator, got a classifier.")
        members.append((model, weight, schema))
    # Preserve the original ratios. Renormalizing an already normalized
    # prefix can break ties and change the ranking of predictions.
    return tuple(members), raw.astype(np.float64)


def _early_weights(weights, first_stage):
    if (
        not isinstance(first_stage, Integral)
        or isinstance(first_stage, bool)
        or not 0 < first_stage < len(weights)
    ):
        raise ValueError("first_stage must split the input estimators into two groups.")
    prefix = weights[:first_stage]
    if not np.any(prefix > 0):
        raise ValueError("The first stage needs at least one positive weight.")
    w = _normalize_weights(prefix, first_stage)
    return w[w > 0]


def _check_fits(members):
    for model, _, schema in members:
        if schema is not None and model.schema_ is not schema:
            raise NotFittedError("A member was refit. Rebuild the ensemble.")


class FittedClassifierEnsemble:
    """Average probabilities in the first positive-weight classifier's class order.

    Pass fitted classifiers with the same labels and a predict_proba method.
    Weights default to equal shares. Zero-weight models are ignored. Rebuild
    the ensemble after refitting any member.
    """

    def __init__(self, estimators, *, weights=None):
        self._members, self._input_weights = _members(
            estimators, weights, "classification"
        )
        self._alignment = []
        for model, _, _ in self._members:
            if getattr(model, "classes_", None) is None:
                raise NotFittedError("Each fitted classifier must expose classes_.")
            if np.ma.is_masked(model.classes_):
                raise ValueError("Fitted class labels must not be masked.")
            labels = np.asarray(model.classes_).copy()
            if labels.ndim != 1 or not labels.size or pd.isna(labels).any():
                raise ValueError(
                    "Expected a nonempty vector of non-missing class labels."
                )
            positions = {label: i for i, label in enumerate(labels)}
            if len(positions) != len(labels):
                raise ValueError("Each classifier must expose distinct class labels.")
            if not self._alignment:
                self.classes_ = labels.copy()
            if len(labels) != len(self.classes_) or not all(
                label in positions for label in self.classes_
            ):
                raise ValueError(
                    "All classifiers must have the same set of class labels."
                )
            self._alignment.append(
                (labels, [positions[label] for label in self.classes_])
            )

    def _probabilities(self, X, selection=slice(None), *, row_reference=None):
        _check_fits(self._members)
        if not np.array_equal(self.classes_, self._alignment[0][0]):
            raise ValueError("Ensemble class order changed. Rebuild the ensemble.")
        for (model, weight, _), (labels, order) in zip(
            self._members[selection], self._alignment[selection], strict=True
        ):
            if np.ma.is_masked(model.classes_) or not np.array_equal(
                labels, model.classes_
            ):
                raise ValueError(
                    "A member's class order changed. Rebuild the ensemble."
                )
            values = model.predict_proba(X)
            _check_rows(X, values)
            if row_reference is not None:
                _check_rows(row_reference, values)
            if isinstance(values, pd.DataFrame):
                order = _probability_order(values.columns, self.classes_)
            prob = class_probabilities(values, len(self.classes_), rows=len(X))
            yield weight, prob[:, order]

    def predict_adaptive(
        self, X, *, first_stage, fraction=None, threshold=None, random_state=0
    ) -> AdaptivePrediction:
        """Use first_stage classifiers on all rows, then route a subset by JS divergence.

        Count estimators in input order, including skipped zero weights.
        Set fraction for the top round(fraction * rows) scores with seeded
        tie breaks, or threshold for scores strictly above the cutoff.
        """
        return _adaptive(
            X,
            self._probabilities,
            _early_weights(self._input_weights, first_stage),
            self.classes_,
            len(self._members),
            fraction,
            threshold,
            random_state,
        )

    def predict_disagreement(
        self, X, *, return_members=False
    ) -> ClassificationDisagreement:
        """Predict once per active classifier and report disagreement in nats.

        Set return_members=True to retain aligned probabilities with shape
        (rows, active classifiers, classes), in positive-weight input order.
        """
        if not isinstance(return_members, (bool, np.bool_)):
            raise TypeError("return_members must be a boolean.")
        weights = np.array([w for _, w, _ in self._members])
        return _classification(
            self._probabilities(X), len(X), self.classes_, weights, return_members
        )

    def predict_proba(self, X):
        """Return one probability per query row and class in classes_ order."""
        result = np.zeros((len(X), len(self.classes_)), dtype=np.float64)
        for weight, prob in self._probabilities(X):
            result += weight * prob
        return result / result.sum(axis=1, keepdims=True)

    def predict(self, X):
        """Return original labels, breaking ties in classes_ order."""
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


class FittedRegressorEnsemble:
    """Average fitted regressors' point predictions on a common target scale.

    Weights default to equal shares. Zero-weight models are ignored. Rebuild
    the ensemble after refitting any member.
    """

    def __init__(self, estimators, *, weights=None):
        self._members, self._input_weights = _members(estimators, weights, "regression")

    def _points(self, X, selection=slice(None)):
        _check_fits(self._members)
        for model, weight, _ in self._members[selection]:
            values = model.predict(X)
            _check_rows(X, values)
            values = _numbers(values, "Point predictions")
            if values.shape != (len(X),):
                raise ValueError("Expected one point prediction per query row.")
            yield weight, values.astype(np.float64, copy=False)

    def predict_adaptive(
        self, X, *, first_stage, fraction=None, threshold=None, random_state=0
    ) -> AdaptivePrediction:
        """Use first_stage regressors on all rows, then route a subset by standard deviation.

        Count estimators in input order, including skipped zero weights.
        Set fraction for the top round(fraction * rows) scores with seeded
        tie breaks, or threshold for scores strictly above the cutoff.
        """
        return _adaptive(
            X,
            self._points,
            _early_weights(self._input_weights, first_stage),
            None,
            len(self._members),
            fraction,
            threshold,
            random_state,
        )

    def predict_disagreement(
        self, X, *, return_members=False
    ) -> RegressionDisagreement:
        """Predict once per active regressor and report between-model spread.

        Set return_members=True to retain point predictions with shape
        (rows, active regressors), in positive-weight input order.
        """
        if not isinstance(return_members, (bool, np.bool_)):
            raise TypeError("return_members must be a boolean.")
        weights = np.array([w for _, w, _ in self._members])
        return _regression(self._points(X), len(X), weights, return_members)

    def predict(self, X):
        """Return a one-dimensional array of weighted point predictions."""
        result = np.zeros(len(X), dtype=np.float64)
        for weight, values in self._points(X):
            # Finite convex combinations are bounded by the largest float.
            # At that boundary, rounding the partial sums can overflow.
            with np.errstate(over="ignore"):
                result += weight * values
        limit = np.finfo(np.float64).max
        return np.clip(result, -limit, limit, out=result)

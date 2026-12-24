"""Apply or tune a decision threshold for binary classification."""

# Copyright 2026 Hachure-AI
# SPDX-License-Identifier: Apache-2.0
# Adapted from Lattice's decisions/decision.py with aligned probability
# validation, a grouped score sweep and balanced accuracy support.
# License and attribution: ../models/lattice/LICENSE and NOTICE.

from numbers import Real

import numpy as np

from ..ensemble import FittedClassifierEnsemble
from ._validation import validation_data


def _best_cutoff(scores, positive, metric, beta):
    # Each candidate includes the entire group tied at the cutoff. Descending
    # order makes the search select the highest observed cutoff on a tie.
    order = np.argsort(-scores)
    sorted_scores = scores[order]
    ends = np.flatnonzero(np.r_[np.diff(sorted_scores) != 0, True])
    predicted = ends + 1
    tp = np.cumsum(positive[order], dtype=np.int64)[ends]
    positives = tp[-1]
    if metric == "balanced_accuracy":
        negatives = len(scores) - positives
        # Compare integer numerators so equal scores stay tied.
        correct = tp * negatives + (negatives - (predicted - tp)) * positives
        best = correct.argmax()
        score = correct[best] / (2 * positives * negatives)
    else:
        # F-beta = (1 + beta²) TP / (predicted + beta² positives).
        # Compare ratios with Python integers. Even very large or small beta
        # cannot overflow or round distinct options into a false tie.
        num, den = beta.as_integer_ratio()
        a, b = num**2, den**2
        offset = a * int(positives)
        best, best_tp, best_den = 0, 0, 1
        for i, (hits, count) in enumerate(zip(tp, predicted, strict=True)):
            denom = b * int(count) + offset
            if int(hits) * best_den > best_tp * denom:
                best, best_tp, best_den = i, int(hits), denom
        score = (a + b) * best_tp / best_den
    return float(sorted_scores[ends[best]]), float(score)


class BinaryDecisionThreshold:
    """Predict fitted binary labels using an inclusive probability cutoff.

    The positive label defaults to classifier.classes_[1]. Set a manual
    threshold or call tune on separate labeled validation data. The fitted
    classifier is never trained or modified. Rebuild after refitting it.
    """

    def __init__(self, classifier, *, threshold=0.5, positive_label=None):
        self.threshold = threshold
        self.classifier = classifier
        self._checked = FittedClassifierEnsemble([classifier])
        self.classes_ = self._checked.classes_
        if len(self.classes_) != 2:
            raise ValueError("A decision threshold requires a binary classifier.")
        if positive_label is None:
            positive_label = self.classes_[1]
        try:
            self._index = {label: i for i, label in enumerate(self.classes_)}[
                positive_label
            ]
        except (KeyError, TypeError) as error:
            raise ValueError("positive_label must match a fitted class.") from error
        self.positive_label_ = self.classes_[self._index]

    @property
    def threshold(self):
        """Current cutoff. Assigning a manual cutoff clears the validation score."""
        return self._threshold

    @threshold.setter
    def threshold(self, value):
        if (
            isinstance(value, bool)
            or not isinstance(value, Real)
            or not 0 <= value <= 1
        ):
            raise ValueError("threshold must be a finite number in [0, 1].")
        self._threshold = float(value)
        self.best_score_ = None

    @property
    def threshold_(self):
        """The active cutoff, including any change made by tune."""
        return self.threshold

    def predict_proba(self, X):
        """Return the classifier's probabilities aligned to classes_."""
        # Use the single validated member before ensemble normalization.
        # Even a small rescaling can change a decision right at the cutoff.
        return next(self._checked._probabilities(X))[1]

    def predict(self, X) -> np.ndarray:
        """Return original labels, predicting positive at or above the cutoff."""
        positive = self.predict_proba(X)[:, self._index] >= self.threshold
        return self.classes_[np.where(positive, self._index, 1 - self._index)]

    def tune(self, X, y, *, metric="fbeta", beta=1.0):
        """Maximize validation F-beta (default F1) or balanced accuracy.

        Use beta > 1 to favor recall and beta < 1 to favor precision. Both
        classes must be present. Ties favor the highest observed probability.
        Store threshold_ and best_score_ and return self.
        """
        if not isinstance(metric, str) or metric not in (
            "fbeta",
            "f1",
            "balanced_accuracy",
        ):
            raise ValueError("metric must be 'fbeta', 'f1' or 'balanced_accuracy'.")
        if (
            isinstance(beta, bool)
            or not isinstance(beta, Real)
            or not 0 < beta <= float(np.finfo(float).max)
            or float(beta) == 0
        ):
            raise ValueError("beta must be finite and positive.")
        if metric != "fbeta" and beta != 1:
            raise ValueError("Only metric='fbeta' accepts a non-default beta.")
        p, ids = validation_data(self._checked, X, y)
        self.threshold, self.best_score_ = _best_cutoff(
            p[:, self._index], ids == self._index, metric, float(beta)
        )
        return self

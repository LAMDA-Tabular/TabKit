"""Cross-fitted predictions and convex ensembles for single-target estimators."""

# Inspired by out-of-fold prediction and ensemble weighting in Google's TabFM
# and by out-of-fold embeddings in TabPFN Extensions. The ensembles reuse
# TabKit's weight solver in weights.py, adapted from Lattice.
# See docs/extensions/oof.md#references for upstream revisions.

from copy import deepcopy
from dataclasses import dataclass
from numbers import Integral

import numpy as np
import pandas as pd
from sklearn.base import (
    BaseEstimator,
    ClassifierMixin,
    RegressorMixin,
    clone,
    is_classifier,
    is_regressor,
)
from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold
from sklearn.utils.validation import check_is_fitted, has_fit_parameter

from ..selection import _check_support
from ..task import classification_targets
from ._validation import _check_rows, _estimator_kind, _normalize_weights, _numbers
from .fitted import FittedClassifierEnsemble, FittedRegressorEnsemble
from .weights import _optimize, _strength


@dataclass(frozen=True)
class OOFResult:
    """Outputs in original row order. Uncovered rows have fold -1 and NaN outputs."""

    predictions: np.ndarray
    fold_ids: np.ndarray
    classes: np.ndarray | None
    estimator: object | None
    embeddings: np.ndarray | None
    index: pd.Index | None = None


def _rows(X, positions):
    if isinstance(X, (pd.DataFrame, pd.Series)):
        return X.iloc[positions]
    if isinstance(X, (list, tuple)):
        return [deepcopy(X[i]) for i in positions]
    return X[positions]


def _positions(values, X):
    n = len(X)
    if np.ma.is_masked(values):
        raise ValueError("Fold positions must not contain masked values.")
    ix = np.asarray(values)
    if ix.dtype.kind == "b" and ix.shape == (n,):
        _check_rows(X, values)
        ix = np.flatnonzero(ix)
    elif isinstance(values, (list, tuple)) and any(
        isinstance(v, (bool, np.bool_)) for v in values
    ):
        raise ValueError("Use a full Boolean mask or integer row positions.")
    if (
        ix.ndim != 1
        or ix.dtype.kind not in "iu"
        or not ix.size
        or (ix < 0).any()
        or (ix >= n).any()
        or len(np.unique(ix)) != len(ix)
    ):
        raise ValueError("Each fold needs distinct, nonempty, in-range row positions.")
    return ix.astype(np.intp, copy=True)


def _folds(X, y, classification, cv, groups, seed, allow_partial):
    _check_support(X)
    if np.ma.is_masked(y) or np.ma.is_masked(groups):
        raise ValueError("OOF targets and groups must not contain masked values.")
    n = len(X)
    # Positional features may still have indexed targets, groups or split masks.
    reference = next(
        (v for v in (X, y, groups) if isinstance(v, (pd.Series, pd.DataFrame))), X
    )
    y = _targets(X, y, classification)
    if groups is not None:
        _check_rows(reference, groups)
        groups = np.asarray(groups, dtype=object)
        if groups.shape != (n,) or pd.isna(groups).any():
            raise ValueError("Provide one non-missing group per row.")
        group_ids = pd.factorize(groups)[0]
    if isinstance(cv, bool):
        raise TypeError("cv must be a fold count, a splitter or a sequence of splits.")
    if isinstance(cv, Integral):
        if groups is None:
            splitter = StratifiedKFold if classification else KFold
            cv = splitter(n_splits=int(cv), shuffle=True, random_state=seed)
        else:
            cv = GroupKFold(n_splits=int(cv))
    if hasattr(cv, "split"):
        cv = cv.split(X, y) if groups is None else cv.split(X, y, groups)
    ids = np.full(n, -1, dtype=int)
    folds = []
    classes = np.unique(y) if classification else None
    for fold, (train, test) in enumerate(cv):
        tr, te = _positions(train, reference), _positions(test, reference)
        if np.intersect1d(tr, te).size or (ids[te] >= 0).any():
            raise ValueError(
                "Train and validation must be disjoint and validation folds cannot overlap."
            )
        if groups is not None and np.intersect1d(group_ids[tr], group_ids[te]).size:
            raise ValueError("A group occurs on both sides of a fold.")
        if classification and len(np.unique(y[tr])) != len(classes):
            raise ValueError("Every training fold must contain all classes.")
        ids[te] = fold
        folds.append((tr, te))
    if not folds or (not allow_partial and (ids < 0).any()):
        raise ValueError(
            "Validation folds must cover every row once unless allow_partial=True."
        )
    return y, classes, ids, folds


def _targets(X, y, classification):
    _check_rows(X, y)
    if classification:
        return classification_targets(y, len(X))
    values = _numbers(y, "Regression targets")
    if values.shape != (len(X),):
        raise ValueError("Provide one regression target per row.")
    return values.astype(float)


def _estimators(template):
    """Include estimators inside pipelines and lists of ensemble members."""
    pending = [template]
    seen = set()
    while pending:
        value = pending.pop()
        if id(value) in seen:
            continue
        seen.add(id(value))
        if isinstance(value, dict):
            pending.extend(value.values())
        elif isinstance(value, (tuple, list)):
            pending.extend(value)
        elif not isinstance(value, type) and hasattr(value, "get_params"):
            if callable(getattr(value, "fit", None)):
                yield value
            pending.extend(value.get_params(deep=False).values())


def _fresh_clone(template):
    model = clone(template)
    # FrozenEstimator returns itself from clone and ignores fit, even in a pipeline.
    original = {id(estimator) for estimator in _estimators(template)}
    if any(id(estimator) in original for estimator in _estimators(model)):
        raise ValueError("Each fit needs a fresh clone of every estimator.")
    return model


def _fit(template, X, y, categorical_columns, groups, train=None):
    model = _fresh_clone(template)
    kwargs = {}
    if categorical_columns is not None and has_fit_parameter(
        model, "categorical_columns"
    ):
        kwargs["categorical_columns"] = categorical_columns
    if groups is not None and has_fit_parameter(model, "groups"):
        kwargs["groups"] = deepcopy(groups) if train is None else _rows(groups, train)
    if train is None:
        # A full refit can center features in place and corrupt later members.
        return model.fit(deepcopy(X), y.copy(), **kwargs)
    return model.fit(_rows(X, train), y[train], **kwargs)


def _class_order(fitted, classes):
    positions = {label: i for i, label in enumerate(fitted.classes_)}
    if len(positions) != len(classes) or not all(c in positions for c in classes):
        raise ValueError("Fitted classes must match all training labels.")
    return np.array([positions[c] for c in classes])


def _ordered_probabilities(fitted, X, classes, order):
    if not np.array_equal(fitted.classes_[order], classes):
        raise ValueError("The fitted class order changed. Refit the estimator.")
    return fitted.predict_proba(X)[:, order]


def _cross_fit(model, X, y, classes, folds, columns, embeddings, groups):
    expected = "regressor" if classes is None else "classifier"
    if _estimator_kind(model) not in (None, expected):
        task = "regression" if classes is None else "classification"
        raise TypeError(f"Expected a {task} estimator.")
    shape = (len(X),) if classes is None else (len(X), len(classes))
    pred = np.full(shape, np.nan)
    vectors = None
    for train, test in folds:
        fitted = _fit(model, X, y, columns, groups, train)
        query = _rows(X, test)
        if classes is None:
            pred[test] = FittedRegressorEnsemble([fitted]).predict(query)
        else:
            member = FittedClassifierEnsemble([fitted])
            order = _class_order(member, classes)
            pred[test] = member.predict_proba(query)[:, order]
            del member
        if embeddings:
            raw = fitted.get_embeddings(query)
            _check_rows(query, raw)
            block = _numbers(raw, "Embeddings")
            if block.ndim != 2 or len(block) != len(test) or not block.shape[1]:
                raise ValueError(
                    "Expected a nonempty embedding matrix with one row per query."
                )
            if vectors is None:
                vectors = np.full(
                    (len(X), block.shape[1]),
                    np.nan,
                    dtype=np.result_type(block.dtype, np.float32),
                )
            if vectors.shape[1] != block.shape[1]:
                raise ValueError("Embedding width changed across folds.")
            dtype = np.result_type(vectors.dtype, block.dtype)
            if dtype != vectors.dtype:
                vectors = vectors.astype(dtype)
            vectors[test] = block
        del fitted
    return pred, vectors


def oof_predict(
    estimator,
    X,
    y,
    *,
    task=None,
    cv=5,
    groups=None,
    random_state=0,
    categorical_columns=None,
    refit=False,
    return_embeddings=False,
    allow_partial=False,
):
    """Predict held-out rows with fresh clones, optionally also refitting on all rows.

    An integer cv selects shuffled stratified folds for classification, shuffled
    folds for regression, or GroupKFold with groups. A splitter or an iterable of
    (train, validation) row positions can define other schemes. With time splits,
    explicitly allow partial coverage and discard fold_ids < 0 before scoring.
    """
    if task is None:
        if is_classifier(estimator):
            task = "classification"
        elif is_regressor(estimator):
            task = "regression"
    if task not in ("classification", "regression"):
        raise ValueError("Specify task='classification' or 'regression'.")
    if not all(isinstance(b, bool) for b in (allow_partial, refit, return_embeddings)):
        raise TypeError("allow_partial, refit and return_embeddings must be booleans.")
    if return_embeddings and not callable(getattr(estimator, "get_embeddings", None)):
        raise TypeError("Embedding extraction requires get_embeddings.")
    classification = task == "classification"
    indexed = X if isinstance(X, (pd.Series, pd.DataFrame)) else y
    index = (
        indexed.index.copy() if isinstance(indexed, (pd.Series, pd.DataFrame)) else None
    )
    y, classes, ids, folds = _folds(
        X, y, classification, cv, groups, random_state, allow_partial
    )
    predictions, vectors = _cross_fit(
        estimator, X, y, classes, folds, categorical_columns, return_embeddings, groups
    )
    full = _fit(estimator, X, y, categorical_columns, groups) if refit else None
    if refit and classification:
        _class_order(FittedClassifierEnsemble([full]), classes)
    return OOFResult(predictions, ids, classes, full, vectors, index)


class _CrossFitted(BaseEstimator):
    def _reset(self):
        for name in list(vars(self)):
            if name.endswith("_"):
                delattr(self, name)

    def set_params(self, **params):
        if params:
            self._reset()
        return super().set_params(**params)


class _OOFEnsemble(_CrossFitted):
    def __init__(
        self,
        estimators,
        *,
        cv=5,
        random_state=0,
        prior_weights=None,
        regularization="auto",
    ):
        self.estimators = estimators
        self.cv = cv
        self.random_state = random_state
        self.prior_weights = prior_weights
        self.regularization = regularization

    def fit(self, X, y, *, groups=None, categorical_columns=None):
        """Fit blend weights on shared folds and refit one clone per member on all rows."""
        self._reset()
        classification = is_classifier(self)
        models = tuple(self.estimators)
        prior = _normalize_weights(self.prior_weights, len(models))
        y, classes, ids, folds = _folds(
            X, y, classification, self.cv, groups, self.random_state, False
        )
        strength = _strength(self.regularization, len(y))
        shape = (len(y), len(models))
        if classification:
            shape += (len(classes),)
        outputs = np.empty(shape)
        for j, model in enumerate(models):
            outputs[:, j] = _cross_fit(
                model, X, y, classes, folds, categorical_columns, False, groups
            )[0]
        if classification:
            labels = pd.Index(classes).get_indexer(y)
            matrix = outputs[np.arange(len(y)), :, labels]
        else:
            with np.errstate(over="ignore"):
                matrix = outputs - y[:, None]
            if not np.isfinite(matrix).all():
                raise ValueError("Regression residuals must fit in float64.")
        result = _optimize(matrix, classification, prior, strength)
        fitted = tuple(_fit(m, X, y, categorical_columns, groups) for m in models)
        wrapper = (
            FittedClassifierEnsemble if classification else FittedRegressorEnsemble
        )
        blend = wrapper(fitted, weights=result.weights)
        if classification:
            self.class_order_ = _class_order(blend, classes)
            self.classes_ = classes
        self.estimators_ = fitted
        self.fold_ids_ = ids
        self.oof_predictions_ = outputs
        self.weight_result_ = result
        self.weights_ = result.weights.copy()
        self.ensemble_ = blend
        return self


class OOFClassifierEnsemble(ClassifierMixin, _OOFEnsemble):
    """Blend refitted classifiers by minimizing regularized out-of-fold log loss."""

    def predict_proba(self, X):
        check_is_fitted(self, "ensemble_")
        return _ordered_probabilities(
            self.ensemble_, X, self.classes_, self.class_order_
        )

    def predict(self, X):
        p = self.predict_proba(X)
        return self.classes_[p.argmax(1)]


class OOFRegressorEnsemble(RegressorMixin, _OOFEnsemble):
    """Blend refitted regressors by minimizing regularized out-of-fold squared error."""

    def predict(self, X):
        check_is_fitted(self, "ensemble_")
        return self.ensemble_.predict(X)

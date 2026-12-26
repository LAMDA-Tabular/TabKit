"""On-demand analyses of one fitted estimator and a fixed batch of queries."""

from dataclasses import replace
from numbers import Integral

import numpy as np
import pandas as pd
from sklearn.exceptions import NotFittedError

from .ensemble import FittedClassifierEnsemble, FittedRegressorEnsemble, member_disagreement
from .estimator import TabEstimator
from .explain import (
    SupportAttention,
    context_influence,
    feature_effects,
    grouped_permutation_importance,
    partial_dependence,
)
from .explain._validation import (
    check_targets,
    class_column,
    fitted_classes,
    query_table,
    response_values,
)
from .task import ClassificationPrediction, RegressionPrediction
from .uncertainty import label_quality, uncertainty_report


def analyze(model, X, *, class_label=None):
    """Inspect a fitted model. No predictions are computed until requested.

    X is copied. Keep the model fixed and treat returned arrays as read-only.
    A class label selects the output for local effects, curves and deletions.
    Held-out metrics always use all classes.
    """
    return PredictionAnalysis(model, X, class_label=class_label)


def _select(prediction, rows):
    if isinstance(prediction, ClassificationPrediction):
        return replace(prediction, probabilities=prediction.probabilities[rows])
    if isinstance(prediction, RegressionPrediction):
        law = prediction.distribution
        return replace(
            prediction,
            mean=prediction.mean[rows],
            quantiles=prediction.quantiles[rows],
            distribution=None if law is None else law._slice_rows(rows),
        )
    return prediction[rows]


class PredictionAnalysis:
    """A query snapshot with a local cache of predictions and model readouts."""

    def __init__(self, model, X, *, class_label=None):
        if isinstance(model, TabEstimator) and model.backend_ is None:
            raise NotFittedError("Fit the model before calling analyze.")
        self._model = model
        self._schema = getattr(model, "schema_", None)
        self._classes = fitted_classes(model)
        if class_label is not None:
            class_column(self._classes, class_label)
        elif self._classes is not None and len(self._classes) == 2:
            class_label = self._classes[1]
        self.class_label = class_label
        self._X = query_table(X).copy()
        self._positions = pd.RangeIndex(len(self._X))
        self._index = self._X.index if isinstance(self._X, pd.DataFrame) else self._positions
        self.clear_cache()

    def clear_cache(self):
        """Release the analysis's references to cached results. Keep the fitted model intact."""
        self._predictions = self._members = None
        self._attention = {}
        self._embeddings = {}
        self._disagreement = {}

    @property
    def model(self):
        if isinstance(self._model, TabEstimator) and self._model.schema_ is not self._schema:
            raise NotFittedError("The model was refitted. Create a new analysis.")
        if self._classes is not None and not np.array_equal(self._model.classes_, self._classes):
            raise ValueError("Class order changed. Create a new analysis.")
        return self._model

    def _method(self, name):
        method = getattr(self.model, name, None)
        if not callable(method):
            raise NotImplementedError(f"This estimator does not provide {name}.")
        return method

    def _predict(self, model, X):
        if self._classes is not None:
            return ClassificationPrediction(response_values(model, X, self._classes), self._classes)
        distribution = getattr(model, "predict_distribution", None)
        if getattr(model, "supports_distribution", True) and callable(distribution):
            return distribution(X)
        return response_values(model, X, None)

    @property
    def predictions(self):
        """ClassificationPrediction, RegressionPrediction or an array for point-only models."""
        model = self.model
        if self._predictions is None:
            self._predictions = self._predict(model, self._X)
        return self._predictions

    def members(self):
        """Return member scores and the final prediction from a single request."""
        read = self._method("predict_members")
        if self._members is None:
            self._members = read(self._X)
            final = self._members.prediction
            if self._predictions is None and final is not None:
                if self._classes is not None:
                    self._predictions = ClassificationPrediction(final, self._classes)
                elif not getattr(self.model, "supports_distribution", False):
                    self._predictions = final
        return self._members

    def member_disagreement(self, *, return_members=False):
        """Compare internal members or the components of a fitted model ensemble."""
        model = self.model
        if return_members not in self._disagreement:
            if isinstance(model, (FittedClassifierEnsemble, FittedRegressorEnsemble)):
                result = model.predict_disagreement(self._X, return_members=return_members)
                if self._predictions is None:
                    self._predictions = (
                        ClassificationPrediction(result.probabilities, result.classes)
                        if self._classes is not None
                        else result.mean
                    )
            else:
                result = member_disagreement(self.members(), return_members=return_members)
            self._disagreement[return_members] = result
        return self._disagreement[return_members]

    def embeddings(self, *, layer=None, return_members=False):
        read = self._method("get_embeddings")
        key = (layer, return_members)
        if key not in self._embeddings:
            self._embeddings[key] = read(self._X, layer=layer, return_members=return_members)
        return self._embeddings[key]

    def attention(self, *, layer=None):
        """Return averaged query-to-support weights and original training positions."""
        read = self._method("get_attention_readout")
        if layer is None:
            layer = getattr(getattr(self.model, "backend_", None), "default_attention_layer", None)
        if layer not in self._attention:
            weights, positions = read(self._X, layer=layer)
            self._attention[layer] = SupportAttention(
                weights, positions, self._index, self._positions, layer
            )
        return self._attention[layer]

    def support_attention(self, *, top_k=10, layer=None):
        return self.attention(layer=layer).top_k(top_k)

    def row(self, position):
        """Select a single query by position. Reuse available batch results."""
        if (
            isinstance(position, bool)
            or not isinstance(position, Integral)
            or not 0 <= position < len(self._X)
        ):
            raise IndexError("Expected a zero-based query position.")
        rows = slice(int(position), int(position) + 1)
        X = self._X.iloc[rows] if isinstance(self._X, pd.DataFrame) else self._X[rows]
        result = PredictionAnalysis(self.model, X, class_label=self.class_label)
        result._positions = self._positions[rows]
        result._index = self._index[rows]
        if self._predictions is not None:
            result._predictions = _select(self._predictions, rows)
        if self._members is not None:
            prediction = self._members.prediction
            result._members = replace(
                self._members,
                values=self._members.values[:, rows],
                prediction=None if prediction is None else prediction[rows],
            )
        for key, array in self._embeddings.items():
            result._embeddings[key] = array[:, rows] if key[1] else array[rows]
        for layer, readout in self._attention.items():
            result._attention[layer] = replace(
                readout,
                weights=readout.weights[rows],
                index=result._index,
                query_positions=result._positions,
            )
        return result

    def uncertainty(self, y, **options):
        check_targets(self._X, y)
        for key in ("prediction_sets", "intervals"):
            if isinstance(options.get(key), (pd.Series, pd.DataFrame)):
                check_targets(self._X, options[key])
        return uncertainty_report(y, self.predictions, **options)

    def label_quality(self, y, *, method=None):
        check_targets(self._X, y)
        quality = label_quality(y, self.predictions, method=method)
        if isinstance(self._X, pd.DataFrame) or not isinstance(y, pd.Series):
            return quality.set_axis(self._index)
        return quality

    def partial_dependence(self, feature, *, values=None, grid_resolution=20):
        curve = partial_dependence(
            self.model,
            self._X,
            feature,
            values=values,
            grid_resolution=grid_resolution,
            class_label=self.class_label,
        )
        return replace(curve, index=self._index)

    feature_response = partial_dependence

    def feature_effects(self, *, background, budget=128, **options):
        effects = feature_effects(
            self.model,
            self._X,
            background=background,
            class_label=self.class_label,
            budget=budget,
            **options,
        )
        return replace(effects, index=self._index)

    shapley = feature_effects

    def feature_importance(self, y, *, groups=None, scoring=None, n_repeats=5, random_state=None):
        """Permutation importance. Default score is negative log loss or negative MAE."""
        if groups is None:
            names = (
                self._X.columns if isinstance(self._X, pd.DataFrame) else range(self._X.shape[1])
            )
            groups = {name: [name] for name in names}
        if scoring is None:
            metric = "mae" if self._classes is None else "log_loss"

            def scoring(model, X, target):
                pred = self.predictions if X is self._X else self._predict(model, X)
                return -uncertainty_report(target, pred).metrics[metric]

        return grouped_permutation_importance(
            self.model,
            self._X,
            y,
            groups=groups,
            scoring=scoring,
            n_repeats=n_repeats,
            random_state=random_state,
        )

    def context_influence(self, X_train, y_train, *, positions=None, **options):
        """Refit independent clones with each requested support row removed."""
        changes = context_influence(
            self.model,
            X_train,
            y_train,
            self._X,
            positions=positions,
            class_label=self.class_label,
            **options,
        )
        changes["query_position"] = self._positions.take(changes.query_position)
        return changes

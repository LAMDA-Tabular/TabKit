"""Numerical explanations. Plotting and SHAP are optional consumers."""

from dataclasses import dataclass
from numbers import Integral

import numpy as np
import pandas as pd
from sklearn.utils import Bunch


class FeatureImportance(Bunch):
    """Permutation score drops, retaining sklearn's attribute and key access."""

    def to_frame(self):
        return pd.DataFrame(
            {"mean": self.importances_mean, "std": self.importances_std},
            index=pd.Index(self.group_names, name="group", tupleize_cols=False),
        )


@dataclass(frozen=True)
class FeatureResponse:
    """One ICE curve per query. Their mean is the partial dependence curve."""

    feature: object
    grid_values: np.ndarray
    individual: np.ndarray
    index: pd.Index
    class_label: object = None

    @property
    def average(self):
        return self.individual.mean(axis=0)

    def to_frame(self):
        return pd.DataFrame(self.individual, index=self.index, columns=self.grid_values)

    def plot(self, *, individual=False, ax=None):
        import matplotlib.pyplot as plt

        if ax is None:
            _, ax = plt.subplots()
        if individual:
            ax.plot(self.grid_values, self.individual.T, alpha=0.2)
        ax.plot(self.grid_values, self.average, color="black")
        ax.set_xlabel(str(self.feature))
        ax.set_ylabel("Prediction" if self.class_label is None else f"P({self.class_label})")
        return ax


@dataclass(frozen=True)
class FeatureEffects:
    """First-order Shapley contributions in query and feature order."""

    values: np.ndarray
    base_values: np.ndarray
    data: np.ndarray
    feature_names: list
    index: pd.Index
    class_label: object = None

    def to_frame(self):
        return pd.DataFrame(self.values, index=self.index, columns=self.feature_names)

    def to_shap(self):
        import shap

        return shap.Explanation(
            values=self.values,
            base_values=self.base_values,
            data=self.data,
            feature_names=self.feature_names,
        )


@dataclass(frozen=True)
class SupportAttention:
    """Attention averaged across members, with positions in the original fit table."""

    weights: np.ndarray
    context_positions: np.ndarray
    index: pd.Index
    query_positions: pd.RangeIndex
    layer: str | int | None

    def to_frame(self):
        return pd.DataFrame(self.weights, index=self.index, columns=self.context_positions)

    def top_k(self, k):
        """Rank support rows within each query. Preserve support order for ties."""
        if not isinstance(k, Integral) or isinstance(k, bool) or k < 1:
            raise ValueError("top_k must be a positive integer.")
        order = np.argsort(-self.weights, axis=1, kind="stable")[:, :k]
        return pd.DataFrame(
            {
                "query_position": self.query_positions.repeat(order.shape[1]),
                "context_position": self.context_positions[order].ravel(),
                "weight": np.take_along_axis(self.weights, order, axis=1).ravel(),
            },
            index=self.index.repeat(order.shape[1]),
        )

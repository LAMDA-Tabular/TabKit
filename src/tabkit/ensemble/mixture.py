"""Pool conditional predictions for the same query rows, without refitting."""

from dataclasses import dataclass

import numpy as np

from ..distributions import PredictiveDistribution, sampling_args
from ..task import ClassificationPrediction, RegressionPrediction
from ._validation import _normalize_weights


def _mix_classes(active):
    components = [(weight, *prediction._law()) for weight, prediction in active]
    _, labels, first = components[0]
    for _, classes, _ in components[1:]:
        labels = labels.union(classes, sort=False)
    out = np.zeros((len(first), len(labels)))
    for weight, classes, probabilities in components:
        if len(probabilities) != len(out):
            raise ValueError("Predictions must cover the same query rows")
        out[:, labels.get_indexer(classes)] += weight * probabilities
    return ClassificationPrediction(out, labels.to_numpy())


def mix_distributions(predictions, *, weights=None):
    """Mix aligned query rows. Labels may differ and numerical grids need not match.

    Pass classification predictions, or regression predictions and/or their
    predictive laws in the same target units. Zero-weight components are skipped.
    """
    parts = tuple(predictions)
    if not parts:
        raise ValueError("Expected at least one distribution")
    weights = _normalize_weights(weights, len(parts))
    active = [(w, d) for w, d in zip(weights, parts, strict=True) if w > 0]
    if all(isinstance(d, ClassificationPrediction) for _, d in active):
        return _mix_classes(active)

    components = []
    for weight, prediction in active:
        if isinstance(prediction, RegressionPrediction):
            prediction = prediction.as_distribution()
        if isinstance(prediction, PredictiveDistribution):
            components.append((weight, prediction))
        elif isinstance(prediction, RegressionMixture):
            components.extend((weight * w, d) for w, d in prediction.components)
        else:
            raise TypeError(
                "Mix only classification distributions or only regression distributions"
            )
    if len({len(d) for _, d in components}) != 1:
        raise ValueError("Predictions must cover the same query rows")
    return RegressionMixture(tuple(components))


@dataclass(frozen=True)
class RegressionMixture:
    """Mixture of numerical laws, preserving their own knots, atoms and tails."""

    components: tuple[tuple[float, PredictiveDistribution], ...]
    kind = distribution_kind = "mixture"

    def __len__(self):
        return len(self.components[0][1])

    def _slice_rows(self, rows):
        return RegressionMixture(tuple((w, d._slice_rows(rows)) for w, d in self.components))

    @classmethod
    def concatenate(cls, parts):
        """Join batches of the same mixture without fitting a new quantile grid."""
        if any(not isinstance(d, cls) for d in parts):
            raise ValueError("Inconsistent distribution types across query batches")
        combined = []
        for group in zip(*(part.components for part in parts), strict=True):
            weights, laws = zip(*group)
            if len(set(weights)) != 1:
                raise ValueError("Inconsistent mixture weights across query batches")
            combined.append((weights[0], PredictiveDistribution.concatenate(laws)))
        return cls(tuple(combined))

    def cdf(self, y, *, side="right"):
        return sum(w * d.cdf(y, side=side) for w, d in self.components)

    def quantile(self, level):
        """Invert the pooled CDF between the outermost component quantiles."""
        levels = np.asarray(level, dtype=float)
        bounds = [d.quantile(levels) for _, d in self.components]
        lo, hi = np.min(bounds, axis=0), np.max(bounds, axis=0)
        hi = np.where(self.cdf(lo) >= levels, lo, hi)
        for _ in range(64):
            mid = lo / 2 + hi / 2
            if np.all((mid == lo) | (mid == hi)):
                break
            below = self.cdf(mid) < levels
            lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
        return hi

    def log_prob(self, y):
        # At an atom, only components with mass at that precise value contribute.
        return self._log_terms(y)[0]

    def _log_terms(self, y):
        mass = density = -np.inf
        for w, d in self.components:
            logp, atom = d._evaluate(y, log_prob=True)
            term = np.log(w) + logp
            mass = np.logaddexp(mass, np.where(atom, term, -np.inf))
            density = np.logaddexp(density, np.where(atom, -np.inf, term))
        return np.where(np.isneginf(mass), density, mass), mass

    def mode(self):
        """Approximate the mixture peak on component knots and interval midpoints."""
        knots = np.sort(np.concatenate([d.x for _, d in self.components], axis=1), axis=1)
        midpoints = (knots[:, 1:] + knots[:, :-1]) / 2
        candidates = np.concatenate((midpoints, knots), axis=1)
        i = np.arange(len(self))
        scores, atoms = self._log_terms(candidates)
        j = np.where(np.isfinite(atoms).any(1), atoms.argmax(1), scores.argmax(1))
        return candidates[i, j]

    def sample(self, n=1, *, random_state=None, temperature=1.0):
        """Select a component independently per row and draw, then sample within it."""
        rng, temperature = sampling_args(n, random_state, temperature)
        weights, laws = zip(*self.components)
        if len(laws) == 1:
            return laws[0].sample(n, random_state=rng, temperature=temperature)
        out = np.empty((n, len(self)))
        selected = rng.choice(len(laws), size=out.shape, p=weights)
        for i, law in enumerate(laws):
            mask = selected == i
            if mask.any():
                values = law.sample(n, random_state=rng, temperature=temperature)
                np.copyto(out, values, where=mask)
        return out

    def mean(self):
        return sum(w * d.mean() for w, d in self.components)

    def variance(self):
        mean = self.mean()
        return sum(w * (d.variance() + (d.mean() - mean) ** 2) for w, d in self.components)

    def expected_improvement(self, best_f, *, maximize=True):
        return sum(
            w * d.expected_improvement(best_f, maximize=maximize) for w, d in self.components
        )

    def probability_of_improvement(self, best_f, *, maximize=True):
        return sum(
            w * d.probability_of_improvement(best_f, maximize=maximize)
            for w, d in self.components
        )

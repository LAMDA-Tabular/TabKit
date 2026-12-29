"""Predictive distributions in the fitted table's original target units."""

from dataclasses import dataclass, replace
from numbers import Real

import numpy as np
from scipy.special import expit, logit, ndtr, ndtri


def sampling_args(n, random_state, temperature):
    if not isinstance(n, (int, np.integer)) or isinstance(n, bool) or n < 1:
        raise ValueError("n must be a positive integer")
    if (
        not isinstance(temperature, Real) or isinstance(temperature, bool)
        or not np.isfinite(temperature) or temperature <= 0
    ):
        raise ValueError("temperature must be a finite positive number")
    return np.random.default_rng(random_state), float(temperature)


def tempered_probabilities(probabilities, temperature):
    """Scale categorical logits without assigning mass to impossible outcomes."""
    p = np.asarray(probabilities, dtype=float)
    if temperature != 1:
        with np.errstate(divide="ignore", over="ignore"):
            logits = np.log(p)
            p = np.exp((logits - logits.max(axis=1, keepdims=True)) / temperature)
    return p / p.sum(axis=1, keepdims=True)


def row_values(values, rows):
    """One scalar per query, or a shared/per-row grid with a second axis."""
    if values.ndim < 2:
        return np.broadcast_to(values, (rows,))[:, None], True
    if values.ndim == 2:
        return np.broadcast_to(values, (rows, values.shape[1])), False
    raise ValueError("Expected a scalar or values shaped [rows] or [rows, points]")


def search_rows(grid, values, side):
    """Look up row-specific probabilities or values, sharing a common grid when possible."""
    if grid.strides[0] == 0 and len(grid):
        return np.searchsorted(grid[0], values, side=side)
    result = np.empty(values.shape, dtype=np.intp)
    for i, row in enumerate(grid):
        result[i] = np.searchsorted(row, values[i], side=side)
    return result


def _divide(a, b):
    return np.divide(
        a, b, out=np.zeros(np.broadcast_shapes(np.shape(a), np.shape(b))), where=b > 0
    )


def _incumbent(best_f, rows):
    best = np.broadcast_to(np.asarray(best_f, dtype=float), (rows,))
    if not np.isfinite(best).all():
        raise ValueError("best_f must be finite")
    return best


def acquisition_scores(prediction, *, kind="ei", best_f=None, maximize=True, kappa=2.0):
    """Score candidates from one regression prediction. Higher scores always win.

    EI and PI use a scalar or per-row incumbent in original target units.
    UCB scores the signed distribution mean plus kappa standard deviations.
    """
    if not isinstance(maximize, (bool, np.bool_)):
        raise ValueError("maximize must be a boolean")
    if kind not in ("ei", "pi", "ucb"):
        raise ValueError("kind must be 'ei', 'pi' or 'ucb'")
    # A reported point prediction can differ from the integrated mean.
    law = prediction.as_distribution() if hasattr(prediction, "as_distribution") else prediction
    if kind in ("ei", "pi"):
        method = "expected_improvement" if kind == "ei" else "probability_of_improvement"
        score = getattr(law, method, None)
        if not callable(score):
            raise TypeError(f"{kind} requires a regression distribution with {method}()")
        if best_f is None:
            raise ValueError(f"{kind} requires best_f")
        return score(best_f, maximize=maximize)
    if not all(callable(getattr(law, name, None)) for name in ("mean", "variance")):
        raise TypeError("ucb requires a regression distribution with mean() and variance()")
    if (
        not isinstance(kappa, Real) or isinstance(kappa, bool)
        or not np.isfinite(kappa) or kappa < 0
    ):
        raise ValueError("kappa must be finite and nonnegative")
    return (1 if maximize else -1) * law.mean() + kappa * np.sqrt(law.variance())


@dataclass(frozen=True)
class PredictiveDistribution:
    """Piecewise uniform interiors with exponential or half-normal outer tails.

    Each row has knots x, cumulative probabilities p at the knots, and two
    tail scales. A repeated knot represents an atom. All arrays live on CPU.
    """

    kind: str
    x: np.ndarray
    p: np.ndarray
    scales: np.ndarray

    def __len__(self):
        return len(self.x)

    def _slice_rows(self, rows):
        """Keep a row slice without re-interpolating the law."""
        return replace(self, x=self.x[rows], p=self.p[rows], scales=self.scales[rows])

    @classmethod
    def from_quantiles(cls, levels, values):
        levels = np.asarray(levels, dtype=float)
        values = np.asarray(values, dtype=float)
        if levels.ndim != 1 or not ((levels > 0) & (levels < 1)).all():
            raise ValueError("Quantile levels must lie strictly between 0 and 1")
        if values.ndim != 2 or values.shape[1] != len(levels):
            raise ValueError("Expected one column per quantile level")
        order = levels.argsort()
        levels = levels[order]
        if len(levels) < 2 or not np.all(np.diff(levels) > 0):
            raise ValueError(
                "A quantile distribution needs at least two distinct levels"
            )
        x = values[:, order]
        if not np.isfinite(x).all():
            raise ValueError("Distribution quantiles must be finite")
        # Rearrange crossing predictions for the interpolant only.
        if np.any(x[:, 1:] < x[:, :-1]):
            x = np.sort(x, axis=1)
        # Match the slope of the inverse CDF at each outermost knot.
        left = (x[:, 1] - x[:, 0]) * levels[0] / (levels[1] - levels[0])
        right = (x[:, -1] - x[:, -2]) * (1 - levels[-1]) / (levels[-1] - levels[-2])
        return cls(
            "quantile_grid",
            x,
            np.broadcast_to(levels, x.shape),
            np.column_stack((left, right)),
        )

    @classmethod
    def from_buckets(cls, borders, probabilities):
        """Use the actual pooled bucket masses and the release half-normal tails."""
        borders = np.asarray(borders, dtype=float)
        probs = np.asarray(probabilities)
        if (
            probs.ndim != 2
            or borders.shape != (probs.shape[1] + 1,)
            or len(borders) < 3
            or not np.isfinite(borders).all()
            or np.any(np.diff(borders) < 0)
            or not np.isfinite(probs).all()
            or np.any(probs < 0)
        ):
            raise ValueError(
                "Expected ordered bucket borders and finite nonnegative probabilities"
            )
        cumulative = np.cumsum(probs, axis=1, dtype=float)
        if np.any(cumulative[:, -1] <= 0) or not np.isfinite(cumulative[:, -1]).all():
            raise ValueError("Expected positive total probability for every row")
        cumulative /= cumulative[:, -1:]
        p = cumulative[:, :-1]
        scales = np.diff(borders)[[0, -1]] / ndtri(0.75)
        return cls(
            "buckets",
            np.broadcast_to(borders[1:-1], p.shape),
            p,
            np.broadcast_to(scales, (len(p), 2)),
        )

    @classmethod
    def concatenate(cls, parts):
        if not parts or any(d is None for d in parts):
            return None
        if len(parts) == 1:
            return parts[0]
        if any(d.kind != parts[0].kind for d in parts):
            raise ValueError("Inconsistent distribution types across query batches")
        # Share a fixed bucket grid instead of copying it for every query.
        first = parts[0].x
        rows = sum(len(d.x) for d in parts)
        x = (
            np.broadcast_to(first[0], (rows, first.shape[1]))
            if parts[0].kind == "buckets"
            and len(first)
            and all(
                len(d.x) and d.x.strides[0] == 0 and np.array_equal(first[0], d.x[0])
                for d in parts
            )
            else np.concatenate([d.x for d in parts])
        )
        return cls(
            parts[0].kind,
            x,
            np.concatenate([d.p for d in parts]),
            np.concatenate([d.scales for d in parts]),
        )

    def _neighbors(self, index):
        i = np.arange(len(self.x))[:, None]
        lo = (index - 1).clip(0, self.x.shape[1] - 1)
        hi = index.clip(0, self.x.shape[1] - 1)
        return self.x[i, lo], self.x[i, hi], self.p[i, lo], self.p[i, hi]

    def _tails(self):
        yield -1, self.x[:, 0], self.p[:, 0], self.scales[:, 0]
        yield 1, self.x[:, -1], 1 - self.p[:, -1], self.scales[:, 1]

    def _inverse(self, q):
        idx = search_rows(self.p, q, "left")
        a, b, pa, pb = self._neighbors(idx)
        out = a + (b - a) * _divide(q - pa, pb - pa)
        for sign, edge, mass, scale in self._tails():
            prob = q if sign < 0 else 1 - q
            i, j = np.where(prob < mass[:, None])
            fraction = prob[i, j] / mass[i]
            distance = (
                -ndtri(fraction / 2) if self.kind == "buckets" else -np.log(fraction)
            )
            out[i, j] = edge[i] + sign * scale[i] * distance
        return out

    def quantile(self, level):
        """Return a single quantile per row, or a common grid of levels."""
        q = np.asarray(level, dtype=float)
        if q.ndim > 1 or not ((q > 0) & (q < 1)).all():
            raise ValueError("Quantile levels must lie strictly between 0 and 1")
        out = self._inverse(np.broadcast_to(q, (len(self.x), q.size)))
        return out[:, 0] if q.ndim == 0 else out

    def sample(self, n=1, *, random_state=None, temperature=1.0):
        """Draw [draws, rows]. Temperature affects draws only, never scoring."""
        rng, temperature = sampling_args(n, random_state, temperature)
        q = rng.random((len(self.x), n)).clip(min=np.finfo(float).tiny)
        law = self
        if temperature != 1:
            if self.kind == "buckets":
                mass = np.diff(self.p, axis=1, prepend=0.0, append=1.0)
                mass = tempered_probabilities(mass, temperature)
                cumulative = mass.cumsum(axis=1)
                law = replace(self, p=cumulative[:, :-1] / cumulative[:, -1:])
            else:
                # Quantiles have no bucket logits. Temper the sampled rank
                # around the median while preserving the distribution's support.
                with np.errstate(over="ignore"):
                    q = expit(logit(q) * temperature)
                q = q.clip(np.finfo(float).tiny, np.nextafter(1.0, 0.0))
        return law._inverse(q).T

    def _evaluate(self, y, *, log_prob, side="right", upper_tail=False):
        y = np.asarray(y, dtype=float)
        if not np.isfinite(y).all():
            raise ValueError("Expected finite values shaped [rows] or [rows, points]")
        y, squeeze = row_values(y, len(self.x))
        idx = search_rows(self.x, y, side)
        a, b, pa, pb = self._neighbors(idx)
        density = _divide(pb - pa, b - a)
        if log_prob:
            with np.errstate(divide="ignore"):
                out = np.log(density)
            # Include mass from plateaus and any collapsed outer tails.
            first = search_rows(self.x, y, "left")
            i = np.arange(len(y))[:, None]
            lower = self.p[i, first.clip(max=self.p.shape[1] - 1)]
            lower = np.where((first == 0) & (self.scales[:, :1] == 0), 0, lower)
            upper = np.where(
                (idx == self.x.shape[1]) & (self.scales[:, 1:] == 0), 1, pa
            )
            atom = np.where(idx > first, upper - lower, 0)
        elif upper_tail:
            out = (1 - pb) + (b - y) * density
        else:
            out = pa + (y - a) * density
        for sign, edge, mass, scale in self._tails():
            distance = sign * (y - edge[:, None])
            # At a collapsed tail the boundary itself carries probability mass.
            include_edge = (sign < 0) == (side == "left")
            outside = distance >= 0 if include_edge else distance > 0
            i, j = np.where(outside)
            s = scale[i]
            z = _divide(distance[i, j], s)
            if log_prob:
                with np.errstate(divide="ignore"):
                    log_pdf = np.log(_divide(mass[i], s))
                log_pdf -= (
                    (z**2 + np.log(np.pi / 2)) / 2 if self.kind == "buckets" else z
                )
                out[i, j] = log_pdf
            else:
                tail = 2 * ndtr(-z) if self.kind == "buckets" else np.exp(-z)
                tail *= np.where(s > 0, mass[i], 0)
                out[i, j] = tail if (sign > 0) == upper_tail else 1 - tail
        if log_prob:
            out[atom > 0] = np.log(atom[atom > 0])
            # A mixture must not add a continuous density to a point mass.
            return (out[:, 0], atom[:, 0] > 0) if squeeze else (out, atom > 0)
        return out[:, 0] if squeeze else out

    def cdf(self, y, *, side="right"):
        """Return P(Y <= y) on the right or P(Y < y) on the left."""
        if side not in ("left", "right"):
            raise ValueError("side must be 'left' or 'right'")
        return self._evaluate(y, log_prob=False, side=side)

    def probability_of_improvement(self, best_f, *, maximize=True):
        """Probability of strictly beating the incumbent, excluding ties."""
        best = _incumbent(best_f, len(self))
        if not maximize:
            return self.cdf(best, side="left")
        # Evaluate the upper tail directly when 1 - cdf would round to zero.
        return self._evaluate(best, log_prob=False, upper_tail=True)

    def log_prob(self, y):
        """Log density, or log point mass for a tied or constant prediction."""
        return self._evaluate(y, log_prob=True)[0]

    @property
    def _tail_mean(self):
        return np.sqrt(2 / np.pi) if self.kind == "buckets" else 1.0

    def _moments(self, origin):
        a = self.x[:, :-1] - origin[:, None]
        b = self.x[:, 1:] - origin[:, None]
        weights = np.diff(self.p, axis=1)
        mean = (weights * (a + b)).sum(1) / 2
        second = (weights * (a * a + a * b + b * b)).sum(1) / 3
        for sign, edge, mass, scale in self._tails():
            offset = edge - origin
            delta = sign * self._tail_mean * scale
            mean += mass * (offset + delta)
            second += mass * (
                offset**2
                + 2 * offset * delta
                + scale**2 * (1 if self.kind == "buckets" else 2)
            )
        return mean, second

    def mean(self):
        origin = self.x[:, self.x.shape[1] // 2]
        return self._moments(origin)[0] + origin

    def mode(self):
        """Choose the largest atom, otherwise a peak tail or the densest bin's midpoint."""
        widths = np.diff(self.x, axis=1)
        density = _divide(np.diff(self.p, axis=1), widths)
        i = np.arange(len(self))
        if widths.shape[1]:
            j = density.argmax(axis=1)
            peak = density[i, j]
            result = self.x[i, j] + widths[i, j] / 2
        else:
            peak = np.zeros(len(self))
            result = self.x[:, 0].copy()
        # Quantile tails match the density of the adjacent interior interval.
        if self.kind == "buckets":
            for _, edge, mass, scale in self._tails():
                height = _divide(mass, scale) * self._tail_mean
                result = np.where(height > peak, edge, result)
                peak = np.maximum(peak, height)
        if np.any(widths == 0) or np.any(self.scales == 0):
            scores, atoms = self._evaluate(self.x, log_prob=True)
            j = np.where(atoms, scores, -np.inf).argmax(axis=1)
            result = np.where(atoms.any(1), self.x[i, j], result)
        return result

    def variance(self):
        mean, second = self._moments(self.x[:, self.x.shape[1] // 2])
        return np.maximum(second - mean**2, 0)

    def expected_improvement(self, best_f, *, maximize=True):
        """Integrate positive improvement over a scalar or per-row incumbent."""
        best = _incumbent(best_f, len(self))
        direction = 1 if maximize else -1
        a, b = self.x[:, :-1], self.x[:, 1:]
        lo, hi = (a, b) if maximize else (b, a)
        base = np.maximum(direction * (lo - best[:, None]), 0)
        span = b - a
        gain = np.clip(direction * (hi - best[:, None]), 0, span)
        result = (
            np.diff(self.p, axis=1) * (base + 0.5 * gain * _divide(gain, span))
        ).sum(1)
        for sign, edge, mass, scale in self._tails():
            offset = direction * (edge - best)
            # E[(D-t)+] for the positive distance D beyond a tail boundary.
            t = np.maximum(-direction * sign * offset, 0)
            z = _divide(t, scale)
            if self.kind == "buckets":
                excess = self._tail_mean * scale * np.exp(-0.5 * z**2) - 2 * t * ndtr(
                    -z
                )
                excess = np.where(scale > 0, excess, 0)
            else:
                excess = scale * np.exp(-z)
            if sign == direction:
                gain = np.maximum(offset, 0) + excess
            else:
                gain = np.where(
                    offset > 0, offset - scale * self._tail_mean + excess, 0
                )
            result += mass * np.maximum(gain, 0)
        return result

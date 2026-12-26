# Copyright (c) Prior Labs GmbH 2026. Adapted from TabPFN; see NOTICE.
from __future__ import annotations

import functools
import math
from typing import Literal, NamedTuple

import numpy as np
import numpy.typing as npt
import torch
from scipy import special
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline


class StandardizeTarget(TransformerMixin, BaseEstimator):
    """Standardize using fitted ``mean_`` and ``std_`` (population std + epsilon).

    Keep NumPy arithmetic rather than StandardScaler to preserve exact model
    inputs when the member sees the full training target.
    """

    EPSILON = 1e-20
    """Prevent division by zero for constant targets."""

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> StandardizeTarget:
        """Learn the mean and standard deviation of the target ``X``."""
        del y
        self.mean_ = float(np.mean(X))
        self.std_ = float(np.std(X)) + self.EPSILON
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Return the standardized target."""
        return (np.asarray(X) - self.mean_) / self.std_

    def inverse_transform(self, X: np.ndarray) -> np.ndarray:
        """Return ``X`` in the original units of the target."""
        return np.asarray(X) * self.std_ + self.mean_


def _repair_borders(borders: np.ndarray, *, inplace: Literal[True]) -> None:
    # Try to repair a broken transformation of the borders:
    #   This is needed when a transformation of the ys leads to very extreme values
    #   in the transformed borders, since the borders spanned a very large range in
    #   the original space.
    #   Borders that were transformed to extreme values are all set to the same
    #   value, the maximum of the transformed borders. Thus probabilities predicted
    #   in these buckets have no effects. The outermost border is set to the
    #   maximum of the transformed borders times 2, so still allow for some weight
    #   in the long tailed distribution and avoid infinite loss.
    if inplace is not True:
        raise NotImplementedError("Only inplace is supported")

    if np.isnan(borders[-1]):
        nans = np.isnan(borders)
        largest = borders[~nans].max()
        borders[nans] = largest
        borders[-1] += np.abs(borders[-1])

    if borders[-1] - borders[-2] < 1e-6:
        borders[-1] += np.abs(borders[-1] * 0.1)

    if borders[0] == borders[1]:
        borders[0] -= np.abs(borders[0] * 0.1)


def _cancel_nan_borders(
    *,
    borders: np.ndarray,
    broken_mask: npt.NDArray[np.bool_],
) -> tuple[np.ndarray, npt.NDArray[np.bool_]]:
    # OPTIM: You could do one check at a time
    # assert it is consecutive areas starting from both ends
    borders = borders.copy()
    num_right_borders = (broken_mask[:-1] > broken_mask[1:]).sum()
    num_left_borders = (broken_mask[1:] > broken_mask[:-1]).sum()
    assert num_left_borders <= 1
    assert num_right_borders <= 1

    if num_right_borders:
        assert bool(broken_mask[0]) is True
        rightmost_nan_of_left = np.where(broken_mask[:-1] > broken_mask[1:])[0][0] + 1
        borders[:rightmost_nan_of_left] = borders[rightmost_nan_of_left]
        borders[0] = borders[1] - 1.0

    if num_left_borders:
        assert bool(broken_mask[-1]) is True
        leftmost_nan_of_right = np.where(broken_mask[1:] > broken_mask[:-1])[0][0]
        borders[leftmost_nan_of_right + 1 :] = borders[leftmost_nan_of_right]
        borders[-1] = borders[-2] + 1.0

    # logit mask, mask out the nan positions, the borders are 1 more than logits
    logit_cancel_mask = broken_mask[1:] | broken_mask[:-1]
    return borders, logit_cancel_mask


def _halfnormal_tail_survival(distance: np.ndarray, width: float) -> np.ndarray:
    """Half-normal mass past each distance, with half the mass beyond one width."""
    # A repaired outer bucket can have zero width. Treat it as a point mass.
    width = max(width, np.finfo(np.float64).tiny)
    sigma = width / (math.sqrt(2.0) * special.erfinv(0.5))
    with np.errstate(over="ignore", under="ignore"):
        z = distance / (sigma * math.sqrt(2.0))
        return special.erfcx(z) * np.exp(-z * z)


class _RemapWeights(NamedTuple):
    """The weights of one grid pair, see `_remap_weights`."""

    source: torch.Tensor
    destination: torch.Tensor
    pairs_per_destination: torch.Tensor
    weight: torch.Tensor
    lower_tail: torch.Tensor
    upper_tail: torch.Tensor


def _remap_weights(
    frm: np.ndarray, to: np.ndarray, *, dtype: torch.dtype
) -> _RemapWeights:
    """Weights that translate bucket masses from the `frm` grid to the `to` grid.

    Destination bucket `j` gets `weight[k] * probs[source[k]]` for each pair `k`
    with `destination[k] == j`. It also gets `lower_tail[j] * probs[0]` and
    `upper_tail[j] * probs[-1]`. The pairs are sorted by destination, and
    `pairs_per_destination[j]` is the number of pairs of bucket `j`.

    An interior source bucket is a uniform bar. Its weight for a destination
    bucket is the share of the source bucket that the two buckets overlap. The
    two outer source buckets are half-normal tails, as in
    `FullSupportBarDistribution`. A tail covers its bucket and the space beyond
    the grid. The first and last destination buckets take all the mass beyond
    `to`.

    Every weight is positive. The weights depend on the grids alone, so they
    are computed once, in float64 on the CPU.
    """
    # These small grids are CPU-only. Avoid starting a parallel Torch kernel
    # for every search, gather and tail calculation on a cache miss.
    src = np.asarray(frm, dtype=np.float64)
    dst = np.asarray(to, dtype=np.float64)
    if len(src) < 4:
        raise ValueError("`frm` needs an interior bucket between its two tails.")
    num_buckets_to = len(dst) - 1

    # Cut the axis at every border of both grids. Keep only interior source
    # buckets here, since the two outer buckets have half-normal tails.
    edges = np.unique(np.concatenate((src[1:-1], dst)))
    mids = (edges[:-1] + edges[1:]) / 2
    source = np.searchsorted(src, mids) - 1
    interior = (source >= 1) & (source < len(src) - 2)
    source = source[interior]
    destination = np.searchsorted(dst, mids[interior]) - 1
    weight = np.diff(edges)[interior] / (src[source + 1] - src[source])

    # Collapsed buckets contribute their full mass to one destination.
    point = np.flatnonzero(src[1:-2] == src[2:-1]) + 1
    if point.size:
        source = np.concatenate((source, point))
        point_destination = np.searchsorted(dst, src[point], side="right") - 1
        destination = np.concatenate((destination, point_destination))
        weight = np.concatenate((weight, np.ones(len(point))))
    np.clip(destination, 0, num_buckets_to - 1, out=destination)
    if point.size:
        order = np.argsort(destination, kind="stable")
        source, destination, weight = source[order], destination[order], weight[order]

    # Each interior border serves both its neighbors. Evaluate each tail once.
    bounds = dst.copy()
    bounds[0], bounds[-1] = -np.inf, np.inf
    lower = _halfnormal_tail_survival(np.maximum(src[1] - bounds, 0), src[1] - src[0])
    upper = _halfnormal_tail_survival(
        np.maximum(bounds - src[-2], 0), src[-1] - src[-2]
    )
    return _RemapWeights(
        torch.from_numpy(source).long(),
        torch.from_numpy(destination).long(),
        torch.from_numpy(np.bincount(destination, minlength=num_buckets_to)).long(),
        torch.from_numpy(weight).to(dtype),
        torch.from_numpy(np.maximum(np.diff(lower), 0)).to(dtype),
        torch.from_numpy(np.maximum(-np.diff(upper), 0)).to(dtype),
    )


def _grid_key(borders: torch.Tensor) -> bytes:
    # Move to the CPU first, then cast. A combined `.to(device, dtype)` casts on
    # MPS, which has no float64 and returns zeros instead of an error.
    return borders.detach().to("cpu").to(torch.float64).numpy().tobytes()


@functools.lru_cache(maxsize=32)
def _cached_remap_weights(
    frm: bytes, to: bytes, dtype: torch.dtype, device: torch.device
) -> _RemapWeights:
    weights = _remap_weights(
        np.frombuffer(frm, dtype=np.float64),
        np.frombuffer(to, dtype=np.float64),
        dtype=dtype,
    )
    return _RemapWeights(*(t.to(device) for t in weights))


def _apply_remap_weights(logits: torch.Tensor, weights: _RemapWeights) -> torch.Tensor:
    """Translate `(rows, num_buckets_frm)` logits, see `_remap_weights`."""
    probs = torch.softmax(logits, dim=-1)
    out = probs[:, :1] * weights.lower_tail + probs[:, -1:] * weights.upper_tail
    if probs.device.type == "cuda":
        # On CUDA, `index_add_` sums with atomics, so the order changes between
        # runs. A segmented sum gives the same bits every run at the same cost.
        contributions = probs.T.index_select(0, weights.source).mul_(
            weights.weight[:, None]
        )
        out += torch.segment_reduce(
            contributions, "sum", lengths=weights.pairs_per_destination, axis=0
        ).T
    else:
        out.index_add_(
            1,
            weights.destination,
            probs.index_select(1, weights.source).mul_(weights.weight),
        )
    return out


_TRANSLATE_CHUNK_BUDGET_ELEMENTS = 10_000_000


def translate_probs_across_borders(
    logits: torch.Tensor,
    *,
    frm: torch.Tensor,
    to: torch.Tensor,
    chunk_budget_elements: int = _TRANSLATE_CHUNK_BUDGET_ELEMENTS,
) -> torch.Tensor:
    """Translate the probabilities from the `frm` grid to the `to` grid.

    A destination bucket's mass is a sum of positive terms: its overlap with
    each source bucket, times that bucket's probability, plus a slice of each
    half-normal tail. Positive terms do not cancel, so no bucket is lost,
    however small it is. The tails fill the destination buckets outside `frm`,
    as `FullSupportBarDistribution.forward` reads them. The result has the
    dtype of `logits`.

    Large batches run in chunks, so the `(rows, pairs)` tensor inside
    `_apply_remap_weights` stays small. All batch dimensions are flattened
    first, so the cap holds whichever dimension is large. Chunking does not
    change the result.

    Args:
        logits: The logits of the distributions to translate. The last
            dimension indexes the buckets of `frm`. Every other dimension is a
            batch dimension. `TabPFNRegressor.predict` passes
            `(num_rows, num_buckets)`.
        frm: The borders to translate from.
        to: The borders to translate to.
        chunk_budget_elements: The largest `(rows, pairs)` tensor one chunk may
            allocate. Lower it to trade time for memory, mostly in tests.

    Returns:
        The translated probabilities.
    """
    if frm.shape == to.shape and frm.dtype == to.dtype and torch.equal(frm, to):
        # Every destination bucket is a source bucket, and reading the outer
        # ones as tails only moves mass around inside them, so the softmax is
        # already the answer. Half of the regressor's default ensemble lands
        # here, because every other member leaves its target untransformed.
        return torch.softmax(logits, dim=-1)

    weights = _cached_remap_weights(
        _grid_key(frm), _grid_key(to), logits.dtype, logits.device
    )
    batch_shape = logits.shape[:-1]
    num_buckets_to = to.shape[0] - 1

    # Flatten batch dims so chunking is independent of which dim is large.
    logits_flat = logits.reshape(-1, logits.shape[-1])
    num_rows = logits_flat.shape[0]
    chunk_size = max(1, chunk_budget_elements // max(weights.source.shape[0], 1))
    if num_rows <= chunk_size:
        out_flat = _apply_remap_weights(logits_flat, weights)
    else:
        # Preallocate output and write chunks in-place to avoid the transient
        # `torch.cat` would create (which would double peak memory).
        out_flat = torch.empty(
            num_rows,
            num_buckets_to,
            dtype=logits.dtype,
            device=logits.device,
        )
        for i in range(0, num_rows, chunk_size):
            out_flat[i : i + chunk_size] = _apply_remap_weights(
                logits_flat[i : i + chunk_size], weights
            )
    return out_flat.reshape(*batch_shape, num_buckets_to)


def transform_borders_one(
    borders: np.ndarray,
    target_transform: TransformerMixin | Pipeline,
    *,
    znorm_mean: float,
    znorm_std: float,
    repair_nan_borders_after_transform: bool,
) -> tuple[npt.NDArray[np.bool_] | None, bool, np.ndarray]:
    """Transforms the borders used for the bar distribution for regression.

    The inverse returns raw target units; map them into the shared standardized
    frame before applying sanity limits and aggregating predictions.

    Args:
        borders: The borders to transform.
        target_transform: The target transformer to use.
        znorm_mean: Mean of the training target, defining the frame the borders
            are returned in.
        znorm_std: Standard deviation of the training target.
        repair_nan_borders_after_transform:
            Whether to repair any borders that are NaN after the transformation.

    Returns:
        logit_cancel_mask:
            The mask of the logit values to ignore,
            those that mapped to NaN borders.
        descending_borders: Whether the borders are descending after transformation
        borders_t: The transformed borders themselves.
    """
    # Use float64 for the cancelling inverse/frame operations, then restore
    # the input dtype for aggregation.
    borders_t = target_transform.inverse_transform(  # type: ignore
        borders.reshape(-1, 1).astype(np.float64)
    ).squeeze()
    # Exponentiated borders reach 1e66 and more; silence the float32 overflow warnings.
    with np.errstate(over="ignore"):
        borders_t = ((borders_t - znorm_mean) / znorm_std).astype(borders.dtype)

    broken_mask: npt.NDArray[np.bool_] | None = None
    if repair_nan_borders_after_transform:
        broken_mask = ~np.isfinite(borders_t) | (borders_t > 1e3) | (borders_t < (-1e3))

    # An order-reversing transform returns descending borders. Read the order off
    # the usable borders and reverse first: the cancelling and the repair below
    # both assume ascending borders.
    usable = borders_t if broken_mask is None else borders_t[~broken_mask]
    descending_borders = len(usable) > 1 and bool((np.diff(usable) < 0).all())
    if descending_borders:
        # Copies, not views: torch rejects the negative strides of a reversed view.
        borders_t = borders_t[::-1].copy()
        broken_mask = broken_mask[::-1].copy() if broken_mask is not None else None

    logit_cancel_mask: npt.NDArray[np.bool_] | None = None
    if broken_mask is not None and broken_mask.any():
        borders_t, logit_cancel_mask = _cancel_nan_borders(
            borders=borders_t,
            broken_mask=broken_mask,
        )

    _repair_borders(borders_t, inplace=True)

    return logit_cancel_mask, descending_borders, borders_t

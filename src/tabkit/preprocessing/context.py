# Adapted from Causilo 1.5 (Apache-2.0). See models/causilo_1_5/NOTICE.
"""Deterministic row budgets for individual ensemble members."""

from __future__ import annotations

from numbers import Integral
from operator import index

import numpy as np

DEFAULT_MEMBER_ROWS = 200_000
MEMBER_SAMPLING = ("independent", "balanced_permutation")


def validate_context_limit(limit: int | None) -> int | None:
    """Accept an optional positive integer row budget."""
    if limit is None:
        return None
    if isinstance(limit, bool) or not isinstance(limit, Integral) or limit < 1:
        raise ValueError("max_context must be a positive integer or None.")
    return int(limit)


def member_context_indices(
    n_rows: int,
    num_members: int,
    *,
    max_context: int | None = DEFAULT_MEMBER_ROWS,
    seed: int | None = 0,
    labels: np.ndarray | None = None,
    strategy: str = "independent",
) -> tuple[np.ndarray, ...] | None:
    """Return one support index array per member, or None below the row limit.

    Independent draws retain input order and have no repeats within a member.
    Balanced permutations spread visits evenly across members, in draw order.
    A member crossing a permutation boundary can see the same row twice.
    Supplying integer labels repairs missing classes in either strategy.
    """
    if strategy not in MEMBER_SAMPLING:
        raise ValueError(f"Expected a sampling strategy from {MEMBER_SAMPLING}")
    if isinstance(n_rows, bool) or not isinstance(n_rows, Integral) or n_rows < 1:
        raise ValueError("n_rows must be a positive integer")
    if isinstance(num_members, bool) or not isinstance(num_members, Integral) or num_members < 1:
        raise ValueError("num_members must be a positive integer")
    limit = validate_context_limit(max_context)
    if limit is None or limit >= n_rows:
        return None

    classes = None
    if labels is not None:
        labels = np.asarray(labels)
        if labels.shape != (n_rows,) or labels.dtype.kind not in "iu":
            raise ValueError("labels must contain one encoded integer per eligible context row.")
        classes = np.unique(labels)
        if limit < len(classes):
            raise ValueError("max_context must be at least the number of observed classes.")

    # Draw for the whole ensemble before splitting it into execution groups.
    balanced = strategy == "balanced_permutation"
    if balanced:
        draws = _balanced_permutation(n_rows, num_members, limit, seed)
        if labels is None:
            return tuple(draws)

    entropy = None if seed is None else abs(index(seed))
    members = []
    for i, child in enumerate(np.random.SeedSequence(entropy).spawn(num_members)):
        rng = np.random.default_rng(child)
        if balanced:
            rows = draws[i]
        else:
            rows = rng.choice(n_rows, size=limit, replace=False).astype(np.intp, copy=False)
        if labels is not None:
            _cover_classes(rows, labels, classes, rng)
        if not balanced:
            rows.sort()
        members.append(rows)
    return tuple(members)


def _balanced_permutation(n_rows, num_members, limit, seed):
    """Match Kumo's CPU draw order without retaining all full permutations."""
    import torch

    generator = torch.Generator(device="cpu")
    if seed is None:
        generator.seed()
    else:
        generator.manual_seed(index(seed))
    flat = np.empty(num_members * limit, dtype=np.intp)
    for start in range(0, len(flat), n_rows):
        block = flat[start:start + n_rows]
        block[:] = torch.randperm(n_rows, generator=generator, device="cpu").numpy()[:len(block)]
    return flat.reshape(num_members, limit)


def _cover_classes(rows, labels, classes, rng):
    present, keep = np.unique(labels[rows], return_index=True)
    missing = np.setdiff1d(classes, present, assume_unique=True)
    if not missing.size:
        return
    # Keep one row per present class. A shuffled first match samples each
    # missing class uniformly, replacing just one redundant slot per class.
    replaceable = np.ones(len(rows), dtype=bool)
    replaceable[keep] = False
    slots = rng.choice(np.flatnonzero(replaceable), size=len(missing), replace=False)
    candidates = np.flatnonzero(np.isin(labels, missing))
    rng.shuffle(candidates)
    _, picks = np.unique(labels[candidates], return_index=True)
    rows[slots] = candidates[picks]

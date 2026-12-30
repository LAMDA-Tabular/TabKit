# Adapted from Causilo 1.5 (Apache-2.0). See models/causilo_v1_5/NOTICE.
"""Deterministic row budgets for individual ensemble members."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from numbers import Integral
from operator import index

import numpy as np

DEFAULT_MEMBER_ROWS = 200_000
MEMBER_SAMPLING = ("independent", "balanced_permutation")


@dataclass
class MemberRows:
    """One fit's row selection in the coordinates of the processed support table."""

    requested: tuple[np.ndarray, ...] | None = None
    sampled: list[np.ndarray] = field(default_factory=list)

    @classmethod
    def from_positions(cls, selections, rows, labels):
        from ..selection import _positions

        indices = tuple(_positions(group, rows) for group in selections)
        if not indices or len({len(group) for group in indices}) != 1:
            raise ValueError("member_contexts needs one equally sized support per member")
        if labels is not None:
            classes = np.unique(labels)
            if any(not np.array_equal(np.unique(labels[group]), classes) for group in indices):
                raise ValueError("Each member context must contain every fitted class")
        # Fit shared transforms only on the union. Preserve each member's exact order.
        union = np.unique(np.concatenate(indices))
        return union, cls(tuple(np.searchsorted(union, group) for group in indices))

    @contextmanager
    def activate(self):
        """Scope sampling to support construction. Never store table rows on shared weights."""
        token = _member_rows.set(self)
        try:
            yield
            if self.requested is not None and len(self.sampled) != len(self.requested):
                raise NotImplementedError("This recipe did not consume the requested member contexts")
        finally:
            _member_rows.reset(token)


_member_rows = ContextVar("member_rows", default=None)


def explicit_member_rows():
    plan = _member_rows.get()
    return plan is not None and plan.requested is not None and not plan.sampled


def record_member_rows(indices, *, pool=None):
    if indices is not None and (plan := _member_rows.get()) is not None:
        plan.sampled.extend(indices if pool is None or isinstance(pool, slice) else pool[indices])
    return indices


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
    """Use explicit member positions when supplied, otherwise sample above the row limit.

    Independent draws retain input order and have no repeats within a member.
    Balanced permutations spread visits evenly across members, in draw order.
    A member crossing a permutation boundary can see the same row twice.
    Supplying integer labels repairs missing classes in either strategy.
    """
    if isinstance(n_rows, bool) or not isinstance(n_rows, Integral) or n_rows < 1:
        raise ValueError("n_rows must be a positive integer")
    if isinstance(num_members, bool) or not isinstance(num_members, Integral) or num_members < 1:
        raise ValueError("num_members must be a positive integer")
    limit = validate_context_limit(max_context)
    if explicit_member_rows():
        plan = _member_rows.get()
        indices = plan.requested
        if len(indices) != num_members or max(g.max() for g in indices) >= n_rows:
            raise ValueError("The recipe's member or support layout differs from member_contexts")
        if limit is not None and len(indices[0]) > limit:
            raise ValueError("Member context exceeds max_context")
        return record_member_rows(indices)
    if strategy not in MEMBER_SAMPLING:
        raise ValueError(f"Expected a sampling strategy from {MEMBER_SAMPLING}")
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
            return record_member_rows(tuple(draws))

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
    return record_member_rows(tuple(members))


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

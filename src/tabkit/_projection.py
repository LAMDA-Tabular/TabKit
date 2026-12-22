"""Temporary K/V for repeated reads of one staged, immutable member group."""

from contextlib import contextmanager
from contextvars import ContextVar

import torch


class _Projections:
    def __init__(self, budget):
        self.budget = budget
        self.entries = {}
        self.used = 0

    def clear(self):
        self.entries.clear()
        self.used = 0

    def project(self, layer, rows, project):
        # Keep a strong reference to the source. Two alternating staging slots
        # can reuse both allocation addresses and tensor objects across groups.
        previous = self.entries.get(layer)
        if previous is not None:
            source, result = previous
            if source is rows or source.is_set_to(rows):
                return result
            return project(rows)
        if self.budget is None:
            from .batching import cuda_available_bytes, host_query_budget

            # Leave most of the live headroom to the forward and next prefetch.
            if rows.is_cuda:
                self.budget = cuda_available_bytes(rows.device) // 4
            else:
                self.budget = min(512 << 20, host_query_budget() // 4)
        result = project(rows)
        if self.used >= self.budget:
            return result
        # A packed projection often returns two views of one allocation.
        # Charge the backing storage, including any unused heads in a slice.
        storage = {t.untyped_storage() for t in result}
        size = sum(s.nbytes() for s in storage)
        if self.used + size <= self.budget:
            self.entries[layer] = (rows, result)
            self.used += size
        return result


_active = ContextVar("tabkit_projected_kv", default=None)


@contextmanager
def projection_window(*, budget=None):
    """Retain only support projections. Never attach request data to fitted state."""
    parent = _active.get()
    if parent is not None and parent.budget == 0:
        budget = 0
    cache = _Projections(budget)
    token = _active.set(cache)
    try:
        yield
    finally:
        _active.reset(token)
        cache.clear()


def projection_enabled():
    if torch.compiler.is_compiling() or torch.is_grad_enabled():
        return False
    cache = _active.get()
    return cache is not None and cache.budget != 0


def next_projection_group():
    """Drop all references before any transfer slot is recycled."""
    cache = _active.get()
    if cache is not None:
        cache.clear()


def project_once(layer, rows, project):
    """Project immutable support rows on demand, bypassing training and compiled graphs."""
    if not projection_enabled():
        return project(rows)
    return _active.get().project(layer, rows, project)

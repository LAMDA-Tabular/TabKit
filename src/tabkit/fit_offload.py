"""Fit-only host workspaces for cell embeddings. Fitted caches have a separate lifetime."""

from contextlib import contextmanager
from contextvars import ContextVar
from math import ceil, prod

import torch

from ._pinned_memory import try_pin
from .batching import chunk_memory_limit, workspace_budget


_active = ContextVar("fit_offload", default=(None, None))
_MAX_TILE_BYTES = 64 << 20


@contextmanager
def fit_offload(mode, device, memory_budget_bytes=None):
    """Scope the policy to one cached fit, including nested fits and error exits."""
    info = {}
    if mode is not None:
        if mode != "cpu" or device.type not in ("cuda", "cpu"):
            raise ValueError("offload='cpu' requires a CUDA or CPU model")
        info = {"offload": mode, "largest_fit_buffer_bytes": 0}
    # Encoders can refine the fit plan after feature expansion, with or without offload.
    token = _active.set((info if mode else None, memory_budget_bytes))
    try:
        yield info
    finally:
        _active.reset(token)


def offloading_fit():
    return not torch.compiler.is_compiling() and _active.get()[0] is not None


def fit_memory_budget():
    """Return the explicit workspace cap scoped to the current fit."""
    return _active.get()[1]


def record_fit_buffer(tensor):
    """Report the largest host workspace, independently of the retained cache size."""
    info, _ = _active.get()
    if info is not None and tensor.device.type == "cpu":
        info["largest_fit_buffer_bytes"] = max(info["largest_fit_buffer_bytes"], tensor.nbytes)


def host_buffer(shape, dtype, *, pin):
    """Keep working storage pageable when the shared pinned pool is full."""
    size = prod(shape) * dtype.itemsize
    # Large fits reuse small tiles. Pinning the entire table can strand a
    # multi-GiB block in the CUDA host allocator beyond the lifetime of the fit.
    if pin and (not offloading_fit() or size <= _MAX_TILE_BYTES):
        buffer = try_pin(
            size,
            lambda: torch.empty(shape, device="cpu", dtype=dtype, pin_memory=True),
        )
        if buffer is not None:
            return buffer
    return torch.empty(shape, device="cpu", dtype=dtype)


def fit_chunk_bytes(device):
    """Reserve room for projections, attention and the MLP beside a staged tile."""
    cap = fit_memory_budget()
    if device.type == "cuda":
        cap = min(chunk_memory_limit(device), workspace_budget(device, cap))
    return max(1, min(_MAX_TILE_BYTES, (cap if cap is not None else 1 << 30) // 16))


class FitBuffer:
    """Row-major [..., rows, tokens, channels] storage for alternating attention.

    A column pass needs all support rows for a subset of tokens. A row pass
    needs all tokens for a subset of rows. Writes finish before the next pass
    can read an overlapping strided host view.
    """

    def __init__(self, shape, device, dtype):
        self.device = device
        self.data = host_buffer(shape, dtype, pin=device.type == "cuda")
        record_fit_buffer(self.data)
        self.budget = fit_chunk_bytes(device)

    def step(self, axis):
        size = max(1, self.data.size(axis))
        item_bytes = max(1, self.data.nbytes // size)
        limit = max(1, self.budget // item_bytes)
        # Balance tiles to avoid a single-row tail switching the BF16 GEMM path.
        return ceil(size / ceil(size / limit))

    def rows(self, *, limit=None):
        offset = 0
        step = self.step(-3)
        for chunk in self.data.split(min(step, limit) if limit else step, dim=-3):
            yield slice(offset, offset + chunk.size(-3)), chunk
            offset += chunk.size(-3)

    def load(self, chunk):
        return chunk.to(self.device, non_blocking=True)

    def column_projections(self, block, start):
        """Fit inducing points over whole columns, joining before cache quantization."""
        projections = [
            block.projections(self.load(chunk).transpose(-2, -3))
            for chunk in self.data[..., start:, :].split(self.step(-2), dim=-2)
        ]
        if len(projections) == 1:
            return projections[0]
        return tuple(torch.cat(parts, dim=-4) for parts in zip(*projections, strict=True))

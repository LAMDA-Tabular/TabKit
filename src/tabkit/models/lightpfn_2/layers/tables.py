# Adapted from LightPFN 2.0.1 (Apache-2.0); see ../NOTICE.
"""Table views, context tensors and layout transforms for LightPFN-2."""

from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from ....batching import cuda_available_bytes
from ....nn.attention import SDPA_MAX_BATCH


def token_sum(feats, stride):
    """(B, n, m, F) per-feature tensors -> (B, n, ceil(m / stride), F): sum over the features of each token's
    block (stride*t .. stride*t + stride - 1). Used for the categorical statistics, which are zero on
    numerical and padded columns and enter the cells through linear maps."""
    if feats is None or stride == 1:
        return feats
    B, n, m, width = feats.shape
    T = -(-m // stride)
    return F.pad(feats, (0, 0, 0, T * stride - m)).view(B, n, T, stride, width).sum(3)


def token_count(d, stride):
    """Feature counts (B,) -> token counts; None stays None."""
    return d if d is None or stride == 1 else (d + stride - 1) // stride


@dataclass
class Context:
    """Everything prediction needs from the training rows."""

    stats: dict
    col_kv: list
    icl_kv: list
    dec_k: torch.Tensor
    y: torch.Tensor
    slots: torch.Tensor
    d: torch.Tensor | None
    n_classes: int
    extra: dict = field(default_factory=dict)
    col_refine_kv: list | None = None


class PermutedTable:
    """Columns perm (B, m) of a shared table base (n, m) or multi-view base (V, n, m) with view (B,), seen as the
    (B, n, m) tensor without copying base. base may live on GPU or on CPU (host-backed for ultra-wide tables that
    exceed GPU VRAM, moving only each requested row slice to `device`). Works for any B >= 1 with base's stats."""

    def __init__(self, base, perm, device=None, view=None):
        self.base, self.perm, self.view = base, perm, view
        n_rows = base.shape[1] if view is not None else base.shape[0]
        self.shape = torch.Size((perm.shape[0], n_rows, perm.shape[1]))
        self.device = base.device if device is None else torch.device(device)
        self.is_cuda = self.device.type == "cuda"
        self.dtype = base.dtype

    def __len__(self):
        return int(self.shape[0])

    def numel(self):
        return int(self.shape.numel())

    def rows(self, row_slice):
        if self.view is None:
            if self.base.device == self.device:
                return self.base[row_slice]
            idx = row_slice.cpu() if isinstance(row_slice, torch.Tensor) else row_slice
            sub = self.base[idx]
            return sub.to(self.device, non_blocking=sub.is_pinned())
        if self.base.device == self.device:
            return self.base[:, row_slice]
        idx = row_slice.cpu() if isinstance(row_slice, torch.Tensor) else row_slice
        sub = self.base[:, idx]
        return sub.to(self.device, non_blocking=sub.is_pinned())

    def rows_batch(self, row_slice):
        """Always (V, nr, m_base) on self.device (V = 1 for single-view tables)."""
        r = self.rows(row_slice)
        return r[None] if self.view is None else r

    def materialize(self):
        """Dense (B, n, m) tensor on self.device (used only by rare categorical-adapter fallback paths)."""
        r = self.rows(slice(None))
        B = self.shape[0]
        if self.view is None:
            return torch.stack([r[:, self.perm[b]] for b in range(B)], 0)
        return torch.stack([r[self.view[b], :, self.perm[b]] for b in range(B)], 0)

    def slice_rows(self, row_slice):
        return PermutedTable(self.rows(row_slice), self.perm, device=self.device, view=self.view)

    def concat_rows(self, other):
        r0 = self.rows(slice(None))
        r1 = other.rows(slice(None)).to(self.dtype)
        return PermutedTable(torch.cat([r0, r1], dim=-2), self.perm, device=self.device, view=self.view)


def _refine_chunk_rows(N_tot, m, E, device):
    """Row chunk size for RowRefinement.forward_mne: 512k cells (VRAM-clamped) avoids tiny launch-bound chunks
    at wide m (e.g. m=500 -> 1024 rows instead of 128) while staying safe on 8 GB GPUs."""
    if N_tot * m <= 65_536:
        return min(N_tot, SDPA_MAX_BATCH)
    cell_budget = 524_288
    if device.type == "cuda":
        vram_cells = int(0.20 * cuda_available_bytes(device)) // max(1, 8 * E)
        cell_budget = max(65_536, min(cell_budget, vram_cells))
    step = max(64, (cell_budget // max(1, m)) // 32 * 32)
    return min(N_tot, SDPA_MAX_BATCH, step)


def _kv_mb_to_bm(kv, m, B):
    if B == 1:
        return kv
    return [tuple(t.unflatten(0, (m, B)).transpose(0, 1).flatten(0, 1).contiguous() for t in pair) for pair in kv]


def _kv_bm_to_mb(kv, B, m):
    if B == 1:
        return kv
    return [tuple(t.unflatten(0, (B, m)).transpose(0, 1).flatten(0, 1).contiguous() for t in pair) for pair in kv]

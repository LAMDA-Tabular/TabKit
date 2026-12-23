# Adapted from LightPFN 2.0.1 (Apache-2.0); see ../NOTICE.
"""Column attention with support-only inducing points."""


import torch
from torch import nn

from ..._lightpfn_shared.layers import (
    FoldedRMSNorm,
    OrthogonalEmbedding,
    fuse_enabled,
)
from . import _triton_ops as _triton
from .blocks import Block


class ColumnStage(nn.Module):
    """ISAB over the rows of each column. Inducing points read the training cells only, so their
    states (col_kv) are all that test rows need."""

    def __init__(self, cfg):
        super().__init__()
        E = cfg.col_dim
        self.y_emb = OrthogonalEmbedding(cfg.label_slots, E)
        self.inducing = nn.ParameterList(nn.Parameter(torch.randn(cfg.n_inducing, E) * 0.02) for _ in range(cfg.col_blocks))
        self.ind_blocks = nn.ModuleList(Block(E, cfg.col_heads, cfg.ff_factor) for _ in range(cfg.col_blocks))
        self.cell_blocks = nn.ModuleList(Block(E, cfg.col_heads, cfg.ff_factor) for _ in range(cfg.col_blocks))

    def context(self, cells, y_slots, label=None):
        """label (B, n, E): the label embedding of the rows in place of y_emb(y_slots) (regression)."""
        B, n, m, E = cells.shape
        if label is None:
            label = self.y_emb(y_slots)
            if not self.training and not torch.is_grad_enabled() and cells.is_cuda and cells.dtype == torch.float16:
                label = label.to(cells.dtype)
        else:
            label = label.to(cells.dtype)
        x = (cells + label[:, :, None]).transpose(1, 2).reshape(B * m, n, E)
        if B * n * m >= _triton.triton_min_cells() and self._can_triton_context_mne(x):
            x = x.contiguous()
            x, col_kv = self.context_mne(x)
            return x.view(B, m, n, E).transpose(1, 2), col_kv
        col_kv = []
        for ind, ib, cb in zip(self.inducing, self.ind_blocks, self.cell_blocks):
            if (not self.training and not torch.is_grad_enabled() and fuse_enabled("colnorm")
                    and type(ib.norm_kv) is FoldedRMSNorm and type(cb.norm_q) is FoldedRMSNorm
                    and ib.norm_kv.eps == cb.norm_q.eps):
                nx = ib.norm_kv(x)
                h = ib(ind.expand(B * m, -1, -1), *ib.attn.keys_values(nx))
                kh, vh = cb.keys_values(h)
                x = x + cb.attn.attend(nx, kh, vh)
                x = x + cb.mlp(cb.norm_ff(x))
            else:
                h = ib(ind.expand(B * m, -1, -1), *ib.keys_values(x))
                kh, vh = cb.keys_values(h)
                x = cb(x, kh, vh)
            col_kv.append((kh, vh))
        return x.view(B, m, n, E).transpose(1, 2), col_kv

    def _can_triton_mne(self, x):
        return (not self.training and not torch.is_grad_enabled() and x.is_cuda
                and torch.is_autocast_enabled("cuda") and x.dtype in (torch.float16, torch.bfloat16)
                and x.shape[-1] in (64, 128) and bool(self.cell_blocks)
                and all(type(cb.norm_q) is FoldedRMSNorm and type(cb.norm_ff) is FoldedRMSNorm
                        and cb.mlp.fc1.weight.shape[0] in (64, 128, 256)
                        and cb.attn.q.bias is None and cb.attn.out.bias is None
                        and cb.mlp.fc1.bias is None and cb.mlp.fc2.bias is None
                        and not hasattr(cb.attn, "q_norm") and cb.attn.scaling is None
                        for cb in self.cell_blocks)
                and _triton.triton_enabled("triton_col")
                and not _triton.any_broken("col_attn_out_res_rmsnorm", "mlp_res_rmsnorm", "rmsnorm_3d"))

    def _can_triton_context_mne(self, x):
        return (self._can_triton_mne(x) and fuse_enabled("colnorm")
                and not _triton.is_broken("kvproj_split")
                and all(type(ib.norm_kv) is FoldedRMSNorm and ib.norm_kv.eps == cb.norm_q.eps
                        and ib.attn.kv.bias is None and not hasattr(ib.attn, "k_norm")
                        and ib.attn.n_heads == cb.attn.n_heads and ib.attn.head_dim in (16, 32)
                        for ib, cb in zip(self.ind_blocks, self.cell_blocks)))

    def query_mne(self, x_mne, col_kv, *, nx_mne=None, blocks=None, has_nx=False, return_nx=False):
        """Replay inducing keys and values on (columns, rows, features)."""
        return self._run_mne(x_mne, nx_mne, has_nx, return_nx, col_kv=col_kv, blocks=blocks)

    def context_mne(self, x_mne, *, nx_mne=None, has_nx=False, return_nx=False):
        """Encode context rows and retain the inducing projections for replay."""
        return self._run_mne(x_mne, nx_mne, has_nx, return_nx, retain=True)

    def context_query_mne(self, x_mne, n, *, nx_mne=None, has_nx=False, return_nx=False, col_mask=None):
        """Only the first n rows contribute to the inducing tokens."""
        return self._run_mne(x_mne, nx_mne, has_nx, return_nx, support=n, mask=col_mask)

    def _run_mne(self, x, nx, has_nx, return_nx, *, col_kv=None, blocks=None, support=None, mask=None, retain=False):
        blocks = self.cell_blocks if blocks is None else blocks
        if not blocks:
            if not has_nx:
                nx = self.cell_blocks[0].norm_q(x) if self.cell_blocks else x
            return (x, nx) if return_nx else x

        batch, rows, width = x.shape
        heads = blocks[0].attn.n_heads
        dim = width // heads
        if nx is None or nx.shape != x.shape or nx.dtype != x.dtype:
            nx = torch.empty(x.shape, device=x.device, dtype=x.dtype)
            has_nx = False
        if not has_nx:
            _triton.rmsnorm_3d(x, blocks[0].norm_q.eps, out=nx)
        if col_kv is None:
            support = rows if support is None else support
            k_buf = x.new_empty(batch, heads, support, dim)
            v_buf = torch.empty_like(k_buf)
        saved = []
        for i, block in enumerate(blocks):
            if col_kv is None:
                inducing = self.ind_blocks[i]
                _triton.kvproj_split(nx[:, :support], inducing.attn.kv, k_buf, v_buf, heads, dim)
                hidden = inducing(self.inducing[i].expand(batch, -1, -1), k_buf, v_buf, mask=mask)
                key, value = block.keys_values(hidden)
                if retain:
                    saved.append((key, value))
            else:
                key, value = col_kv[i]
            _triton.col_attn_out_res_rmsnorm(
                x, nx, key, value, block.attn.q, block.attn.out, block.norm_ff.eps,
                heads, dim, x_out=x, nx_out=nx,
            )
            has_next = i + 1 < len(blocks)
            eps = blocks[i + 1 if has_next else 0].norm_q.eps
            _triton.mlp_res_rmsnorm(
                nx, x, block.mlp.fc1, block.mlp.fc2, eps,
                do_norm=has_next or return_nx, x_out=x, nx_out=nx,
            )
        if retain:
            return (x, saved, nx) if return_nx else (x, saved)
        return (x, nx) if return_nx else x

    def query(self, cells, col_kv):
        B, n, m, E = cells.shape
        x = cells.transpose(1, 2).reshape(B * m, n, E)
        if B * n * m >= _triton.triton_min_cells() and self._can_triton_mne(x):
            x = x.contiguous()
            x = self.query_mne(x, col_kv)
            return x.view(B, m, n, E).transpose(1, 2)
        for cb, (kh, vh) in zip(self.cell_blocks, col_kv):
            x = cb(x, kh, vh)
        return x.view(B, m, n, E).transpose(1, 2)

    def _context_query_blocks(self, x, ctx_marker, col_mask=None):
        n = ctx_marker.shape[0]
        Bm = x.shape[0]
        for ind, ib, cb in zip(self.inducing, self.ind_blocks, self.cell_blocks):
            h = ib(ind.expand(Bm, -1, -1), *ib.keys_values(x[:, :n].contiguous()), mask=col_mask)
            x = cb(x, *cb.keys_values(h))
        return x

    def context_query(self, cells, n, y_slots, label=None, ind_mask=None):
        """context() of the first n rows of cells followed by query() of the others, in one pass:
        the inducing points read the first n rows only, and the cell blocks treat rows independently."""
        B, N, m, E = cells.shape
        if label is None:
            label = self.y_emb(y_slots)
            if not self.training and not torch.is_grad_enabled() and cells.is_cuda and cells.dtype == torch.float16:
                label = label.to(cells.dtype)
        else:
            label = label.to(cells.dtype)
        x = torch.cat([cells[:, :n] + label[:, :, None], cells[:, n:]], 1).transpose(1, 2).reshape(B * m, N, E)
        if not x.is_contiguous() or (getattr(self, "_compile_clean", False) and x._base is not None):
            x = x.clone(memory_format=torch.contiguous_format)
        col_mask = (None if ind_mask is None
                    else ind_mask[:, None, None, None, :].expand(B, m, 1, 1, n).reshape(B * m, 1, 1, n))
        if B * N * m >= _triton.triton_min_cells() and self._can_triton_context_mne(x):
            x = self.context_query_mne(x, n, col_mask=col_mask)
            return x.view(B, m, N, E).transpose(1, 2)
        x = self._context_query_blocks(x, torch.empty(n, device=cells.device, dtype=torch.bool), col_mask=col_mask)
        return x.view(B, m, N, E).transpose(1, 2)

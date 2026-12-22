# Adapted from LightPFN 2.0.1 (Apache-2.0); see ../NOTICE.
"""Encode queries using cached columns or a joint support and query pass."""

from typing import TYPE_CHECKING

import torch

from ....nn.attention import SDPA_MAX_BATCH
from ..._lightpfn_shared.layers import (
    FoldedRMSNorm,
    fuse_enabled,
    normalize_cells,
)
from . import _triton_ops as _triton
from .catstats import combined_stats, query_stats
from .tables import PermutedTable, _kv_bm_to_mb, _refine_chunk_rows, token_count, token_sum

if TYPE_CHECKING:
    from .network import LightPFN


def _test_rows_mne(model: "LightPFN", ctx, X_test, catg, stride):
    """Zero-transpose (m, B, M, E) Triton query pipeline for CUDA fp16/bf16 inference, or None."""
    B, M, m = X_test.shape
    E = model.cfg.col_dim
    if not (not model.training and not torch.is_grad_enabled() and X_test.is_cuda
            and torch.is_autocast_enabled("cuda") and fuse_enabled("halfcell")
            and ctx.d is None and stride == 1 and m >= 2 and B * M * m >= _triton.triton_min_cells()):
        return None
    dt_amp = torch.get_autocast_dtype("cuda")
    if dt_amp not in (torch.float16, torch.bfloat16):
        return None
    probe = torch.empty(1, 1, E, device=X_test.device, dtype=dt_amp)
    if not (model.col._can_triton_mne(probe)
            and (not model.cfg.row_refine or (model.refine._can_triton_mne(probe)
                                             and model.col_refine._can_triton_mne(probe)))
            and model.row.mode == "summary"
            and _triton.can_fuse_cell_embed(model.cells, dt_amp, None, catg, stride, allow_cat=True)):
        return None
    lazy = isinstance(X_test, PermutedTable)
    if lazy:
        z_u, r_u, nan_u = normalize_cells(X_test.rows_batch(slice(None)), ctx.stats)
        perm, view = X_test.perm, X_test.view
    else:
        z_u, r_u, nan_u = model.cells.normalize(X_test, ctx.stats)
        perm, view = None, None
    buf = torch.empty((m, B, M, E), device=X_test.device, dtype=dt_amp)
    nx_buf = torch.empty((m * B, M, E), device=X_test.device, dtype=dt_amp)
    cat_m = None if catg is None else catg[:, 0, :, 0].expand(B, m)
    do_rms0 = catg is None
    eps_col0 = model.col.cell_blocks[0].norm_q.eps
    _triton.fused_cell_embed_zrn(
        z_u, r_u, nan_u, model.cells, dt_amp, cat_mask=cat_m, layout="mbne",
        out_buf=buf.view(m * B, M, E), nx_buf=nx_buf if do_rms0 else None,
        eps_rms=eps_col0, do_rms=do_rms0, perm=perm, view=view,
    )
    del z_u, r_u, nan_u
    if catg is not None:
        X_cat = X_test.materialize() if lazy else X_test
        feats = token_sum(query_stats(ctx.extra["cat_table"], X_cat), stride)
        emb = model.cat_stats(feats, ctx.extra["cat_labels"]).to(dt_amp)  # (B, M, m, E)
        buf.add_(emb.permute(2, 0, 1, 3))
    col_kv_mb = _kv_bm_to_mb(ctx.col_kv, B, m)
    reuse_nx_col1 = (not model.cfg.row_refine and type(model.row.blocks[0].norm_kv) is FoldedRMSNorm
                     and model.row.blocks[0].norm_kv.eps == eps_col0)
    model.col.query_mne(buf.view(m * B, M, E), col_kv_mb, nx_mne=nx_buf, has_nx=do_rms0,
                       return_nx=reuse_nx_col1)
    nx_for_row = nx_buf.view(m, B, M, E) if reuse_nx_col1 else None
    N_tot = B * M
    if model.cfg.row_refine:
        rows_ref = _refine_chunk_rows(N_tot, m, E, X_test.device)
        nx_ref = torch.empty((m, rows_ref, E), device=X_test.device, dtype=dt_amp)
        buf_2d = buf.view(m, N_tot, E)
        for i in range(0, N_tot, rows_ref):
            i1 = min(N_tot, i + rows_ref)
            nr = i1 - i
            nxm = nx_ref if nr == rows_ref else torch.empty((m, nr, E), device=X_test.device, dtype=dt_amp)
            model.refine.forward_mne(buf_2d[:, i:i1], None, nx_mne=nxm, has_nx=False)
        del nx_ref
        cr_kv_mb = _kv_bm_to_mb(ctx.col_refine_kv, B, m)
        reuse_nx = (type(model.row.blocks[0].norm_kv) is FoldedRMSNorm
                    and model.row.blocks[0].norm_kv.eps == model.col_refine.cell_blocks[0].norm_q.eps)
        model.col_refine.query_mne(buf.view(m * B, M, E), cr_kv_mb, nx_mne=nx_buf, has_nx=False,
                                  return_nx=reuse_nx)
        nx_for_row = nx_buf.view(m, B, M, E) if reuse_nx else None
    buf_2d = buf.view(m, N_tot, E)
    nx_2d = None if nx_for_row is None else nx_for_row.view(m, N_tot, E)
    if N_tot <= SDPA_MAX_BATCH:
        out = model.row.forward_mne(buf_2d, None, cn=nx_2d)
    else:
        out = torch.cat([
            model.row.forward_mne(buf_2d[:, i : i + SDPA_MAX_BATCH], None,
                                 cn=None if nx_2d is None else nx_2d[:, i : i + SDPA_MAX_BATCH])
            for i in range(0, N_tot, SDPA_MAX_BATCH)
        ], 1)
    del buf, nx_buf, nx_for_row
    return out.view(B, M, -1)


def _test_rows(model: "LightPFN", ctx, X_test):
    catg, stride = ctx.extra.get("catg"), ctx.extra.get("stride", 1)
    rows = _test_rows_mne(model, ctx, X_test, catg, stride)
    if rows is not None:
        return rows
    cells = model.cells(X_test, ctx.stats, ctx.d, catg=catg, stride=stride)
    if catg is not None:
        X_cat = X_test.materialize() if isinstance(X_test, PermutedTable) else X_test
        feats = token_sum(query_stats(ctx.extra["cat_table"], X_cat), stride)
        cells = cells + model.cat_stats(feats, ctx.extra["cat_labels"]).to(cells.dtype)
    col = model.col.query(cells, ctx.col_kv)
    dt = token_count(ctx.d, stride)
    if model.cfg.row_refine:
        col = model.refine(col, dt, ctx.extra.get("has_padding"))
        col = model.col_refine.query(col, ctx.col_refine_kv)
    return model.row(col, dt, ctx.extra.get("has_padding"))


def encode_query_rows(model: "LightPFN", ctx, X_test, chunk_cells=None):
    """Row representations (B, M, D) of query rows."""
    if chunk_cells is None:
        return _test_rows(model, ctx, X_test)
    step = max(1, chunk_cells // (X_test.shape[0] * X_test.shape[2]))
    if step >= X_test.shape[1]:
        return _test_rows(model, ctx, X_test)
    if isinstance(X_test, PermutedTable):
        return torch.cat([
            _test_rows(model, ctx, X_test.slice_rows(slice(i, i + step)))
            for i in range(0, X_test.shape[1], step)
        ], 1)
    return torch.cat([_test_rows(model, ctx, X_test[:, i : i + step])
                      for i in range(0, X_test.shape[1], step)], 1)


def try_joint_rows(model: "LightPFN", X, stats, n, y_slots, labels, cat_dev, cat_mc, catg,
                   slots, n_classes, y_train, z, cat_perm, stride, n_train_per_task=None):
    """Zero-transpose (m, B, N, E) one-pass cell->col->refine->col_refine->row pipeline for inference,
    or None when ineligible (small tables, CPU, non-Triton shapes)."""
    B, N, m = X.shape
    E = model.cfg.col_dim
    if not (X.is_cuda and torch.is_autocast_enabled("cuda") and fuse_enabled("halfcell")
            and stride == 1 and m >= 2 and B * N * m >= _triton.triton_min_cells()):
        return None
    dt_amp = torch.get_autocast_dtype("cuda")
    if dt_amp not in (torch.float16, torch.bfloat16):
        return None
    probe = torch.empty(1, 1, E, device=X.device, dtype=dt_amp)
    if not (model.col._can_triton_context_mne(probe)
            and (not model.cfg.row_refine or (model.refine._can_triton_mne(probe)
                                             and model.col_refine._can_triton_context_mne(probe)))
            and model.row.mode == "summary"
            and _triton.can_fuse_cell_embed(model.cells, dt_amp, None, catg, stride, allow_cat=True)):
        return None
    lazy = isinstance(X, PermutedTable)
    buf = torch.empty((m, B, N, E), device=X.device, dtype=dt_amp)
    nx_buf = torch.empty((m * B, N, E), device=X.device, dtype=dt_amp)
    if lazy:
        z_u, r_u, nan_u = normalize_cells(X.rows_batch(slice(None)), stats)
        perm, view = X.perm, X.view
    else:
        z_u, r_u, nan_u = model.cells.normalize(X, stats)
        perm, view = None, None
    lbl0 = (model.col.y_emb(y_slots) if labels[0] is None else labels[0]).to(dt_amp)
    lbl0_pad = torch.zeros((B, N, E), device=X.device, dtype=dt_amp)
    lbl0_pad[:, :n] = lbl0
    del lbl0
    cat_m = None if catg is None else catg[:, 0, :, 0].expand(B, m)
    do_rms0 = catg is None
    eps_col0 = model.col.cell_blocks[0].norm_q.eps
    _triton.fused_cell_embed_zrn(
        z_u, r_u, nan_u, model.cells, dt_amp, cat_mask=cat_m, lbl=lbl0_pad,
        layout="mbne", out_buf=buf.view(m * B, N, E),
        nx_buf=nx_buf if do_rms0 else None, eps_rms=eps_col0, do_rms=do_rms0, perm=perm, view=view,
    )
    del z_u, r_u, nan_u, lbl0_pad
    if catg is not None:
        X_cat = X.materialize() if lazy else X
        gen = torch.Generator().manual_seed(0)
        if z is not None:
            feats, cols, valid = combined_stats(X_cat, z[..., None], cat_dev, 1, n, model.cfg.cat_smooth,
                                                cat_perm, gen, mc=cat_mc, n_train_per_task=n_train_per_task)
            c_labels = model.reg.col_label.weight.T[None].expand(B, -1, -1)
        else:
            feats, cols, valid = combined_stats(X_cat, y_train, cat_dev, n_classes, n, model.cfg.cat_smooth,
                                                cat_perm, gen, mc=cat_mc, n_train_per_task=n_train_per_task)
            c_labels = model.col.y_emb.weight[slots[:, :n_classes]]
        if feats is not None:
            emb = model.cat_stats(feats, c_labels).to(dt_amp) * valid[:, None, :, None]
            for b in range(B):
                buf[:, b].index_add_(0, cols[b], emb[b].transpose(0, 1))
    col_mask = (None if n_train_per_task is None
                else (torch.arange(n, device=X.device)[None] < n_train_per_task.to(X.device)[:, None])[
                    None, :, None, None, :].expand(m, B, 1, 1, n).reshape(m * B, 1, 1, n))
    reuse_nx_col1 = (not model.cfg.row_refine and type(model.row.blocks[0].norm_kv) is FoldedRMSNorm
                     and model.row.blocks[0].norm_kv.eps == eps_col0)
    model.col.context_query_mne(buf.view(m * B, N, E), n, nx_mne=nx_buf, has_nx=do_rms0,
                               return_nx=reuse_nx_col1, col_mask=col_mask)
    nx_for_row = nx_buf.view(m, B, N, E) if reuse_nx_col1 else None
    N_tot = B * N
    if model.cfg.row_refine:
        rows_ref = _refine_chunk_rows(N_tot, m, E, X.device)
        nx_ref = torch.empty((m, rows_ref, E), device=X.device, dtype=dt_amp)
        lbl1 = (model.col_refine.y_emb(y_slots) if labels[1] is None else labels[1]).to(dt_amp)
        lbl1_pad = torch.zeros((B, N, E), device=X.device, dtype=dt_amp)
        lbl1_pad[:, :n] = lbl1
        lbl1_flat = lbl1_pad.view(N_tot, E)
        buf_2d = buf.view(m, N_tot, E)
        for i in range(0, N_tot, rows_ref):
            i1 = min(N_tot, i + rows_ref)
            nr = i1 - i
            xm = buf_2d[:, i:i1]
            nxm = nx_ref if nr == rows_ref else torch.empty((m, nr, E), device=X.device, dtype=dt_amp)
            model.refine.forward_mne(xm, None, nx_mne=nxm, has_nx=False)
            _triton.add_rowvec_rmsnorm(xm, lbl1_flat[i:i1], None, do_rms=False, x_out=xm)
        del nx_ref, lbl1, lbl1_pad, lbl1_flat
        reuse_nx = (type(model.row.blocks[0].norm_kv) is FoldedRMSNorm
                    and model.row.blocks[0].norm_kv.eps == model.col_refine.cell_blocks[0].norm_q.eps)
        model.col_refine.context_query_mne(buf.view(m * B, N, E), n, nx_mne=nx_buf, has_nx=False,
                                          return_nx=reuse_nx, col_mask=col_mask)
        nx_for_row = nx_buf.view(m, B, N, E) if reuse_nx else None
    buf_2d = buf.view(m, N_tot, E)
    nx_2d = None if nx_for_row is None else nx_for_row.view(m, N_tot, E)
    if N_tot <= SDPA_MAX_BATCH:
        rows = model.row.forward_mne(buf_2d, None, cn=nx_2d)
    else:
        rows = torch.cat([
            model.row.forward_mne(buf_2d[:, i : i + SDPA_MAX_BATCH], None,
                                 cn=None if nx_2d is None else nx_2d[:, i : i + SDPA_MAX_BATCH])
            for i in range(0, N_tot, SDPA_MAX_BATCH)
        ], 1)
    del buf, nx_buf, nx_for_row
    return rows.view(B, N, -1)

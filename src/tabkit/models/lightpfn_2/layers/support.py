# Adapted from LightPFN 2.0.1 (Apache-2.0); see ../NOTICE.
"""Build support rows and column caches within the available cell buffer."""

import gc
import os
from typing import TYPE_CHECKING

import torch

from ....batching import cuda_available_bytes
from ....nn.attention import SDPA_MAX_BATCH
from ..._lightpfn_shared.layers import (
    FoldedRMSNorm,
    fuse_enabled,
    normalize_cells,
)
from . import _triton_ops as _triton
from . import blocks as _layers
from .blocks import flash_sdpa_lse
from .tables import PermutedTable, _kv_mb_to_bm, _refine_chunk_rows, token_count

if TYPE_CHECKING:
    from .network import LightPFN


_BUF_MIN_RETRY_BYTES = 32 << 20  # smaller cell buffers rarely OOM alone; keep low for 8 GB GPUs


def _is_cuda_oom(exc):
    oom = getattr(torch, "OutOfMemoryError", None) or getattr(torch.cuda, "OutOfMemoryError", None)
    return (oom is not None and isinstance(exc, oom)) or "out of memory" in str(exc).lower()


def _stream_buf_limit(device):
    env = os.environ.get("LIGHTPFN_STREAM_BUF_BYTES")
    if env is not None:
        return int(env)
    if device.type != "cuda" or not fuse_enabled("stream"):
        return 1 << 60
    if not fuse_enabled("bufretry"):
        free = cuda_available_bytes(device)
        total = torch.cuda.get_device_properties(device).total_memory
        return int(free * (0.45 if total >= (48 << 30) else 0.35))
    # The one-buffer path is tried whenever the buffer fits within frac (default 80%) of spare VRAM,
    # without an artificial 40 GiB ceiling on 80-192 GB GPUs; any OOM inside falls back to streaming.
    frac = float(os.environ.get("LIGHTPFN_STREAM_BUF_FRAC", "0.8"))
    return int(cuda_available_bytes(device) * frac)


def encode_support_rows(
    model: "LightPFN", X, stats, y_slots, d, has_padding, chunk_cells, ci=None, labels=(None, None),
    stride=1, sink=None,
):
    """Run column and row stages with a full cell buffer or a streaming fallback.

    A sink consumes encoded row chunks in order. Once a chunk has been sent,
    restarting the encoder would duplicate rows.
    """
    B, n, m_raw = X.shape
    m = -(-m_raw // stride)
    E = model.cfg.col_dim
    elem_bytes = 2 if (X.is_cuda and torch.is_autocast_enabled("cuda") and fuse_enabled("halfcell")) else 4
    buf_bytes = B * n * m * E * elem_bytes
    stream_work = min(chunk_cells, 524_288) if (X.is_cuda and B * n * m > 2_000_000) else chunk_cells
    if buf_bytes > _stream_buf_limit(X.device):
        return _train_rows_streaming(model, X, stats, y_slots, d, has_padding, stream_work, ci, labels, stride, sink)

    can_retry = (
        X.is_cuda and fuse_enabled("stream") and fuse_enabled("bufretry")
        and os.environ.get("LIGHTPFN_STREAM_BUF_BYTES") is None and buf_bytes >= _BUF_MIN_RETRY_BYTES
    )
    if not can_retry:
        return _train_rows_buffered(
            model, X, stats, y_slots, d, has_padding, chunk_cells, ci, labels, stride, sink, buf_bytes
        )

    emitted = False

    def emit(rows):
        nonlocal emitted
        emitted = True
        sink(rows)

    # The buffered path discards consumed features. Keep the originals for retries.
    try:
        return _train_rows_buffered(
            model, X, stats, y_slots, d, has_padding, chunk_cells, None if ci is None else dict(ci),
            labels, stride, None if sink is None else emit, buf_bytes,
        )
    except RuntimeError as exc:
        if emitted or not _is_cuda_oom(exc):
            raise
    # Outside the except block: the traceback no longer holds the tensors of the failed attempt.
    gc.collect()
    torch.cuda.empty_cache()
    model.stream_fallbacks = getattr(model, "stream_fallbacks", 0) + 1
    return _train_rows_streaming(model, X, stats, y_slots, d, has_padding, stream_work, ci, labels, stride, sink)


def _train_rows_buffered(model: "LightPFN", X, stats, y_slots, d, has_padding, chunk_cells, ci, labels, stride, sink,
                         buf_bytes):
    """Keep the complete (batch, rows, tokens, channels) cell buffer in memory."""
    B, n, m_raw = X.shape
    m = -(-m_raw // stride)
    E = model.cfg.col_dim
    if X.is_cuda and B * n * m >= 1_000_000 and chunk_cells >= (1 << 20):
        # Scale chunk size with spare VRAM (respecting allocator reserve & process cap) for high GPU
        # occupancy on large tables without risking OOM; predictions are invariant to chunk size.
        avail = max(0, cuda_available_bytes(X.device) - buf_bytes)
        work_cells = max(524_288, min(8 << 20, avail // max(1, 48 * E)))
        col_work_cells = max(work_cells, min(16 << 20, avail // max(1, 28 * E)))
    else:
        work_cells = min(chunk_cells, 524_288) if (X.is_cuda and B * n * m > 2_000_000) else chunk_cells
        col_work_cells = work_cells

    dt = token_count(d, stride)
    cols = max(1, col_work_cells // (B * n))
    if cols < m:
        n_col_chunks = (m + cols - 1) // cols
        cols = (m + n_col_chunks - 1) // n_col_chunks
    rows = min(max(1, work_cells // (B * m)), max(1, SDPA_MAX_BATCH // B))
    catg = None if ci is None else ci["catg"]

    # Zero-transpose (m, B, n, E) unified Triton pipeline for CUDA inference (any B >= 1, any cols <= m):
    # - Column stages see buf[j:j1].view(c_len * B, n, E) zero-copy contiguous.
    # - RowRefinement & RowStage see buf.view(m, B * n, E) zero-copy contiguous (zero per-B Python loops).
    amp_cuda = X.is_cuda and torch.is_autocast_enabled("cuda") and fuse_enabled("halfcell")
    dt_amp = torch.get_autocast_dtype("cuda") if amp_cuda else torch.float32
    probe = torch.empty(1, 1, E, device=X.device, dtype=dt_amp) if amp_cuda else None
    use_buf_mne = (
        amp_cuda and dt_amp in (torch.float16, torch.bfloat16)
        and d is None and stride == 1 and m >= 2 and B * n * m >= _triton.triton_min_cells()
        and model.col._can_triton_context_mne(probe)
        and (not model.cfg.row_refine or (model.refine._can_triton_mne(probe)
                                         and model.col_refine._can_triton_context_mne(probe)))
        and model.row.mode == "summary"
        and (ci is None or bool(ci.get("compact")))
    )
    if use_buf_mne:
        can_rtrain = ("r_train" in stats and ci is None
                      and (isinstance(X, PermutedTable) or (B == 1 and "perm" not in stats))
                      and _triton.can_fuse_cell_embed(model.cells, dt_amp, d, catg, stride))
        can_zrn = _triton.can_fuse_cell_embed(model.cells, dt_amp, d, catg, stride, allow_cat=True)
        buf = torch.empty((m, B, n, E), device=X.device, dtype=dt_amp)
        nx_col = torch.empty((min(m, cols) * B, n, E), device=X.device, dtype=dt_amp)
        lbl0 = (model.col.y_emb(y_slots) if labels[0] is None else labels[0]).to(dt_amp)
        eps_col0 = model.col.cell_blocks[0].norm_q.eps
        reuse_row_nx_col1 = (
            not model.cfg.row_refine and cols >= m
            and type(model.row.blocks[0].norm_kv) is FoldedRMSNorm
            and model.row.blocks[0].norm_kv.eps == eps_col0
        )
        # When chunking across columns with a shared PermutedTable and no r_train, normalize base once (V=1..2).
        pre_zrn = None
        if not can_rtrain and can_zrn and isinstance(X, PermutedTable) and cols < m:
            z1, r1, nan1 = normalize_cells(X.rows_batch(slice(None)), stats)
            pre_zrn = (z1, r1, nan1, X.perm, X.view)
        col_parts = []
        for j in range(0, m, cols):
            j1 = min(m, j + cols)
            c_len = j1 - j
            out_sl = buf[j:j1].view(c_len * B, n, E)
            nx_c = nx_col[: c_len * B]
            active_cat = None
            in_slice = None
            if ci is not None:
                in_slice = ci["valid_cpu"] & (ci["tok_cpu"] >= j) & (ci["tok_cpu"] < j1)
                act = in_slice.any(0).nonzero(as_tuple=False).flatten()
                if act.numel() > 0:
                    active_cat = act
            if can_rtrain:
                _embed_train_mne(model, X, stats, y_slots, labels[0], slice(None), j, j1, dt_amp,
                                      out_buf=out_sl, nx_buf=nx_c, do_rms=True, eps_rms=eps_col0, layout="mbne")
                has_nx = True
            elif can_zrn:
                do_rms = active_cat is None
                model.cells.embed_slice_triton(
                    X, stats, slice(None), j, j1, catg, dt_amp,
                    layout="mbne", lbl=lbl0, out_buf=out_sl,
                    nx_buf=nx_c if do_rms else None, eps_rms=eps_col0, do_rms=do_rms,
                    pre_zrn=pre_zrn,
                )
                if active_cat is not None:
                    k_idx = active_cat.to(X.device)
                    emb = model.cat_stats(ci["feats"][:, :, k_idx], ci["labels"]).to(dt_amp)
                    if not bool(in_slice[:, active_cat].all()):
                        emb = emb * in_slice[:, active_cat].to(X.device)[:, None, :, None]
                    local_tok = (ci["tok"][:, k_idx] - j).clamp(0, c_len - 1)
                    for b in range(B):
                        buf[j:j1, b].index_add_(0, local_tok[b], emb[b].transpose(0, 1))
                has_nx = do_rms
            else:
                c = model.cells.embed_slice(X, stats, d, slice(None), j, j1, catg=catg, stride=stride)
                c = model._add_cat_stats(c, ci, slice(None), j, j1)
                out_sl.copy_((c + lbl0[:, :, None]).permute(2, 0, 1, 3).reshape(c_len * B, n, E))
                has_nx = False
            _, kv, *_ = model.col.context_mne(out_sl, nx_mne=nx_c, has_nx=has_nx,
                                             return_nx=reuse_row_nx_col1)
            col_parts.append(kv)
        pre_zrn = None
        if len(col_parts) == 1:
            col_kv_mb = col_parts[0]
        else:
            col_kv_mb = [tuple(torch.cat([p[i][t] for p in col_parts], 0) for t in (0, 1))
                         for i in range(len(col_parts[0]))]
        col_kv = _kv_mb_to_bm(col_kv_mb, m, B)
        del col_parts, col_kv_mb, lbl0
        if ci is not None:
            ci.pop("feats", None)
        col_refine_kv = None
        nx_for_row = nx_col.view(m, B, n, E) if reuse_row_nx_col1 else None
        if not reuse_row_nx_col1:
            del nx_col
        N_tot = B * n
        if model.cfg.row_refine:
            rows_ref = _refine_chunk_rows(N_tot, m, E, X.device)
            nx_ref = torch.empty((m, rows_ref, E), device=X.device, dtype=dt_amp)
            lbl1 = (model.col_refine.y_emb(y_slots) if labels[1] is None else labels[1]).to(dt_amp)
            lbl1_flat = lbl1.reshape(N_tot, E)
            buf_2d = buf.view(m, N_tot, E)
            for i in range(0, N_tot, rows_ref):
                i1 = min(N_tot, i + rows_ref)
                nr = i1 - i
                xm = buf_2d[:, i:i1]
                nxm = nx_ref if nr == rows_ref else torch.empty((m, nr, E), device=X.device, dtype=dt_amp)
                model.refine.forward_mne(xm, None, nx_mne=nxm, has_nx=False)
                _triton.add_rowvec_rmsnorm(xm, lbl1_flat[i:i1], None, do_rms=False, x_out=xm)
            del nx_ref, lbl1, lbl1_flat
            eps_cr0 = model.col_refine.cell_blocks[0].norm_q.eps
            reuse_row_nx = (
                cols >= m and type(model.row.blocks[0].norm_kv) is FoldedRMSNorm
                and model.row.blocks[0].norm_kv.eps == eps_cr0
            )
            nx_cr = torch.empty((min(m, cols) * B, n, E), device=X.device, dtype=dt_amp)
            cr_parts = []
            for j in range(0, m, cols):
                j1 = min(m, j + cols)
                c_len = j1 - j
                out_sl = buf[j:j1].view(c_len * B, n, E)
                _, kv, *_ = model.col_refine.context_mne(out_sl, nx_mne=nx_cr[: c_len * B],
                                                        has_nx=False, return_nx=reuse_row_nx)
                cr_parts.append(kv)
            if len(cr_parts) == 1:
                cr_kv_mb = cr_parts[0]
            else:
                cr_kv_mb = [tuple(torch.cat([p[i][t] for p in cr_parts], 0) for t in (0, 1))
                            for i in range(len(cr_parts[0]))]
            col_refine_kv = _kv_mb_to_bm(cr_kv_mb, m, B)
            del cr_parts, cr_kv_mb
            if reuse_row_nx:
                nx_for_row = nx_cr.view(m, B, n, E)
            else:
                del nx_cr
        if sink is None:
            rows_r = min(N_tot, min(SDPA_MAX_BATCH, max(256, rows * B)))
            buf_2d = buf.view(m, N_tot, E)
            nx_2d = None if nx_for_row is None else nx_for_row.view(m, N_tot, E)
            row_parts = []
            for i in range(0, N_tot, rows_r):
                i1 = min(N_tot, i + rows_r)
                cn_sl = None if nx_2d is None else nx_2d[:, i:i1]
                row_parts.append(model.row.forward_mne(buf_2d[:, i:i1], None, cn=cn_sl))
            del buf, nx_for_row
            out_flat = row_parts[0] if len(row_parts) == 1 else torch.cat(row_parts, 1)
            return out_flat.view(B, n, -1), col_kv, col_refine_kv
        rows_r = min(n, max(256, rows))
        for i in range(0, n, rows_r):
            i1 = min(n, i + rows_r)
            nr = i1 - i
            if B == 1:
                cn_sl = None if nx_for_row is None else nx_for_row[:, 0, i:i1]
                r_part = model.row.forward_mne(buf[:, 0, i:i1], None, cn=cn_sl)
            else:
                sub = buf[:, :, i:i1].reshape(m, B * nr, E)
                cn_sl = None if nx_for_row is None else nx_for_row[:, :, i:i1].reshape(m, B * nr, E)
                r_part = model.row.forward_mne(sub, None, cn=cn_sl).view(B, nr, -1)
            sink(r_part)
        del buf, nx_for_row
        return None, col_kv, col_refine_kv

    # For small tables without Triton embed fusion, pre-grouping once avoids repeated gather setup;
    # when Triton fused cell embed is active, slice on demand so fused_cell_embed_zrn runs directly.
    can_tri_emb = (amp_cuda and _triton.can_fuse_cell_embed(model.cells, dt_amp, d, catg, stride, allow_cat=True))
    grouped = (model.cells.grouped(X, stats, d, stride=stride)
               if (not can_tri_emb and B * n * m <= 2_000_000 and not isinstance(X, PermutedTable)) else None)
    buf = None  # (B, n, m, E), allocated with the dtype of the first column-stage output

    def column_stage(stage, cells_of, label):
        nonlocal buf
        parts = []
        for j in range(0, m, cols):
            out, kv = stage.context(cells_of(j, min(m, j + cols)), y_slots, label)
            if buf is None:
                buf = out.new_empty(B, n, m, out.shape[-1])
            buf[:, :, j : j + cols] = out
            parts.append(kv)
        return [tuple(torch.cat([p[i][t].unflatten(0, (B, -1)) for p in parts], 1).flatten(0, 1) for t in (0, 1))
                for i in range(len(parts[0]))]

    def cells_of(a, b):
        if grouped is not None:
            c = model.cells.embed(*(t[:, :, a:b] for t in grouped), catg=None if catg is None else catg[:, :, a:b])
        else:
            c = model.cells.embed_slice(X, stats, d, slice(None), a, b, catg=catg, stride=stride)
        return model._add_cat_stats(c, ci, slice(None), a, b)

    col_kv = column_stage(model.col, cells_of, labels[0])
    grouped = None
    if ci is not None:
        ci.pop("feats", None)  # free compact category features before refine/col_refine
    col_refine_kv = None
    if model.cfg.row_refine:
        for i in range(0, n, rows):
            buf[:, i : i + rows] = model.refine(buf[:, i : i + rows], dt, has_padding)
        col_refine_kv = column_stage(model.col_refine, lambda a, b: buf[:, :, a:b], labels[1])
    if sink is not None:
        for i in range(0, n, rows):
            sink(model.row(buf[:, i : i + rows], dt, has_padding))
        return None, col_kv, col_refine_kv
    out = torch.cat([model.row(buf[:, i : i + rows], dt, has_padding) for i in range(0, n, rows)], 1)
    return out, col_kv, col_refine_kv


def _embed_train_mne(model: "LightPFN", X, stats, y_slots, label, sl, col_start, col_end, dt,
                     out_buf=None, nx_buf=None, do_rms=False, eps_rms=None, layout="bmne"):
    """Fused Triton CellEmbedder directly into (B*T_sub, nr, E) or (T_sub*B, nr, E) with uint16 r_train."""
    r_train = stats["r_train"]
    if isinstance(X, PermutedTable):
        x_sub = X.rows(sl)
        perm = X.perm
        view = X.view
        B = X.shape[0]
    else:
        x_sub = X[0, sl]
        perm = None
        view = None
        B = 1
    if x_sub.stride(-1) != 1:
        x_sub = x_sub.contiguous()
    if view is not None:
        if r_train.device == X.device:
            r_sub = r_train[:, sl]
        else:
            idx = sl.cpu() if isinstance(sl, torch.Tensor) else sl
            r_sub = r_train[:, idx].to(X.device, non_blocking=r_train.is_pinned())
        mean_t, std_t = stats["mean"], stats["std"]
    else:
        if r_train.device == X.device:
            r_sub = r_train[sl]
        else:
            idx = sl.cpu() if isinstance(sl, torch.Tensor) else sl
            r_sub = r_train[idx].to(X.device, non_blocking=r_train.is_pinned())
        mean_t, std_t = stats["mean"][0], stats["std"][0]
    if r_sub.stride(-1) != 1:
        r_sub = r_sub.contiguous()
    if B == 1:
        lbl = (model.col.y_emb(y_slots[0, sl]) if label is None else label[0, sl]).to(dt)
        p_arg = None if perm is None else perm[0]
    else:
        lbl = (model.col.y_emb(y_slots[:, sl]) if label is None else label[:, sl]).to(dt)
        p_arg = perm
    return _triton.fused_cell_embed_mne(
        x_sub, r_sub, mean_t, std_t, p_arg, model.cells, dt,
        lbl=lbl, col_start=col_start, col_end=col_end,
        out_buf=out_buf, nx_buf=nx_buf, eps_rms=eps_rms, do_rms=do_rms, layout=layout, view=view,
    )


def _train_rows_streaming(model: "LightPFN", X, stats, y_slots, d, has_padding, chunk_cells, ci=None, labels=(None, None),
                          stride=1, sink=None):
    """Exact memory-bounded encoder: never allocates the (B, n, m, E) cell buffer.
    Column stage 1 runs column-by-column (or small column batches with streaming FlashAttention-LSE) to produce
    col_kv; row refinement and column stage 2 stream in L2-friendly row chunks with exact FP32 online softmax."""
    B, n, m_raw = X.shape
    m = -(-m_raw // stride)
    E = model.cfg.col_dim
    dt = token_count(d, stride)
    cols = max(1, chunk_cells // (B * n))
    rows = min(max(1, chunk_cells // (B * m)), max(1, SDPA_MAX_BATCH // B))
    catg = None if ci is None else ci["catg"]
    # Optional (LIGHTPFN_INDUCING_ROWS=R, off by default, changes the predictions): the inducing points of both
    # column stages read R random context rows instead of all n; only pass 3 visits every row.
    sel = _inducing_rows(n, X.device) if ci is None else None
    n_ind = n if sel is None else sel.shape[0]

    amp_cuda = X.is_cuda and torch.is_autocast_enabled("cuda") and fuse_enabled("halfcell")
    dt_amp = torch.get_autocast_dtype("cuda") if amp_cuda else torch.float32
    can_colchunk = fuse_enabled("colchunk") and not any(hasattr(ib.attn, "k_norm") for ib in model.col.ind_blocks)
    if (can_colchunk and amp_cuda and torch.version.hip is None
            and dt_amp in (torch.float16, torch.bfloat16) and fuse_enabled("streamattn")):
        # Streaming FlashAttention-LSE removes the O(n) kv buffer in Pass 1, so we can safely batch multiple
        # columns at once within ~35% of spare VRAM for higher GPU occupancy on wide tables.
        n_p1 = n if os.environ.get("LIGHTPFN_INDUCING_PASS1") == "exact" else n_ind
        col_bytes = max(1, B * n_p1 * E * 2)
        cols_p1 = min(m, max(cols, min(64, int(cuda_available_bytes(X.device) * 0.35) // col_bytes)))
    else:
        cols_p1 = cols

    # Pass 1: column stage 1, retaining only the tiny col_kv (~1 MB at m=500).
    parts = []
    for j in range(0, m, cols_p1):
        j1 = min(m, j + cols_p1)
        if can_colchunk:
            kv = _col_context_rowchunked(model, X, stats, y_slots, d, j, j1, chunk_cells, ci, catg, labels[0], stride,
                                              None if os.environ.get("LIGHTPFN_INDUCING_PASS1") == "exact" else sel)
        else:
            c = model.cells.embed_slice(X, stats, d, slice(None), j, j1, catg=catg, stride=stride)
            c = model._add_cat_stats(c, ci, slice(None), j, j1)
            _, kv = model.col.context(c, y_slots, labels[0])
        parts.append(kv)
    col_kv = [tuple(torch.cat([p[i][t].unflatten(0, (B, -1)) for p in parts], 1).flatten(0, 1) for t in (0, 1))
              for i in range(len(parts[0]))]
    del parts

    def row_cells_col1(r0, r1, subset=None):
        sl = slice(r0, r1) if subset is None else subset[r0:r1]
        c = model.cells.embed_slice(X, stats, d, sl, 0, m, catg=catg, stride=stride)
        c = model._add_cat_stats(c, ci, sl, 0, m)
        lbl0 = (model.col.y_emb(y_slots[:, sl]).to(c.dtype) if labels[0] is None
                else labels[0][:, sl].to(c.dtype))
        return model.col.query(c + lbl0[:, :, None], col_kv)

    if not model.cfg.row_refine:
        row_parts = []
        for i in range(0, n, rows):
            (row_parts.append if sink is None else sink)(model.row(row_cells_col1(i, min(n, i + rows)), dt, has_padding))
        return (torch.cat(row_parts, 1) if sink is None else None), col_kv, None

    # Fast unified L2-resident (m, nr, E) Triton + FlashAttention-LSE pipeline for Pass 2 & Pass 3.
    probe = torch.empty(1, 1, E, device=X.device, dtype=dt_amp) if amp_cuda else None
    use_fast_mne = (
        B == 1 and amp_cuda and dt_amp in (torch.float16, torch.bfloat16)
        and ci is None and d is None and stride == 1 and m >= 2
        and model.col._can_triton_mne(probe) and model.refine._can_triton_mne(probe)
        and model.col_refine._can_triton_mne(probe)
        and model.row.mode == "summary" and not any(hasattr(ib.attn, "k_norm") for ib in model.col_refine.ind_blocks)
    )
    can_fused_embed = (
        use_fast_mne and "r_train" in stats and (isinstance(X, PermutedTable) or "perm" not in stats)
        and _triton.can_fuse_cell_embed(model.cells, dt_amp, d, catg, stride)
    )
    if use_fast_mne:
        rows_mne = min(n, max(64, min(256, (131072 // max(1, m)) // 32 * 32)))
        H_c = model.col.cell_blocks[0].attn.n_heads
        D_c = E // H_c
        need_o_full = model.refine.broadcast[0].attn.head_dim not in (16, 32)
        need_q_full = not (col_kv[0][0].shape[2] in (16, 32, 64) and D_c in (16, 32))
        x_full = torch.empty((m, rows_mne, E), device=X.device, dtype=dt_amp)
        nx_full = torch.empty((m, rows_mne, E), device=X.device, dtype=dt_amp)
        o_full = torch.empty((m, rows_mne, E), device=X.device, dtype=dt_amp) if need_o_full else None
        q_full = torch.empty((m, H_c, rows_mne, D_c), device=X.device, dtype=dt_amp) if need_q_full else None
        eps_col0 = model.col.cell_blocks[0].norm_q.eps
        eps_cr0 = model.col_refine.cell_blocks[0].norm_q.eps
        eps_ref0 = model.refine.broadcast[0].norm_q.eps
        use_tri_lse = _triton.triton_enabled("triton_col")

        def fill_refined_mne(r0, r1, subset=None):
            sl = slice(r0, r1) if subset is None else subset[r0:r1]
            nr = r1 - r0
            xm = x_full if nr == rows_mne else torch.empty((m, nr, E), device=X.device, dtype=dt_amp)
            nxm = nx_full if nr == rows_mne else torch.empty((m, nr, E), device=X.device, dtype=dt_amp)
            ob = (o_full if nr == rows_mne else torch.empty((m, nr, E), device=X.device, dtype=dt_amp)) if need_o_full else None
            qb = (q_full if nr == rows_mne else torch.empty((m, H_c, nr, D_c), device=X.device, dtype=dt_amp)) if need_q_full else None
            if can_fused_embed:
                _embed_train_mne(model, X, stats, y_slots, labels[0], sl, 0, m, dt_amp,
                                      out_buf=xm, nx_buf=nxm, do_rms=True, eps_rms=eps_col0)
                has_nx = True
            else:
                c = model.cells.embed_slice(X, stats, d, sl, 0, m, catg=catg, stride=stride)
                lbl0 = (model.col.y_emb(y_slots[:, sl]).to(c.dtype) if labels[0] is None
                        else labels[0][:, sl].to(c.dtype))
                xm.copy_((c + lbl0[:, :, None])[0].transpose(0, 1))
                has_nx = False
            model.col.query_mne(xm, col_kv, nx_mne=nxm, q_buf=qb, has_nx=has_nx, return_nx=True)
            model.refine.forward_mne(xm, None, nx_mne=nxm, o_buf=ob,
                                    has_nx=(eps_col0 == eps_ref0))
            lbl1 = (model.col_refine.y_emb(y_slots[0, sl]) if labels[1] is None else labels[1][0, sl]).to(dt_amp)
            _triton.add_rowvec_rmsnorm(xm, lbl1, eps_cr0, do_rms=True, x_out=xm, nx_out=nxm)
            return xm, nxm, qb

        # Pass 2: col_refine inducing blocks via unified (m, nr, E) + kvproj_split + FlashAttention-LSE.
        col_refine_kv = []
        for b_idx, (ind, ib, cb) in enumerate(
                zip(model.col_refine.inducing, model.col_refine.ind_blocks, model.col_refine.cell_blocks)):
            q_one = ib.attn.split(ib.attn.q(ib.norm_q(ind[None])))
            H, Lq, D = q_one.shape[1:]
            q_exp = q_one.to(dt_amp).expand(m, -1, -1, -1).contiguous()
            o_acc = None
            lse_acc = None
            share_kv_norm = type(ib.norm_kv) is FoldedRMSNorm and ib.norm_kv.eps == eps_cr0
            use_kv_tri = share_kv_norm and ib.attn.kv.bias is None and D in (16, 32) and use_tri_lse
            k_p2 = torch.empty((m, H, rows_mne, D), device=X.device, dtype=dt_amp) if use_kv_tri else None
            v_p2 = torch.empty((m, H, rows_mne, D), device=X.device, dtype=dt_amp) if use_kv_tri else None
            for i in range(0, n_ind, rows_mne):
                i1 = min(n_ind, i + rows_mne)
                nr = i1 - i
                xm, nxm, qb = fill_refined_mne(i, i1, sel)
                if b_idx > 0:
                    model.col_refine.query_mne(
                        xm, col_refine_kv, blocks=model.col_refine.cell_blocks[:b_idx],
                        nx_mne=nxm, q_buf=qb, has_nx=True, return_nx=share_kv_norm,
                    )
                if use_kv_tri:
                    kc_buf = k_p2 if nr == rows_mne else torch.empty((m, H, nr, D), device=X.device, dtype=dt_amp)
                    vc_buf = v_p2 if nr == rows_mne else torch.empty((m, H, nr, D), device=X.device, dtype=dt_amp)
                    k_c, v_c = _triton.kvproj_split(nxm, ib.attn.kv, kc_buf, vc_buf, H, D)
                    fl = flash_sdpa_lse(q_exp, k_c, v_c)
                else:
                    k_c, v_c = ib.attn.keys_values(nxm) if share_kv_norm else ib.keys_values(xm)
                    fl = flash_sdpa_lse(q_exp, k_c.to(dt_amp).contiguous(), v_c.to(dt_amp).contiguous())
                if fl is not None:
                    out_c, lse_c = fl
                    if o_acc is None:
                        o_acc = out_c.float()
                        lse_acc = lse_c
                    elif use_tri_lse:
                        _triton.lse_merge_inplace(o_acc, lse_acc, out_c, lse_c)
                    else:
                        alpha = torch.sigmoid(lse_c - lse_acc)[..., None]
                        o_acc.add_(alpha * (out_c.float() - o_acc))
                        lse_acc = torch.logaddexp(lse_acc, lse_c)
                else:
                    # Fallback if streamattn disabled via LIGHTPFN_FUSE_DISABLE=streamattn
                    qf = q_one.float()
                    scores = torch.matmul(qf, k_c.float().transpose(-2, -1)) * (D ** -0.5)
                    bmax = scores.amax(dim=-1, keepdim=True)
                    w = torch.exp(scores - bmax)
                    ls_c = bmax.squeeze(-1) + torch.log(w.sum(dim=-1))
                    out_c = torch.matmul(w / w.sum(dim=-1, keepdim=True), v_c.float())
                    if o_acc is None:
                        o_acc, lse_acc = out_c, ls_c
                    else:
                        alpha = torch.sigmoid(ls_c - lse_acc)[..., None]
                        o_acc.add_(alpha * (out_c - o_acc))
                        lse_acc = torch.logaddexp(lse_acc, ls_c)
            attn_out = o_acc.to(ib.attn.out.weight.dtype).transpose(1, 2).reshape(m, Lq, H * D)
            ind_b = ind.expand(m, -1, -1)
            h = ind_b + ib.attn.out(attn_out)
            h = h + ib.mlp(ib.norm_ff(h))
            col_refine_kv.append(cb.keys_values(h))
            del k_p2, v_p2
        del q_exp, o_acc, lse_acc

        # Pass 3: final unified (m, nr, E) pass -> col_refine.query_mne -> row.forward_mne -> sink.
        reuse_row_nx = (type(model.row.blocks[0].norm_kv) is FoldedRMSNorm
                        and model.row.blocks[0].norm_kv.eps == eps_cr0)
        row_parts = []
        for i in range(0, n, rows_mne):
            i1 = min(n, i + rows_mne)
            xm, nxm, qb = fill_refined_mne(i, i1)
            model.col_refine.query_mne(xm, col_refine_kv, nx_mne=nxm, q_buf=qb, has_nx=True,
                                      return_nx=reuse_row_nx)
            (row_parts.append if sink is None else sink)(
                model.row.forward_mne(xm, None, cn=nxm if reuse_row_nx else None))
        del x_full, nx_full, o_full, q_full
        return (torch.cat(row_parts, 1) if sink is None else None), col_kv, col_refine_kv

    # Pass 2 (portable fallback): column stage 2 (col_refine) via row-chunked online softmax.
    col_refine_kv = []
    Bm = B * m
    for b_idx, (ind, ib, cb) in enumerate(
            zip(model.col_refine.inducing, model.col_refine.ind_blocks, model.col_refine.cell_blocks)):
        q_one = ib.attn.split(ib.attn.q(ib.norm_q(ind[None]))).float()  # (1, H, Lq, D)
        H, Lq, D = q_one.shape[1:]
        use_fl_p2 = (amp_cuda and torch.version.hip is None and dt_amp in (torch.float16, torch.bfloat16)
                     and 8 <= D <= 256 and D % 8 == 0 and fuse_enabled("streamattn")
                     and _layers._can_flash_lse(X.device)
                     and hasattr(torch.ops.aten, "_scaled_dot_product_flash_attention"))
        if use_fl_p2:
            q_exp = q_one.to(dt_amp).expand(Bm, -1, -1, -1).contiguous()
            o_acc = None
            lse_acc = None
            for i in range(0, n_ind, rows):
                i1 = min(n_ind, i + rows)
                sl = slice(i, i1) if sel is None else sel[i:i1]
                x_c = model.refine(row_cells_col1(i, i1, sel), dt, has_padding)
                lbl1 = (model.col_refine.y_emb(y_slots[:, sl]).to(x_c.dtype) if labels[1] is None
                        else labels[1][:, sl].to(x_c.dtype))
                x_c = (x_c + lbl1[:, :, None]).transpose(1, 2).reshape(Bm, i1 - i, E)
                for prev_cb, (pkh, pvh) in zip(model.col_refine.cell_blocks[:b_idx], col_refine_kv):
                    x_c = prev_cb(x_c, pkh, pvh)
                k_c, v_c = ib.keys_values(x_c)
                out_c, lse_c = flash_sdpa_lse(q_exp, k_c.to(dt_amp).contiguous(), v_c.to(dt_amp).contiguous())
                if o_acc is None:
                    o_acc = out_c.float()
                    lse_acc = lse_c
                else:
                    alpha = torch.sigmoid(lse_c - lse_acc)[..., None]
                    o_acc.add_(alpha * (out_c.float() - o_acc))
                    lse_acc = torch.logaddexp(lse_acc, lse_c)
            attn_out = o_acc.to(ib.attn.out.weight.dtype).transpose(1, 2).reshape(Bm, Lq, H * D)
        else:
            scale = D ** -0.5
            m_max = torch.full((Bm, H, Lq, 1), -float("inf"), device=X.device, dtype=torch.float32)
            l_sum = torch.zeros((Bm, H, Lq, 1), device=X.device, dtype=torch.float32)
            o_acc = torch.zeros((Bm, H, Lq, D), device=X.device, dtype=torch.float32)
            first_chunk = True
            for i in range(0, n_ind, rows):
                i1 = min(n_ind, i + rows)
                sl = slice(i, i1) if sel is None else sel[i:i1]
                x_c = model.refine(row_cells_col1(i, i1, sel), dt, has_padding)
                lbl1 = (model.col_refine.y_emb(y_slots[:, sl]).to(x_c.dtype) if labels[1] is None
                        else labels[1][:, sl].to(x_c.dtype))
                x_c = (x_c + lbl1[:, :, None]).transpose(1, 2).reshape(Bm, i1 - i, E)
                for prev_cb, (pkh, pvh) in zip(model.col_refine.cell_blocks[:b_idx], col_refine_kv):
                    x_c = prev_cb(x_c, pkh, pvh)
                k_c, v_c = ib.keys_values(x_c)
                R = k_c.shape[2]
                # Chunk across columns rather than short slices of R to avoid thousands of tiny launches.
                c_step = max(1, 16_000_000 // max(1, R * H * Lq))
                for c0 in range(0, Bm, c_step):
                    c1 = min(Bm, c0 + c_step)
                    scores = torch.matmul(q_one, k_c[c0:c1].float().transpose(-2, -1)) * scale
                    bmax = scores.amax(dim=-1, keepdim=True)
                    vs = v_c[c0:c1].float()
                    if first_chunk:
                        m_max[c0:c1] = bmax
                        w = torch.exp(scores - bmax)
                        l_sum[c0:c1] = w.sum(dim=-1, keepdim=True)
                        o_acc[c0:c1] = torch.matmul(w, vs)
                    else:
                        nmax = torch.maximum(m_max[c0:c1], bmax)
                        alpha = torch.exp(m_max[c0:c1] - nmax)
                        w = torch.exp(scores - nmax)
                        l_sum[c0:c1] = l_sum[c0:c1] * alpha + w.sum(dim=-1, keepdim=True)
                        o_acc[c0:c1] = o_acc[c0:c1] * alpha + torch.matmul(w, vs)
                        m_max[c0:c1] = nmax
                first_chunk = False
            attn_out = (o_acc / l_sum).to(ib.attn.out.weight.dtype).transpose(1, 2).reshape(Bm, Lq, H * D)
        ind_b = ind.expand(Bm, -1, -1)
        h = ind_b + ib.attn.out(attn_out)
        h = h + ib.mlp(ib.norm_ff(h))
        col_refine_kv.append(cb.keys_values(h))

    # Pass 3 (portable fallback): final row-chunked pass through col_refine.query and row compression.
    row_parts = []
    for i in range(0, n, rows):
        i1 = min(n, i + rows)
        x_c = model.refine(row_cells_col1(i, i1), dt, has_padding)
        lbl1 = (model.col_refine.y_emb(y_slots[:, i:i1]).to(x_c.dtype) if labels[1] is None
                else labels[1][:, i:i1].to(x_c.dtype))
        x_c = model.col_refine.query(x_c + lbl1[:, :, None], col_refine_kv)
        (row_parts.append if sink is None else sink)(model.row(x_c, dt, has_padding))
    return (torch.cat(row_parts, 1) if sink is None else None), col_kv, col_refine_kv


def _inducing_rows(n, device):
    """Row sample (sorted indices) of LIGHTPFN_INDUCING_ROWS, or None (all rows)."""
    r = int(os.environ.get("LIGHTPFN_INDUCING_ROWS", "0"))
    if r <= 0 or n <= r:
        return None
    gen = torch.Generator(device="cpu").manual_seed(0)
    return torch.randint(0, n, (r,), generator=gen).sort().values.to(device)


def _col_context_rowchunked(model: "LightPFN", X, stats, y_slots, d, j0, j1, chunk_cells, ci, catg, label, stride, sel=None):
    """col_kv of ColumnStage.context for tokens [j0, j1), with the cells of all rows (B, j1 - j0, n, E) as the
    only O(n) tensor when FlashAttention-LSE streams the inducing attention (else one O(n) kv buffer too).
    The cell update after the last inducing block is skipped (its output is not used here)."""
    B, n = X.shape[:2]
    n = n if sel is None else sel.shape[0]
    E = model.cfg.col_dim
    Bc = B * (j1 - j0)
    step = max(_layers.ICL_CHUNK_MIN_ROWS, chunk_cells // Bc)
    amp_cuda = X.is_cuda and torch.is_autocast_enabled("cuda") and fuse_enabled("halfcell")
    dt_amp = torch.get_autocast_dtype("cuda") if amp_cuda else torch.float32
    can_fused_embed = (
        B == 1 and amp_cuda and ci is None and "r_train" in stats
        and (isinstance(X, PermutedTable) or "perm" not in stats)
        and _triton.can_fuse_cell_embed(model.cells, dt_amp, d, catg, stride)
    )
    # Pass 1 fused streaming: when FlashAttention-LSE is active on CUDA, fuse embed+ib0 and cb[bi]+ib[bi+1]
    # in the same row-chunk loop (halving DRAM traffic over x and skipping the last write-back to x).
    can_fused_p1 = (
        amp_cuda and torch.version.hip is None and dt_amp in (torch.float16, torch.bfloat16)
        and fuse_enabled("streamattn") and hasattr(torch.ops.aten, "_scaled_dot_product_flash_attention")
        and all(8 <= ib.attn.head_dim <= 256 and ib.attn.head_dim % 8 == 0 for ib in model.col.ind_blocks)
    )
    if can_fused_p1:
        last = len(model.col.inducing) - 1
        step_p1 = max(_layers.ICL_CHUNK_MIN_ROWS, min(step, 131_072 // max(1, Bc)))
        col_kv = []
        x = None
        use_triton_cb = False
        # Block 0: fuse cell embedding + Block 0 inducing attention in one pass over rows.
        ind0, ib0, cb0 = model.col.inducing[0], model.col.ind_blocks[0], model.col.cell_blocks[0]
        q0 = ib0.attn.split(ib0.attn.q(ib0.norm_q(ind0[None]))).to(dt_amp).expand(Bc, -1, -1, -1).contiguous()
        H0, Lq0, D0 = q0.shape[1:]
        use_tri_p1 = _triton.triton_enabled("triton_col")
        use_kv0_tri = (can_fused_embed and type(ib0.norm_kv) is FoldedRMSNorm
                       and ib0.attn.kv.bias is None and D0 in (16, 32) and use_tri_p1)
        k0_buf = torch.empty((Bc, H0, step_p1, D0), device=X.device, dtype=dt_amp) if use_kv0_tri else None
        v0_buf = torch.empty((Bc, H0, step_p1, D0), device=X.device, dtype=dt_amp) if use_kv0_tri else None
        o_acc = None
        lse_acc = None
        for i in range(0, n, step_p1):
            i1 = min(n, i + step_p1)
            nr = i1 - i
            rng = slice(i, i1)
            sl = rng if sel is None else sel[rng]
            if use_kv0_tri:
                c, nc = _embed_train_mne(model, X, stats, y_slots, label, sl, j0, j1, dt_amp,
                                              do_rms=True, eps_rms=ib0.norm_kv.eps)
            elif can_fused_embed:
                c = _embed_train_mne(model, X, stats, y_slots, label, sl, j0, j1, dt_amp)
            else:
                c = model.cells.embed_slice(X, stats, d, sl, j0, j1, catg=catg, stride=stride)
                c = model._add_cat_stats(c, ci, sl, j0, j1)
                lbl = (model.col.y_emb(y_slots[:, sl]) if label is None else label[:, sl]).to(c.dtype)
                c = (c + lbl[:, :, None]).transpose(1, 2).reshape(Bc, -1, E).contiguous()
                del lbl
            if last > 0:
                if x is None:
                    x = c.new_empty(Bc, n, E)
                    use_triton_cb = model.col._can_triton_mne(x)
                x[:, rng] = c
            if use_kv0_tri:
                kb = k0_buf if nr == step_p1 else torch.empty((Bc, H0, nr, D0), device=X.device, dtype=dt_amp)
                vb = v0_buf if nr == step_p1 else torch.empty((Bc, H0, nr, D0), device=X.device, dtype=dt_amp)
                k_c, v_c = _triton.kvproj_split(nc, ib0.attn.kv, kb, vb, H0, D0)
                del nc
                out_c, lse_c = flash_sdpa_lse(q0, k_c, v_c)
            else:
                k_c, v_c = ib0.attn.keys_values(ib0.norm_kv(c))
                out_c, lse_c = flash_sdpa_lse(q0, k_c.to(dt_amp).contiguous(), v_c.to(dt_amp).contiguous())
            if o_acc is None:
                o_acc, lse_acc = out_c.float(), lse_c
            elif use_tri_p1:
                _triton.lse_merge_inplace(o_acc, lse_acc, out_c, lse_c)
            else:
                alpha = torch.sigmoid(lse_c - lse_acc)[..., None]
                o_acc.add_(alpha * (out_c.float() - o_acc))
                lse_acc = torch.logaddexp(lse_acc, lse_c)
            del c, k_c, v_c, out_c, lse_c
        del k0_buf, v0_buf
        attn_out = o_acc.to(ib0.attn.out.weight.dtype).transpose(1, 2).reshape(Bc, Lq0, H0 * D0)
        h = ind0.expand(Bc, -1, -1) + ib0.attn.out(attn_out)
        h = h + ib0.mlp(ib0.norm_ff(h))
        kh, vh = cb0.keys_values(h)
        col_kv.append((kh, vh))
        del q0, o_acc, lse_acc, attn_out, h

        # Blocks 1..last: fuse prev cell_block update + next inducing attention in one pass;
        # on bi == last, do not even write the updated chunk back to x.
        for bi in range(1, last + 1):
            prev_cb = model.col.cell_blocks[bi - 1]
            prev_kv = col_kv[bi - 1]
            ind, ib, cb = model.col.inducing[bi], model.col.ind_blocks[bi], model.col.cell_blocks[bi]
            q_ind = ib.attn.split(ib.attn.q(ib.norm_q(ind[None]))).to(dt_amp).expand(Bc, -1, -1, -1).contiguous()
            H, Lq, D = q_ind.shape[1:]
            share_kv_norm = (use_triton_cb and type(ib.norm_kv) is FoldedRMSNorm
                             and ib.norm_kv.eps == prev_cb.norm_q.eps)
            use_kv_tri = share_kv_norm and ib.attn.kv.bias is None and D in (16, 32) and use_tri_p1
            k_buf = torch.empty((Bc, H, step_p1, D), device=X.device, dtype=dt_amp) if use_kv_tri else None
            v_buf = torch.empty((Bc, H, step_p1, D), device=X.device, dtype=dt_amp) if use_kv_tri else None
            o_acc = None
            lse_acc = None
            for i in range(0, n, step_p1):
                i1 = min(n, i + step_p1)
                nr = i1 - i
                rng = slice(i, i1)
                if use_triton_cb:
                    chunk_x = x[:, rng].contiguous()
                    if share_kv_norm:
                        chunk_x, chunk_nx = model.col.query_mne(chunk_x, [prev_kv], blocks=[prev_cb], return_nx=True)
                        if use_kv_tri:
                            kb = k_buf if nr == step_p1 else torch.empty((Bc, H, nr, D), device=X.device, dtype=dt_amp)
                            vb = v_buf if nr == step_p1 else torch.empty((Bc, H, nr, D), device=X.device, dtype=dt_amp)
                            k_c, v_c = _triton.kvproj_split(chunk_nx, ib.attn.kv, kb, vb, H, D)
                        else:
                            k_c, v_c = ib.attn.keys_values(chunk_nx)
                        del chunk_nx
                    else:
                        model.col.query_mne(chunk_x, [prev_kv], blocks=[prev_cb])
                        k_c, v_c = ib.attn.keys_values(ib.norm_kv(chunk_x))
                else:
                    chunk_x = prev_cb(x[:, rng], *prev_kv)
                    k_c, v_c = ib.attn.keys_values(ib.norm_kv(chunk_x))
                if bi < last:
                    x[:, rng] = chunk_x
                if use_kv_tri:
                    out_c, lse_c = flash_sdpa_lse(q_ind, k_c, v_c)
                else:
                    out_c, lse_c = flash_sdpa_lse(q_ind, k_c.to(dt_amp).contiguous(), v_c.to(dt_amp).contiguous())
                if o_acc is None:
                    o_acc, lse_acc = out_c.float(), lse_c
                elif use_tri_p1:
                    _triton.lse_merge_inplace(o_acc, lse_acc, out_c, lse_c)
                else:
                    alpha = torch.sigmoid(lse_c - lse_acc)[..., None]
                    o_acc.add_(alpha * (out_c.float() - o_acc))
                    lse_acc = torch.logaddexp(lse_acc, lse_c)
                del chunk_x, k_c, v_c, out_c, lse_c
            del k_buf, v_buf
            attn_out = o_acc.to(ib.attn.out.weight.dtype).transpose(1, 2).reshape(Bc, Lq, H * D)
            h = ind.expand(Bc, -1, -1) + ib.attn.out(attn_out)
            h = h + ib.mlp(ib.norm_ff(h))
            col_kv.append(cb.keys_values(h))
            del q_ind, o_acc, lse_acc, attn_out, h
        return col_kv

    x = None
    for i in range(0, n, step):
        rng = slice(i, min(n, i + step))
        sl = rng if sel is None else sel[rng]
        if can_fused_embed:
            c = _embed_train_mne(model, X, stats, y_slots, label, sl, j0, j1, dt_amp)
        else:
            c = model.cells.embed_slice(X, stats, d, sl, j0, j1, catg=catg, stride=stride)
            c = model._add_cat_stats(c, ci, sl, j0, j1)
            lbl = (model.col.y_emb(y_slots[:, sl]) if label is None else label[:, sl]).to(c.dtype)
            c = (c + lbl[:, :, None]).transpose(1, 2).reshape(Bc, -1, E)
            del lbl
        if x is None:
            x = c.new_empty(Bc, n, E)
        x[:, rng] = c
        del c
    col_kv = []
    last = len(model.col.inducing) - 1
    for bi, (ind, ib, cb) in enumerate(zip(model.col.inducing, model.col.ind_blocks, model.col.cell_blocks)):
        kv = None
        for i in range(0, n, step):
            part = ib.attn.kv(ib.norm_kv(x[:, i : i + step]))
            if kv is None:
                kv = part.new_empty(Bc, n, part.shape[-1])
            kv[:, i : i + step] = part
            del part
        h = ib(ind.expand(Bc, -1, -1), *(ib.attn.split(t) for t in kv.chunk(2, dim=-1)))
        del kv
        kh, vh = cb.keys_values(h)
        if bi < last:
            for i in range(0, n, step):
                x[:, i : i + step] = cb(x[:, i : i + step], kh, vh)
        col_kv.append((kh, vh))
    return col_kv

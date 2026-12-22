# Adapted from LightPFN 2.0.1 (Apache-2.0); see ../NOTICE.
"""Value embeddings and categorical summary features."""


import torch
from torch import nn

from ..._lightpfn_shared.layers import (
    fuse_enabled,
    normalize_cells,
)
from . import _triton_ops as _triton
from .catstats import N_COUNT
from .tables import PermutedTable


class CellEmbedder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        G = len(cfg.group_offsets)
        self.offsets = cfg.group_offsets
        self.n_ecdf_freq = cfg.n_ecdf_freq
        self.cell_embed = cfg.cell_embed
        if cfg.cell_embed == "fourier":
            self.freq = nn.Parameter(torch.randn(G, cfg.n_freq) * 2.0)
            self.fourier = nn.Linear(2 * cfg.n_freq, cfg.col_dim, bias=False)
        else:
            # RaBEL's verified sweep favors 64 uniform kernels and fixed sigma=1.
            # The range is adapted to LightPFN's already soft-clipped z scores.
            self.register_buffer("rbf_centers", torch.linspace(-5.0, 5.0, 64))
            self.rbf = nn.Linear(64, cfg.col_dim, bias=False)
        self.meta = nn.Linear(G * (2 + 2 * cfg.n_ecdf_freq), cfg.col_dim, bias=False)
        self.norm = nn.LayerNorm(cfg.col_dim)
        if cfg.cat_adapter:
            # Categorical group members use their own frequencies and projection (Kumo Tabular); copies
            # of the numerical ones (init_cat_adapter) make the adapter start as the plain model.
            self.cat_freq = nn.Parameter(self.freq.detach().clone())
            self.cat_fourier = nn.Linear(2 * cfg.n_freq, cfg.col_dim, bias=False)
            self.cat_fourier.weight.data.copy_(self.fourier.weight.data)

    @staticmethod
    def _midranks_u16(vals, idx, c, valid_t, pos_row=None, zero_i32=None):
        """Exact tie-aware training mid-ranks (n, k) uint16 from sorted (k, n) vals/idx."""
        k, n = vals.shape
        dev = vals.device
        if pos_row is None:
            pos_row = torch.arange(n, device=dev, dtype=torch.int32)
        if zero_i32 is None:
            zero_i32 = torch.zeros(1, device=dev, dtype=torch.int32)
        diff_prev = torch.ones((k, n), device=dev, dtype=torch.bool)
        if n > 1:
            diff_prev[:, 1:] = vals[:, 1:] != vals[:, :-1]
        lo = torch.where(diff_prev, pos_row[None], zero_i32).cummax(dim=-1).values
        diff_next = torch.ones((k, n), device=dev, dtype=torch.bool)
        if n > 1:
            diff_next[:, :-1] = vals[:, :-1] != vals[:, 1:]
        hi_rev = torch.where(diff_next.flip(-1), pos_row[None], zero_i32).cummax(dim=-1).values.flip(-1)
        hi = n - hi_rev
        denom = c[:, None].clamp(min=1).float()
        r_sorted = ((lo.float() + hi.float()) * (0.5 / denom)).clamp(0.0, 1.0)
        r_sorted = torch.where(c[:, None] > 0, r_sorted, 0.5)
        r_orig = torch.empty_like(r_sorted)
        r_orig.scatter_(1, idx, r_sorted)
        r_orig = torch.where(valid_t, r_orig, 0.5)
        return torch.round(r_orig.t() * 65535.0).to(torch.uint16)

    @staticmethod
    @torch.no_grad()
    def stats(x_train, compute_r_train=False):
        """Column statistics of the training rows (NaN ignored). x_train: (B, n, m).
        With compute_r_train=True and B == 1, also derives exact uint16 training mid-ranks (n, m)
        directly from the sort so multi-estimator passes skip searchsorted completely."""
        B, n, m = x_train.shape
        dev = x_train.device
        want_r = bool(compute_r_train and B == 1 and n > 0 and m > 0)
        # Chunk across columns on large tables so sort's int64 indices stay bounded (<~64 MB).
        if B * n * m > 8_000_000 and m > 1:
            step = max(1, 8_000_000 // max(1, B * n))
            mean = torch.empty(B, m, device=dev, dtype=torch.float32)
            std = torch.empty(B, m, device=dev, dtype=torch.float32)
            cnt = torch.empty(B, m, device=dev, dtype=torch.long)
            srt = torch.empty(B, m, n, device=dev, dtype=torch.float32)
            r_train = torch.empty(n, m, device=dev, dtype=torch.uint16) if want_r else None
            pos_row = torch.arange(n, device=dev, dtype=torch.int32) if want_r else None
            zero_i32 = torch.zeros(1, device=dev, dtype=torch.int32) if want_r else None
            for j in range(0, m, step):
                j1 = min(m, j + step)
                x = x_train[:, :, j:j1].float()
                valid = ~torch.isnan(x)
                c = valid.sum(1)
                x0 = torch.where(valid, x, 0.0)
                mu = x0.sum(1) / c.clamp(min=1)
                var = (torch.where(valid, x - mu[:, None], 0.0) ** 2).sum(1) / (c - 1).clamp(min=1)
                mean[:, j:j1] = mu
                std[:, j:j1] = var.sqrt()
                cnt[:, j:j1] = c
                vals, idx = torch.where(valid, x, float("inf")).transpose(1, 2).sort(-1)
                srt[:, j:j1] = vals
                if want_r:
                    r_train[:, j:j1] = CellEmbedder._midranks_u16(vals[0], idx[0], c[0], valid[0].t(), pos_row, zero_i32)
            out = dict(mean=mean, std=std, sorted=srt, cnt=cnt)
            if want_r:
                out["r_train"] = r_train
            return out
        x = x_train.float()
        valid = ~torch.isnan(x)
        cnt = valid.sum(1)  # (B, m)
        x0 = torch.where(valid, x, 0.0)
        mean = x0.sum(1) / cnt.clamp(min=1)
        var = (torch.where(valid, x - mean[:, None], 0.0) ** 2).sum(1) / (cnt - 1).clamp(min=1)
        std = var.sqrt()
        vals, idx = torch.where(valid, x, float("inf")).transpose(1, 2).sort(-1)
        srt = vals.contiguous()  # (B, m, n)
        out = dict(mean=mean, std=std, sorted=srt, cnt=cnt)
        if want_r:
            out["r_train"] = CellEmbedder._midranks_u16(vals[0], idx[0], cnt[0], valid[0].t())
        return out

    @staticmethod
    @torch.no_grad()
    def stats_streaming(x_source, device, offload_sorted=False, compute_r_train=True, r_train_cpu=False):
        """Memory-bounded column statistics for a single big table (n, m) or (1, n, m) on GPU or CPU.

        Computes mean/std/cnt on `device`, places `sorted` on pinned CPU RAM when `offload_sorted=True`
        (freeing 4*n*m bytes of VRAM during fit), and optionally derives exact tie-aware training mid-ranks
        `r_train` (n, m) uint16 directly from the sort in O(n) so streaming training passes skip searchsorted.
        """
        dev = torch.device(device)
        x2d = x_source[0] if x_source.ndim == 3 else x_source
        n, m = x2d.shape
        step = max(1, 8_000_000 // max(1, n))
        mean = torch.empty(1, m, device=dev, dtype=torch.float32)
        std = torch.empty(1, m, device=dev, dtype=torch.float32)
        cnt = torch.empty(1, m, device=dev, dtype=torch.long)
        srt_dev = torch.device("cpu") if offload_sorted else dev
        # Never pin multi-GiB CPU buffers: cudaHostAlloc/mlock can trigger container OOM on huge wide tables.
        pin_srt = offload_sorted and dev.type == "cuda" and (n * m * 4) < (1 << 30)
        srt = torch.empty(1, m, n, device=srt_dev, dtype=torch.float32, pin_memory=pin_srt)
        r_train = None
        if compute_r_train:
            r_dev = torch.device("cpu") if r_train_cpu else dev
            pin_r = r_train_cpu and dev.type == "cuda" and (n * m * 2) < (1 << 30)
            r_train = torch.empty(n, m, device=r_dev, dtype=torch.uint16, pin_memory=pin_r)
            pos_row = torch.arange(n, device=dev, dtype=torch.int32)
            zero_i32 = torch.zeros(1, device=dev, dtype=torch.int32)
        for j in range(0, m, step):
            j1 = min(m, j + step)
            k = j1 - j
            x_col = x2d[:, j:j1]
            x = (x_col.to(dev, dtype=torch.float32, non_blocking=x_col.is_pinned())
                 if x_col.device != dev else x_col.float())
            valid = ~torch.isnan(x)
            c = valid.sum(0)
            x0 = torch.where(valid, x, 0.0)
            mu = x0.sum(0) / c.clamp(min=1)
            var = (torch.where(valid, x - mu[None], 0.0) ** 2).sum(0) / (c - 1).clamp(min=1)
            mean[0, j:j1] = mu
            std[0, j:j1] = var.sqrt()
            cnt[0, j:j1] = c
            vals, idx = torch.where(valid, x, float("inf")).t().sort(-1)  # (k, n)
            if offload_sorted:
                srt[0, j:j1].copy_(vals, non_blocking=pin_srt)
            else:
                srt[0, j:j1] = vals
            if compute_r_train:
                diff_prev = torch.ones((k, n), device=dev, dtype=torch.bool)
                if n > 1:
                    diff_prev[:, 1:] = vals[:, 1:] != vals[:, :-1]
                lo = torch.where(diff_prev, pos_row[None], zero_i32).cummax(dim=-1).values
                diff_next = torch.ones((k, n), device=dev, dtype=torch.bool)
                if n > 1:
                    diff_next[:, :-1] = vals[:, :-1] != vals[:, 1:]
                hi_rev = torch.where(diff_next.flip(-1), pos_row[None], zero_i32).cummax(dim=-1).values.flip(-1)
                hi = n - hi_rev
                denom = c[:, None].clamp(min=1).float()
                r_sorted = ((lo.float() + hi.float()) * (0.5 / denom)).clamp(0.0, 1.0)
                r_sorted = torch.where(c[:, None] > 0, r_sorted, 0.5)
                r_orig = torch.empty_like(r_sorted)
                r_orig.scatter_(1, idx, r_sorted)
                r_orig = torch.where(valid.t(), r_orig, 0.5)
                r_u16 = torch.round(r_orig.t() * 65535.0).to(torch.uint16)
                if r_train_cpu:
                    r_train[:, j:j1].copy_(r_u16, non_blocking=pin_r)
                else:
                    r_train[:, j:j1] = r_u16
        out = dict(mean=mean, std=std, sorted=srt, cnt=cnt)
        if compute_r_train:
            out["r_train"] = r_train
        return out

    @staticmethod
    def normalize(x, st):
        """Returns z-score (soft-clipped), ECDF mid-rank in [0, 1] and NaN flag, each (B, n, m)."""
        if isinstance(x, PermutedTable):
            B, n, m = x.shape
            z1, r1, nan1 = normalize_cells(x.rows_batch(slice(None)), st)
            pe = x.perm[:, None].expand(B, n, m)
            if x.view is not None:
                return tuple(torch.gather(t[x.view], 2, pe) for t in (z1, r1, nan1))
            return tuple(torch.gather(t.expand(B, n, -1), 2, pe) for t in (z1, r1, nan1))
        if "perm" in st:
            p = st["perm"]  # (B, m) column permutation into shared base stats (V, m, ...)
            B, n, m = x.shape
            inv = torch.argsort(p, dim=1)
            x_base = torch.gather(x, 2, inv[:, None].expand(B, n, m))
            if "view" in st and st["sorted"].shape[0] > 1:
                v_idx = st["view"]
                z_out = torch.empty((B, n, m), device=x.device, dtype=torch.float32)
                r_out = torch.empty((B, n, m), device=x.device, dtype=torch.float32)
                n_out = torch.empty((B, n, m), device=x.device, dtype=torch.float32)
                for v in range(st["sorted"].shape[0]):
                    sel = (v_idx == v).nonzero(as_tuple=False).flatten()
                    if sel.numel() == 0:
                        continue
                    st_v = {k: st[k][v : v + 1] for k in ("mean", "std", "sorted", "cnt")}
                    zv, rv, nv = normalize_cells(x_base[sel], st_v)
                    z_out[sel], r_out[sel], n_out[sel] = zv, rv, nv
                z, r, nan = z_out, r_out, n_out
            else:
                z, r, nan = normalize_cells(x_base, st)
            pe = p[:, None].expand(B, n, m)
            return tuple(torch.gather(t, 2, pe) for t in (z, r, nan))
        return normalize_cells(x, st)

    @staticmethod
    def _sel_stats(st, idx, v=None):
        if v is None:
            return {k: st[k][:, idx if st[k].device == idx.device else idx.to(st[k].device)]
                    for k in ("mean", "std", "sorted", "cnt")}
        return {k: st[k][v : v + 1, idx if st[k].device == idx.device else idx.to(st[k].device)]
                for k in ("mean", "std", "sorted", "cnt")}

    def embed_slice_triton(self, x, st, row_slice, col_start, col_end, catg, dt, *,
                           layout="bnme", lbl=None, out_buf=None, nx_buf=None, eps_rms=None, do_rms=False,
                           pre_zrn=None):
        """Fused Triton CellEmbedder directly from raw x (tensor or PermutedTable) -> bnme / bmne / mbne."""
        B, _, m = x.shape
        lazy = isinstance(x, PermutedTable)
        col_end = m if col_end is None else min(col_end, m)
        T_sub = col_end - col_start
        if pre_zrn is not None:
            z_u, r_u, nan_u, perm, view = pre_zrn
            cat_m = None if catg is None else catg[:, 0, :, 0].expand(B, m)
            return _triton.fused_cell_embed_zrn(
                z_u, r_u, nan_u, self, dt, cat_mask=cat_m, lbl=lbl,
                col_start=col_start, col_end=col_end, layout=layout,
                out_buf=out_buf, nx_buf=nx_buf, eps_rms=eps_rms, do_rms=do_rms, perm=perm, view=view,
            )
        x_sub = x.rows_batch(row_slice) if lazy else x[:, row_slice]
        if col_start == 0 and col_end == m:
            if lazy:
                z_u, r_u, nan_u = normalize_cells(x_sub, st)
                perm, view = x.perm, x.view
            else:
                z_u, r_u, nan_u = self.normalize(x_sub, st)
                perm, view = None, None
            cat_m = None if catg is None else catg[:, 0, :, 0].expand(B, m)
            return _triton.fused_cell_embed_zrn(
                z_u, r_u, nan_u, self, dt, cat_mask=cat_m, lbl=lbl,
                col_start=0, col_end=m, layout=layout,
                out_buf=out_buf, nx_buf=nx_buf, eps_rms=eps_rms, do_rms=do_rms, perm=perm, view=view,
            )
        if lazy and B > 1:
            z_u, r_u, nan_u = normalize_cells(x_sub, st)
            cat_m = None if catg is None else catg[:, 0, :, 0].expand(B, m)
            return _triton.fused_cell_embed_zrn(
                z_u, r_u, nan_u, self, dt, cat_mask=cat_m, lbl=lbl,
                col_start=col_start, col_end=col_end, layout=layout,
                out_buf=out_buf, nx_buf=nx_buf, eps_rms=eps_rms, do_rms=do_rms, perm=x.perm, view=x.view,
            )
        src_cols = (torch.arange(T_sub + 3, device=x.device) + col_start) % m
        x_u = x_sub[:, :, x.perm[0, src_cols]] if lazy else x_sub[:, :, src_cols]
        if "perm" not in st:
            z_u, r_u, nan_u = normalize_cells(x_u, self._sel_stats(st, src_cols))
        elif B == 1:
            v0 = int(st["view"][0]) if ("view" in st and st["sorted"].shape[0] > 1) else None
            z_u, r_u, nan_u = normalize_cells(x_u, self._sel_stats(st, st["perm"][0, src_cols], v=v0))
        else:
            p_u = st["perm"][:, src_cols]
            vl = st["view"].tolist() if ("view" in st and st["sorted"].shape[0] > 1) else None
            parts = [normalize_cells(x_u[b : b + 1], self._sel_stats(st, p_u[b], v=None if vl is None else int(vl[b])))
                     for b in range(B)]
            z_u, r_u, nan_u = (torch.cat([t[i] for t in parts], 0) for i in range(3))
        cat_m = None if catg is None else catg[:, 0, src_cols, 0].expand(B, T_sub + 3)
        return _triton.fused_cell_embed_zrn(
            z_u, r_u, nan_u, self, dt, cat_mask=cat_m, lbl=lbl,
            col_start=0, col_end=T_sub, layout=layout,
            out_buf=out_buf, nx_buf=nx_buf, eps_rms=eps_rms, do_rms=do_rms,
        )

    def embed_slice(self, x, st, d=None, row_slice=slice(None), col_start=0, col_end=None, catg=None, stride=1):
        """Cell embeddings (B, nr, T_sub, E) for rows row_slice and tokens [col_start, col_end),
        normalizing only the raw columns referenced by those tokens (avoids materializing grouped)."""
        B, _, m = x.shape
        if (not self.training and not torch.is_grad_enabled() and x.is_cuda
                and torch.is_autocast_enabled("cuda") and fuse_enabled("halfcell")):
            dt = torch.get_autocast_dtype("cuda")
            if _triton.can_fuse_cell_embed(self, dt, d, catg, stride, allow_cat=True):
                ce = m if col_end is None else min(col_end, m)
                nr_est = (x.shape[1] if row_slice == slice(None)
                          else len(range(*row_slice.indices(x.shape[1]))) if isinstance(row_slice, slice)
                          else len(row_slice))
                if B * nr_est * (ce - col_start) >= 4096:
                    return self.embed_slice_triton(x, st, row_slice, col_start, ce, catg, dt, layout="bnme")
        lazy = isinstance(x, PermutedTable)
        x_sub = x.rows_batch(row_slice) if lazy else x[:, row_slice]
        nr = x_sub.shape[1]
        idx_all = self.group_index(d, B, m, x.device, stride)
        T_total = idx_all.shape[1]
        col_end = T_total if col_end is None else min(col_end, T_total)
        idx = idx_all[:, col_start:col_end]
        T_sub, G = idx.shape[1:]
        if col_start == 0 and col_end == T_total:
            if lazy:  # x_sub is already in the order of the base stats
                pe = x.perm[:, None].expand(B, nr, m)
                z1, r1, nan1 = normalize_cells(x_sub, st)
                if x.view is not None:
                    z_u, r_u, nan_u = (torch.gather(t[x.view], 2, pe) for t in (z1, r1, nan1))
                else:
                    z_u, r_u, nan_u = (torch.gather(t.expand(B, nr, -1), 2, pe) for t in (z1, r1, nan1))
            else:
                z_u, r_u, nan_u = self.normalize(x_sub, st)
            inv = idx
        else:
            uniq, inv = torch.unique(idx, return_inverse=True)
            if lazy:
                if B == 1:
                    v0 = 0 if x.view is None else int(x.view[0])
                    x_u = x_sub[v0 : v0 + 1, :, x.perm[0, uniq]]
                elif x.view is not None:
                    vl = x.view.tolist()
                    x_u = torch.stack([x_sub[int(vl[b]), :, x.perm[b, uniq]] for b in range(B)], 0)
                else:
                    x_u = torch.stack([x_sub[0, :, x.perm[b, uniq]] for b in range(B)], 0)
            else:
                x_u = x_sub[:, :, uniq]
            if "perm" not in st:
                st_u = self._sel_stats(st, uniq)
                z_u, r_u, nan_u = normalize_cells(x_u, st_u)
            elif B == 1:
                v0 = int(st["view"][0]) if ("view" in st and st["sorted"].shape[0] > 1) else None
                st_u = self._sel_stats(st, st["perm"][0, uniq], v=v0)
                z_u, r_u, nan_u = normalize_cells(x_u, st_u)
            else:
                p_u = st["perm"][:, uniq]
                vl = st["view"].tolist() if ("view" in st and st["sorted"].shape[0] > 1) else None
                parts = [normalize_cells(x_u[b : b + 1], self._sel_stats(st, p_u[b], v=None if vl is None else int(vl[b])))
                         for b in range(B)]
                z_u, r_u, nan_u = (torch.cat([t[i] for t in parts], 0) for i in range(3))
        gidx = inv.view(B, 1, T_sub * G).expand(B, nr, T_sub * G)
        z, r, nan = (torch.gather(t, 2, gidx).view(B, nr, T_sub, G) for t in (z_u, r_u, nan_u))
        cg = None if catg is None else catg[:, :, col_start:col_end]
        return self.embed(z, r, nan, catg=cg)

    def group_index(self, d, B, m, device, stride=1):
        """Features of every token's group, (B, T, G) with T = ceil(m / stride) tokens (stride 1: T = m)."""
        j = torch.arange(0, m, stride, device=device)[None]
        d = torch.full((B, 1), m, device=device) if d is None else d.to(device)[:, None]
        return torch.stack([torch.where(j < d, (j + o) % d, j) for o in self.offsets], -1)

    def group_mask(self, cat, d=None, stride=1):
        """cat: (B, m) bool categorical columns -> (B, 1, T, G): which members of each token's group are."""
        B, m = cat.shape
        idx = self.group_index(d, B, m, cat.device, stride)
        return torch.gather(cat, 1, idx.view(B, -1)).view(B, 1, idx.shape[1], -1)

    def grouped(self, x, st, d=None, mask=None, mask_token=None, stride=1):
        """z, ECDF rank and NaN flag of the group members of every token, each (B, n, T, G)."""
        B, n, m = x.shape
        if mask is not None and stride != 1:
            raise ValueError("cell masking needs token_stride 1")
        if mask is None:
            z, r, nan = self.normalize(x, st)
        else:
            if mask.shape != x.shape or mask.dtype != torch.bool or mask_token is None:
                raise ValueError("cell masking needs a bool mask matching x and a mask token")
            # Neutralize BEFORE circular grouping: otherwise a hidden value leaks into
            # the embeddings of its neighbors through the grouped z/ECDF/NaN features.
            z, r, nan = self.normalize(x.masked_fill(mask, 0.0), st)
            z, r, nan = (t.masked_fill(mask, 0.0) for t in (z, r, nan))
        idx = self.group_index(d, B, m, x.device, stride)
        T, G = idx.shape[1:]
        if getattr(self, "_flat_embed", False) and self.training and torch.is_grad_enabled():
            # Gather on flattened (B*n, m) so the base tensor has dim 0 = B*n >= 2 (no B==1 guard on _base).
            gidx = idx.view(B, 1, T * G).expand(B, n, T * G).reshape(B * n, T * G)
            return tuple(torch.gather(t.reshape(B * n, m), 1, gidx).view(B, n, T, G) for t in (z, r, nan))
        gidx = idx.view(B, 1, T * G).expand(B, n, T * G)
        return tuple(torch.gather(t, 2, gidx).view(B, n, T, G) for t in (z, r, nan))

    def forward(self, x, st, d=None, mask=None, mask_token=None, catg=None, stride=1):
        if (mask is None and not self.training and not torch.is_grad_enabled() and x.is_cuda
                and torch.is_autocast_enabled("cuda") and fuse_enabled("halfcell")
                and x.numel() >= _triton.triton_min_cells()):
            dt = torch.get_autocast_dtype("cuda")
            if _triton.can_fuse_cell_embed(self, dt, d, catg, stride, allow_cat=True):
                B, _, m = x.shape
                if isinstance(x, PermutedTable):
                    z, r, nan = normalize_cells(x.rows_batch(slice(None)), st)
                    perm, view = x.perm, x.view
                else:
                    z, r, nan = self.normalize(x, st)
                    perm, view = None, None
                cat_m = None if catg is None else catg[:, 0, :, 0].expand(B, m)
                return _triton.fused_cell_embed_zrn(z, r, nan, self, dt, cat_mask=cat_m, layout="bnme", perm=perm, view=view)
        out = self.embed(*self.grouped(x, st, d, mask, mask_token, stride), catg=catg)
        if mask is not None:
            out = torch.where(mask[..., None], mask_token.to(out.dtype), out)
        return out

    def embed(self, z, r, nan, catg=None):
        """Cell embeddings (B, n, m, E) from grouped features; cells are independent, so any slice
        of rows or columns of the features gives the same slice of the embeddings. catg (B, 1, m, G)
        (cat_adapter): categorical group members, embedded with the categorical Fourier weights."""
        return self._embed(z, r, nan, catg)

    def _embed_num(self, z, r, nan):
        if self.cell_embed == "fourier":
            ang = z[..., None] * self.freq  # (..., G, F), fp32
            value = self.fourier(torch.cat([ang.sin().sum(-2), ang.cos().sum(-2)], -1))  # (..., 2F) -> E
        else:
            kernels = torch.exp(-0.5 * (z[..., None] - self.rbf_centers).square())
            value = self.rbf(kernels.sum(-2))
        k = torch.pi * 2.0 ** torch.arange(self.n_ecdf_freq, device=z.device)
        rang = r[..., None] * k
        meta = torch.cat([z, nan, rang.sin().flatten(-2), rang.cos().flatten(-2)], -1)
        return self.norm(value + self.meta(meta))

    def _embed_cat(self, z, r, nan, catg):
        # Numerical members exactly as without the adapter, categorical ones through their own
        # weights: a table without categorical columns gets the plain embedding, bit for bit.
        freq = torch.where(catg[..., None], self.cat_freq, self.freq)
        ang = z[..., None] * freq
        s, c = ang.sin(), ang.cos()
        cm = catg[..., None]
        num = torch.cat([s.masked_fill(cm, 0.0).sum(-2), c.masked_fill(cm, 0.0).sum(-2)], -1)
        cat = torch.cat([s.masked_fill(~cm, 0.0).sum(-2), c.masked_fill(~cm, 0.0).sum(-2)], -1)
        value = self.fourier(num) + self.cat_fourier(cat)
        k = torch.pi * 2.0 ** torch.arange(self.n_ecdf_freq, device=z.device)
        rang = r[..., None] * k
        meta = torch.cat([z, nan, rang.sin().flatten(-2), rang.cos().flatten(-2)], -1)
        return self.norm(value + self.meta(meta))

    def _embed(self, z, r, nan, catg=None):
        if getattr(self, "_flat_embed", False) and self.training and torch.is_grad_enabled():
            shape = z.shape[:-1]
            G = z.shape[-1]
            zf, rf, nanf = z.reshape(-1, G), r.reshape(-1, G), nan.reshape(-1, G)
            if catg is None:
                out = self._embed_num(zf, rf, nanf).view(*shape, -1)
            else:
                cf = catg.expand(*shape, G).reshape(-1, G)
                out = self._embed_cat(zf, rf, nanf, cf).view(*shape, -1)
        elif catg is None:
            out = self._embed_num(z, r, nan)
        else:
            out = self._embed_cat(z, r, nan, catg)
        if (not self.training and not torch.is_grad_enabled() and out.is_cuda
                and torch.is_autocast_enabled("cuda") and fuse_enabled("halfcell")):
            out = out.to(torch.get_autocast_dtype("cuda"))
        return out


class CatStatsEmbed(nn.Module):
    """Embeds the category statistics of catstats.py: the class deviations through the label embedding of
    the column stage (so they live where the column stage adds the training labels, whatever the class ->
    slot map) and a projection, plus the count features. Both projections start at zero."""

    def __init__(self, cfg):
        super().__init__()
        self.ts = nn.Linear(cfg.col_dim, cfg.col_dim, bias=False)
        self.cnt = nn.Linear(N_COUNT, cfg.col_dim, bias=False)
        nn.init.zeros_(self.ts.weight)
        nn.init.zeros_(self.cnt.weight)

    def forward(self, feats, labels):
        """feats (B, n, m, C + N_COUNT), labels (B, C, E) label embeddings of the classes."""
        return self._forward(feats, labels)

    def _forward(self, feats, labels):
        C = labels.shape[1]
        if getattr(self, "_flat_embed", False) and self.training and torch.is_grad_enabled():
            B, N, mc, Fw = feats.shape
            ff = feats.reshape(B, N * mc, Fw)
            ts = torch.einsum("bsc,bce->bse", ff[..., :C].to(labels.dtype), labels)
            return (self.ts(ts) + self.cnt(ff[..., C:].to(self.cnt.weight.dtype))).view(B, N, mc, -1)
        ts = torch.einsum("bnmc,bce->bnme", feats[..., :C].to(labels.dtype), labels)
        return self.ts(ts) + self.cnt(feats[..., C:].to(self.cnt.weight.dtype))

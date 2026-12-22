# Adapted from LightPFN 2.0.1 (Apache-2.0); see ../NOTICE.
"""Within-row attention, rotary projections and summary refinement."""

from collections import OrderedDict

import torch
import torch.nn.functional as F
from torch import nn

from ....nn.attention import SDPA_MAX_BATCH
from ..._lightpfn_shared.layers import (
    FoldedRMSNorm,
    _stream_key,
    apply_rope_tables,
    fuse_enabled,
    rope,
    rope_tables,
)
from . import _triton_ops as _triton
from .blocks import (
    Block,
)
from .tables import _refine_chunk_rows

# Row stages fold RoPE into per-position key/query weights (rotbmm) when m * E * E is at most ROTBMM_MAX_MEE
# (up to ~3900 feature tokens at E=128). It was 4M (m <= 244 at E=128): above it wide tables rotated the keys of
# every block elementwise, 23-28% slower on the 27.5M (RX 7900 XT, D3 tables with 256-1558 features, AUC and
# logloss within run-to-run fp16 noise, 2026-11-29). Rotated weights are cached per (m, dtype, device), at most
# 4 entries and ROT_CACHE_BYTES in all per module (an entry is m * E * 1024 * 2 bytes for the 27.5M row stage).
ROTBMM_MAX_MEE = 64_000_000
ROT_CACHE_BYTES = 256 << 20


def _batch_t(x):
    """x.transpose(0, 1) as a bmm operand: cuBLAS reads the batch-strided view directly (same result, no copy,
    ~10% faster on an RTX PRO 6000); hipBLAS is slower on it at m=50 (RX 7900 XT), so ROCm keeps the copy."""
    xt = x.transpose(0, 1)
    return xt.contiguous() if (torch.version.hip or not x.is_cuda or not fuse_enabled("bmmview")) else xt


def _rot_cache_put(cache, key, entry, nbytes):
    """LRU insert bounded by 4 entries and ROT_CACHE_BYTES; an entry larger than the budget is not kept."""
    if nbytes > ROT_CACHE_BYTES:
        return
    cache[key] = (entry, nbytes)
    while len(cache) > 4 or sum(b for _, b in cache.values()) > ROT_CACHE_BYTES:
        cache.popitem(last=False)


def _weight_key(w):
    """Cache key for a weight tensor: tracks both storage address and in-place version (inference-mode safe)."""
    return (w.data_ptr(), -1 if w.is_inference() else w._version)


def _rot_bmm_weight(w, cos, sin, n_heads, head_dim, dtype, kv=False):
    """Fold per-feature interleaved RoPE rotations into a projection weight: (m, E, E) or (m, E, 2*E).

    Computed in fp32 before casting to `dtype`, turning separate projection + multi-kernel RoPE passes
    into one fused contiguous `torch.bmm` over features j = 0..m-1.
    """
    m = cos.shape[0]
    E = n_heads * head_dim
    if kv:
        wk = _rot_bmm_weight(w[:E], cos, sin, n_heads, head_dim, dtype, False)
        wv = w[E:].T.to(dtype)[None].expand(m, -1, -1)
        return torch.cat([wk, wv], dim=-1).contiguous()
    w4 = w.float().view(n_heads, head_dim // 2, 2, E)
    w0, w1 = w4[:, :, 0, :], w4[:, :, 1, :]
    c, s = cos.float()[:, None, :, None], sin.float()[:, None, :, None]
    wrot = torch.stack([w0[None] * c - w1[None] * s, w0[None] * s + w1[None] * c], dim=3).reshape(m, E, E)
    return wrot.transpose(1, 2).to(dtype).contiguous()


class _RotaryWeightCache(nn.Module):
    """Keep derived projections out of checkpoints and invalidate them on weight changes."""

    def _clear_rot_cache(self):
        self.__dict__.pop("_rot_cache", None)

    def _apply(self, fn, recurse=True):
        self._clear_rot_cache()
        return super()._apply(fn, recurse)

    def train(self, mode=True):
        self._clear_rot_cache()
        return super().train(mode)

    def _load_from_state_dict(self, *args, **kwargs):
        self._clear_rot_cache()
        return super()._load_from_state_dict(*args, **kwargs)

    def __getstate__(self):
        state = super().__getstate__().copy()
        state.pop("_rot_cache", None)
        return state


class RowStage(_RotaryWeightCache):
    """Transformer over the features of each row; CLS tokens (no rotation) collect the row."""

    def __init__(self, cfg):
        super().__init__()
        self.n_cls, self.rope_base = cfg.n_cls, cfg.rope_base
        self.rope_interleaved = False  # set by LightPFN.folded()
        self.mode = cfg.row_mode
        self.cls = nn.Parameter(torch.randn(cfg.n_cls, cfg.col_dim) * 0.02)
        self.blocks = nn.ModuleList(Block(cfg.col_dim, cfg.row_heads, cfg.ff_factor) for _ in range(cfg.row_blocks))

    def _rot_weights(self, m, dtype, device):
        key = (m, dtype, device, _stream_key(device),
               tuple(_weight_key(b.attn.kv.weight) for b in self.blocks))
        cache = self.__dict__.setdefault("_rot_cache", OrderedDict())
        hit = cache.get(key)
        if hit is not None:
            cache.move_to_end(key)
            return hit[0]
        H, D = self.blocks[0].attn.n_heads, self.blocks[0].attn.head_dim
        cos, sin = rope_tables(m, D, self.rope_base, torch.float32, device, False)
        W = torch.cat([_rot_bmm_weight(b.attn.kv.weight, cos, sin, H, D, dtype, kv=True)
                       for b in self.blocks], dim=-1).contiguous()
        _rot_cache_put(cache, key, W, W.numel() * W.element_size())
        return W

    def _rope(self, t):
        C = self.n_cls
        return torch.cat([t[:, :, :C], rope(t[:, :, C:], None, self.rope_base, self.rope_interleaved)], dim=2)

    def _can_triton_gather_row(self, dt):
        return (self.n_cls == 4 and bool(self.blocks)
                and dt in (torch.float16, torch.bfloat16)
                and self.blocks[0].attn.head_dim in (16, 32)
                and all(type(b.norm_q) is FoldedRMSNorm and type(b.norm_kv) is FoldedRMSNorm
                        and type(b.norm_ff) is FoldedRMSNorm and b.norm_q.eps == b.norm_kv.eps
                        and not hasattr(b.attn, "q_norm") and b.attn.scaling is None
                        and b.attn.out.bias is None and b.mlp.fc1.bias is None and b.mlp.fc2.bias is None
                        and b.mlp.fc1.weight.shape[0] in (64, 128, 256)
                        for b in self.blocks)
                and _triton.triton_enabled("triton_row")
                and not _triton.any_broken("gather_attn_q4", "out_res_rmsnorm", "mlp_res_rmsnorm"))

    def _run_gather_row_q4(self, kv_all, N, dt):
        """Run all summary RowStage blocks directly on kv_all (m, N, 2*nb*E) via gather_attn_q4."""
        C = self.n_cls
        E = self.cls.shape[-1]
        nb = len(self.blocks)
        s_part = None
        ns = None
        for bi, blk in enumerate(self.blocks):
            if bi == 0:
                s0 = self.cls.to(dt)[None]  # (1, 4, E)
                ns0 = blk.norm_q(s0)
                k_s, v_s = blk.attn.keys_values(ns0)
                q_s = blk.attn.split(blk.attn.q(ns0))
                q_s = q_s.expand(N, -1, -1, -1)
                k_s = k_s.expand(N, -1, -1, -1)
                v_s = v_s.expand(N, -1, -1, -1)
                s_in = self.cls.to(dt).expand(N, C, E).contiguous()
            else:
                k_s, v_s = blk.attn.keys_values(ns)
                q_s = blk.attn.split(blk.attn.q(ns))
                s_in = s_part
            o_g = _triton.gather_attn_q4(q_s, kv_all, k_col_off=(2 * bi) * E, v_col_off=(2 * bi + 1) * E,
                                         ks=k_s, vs=v_s)
            s_part, ns_ff = _triton.out_res_rmsnorm(o_g, s_in, blk.attn.out, blk.norm_ff.eps,
                                                    x_out=None if bi == 0 else s_part, nx_out=ns)
            if bi < nb - 1:
                s_part, ns = _triton.mlp_res_rmsnorm(ns_ff, s_part, blk.mlp.fc1, blk.mlp.fc2,
                                                     self.blocks[bi + 1].norm_q.eps,
                                                     do_norm=True, x_out=s_part, nx_out=ns_ff)
            else:
                s_part = _triton.mlp_res_rmsnorm(ns_ff, s_part, blk.mlp.fc1, blk.mlp.fc2, None,
                                                 do_norm=False, x_out=s_part)
        return s_part

    def forward_mne(self, x_mne, mask=None, *, cn=None):
        """Summary RowStage directly on (m, N, E) fp16/bf16 (contiguous or strided; no N<->m transpose)."""
        m, N, E = x_mne.shape
        C = self.n_cls
        dt = x_mne.dtype
        H, D = self.blocks[0].attn.n_heads, self.blocks[0].attn.head_dim
        nb = len(self.blocks)
        if cn is None:
            cn = self.blocks[0].norm_kv(x_mne).to(dt)
        elif cn.dtype != dt:
            cn = cn.to(dt)
        cn_bmm = (cn if (cn.stride(1) == E and cn.stride(2) == 1
                         and not torch.version.hip and fuse_enabled("bmmview"))
                  else cn.contiguous())
        s_part = self.cls.to(dt).expand(N, C, E)
        if m <= 1024 and m * E * E <= ROTBMM_MAX_MEE and fuse_enabled("rotbmm") and self.rope_interleaved:
            W_all = self._rot_weights(m, dt, x_mne.device)
            if mask is None and m <= 160 and self._can_triton_gather_row(dt):
                kv_all = torch.bmm(cn_bmm, W_all)
                s_part = self._run_gather_row_q4(kv_all, N, dt)
                return s_part.reshape(1, N, C * E)
            if fuse_enabled("rowkvbuf"):
                kv_buf = cn.new_empty(C + m, N, W_all.shape[-1])
                torch.bmm(cn_bmm, W_all, out=kv_buf[C:])
                kv_all = kv_buf.chunk(2 * nb, dim=-1)
                for bi, blk in enumerate(self.blocks):
                    k_s, v_s = blk.attn.keys_values(blk.norm_kv(s_part))
                    k = kv_all[2 * bi].view(C + m, N, H, D).permute(1, 2, 0, 3)
                    v = kv_all[2 * bi + 1].view(C + m, N, H, D).permute(1, 2, 0, 3)
                    k[:, :, :C] = k_s
                    v[:, :, :C] = v_s
                    s_part = blk(s_part, k, v, mask)
                return s_part.reshape(1, N, C * E)
            kv_all = torch.bmm(cn_bmm, W_all).chunk(2 * nb, dim=-1)
            for bi, blk in enumerate(self.blocks):
                k_c = kv_all[2 * bi].view(m, N, H, D).permute(1, 2, 0, 3)
                v_c = kv_all[2 * bi + 1].view(m, N, H, D).permute(1, 2, 0, 3)
                k_s, v_s = blk.attn.keys_values(blk.norm_kv(s_part))
                s_part = blk(s_part, torch.cat([k_s, k_c], dim=2), torch.cat([v_s, v_c], dim=2), mask)
            return s_part.reshape(1, N, C * E)
        if self.rope_interleaved and _triton.triton_enabled("triton_row") and D in (16, 32, 64, 128):
            cos, sin = rope_tables(m, D, self.rope_base, torch.float32, x_mne.device, False)
            cos, sin = cos.contiguous(), sin.contiguous()
            k_buf = cn.new_empty(N, H, C + m, D)
            v_buf = cn.new_empty(N, H, C + m, D)
            for blk in self.blocks:
                kv_c = blk.attn.kv(cn)  # (m, N, 2*E)
                _triton.rope_perm_kv(kv_c, cos, sin, k_buf[:, :, C:], v_buf[:, :, C:], 0, E)
                k_s, v_s = blk.attn.keys_values(blk.norm_kv(s_part))
                k_buf[:, :, :C] = k_s
                v_buf[:, :, :C] = v_s
                s_part = blk(s_part, k_buf, v_buf, mask)
            return s_part.reshape(1, N, C * E)
        return self.forward(x_mne.transpose(0, 1)[None], None, False)

    def forward(self, cells, d=None, has_padding=None, return_cells=False):
        B, n, m, E = cells.shape
        C = self.n_cls
        mask = None
        # Training supplies the exact decision from CPU metadata. Other callers
        # retain the original automatic padding detection.
        if d is not None and (bool((d < m).any()) if has_padding is None else has_padding):
            valid = torch.arange(m, device=cells.device)[None] < d.to(cells.device)[:, None]  # (B, m)
            valid = torch.cat([torch.ones(B, C, dtype=torch.bool, device=cells.device), valid], 1)
            mask = valid[:, None, None, None, :].expand(B, n, 1, 1, C + m).reshape(B * n, 1, 1, C + m)
        if (self.mode == "summary" and not return_cells and not self.training
                and not torch.is_grad_enabled() and cells.is_cuda
                and torch.is_autocast_enabled("cuda") and fuse_enabled("rowsum")):
            cells_flat = cells.reshape(B * n, m, E)
            summary = self.cls.to(cells.dtype).expand(B * n, C, E)
            shared_norm = all(type(b.norm_kv) is FoldedRMSNorm and b.norm_kv.eps == self.blocks[0].norm_kv.eps
                              for b in self.blocks)
            if (shared_norm and self.rope_interleaved and fuse_enabled("rotbmm") and self.blocks
                    and B * n >= 256 and m >= 2 and m * E * E <= ROTBMM_MAX_MEE):
                dt = torch.get_autocast_dtype("cuda")
                W_all = self._rot_weights(m, dt, cells.device)
                H, D = self.blocks[0].attn.n_heads, self.blocks[0].attn.head_dim
                nb, N = len(self.blocks), B * n
                step = min(SDPA_MAX_BATCH, max(256, (1 << 29) // max(1, m * nb * E * 2)))
                parts = []
                use_q4 = (mask is None and m <= 160 and B * n * m >= _triton.triton_min_cells()
                          and self._can_triton_gather_row(dt))
                for i in range(0, N, step):
                    i1 = min(N, i + step)
                    ni = i1 - i
                    cn = self.blocks[0].norm_kv(cells_flat[i:i1]).to(dt)
                    s_part = summary[i:i1]
                    mi = None if mask is None else mask[i:i1]
                    if use_q4:
                        kv_all = torch.bmm(_batch_t(cn), W_all)
                        parts.append(self._run_gather_row_q4(kv_all, ni, dt))
                        continue
                    if fuse_enabled("rowkvbuf"):
                        # The cell keys/values go straight into rows C: of one buffer whose first C rows take each
                        # block's summary keys/values: no per-block concatenation copy of the m cell keys.
                        kv_buf = cn.new_empty(C + m, ni, W_all.shape[-1])
                        torch.bmm(_batch_t(cn), W_all, out=kv_buf[C:])
                        kv_all = kv_buf.chunk(2 * nb, dim=-1)
                        for bi, blk in enumerate(self.blocks):
                            k_s, v_s = blk.attn.keys_values(blk.norm_kv(s_part))
                            k = kv_all[2 * bi].view(C + m, ni, H, D).permute(1, 2, 0, 3)
                            v = kv_all[2 * bi + 1].view(C + m, ni, H, D).permute(1, 2, 0, 3)
                            k[:, :, :C] = k_s
                            v[:, :, :C] = v_s
                            s_part = blk(s_part, k, v, mi)
                        parts.append(s_part)
                        continue
                    kv_all = torch.bmm(_batch_t(cn), W_all).chunk(2 * nb, dim=-1)
                    for bi, blk in enumerate(self.blocks):
                        k_c = kv_all[2 * bi].view(m, ni, H, D).permute(1, 2, 0, 3)
                        v_c = kv_all[2 * bi + 1].view(m, ni, H, D).permute(1, 2, 0, 3)
                        k_s, v_s = blk.attn.keys_values(blk.norm_kv(s_part))
                        s_part = blk(s_part, torch.cat([k_s, k_c], dim=2), torch.cat([v_s, v_c], dim=2), mi)
                    parts.append(s_part)
                return (parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)).reshape(B, n, C * E)
            cells_norm = self.blocks[0].norm_kv(cells_flat) if shared_norm else None
            for blk in self.blocks:
                cn = cells_norm if shared_norm else blk.norm_kv(cells_flat)
                k_c, v_c = blk.attn.keys_values(cn)
                k_c = rope(k_c, None, self.rope_base, self.rope_interleaved)
                k_s, v_s = blk.attn.keys_values(blk.norm_kv(summary))
                summary = blk(summary, torch.cat([k_s, k_c], dim=2), torch.cat([v_s, v_c], dim=2), mask)
            return summary.reshape(B, n, C * E)
        x = torch.cat([self.cls.to(cells.dtype).expand(B * n, C, E), cells.reshape(B * n, m, E)], dim=1)
        q_dtype = (torch.get_autocast_dtype(cells.device.type)
                   if torch.is_autocast_enabled(cells.device.type) else cells.dtype)
        tables = rope_tables(m, self.blocks[0].attn.head_dim, self.rope_base, q_dtype, cells.device,
                             self.rope_interleaved) if self.blocks else None
        if x.shape[0] > SDPA_MAX_BATCH:
            parts = []
            for i in range(0, x.shape[0], SDPA_MAX_BATCH):
                mi = None if mask is None else mask[i : i + SDPA_MAX_BATCH]
                parts.append(self._run_blocks(x[i : i + SDPA_MAX_BATCH], tables, mi))
            x = torch.cat(parts, dim=0)
        else:
            x = self._run_blocks(x, tables, mask)
        rows = x[:, :C].reshape(B, n, C * E)
        if return_cells:
            return rows, x[:, C:].reshape(B, n, m, E)
        return rows

    def _run_blocks(self, x, tables, mask):
        C = self.n_cls
        q_rt = (tables, self.rope_interleaved, C)
        for blk in self.blocks:
            if self.mode == "self_attention":
                k, v = blk.keys_values(x)
                x = blk(x, apply_rope_tables(k, tables, self.rope_interleaved, C), v, mask, q_rope_tables=q_rt)
            else:
                # Only C queries: cells stay fixed; summaries also attend to each other.
                k, v = blk.keys_values(x)
                summary = blk(x[:, :C], apply_rope_tables(k, tables, self.rope_interleaved, C), v, mask)
                x = torch.cat([summary, x[:, C:]], dim=1)
        return x


class RowRefinement(_RotaryWeightCache):
    """Temporary summaries, independent broadcast/gather weights per round, final broadcast.

    Each row is processed independently. Feature attention is O(m*K), K=4;
    summaries are discarded before the second column stage and final compression.
    """

    def __init__(self, cfg):
        super().__init__()
        self.rope_base = cfg.rope_base
        self.rope_interleaved = False  # set by LightPFN.folded()
        self.summary = nn.Parameter(torch.randn(4, cfg.col_dim) * 0.02)
        self.broadcast = nn.ModuleList(
            Block(cfg.col_dim, cfg.row_heads, cfg.ff_factor) for _ in range(cfg.row_refine_rounds + 1))
        self.gather = nn.ModuleList(
            Block(cfg.col_dim, cfg.row_heads, cfg.ff_factor) for _ in range(cfg.row_refine_rounds))

    def _rot_weights(self, m, dtype, device):
        ptrs = (tuple(_weight_key(b.attn.q.weight) for b in self.broadcast),
                tuple(_weight_key(g.attn.kv.weight) for g in self.gather))
        key = (m, dtype, device, _stream_key(device), ptrs)
        cache = self.__dict__.setdefault("_rot_cache", OrderedDict())
        hit = cache.get(key)
        if hit is not None:
            cache.move_to_end(key)
            return hit[0]
        H, D = self.broadcast[0].attn.n_heads, self.broadcast[0].attn.head_dim
        cos, sin = rope_tables(m, D, self.rope_base, torch.float32, device, False)
        Wq0 = _rot_bmm_weight(self.broadcast[0].attn.q.weight, cos, sin, H, D, dtype, kv=False)
        W3 = [torch.cat([_rot_bmm_weight(g.attn.kv.weight, cos, sin, H, D, dtype, kv=True),
                         _rot_bmm_weight(b.attn.q.weight, cos, sin, H, D, dtype, kv=False)], dim=-1).contiguous()
              for g, b in zip(self.gather, self.broadcast[1:])]
        entry = (Wq0, W3)
        nbytes = (Wq0.numel() + sum(w.numel() for w in W3)) * Wq0.element_size()
        _rot_cache_put(cache, key, entry, nbytes)
        return entry

    def _run_blocks_rotbmm(self, x, mask, Wq0, W3, dt):
        N, m, E = x.shape
        H, D = self.broadcast[0].attn.n_heads, self.broadcast[0].attn.head_dim
        bc0 = self.broadcast[0]
        ks0, vs0 = bc0.keys_values(self.summary.to(x.dtype)[None])
        ks0, vs0 = ks0.expand(N, -1, -1, -1), vs0.expand(N, -1, -1, -1)
        nx = bc0.norm_q(x).to(dt)
        q0 = torch.bmm(_batch_t(nx), Wq0).view(m, N, H, D).permute(1, 2, 0, 3)
        o = F.scaled_dot_product_attention(q0, ks0.to(q0.dtype), vs0.to(q0.dtype))
        x = x + bc0.attn.out(o.transpose(1, 2).reshape(N, m, E))
        x = x + bc0.mlp(bc0.norm_ff(x))
        s = self.summary.to(x.dtype).expand(N, -1, -1)
        for ga, bc, W_all in zip(self.gather, self.broadcast[1:], W3):
            nx = ga.norm_kv(x).to(dt)
            k_g, v_g, q_b = torch.bmm(_batch_t(nx), W_all).chunk(3, dim=-1)
            s = ga(s, k_g.view(m, N, H, D).permute(1, 2, 0, 3), v_g.view(m, N, H, D).permute(1, 2, 0, 3), mask)
            ks, vs = bc.keys_values(s)
            q_b = q_b.view(m, N, H, D).permute(1, 2, 0, 3)
            o = F.scaled_dot_product_attention(q_b, ks.to(q_b.dtype), vs.to(q_b.dtype))
            x = x + bc.attn.out(o.transpose(1, 2).reshape(N, m, E))
            x = x + bc.mlp(bc.norm_ff(x))
        return x

    def _run_blocks(self, x, s, tables, mask):
        q_rt = (tables, self.rope_interleaved, 0)
        for i, broadcast in enumerate(self.broadcast):
            x = broadcast(x, *broadcast.keys_values(s), q_rope_tables=q_rt)
            if i < len(self.gather):
                gather = self.gather[i]
                k, v = gather.keys_values(x)
                s = gather(s, apply_rope_tables(k, tables, self.rope_interleaved), v, mask)
        return x

    def _can_triton_mne(self, x):
        return (not self.training and not torch.is_grad_enabled() and x.is_cuda
                and torch.is_autocast_enabled("cuda") and x.dtype in (torch.float16, torch.bfloat16)
                and self.rope_interleaved and self.summary.shape[0] == 4
                and x.shape[-1] in (64, 128) and len(self.broadcast) == len(self.gather) + 1
                and self.broadcast[0].attn.head_dim in (16, 32, 64, 128)
                and all(type(g.norm_kv) is FoldedRMSNorm and type(b.norm_q) is FoldedRMSNorm
                        and type(b.norm_ff) is FoldedRMSNorm and g.norm_kv.eps == b.norm_q.eps
                        for g, b in zip(self.gather, self.broadcast[1:]))
                and type(self.broadcast[0].norm_q) is FoldedRMSNorm
                and type(self.broadcast[0].norm_ff) is FoldedRMSNorm
                and all(not hasattr(b.attn, "q_norm") and b.attn.scaling is None
                        and b.attn.q.bias is None and b.attn.out.bias is None
                        and b.mlp.fc1.bias is None and b.mlp.fc2.bias is None
                        and b.mlp.fc1.weight.shape[0] in (64, 128, 256)
                        for b in self.broadcast)
                and _triton.triton_enabled("triton_refine")
                and not _triton.any_broken("bcast_out_res_rmsnorm_k4", "bcast_attn_k4",
                                           "mlp_res_rmsnorm", "rmsnorm_3d", "out_res_rmsnorm"))

    def _can_triton_gather_block(self, ga):
        return (type(ga.norm_q) is FoldedRMSNorm and type(ga.norm_ff) is FoldedRMSNorm
                and not hasattr(ga.attn, "q_norm") and ga.attn.scaling is None
                and ga.attn.out.bias is None and ga.mlp.fc1.bias is None and ga.mlp.fc2.bias is None
                and ga.mlp.fc1.weight.shape[0] in (64, 128, 256)
                and _triton.triton_enabled("triton_row")
                and not _triton.any_broken("gather_attn_q4", "out_res_rmsnorm", "mlp_res_rmsnorm"))

    def forward_mne(self, x_mne, mask=None, *, nx_mne=None, o_buf=None, has_nx=False):
        """In-place RowRefinement on (m, N, E) fp16/bf16 (contiguous or strided) with fused Triton kernels.

        Uses rotbmm for m <= 1024 (fits L2/ROT_CACHE) and single GEMM + in-register RoPE for wide m > 1024
        (e.g. m = 2000, zero rot_cache overhead). Eliminates o_buf via bcast_out_res_rmsnorm_k4 and replaces
        low-Lq FlashAttention gather with gather_attn_q4 for m <= 160.
        """
        m, N, E = x_mne.shape
        dt = x_mne.dtype
        H, D = self.broadcast[0].attn.n_heads, self.broadcast[0].attn.head_dim
        if (nx_mne is None or nx_mne.shape != x_mne.shape or nx_mne.dtype != dt
                or not nx_mne.is_contiguous()):
            nx_mne = torch.empty((m, N, E), device=x_mne.device, dtype=dt)
            has_nx = False
        if not has_nx:
            _triton.rmsnorm_3d(x_mne, self.broadcast[0].norm_q.eps, out=nx_mne)
        use_fused_bcast = D in (16, 32)
        if not use_fused_bcast and (o_buf is None or o_buf.shape != x_mne.shape or o_buf.dtype != dt):
            o_buf = torch.empty((m, N, E), device=x_mne.device, dtype=dt)
        use_rotbmm = m <= 1024 and m * E * E <= ROTBMM_MAX_MEE and fuse_enabled("rotbmm")
        bc0 = self.broadcast[0]
        ks0, vs0 = bc0.keys_values(self.summary.to(dt)[None])
        n_rounds = len(self.gather)
        if use_rotbmm:
            Wq0, W3 = self._rot_weights(m, dt, x_mne.device)
            q0 = torch.bmm(nx_mne, Wq0)
            if use_fused_bcast:
                _triton.bcast_out_res_rmsnorm_k4(q0, ks0, vs0, x_mne, bc0.attn.out, bc0.norm_ff.eps,
                                                 q_col_off=0, x_out=x_mne, nx_out=nx_mne)
                del q0
            else:
                _triton.bcast_attn_k4(q0, ks0, vs0, q_col_off=0, out=o_buf)
                del q0
                _triton.out_res_rmsnorm(o_buf, x_mne, bc0.attn.out, bc0.norm_ff.eps, x_out=x_mne, nx_out=nx_mne)
            _triton.mlp_res_rmsnorm(nx_mne, x_mne, bc0.mlp.fc1, bc0.mlp.fc2,
                                    self.gather[0].norm_kv.eps if n_rounds else None,
                                    do_norm=bool(n_rounds), x_out=x_mne, nx_out=nx_mne)
            use_q4_gather = (mask is None and m <= 160 and D in (16, 32)
                             and all(self._can_triton_gather_block(g) for g in self.gather))
            s = self.summary.to(dt).expand(N, -1, -1)
            ns = None
            for ri, (ga, bc, W_all) in enumerate(zip(self.gather, self.broadcast[1:], W3)):
                kvq = torch.bmm(nx_mne, W_all)
                if use_q4_gather:
                    if ri == 0:
                        qs = ga.attn.split(ga.attn.q(ga.norm_q(self.summary.to(dt)[None]))).expand(N, -1, -1, -1)
                        s_in = s.contiguous()
                    else:
                        qs = ga.attn.split(ga.attn.q(ns if ns is not None else ga.norm_q(s)))
                        s_in = s
                    o_g = _triton.gather_attn_q4(qs, kvq, k_col_off=0, v_col_off=E)
                    s, ns_ff = _triton.out_res_rmsnorm(o_g, s_in, ga.attn.out, ga.norm_ff.eps,
                                                       x_out=None if ri == 0 else s, nx_out=ns)
                    if type(bc.norm_kv) is FoldedRMSNorm:
                        s, ns = _triton.mlp_res_rmsnorm(ns_ff, s, ga.mlp.fc1, ga.mlp.fc2, bc.norm_kv.eps,
                                                        do_norm=True, x_out=s, nx_out=ns_ff)
                        ks, vs = bc.attn.keys_values(ns)
                        if not (ri + 1 < n_rounds and self.gather[ri + 1].norm_q.eps == bc.norm_kv.eps):
                            ns = None
                    else:
                        s = _triton.mlp_res_rmsnorm(ns_ff, s, ga.mlp.fc1, ga.mlp.fc2, None, do_norm=False, x_out=s)
                        ks, vs = bc.keys_values(s)
                        ns = None
                else:
                    k_g = kvq[:, :, :E].view(m, N, H, D).permute(1, 2, 0, 3)
                    v_g = kvq[:, :, E : 2 * E].view(m, N, H, D).permute(1, 2, 0, 3)
                    s = ga(s, k_g, v_g, mask)
                    ks, vs = bc.keys_values(s)
                if use_fused_bcast:
                    _triton.bcast_out_res_rmsnorm_k4(kvq, ks, vs, x_mne, bc.attn.out, bc.norm_ff.eps,
                                                     q_col_off=2 * E, x_out=x_mne, nx_out=nx_mne)
                    del kvq
                else:
                    _triton.bcast_attn_k4(kvq, ks, vs, q_col_off=2 * E, out=o_buf)
                    del kvq
                    _triton.out_res_rmsnorm(o_buf, x_mne, bc.attn.out, bc.norm_ff.eps, x_out=x_mne, nx_out=nx_mne)
                need_next = ri < n_rounds - 1
                next_eps = self.gather[ri + 1].norm_kv.eps if need_next else None
                _triton.mlp_res_rmsnorm(nx_mne, x_mne, bc.mlp.fc1, bc.mlp.fc2, next_eps,
                                        do_norm=need_next, x_out=x_mne, nx_out=nx_mne)
            return x_mne
        cos, sin = rope_tables(m, D, self.rope_base, torch.float32, x_mne.device, False)
        cos, sin = cos.contiguous(), sin.contiguous()
        q0 = F.linear(nx_mne, bc0.attn.q.weight if bc0.attn.q.weight.dtype == dt else bc0.attn.q.weight.to(dt))
        if use_fused_bcast:
            _triton.bcast_out_res_rmsnorm_k4(q0, ks0, vs0, x_mne, bc0.attn.out, bc0.norm_ff.eps,
                                             q_col_off=0, x_out=x_mne, nx_out=nx_mne, cos=cos, sin=sin)
            del q0
        else:
            _triton.bcast_attn_k4(q0, ks0, vs0, q_col_off=0, out=o_buf, cos=cos, sin=sin)
            del q0
            _triton.out_res_rmsnorm(o_buf, x_mne, bc0.attn.out, bc0.norm_ff.eps, x_out=x_mne, nx_out=nx_mne)
        _triton.mlp_res_rmsnorm(nx_mne, x_mne, bc0.mlp.fc1, bc0.mlp.fc2,
                                self.gather[0].norm_kv.eps if n_rounds else None,
                                do_norm=bool(n_rounds), x_out=x_mne, nx_out=nx_mne)
        s = self.summary.to(dt).expand(N, -1, -1)
        k_g = x_mne.new_empty(N, H, m, D)
        v_g = x_mne.new_empty(N, H, m, D)
        for ri, (ga, bc) in enumerate(zip(self.gather, self.broadcast[1:])):
            w_kvq = _triton.cached_kvq_weight(ga.attn.kv.weight, bc.attn.q.weight)
            if w_kvq.dtype != dt:
                w_kvq = w_kvq.to(dt)
            kvq = F.linear(nx_mne, w_kvq)
            _triton.rope_perm_kv(kvq, cos, sin, k_g, v_g, 0, E)
            s = ga(s, k_g, v_g, mask)
            ks, vs = bc.keys_values(s)
            if use_fused_bcast:
                _triton.bcast_out_res_rmsnorm_k4(kvq, ks, vs, x_mne, bc.attn.out, bc.norm_ff.eps,
                                                 q_col_off=2 * E, x_out=x_mne, nx_out=nx_mne, cos=cos, sin=sin)
                del kvq
            else:
                _triton.bcast_attn_k4(kvq, ks, vs, q_col_off=2 * E, out=o_buf, cos=cos, sin=sin)
                del kvq
                _triton.out_res_rmsnorm(o_buf, x_mne, bc.attn.out, bc.norm_ff.eps, x_out=x_mne, nx_out=nx_mne)
            need_next = ri < n_rounds - 1
            next_eps = self.gather[ri + 1].norm_kv.eps if need_next else None
            _triton.mlp_res_rmsnorm(nx_mne, x_mne, bc.mlp.fc1, bc.mlp.fc2, next_eps,
                                    do_norm=need_next, x_out=x_mne, nx_out=nx_mne)
        return x_mne

    def forward(self, cells, d=None, has_padding=None):
        B, n, m, E = cells.shape
        x = cells.contiguous().view(B * n, m, E)
        mask = None
        if d is not None and (bool((d < m).any()) if has_padding is None else has_padding):
            valid = torch.arange(m, device=cells.device)[None] < d.to(cells.device)[:, None]
            mask = valid[:, None, None, None, :].expand(B, n, 1, 1, m).reshape(B * n, 1, 1, m)
        if B * n * m >= 4096 and m >= 2 and self._can_triton_mne(x):
            N = x.shape[0]
            step = _refine_chunk_rows(N, m, E, cells.device)
            if N <= step:
                xm = x.transpose(0, 1).contiguous()
                self.forward_mne(xm, mask)
                return xm.transpose(0, 1).reshape(B, n, m, E)
            parts = []
            for i in range(0, N, step):
                xm = x[i : i + step].transpose(0, 1).contiguous()
                mi = None if mask is None else mask[i : i + step]
                self.forward_mne(xm, mi)
                parts.append(xm.transpose(0, 1).contiguous())
            return torch.cat(parts, dim=0).reshape(B, n, m, E)
        if (not self.training and not torch.is_grad_enabled() and cells.is_cuda
                and torch.is_autocast_enabled("cuda") and self.rope_interleaved and fuse_enabled("rotbmm")
                and B * n >= 256 and m >= 2 and m * E * E <= ROTBMM_MAX_MEE
                and len(self.broadcast) == len(self.gather) + 1
                and all(type(g.norm_kv) is FoldedRMSNorm and type(b.norm_q) is FoldedRMSNorm
                        and g.norm_kv.eps == b.norm_q.eps
                        for g, b in zip(self.gather, self.broadcast[1:]))
                and all(not hasattr(b.attn, "q_norm") and b.attn.scaling is None for b in self.broadcast)):
            dt = torch.get_autocast_dtype("cuda")
            Wq0, W3 = self._rot_weights(m, dt, cells.device)
            N = x.shape[0]
            step = min(SDPA_MAX_BATCH, max(256, (1 << 29) // max(1, m * E * 3)))
            if N <= step:
                x = self._run_blocks_rotbmm(x, mask, Wq0, W3, dt)
            else:
                parts = [self._run_blocks_rotbmm(x[i : i + step], None if mask is None else mask[i : i + step],
                                                 Wq0, W3, dt)
                         for i in range(0, N, step)]
                x = torch.cat(parts, dim=0)
            return x.reshape(B, n, m, E)
        s = self.summary.to(cells.dtype).expand(B * n, -1, -1)
        q_dtype = (torch.get_autocast_dtype(cells.device.type)
                   if torch.is_autocast_enabled(cells.device.type) else cells.dtype)
        tables = rope_tables(m, self.broadcast[0].attn.head_dim, self.rope_base, q_dtype, cells.device,
                             self.rope_interleaved)
        if x.shape[0] > SDPA_MAX_BATCH:
            parts = []
            for i in range(0, x.shape[0], SDPA_MAX_BATCH):
                mi = None if mask is None else mask[i : i + SDPA_MAX_BATCH]
                parts.append(self._run_blocks(x[i : i + SDPA_MAX_BATCH], s[i : i + SDPA_MAX_BATCH], tables, mi))
            x = torch.cat(parts, dim=0)
        else:
            x = self._run_blocks(x, s, tables, mask)
        return x.reshape(B, n, m, E)

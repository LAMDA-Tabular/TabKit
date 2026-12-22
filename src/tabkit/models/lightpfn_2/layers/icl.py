# Adapted from LightPFN 2.0.1 (Apache-2.0); see ../NOTICE.
"""Row-context attention, including the streaming anchor implementation."""

import os

import torch
import torch.nn.functional as F
from torch import nn

from ....modeling_outputs import record_query_layer
from ....nn.attention import SDPA_MAX_BATCH
from ..._lightpfn_shared.layers import (
    FoldedRMSNorm,
    OrthogonalEmbedding,
    fuse_enabled,
)
from . import _triton_ops as _triton
from . import blocks as _layers
from .blocks import (
    Block,
    HedgehogBlock,
    HybridHeadBlock,
    ISABBlock,
)


def _stratified_anchor_perm(B, n, K, device, y_order=None, training=False, anchor_seed=None):
    """GPU-native, zero-sync stratified row permutation for anchor-hub ICL.

    Groups rows by class (classification) or target value (regression) with random intra-class order,
    then maps position p to target rank ~= frac(p * phi) * n using exact 32-bit golden-ratio arithmetic
    (double argsort) so every contiguous K-row window has low-discrepancy class or quantile stratification, including cyclic windows.
    Deterministic at inference (fixed CPU generator seed 0, or explicit per-member anchor_seed for batch-size
    invariance across estimator groupings).
    """
    if training:
        u = torch.rand((B, n), device=device, dtype=torch.float32)
    elif anchor_seed is None:
        gen = torch.Generator(device="cpu").manual_seed(0)
        u = torch.rand((B, n), generator=gen, dtype=torch.float32).to(device)
    else:
        seeds = (anchor_seed,) * B if isinstance(anchor_seed, int) else tuple(anchor_seed)
        if len(seeds) != B:
            raise ValueError(f"anchor_seed length {len(seeds)} != batch size {B}")
        u = torch.stack([
            torch.rand((n,), generator=torch.Generator(device="cpu").manual_seed(int(s)), dtype=torch.float32)
            for s in seeds
        ], dim=0).to(device)
    if y_order is not None:
        if y_order.is_floating_point():
            key = y_order.float() + u * 1e-6
        else:
            key = y_order.float() + u * 0.999
        base = torch.argsort(key, dim=1)
    else:
        base = torch.argsort(u, dim=1)
    # Exact int64 golden-ratio Kronecker sequence: rank_of_pos[p] ~= frac(p * phi) * n for all n < 2^32.
    # Double argsort puts rank frac(p * phi) at position p, so every contiguous K-window (and cyclic roll)
    # covers all classes/quantiles uniformly even when n is not a multiple of K.
    pos = torch.arange(n, device=device, dtype=torch.int64)
    frac_key = (pos * 2654435769) & 0xFFFFFFFF  # round(((sqrt(5) - 1) / 2) * 2^32)
    rank_of_pos = torch.argsort(torch.argsort(frac_key))
    perm = base[:, rank_of_pos]
    inv = torch.argsort(perm, dim=1)
    return perm, inv


ICL_STREAM_BYTES = 1 << 30  # LowmemICLStream from this size of the fp32 ICL rows (~500k rows of the 27.5M model)


class LowmemICLStream:
    """The hybrid_ha context of ICLStage for n > K rows with one fp32 buffer of the rows (B, T + n, D) as the only
    O(n * dim) state. The rows (with their label embedding) arrive in context order, chunk by chunk, and go straight
    to their permuted place: neither the encoder rows nor their fp32 copy ever exist whole. The anchor rotation
    moves the rows in place, the blocks overwrite their input (Block.anchor_ctx_inplace,
    HedgehogBlock.forward_inplace), and the normalized output is gathered back into context order in chunks that a
    caller can turn directly into decoder keys (finish(row_fn)). Same operations per row as the branch of
    ICLStage.context."""

    def __init__(self, icl, y_slots, y_order, K, anchor_seed, n):
        self.icl, self.y_slots, self.K, self.n = icl, y_slots, K, n
        order_key = y_slots if y_order is None else y_order
        perm, self.inv = _stratified_anchor_perm(order_key.shape[0], n, K, order_key.device, order_key,
                                                 training=False, anchor_seed=anchor_seed)
        del perm
        self.x, self.filled = None, 0

    def add(self, r, label=None):
        """r (B, c, D): the next c rows of the context; label (B, c, D): their label embedding (regression)."""
        icl, (B, c, D) = self.icl, r.shape
        T, i = icl.thinking.shape[0], self.filled
        dtype = torch.float32 if r.dtype == torch.float16 else r.dtype  # the fp32 residual stream of context()
        if self.x is None:
            self.x = r.new_empty(B, T + self.n, D, dtype=dtype)
            self.x[:, :T] = icl.thinking.to(dtype)
        rows = r.to(dtype) + (icl.y_emb(self.y_slots[:, i : i + c]) if label is None else label.to(dtype))
        pos = self.inv[:, i : i + c] + T
        for b in range(B):
            self.x[b].index_copy_(0, pos[b], rows[b])
        self.filled = i + c

    def finish(self, row_fn=None):
        """Run the blocks. Returns (out, icl_kv): out is the normalized rows (B, n, D), or, with row_fn, the rows
        of row_fn(normalized chunk (B, c, D)) -> (B, H, c, d), as one (B, H, n, d)."""
        icl, K, n, x = self.icl, self.K, self.n, self.x
        self.x = None
        assert self.filled == n
        B, T, D = x.shape[0], icl.thinking.shape[0], x.shape[-1]
        hub_len = T + K
        icl_kv = []
        n_anchor = 0
        for blk in icl.blocks:
            if isinstance(blk, HedgehogBlock):
                st = blk.build_state_rows(x)
                x = blk.forward_inplace(x, *st)
                icl_kv.append(st)
            else:
                hub_start = (n_anchor * K) % n if (icl.anchor_rotate and n_anchor > 0) else 0
                n_anchor += 1
                x, state = icl._anchor_block(blk, x, hub_len, hub_start, T)
                icl_kv.append(state)
        idx = self.inv  # logical hub rotation never physically shifts data rows in x
        step = max(_layers.ICL_CHUNK_MIN_ROWS, _layers.ICL_CHUNK_TOKENS // max(1, B))
        out = None
        for i in range(0, n, step):
            h = icl.norm(torch.gather(x[:, T:], 1, idx[:, i : i + step, None].expand(-1, -1, D)))
            if row_fn is None:
                if out is None:
                    out = h.new_empty(B, n, h.shape[-1])
                out[:, i : i + step] = h
            else:
                k = row_fn(h).transpose(1, 2)  # (B, c, H, d), the row order of the projection
                if out is None:
                    out = k.new_empty(B, n, *k.shape[2:])
                out[:, i : i + step] = k
        return (out if row_fn is None else out.transpose(1, 2)), icl_kv


class ICLStage(nn.Module):
    row_attention = None

    def _anchor_block(self, block, x, length, start, thinking):
        if self.row_attention is not None:
            return block.anchor_ctx_inplace(
                x, length, hub_start=start, n_thinking=thinking,
                policy=self.row_attention, kv_heads=self.kv_heads_test,
            )
        x, k, v = block.anchor_ctx_inplace(x, length, hub_start=start, n_thinking=thinking)
        return x, (k[:, :self.kv_heads_test].contiguous(), v[:, :self.kv_heads_test].contiguous())

    def _selected_dense(self, rows, *, valid=None, lengths=None):
        # The linear Hedgehog layers keep their own sufficient statistics.
        cache = []
        mask = None if valid is None else valid[:, None, None, :]
        for block in self.blocks:
            if isinstance(block, HedgehogBlock):
                state = block.build_state(rows, valid_mask=valid)
                rows = block(rows, *state)
            else:
                rows, state = block.selected_context(
                    rows, self.row_attention, self.kv_heads_test, mask=mask, lengths=lengths,
                )
            cache.append(state)
        return self.norm(rows[:, self.thinking.shape[0]:]), cache

    def __init__(self, cfg):
        super().__init__()
        D = cfg.icl_dim
        self.mode = cfg.icl_mode
        self.n_latents = cfg.icl_n_latents
        self.anchor_rotate = cfg.icl_anchor_rotate
        self.kv_heads_test = cfg.icl_kv_heads_test
        self.y_emb = OrthogonalEmbedding(cfg.label_slots, D)
        self.thinking = nn.Parameter(torch.randn(cfg.n_thinking, D) * 0.02)
        if self.mode in ("latent", "isab"):
            self.latents = nn.Parameter(torch.randn(cfg.icl_n_latents, D) * 0.02)
        depth = cfg.icl_blocks - cfg.icl_drop_blocks
        self.hybrid_layers = ()
        if self.mode == "isab":
            self.blocks = nn.ModuleList(
                ISABBlock(D, cfg.icl_heads, cfg.ff_factor, scaling=True,
                          ff_hidden=D * cfg.ff_factor - (cfg.icl_ff_reallocation if i == depth - 1 else 0))
                for i in range(depth))
        elif self.mode == "hedgehog":
            self.blocks = nn.ModuleList(
                HedgehogBlock(D, cfg.icl_heads, cfg.ff_factor, feat_dim=cfg.icl_n_latents,
                              ff_hidden=D * cfg.ff_factor - (cfg.icl_ff_reallocation if i == depth - 1 else 0))
                for i in range(depth))
        elif self.mode == "hybrid_ha":
            if cfg.icl_hybrid_layers:
                h_layers = tuple(sorted(set(cfg.icl_hybrid_layers)))
            elif depth <= 4:
                h_layers = (0,)
            elif depth <= 8:
                h_layers = (0, depth // 2)
            else:
                h_layers = (0, depth // 3, (2 * depth) // 3)
            if any(i < 0 or i >= depth for i in h_layers):
                raise ValueError(f"icl_hybrid_layers {h_layers} out of range for depth {depth}")
            self.hybrid_layers = h_layers
            h_set = set(h_layers)
            self.blocks = nn.ModuleList(
                (HedgehogBlock(D, cfg.icl_heads, cfg.ff_factor, feat_dim=cfg.icl_hedgehog_dim,
                               ff_hidden=D * cfg.ff_factor - (cfg.icl_ff_reallocation if i == depth - 1 else 0))
                 if i in h_set else
                 Block(D, cfg.icl_heads, cfg.ff_factor, scaling=True,
                       ff_hidden=D * cfg.ff_factor - (cfg.icl_ff_reallocation if i == depth - 1 else 0)))
                for i in range(depth))
        elif self.mode == "head_hybrid":
            if cfg.icl_hybrid_layers:
                h_layers = tuple(sorted(set(cfg.icl_hybrid_layers)))
            elif depth >= 3:
                h_layers = tuple(range(1, depth - 1, 2))  # depth 7 -> (1, 3, 5); keeps layer 0 & last 100% sharp
            else:
                h_layers = (depth - 1,)
            if any(i < 0 or i >= depth for i in h_layers):
                raise ValueError(f"icl_hybrid_layers {h_layers} out of range for depth {depth}")
            self.hybrid_layers = h_layers
            h_set = set(h_layers)
            self.blocks = nn.ModuleList(
                (HybridHeadBlock(D, cfg.icl_heads, cfg.ff_factor, n_hedgehog_heads=cfg.icl_hedgehog_heads,
                                 feat_dim=cfg.icl_hedgehog_dim,
                                 ff_hidden=D * cfg.ff_factor - (cfg.icl_ff_reallocation if i == depth - 1 else 0))
                 if i in h_set else
                 Block(D, cfg.icl_heads, cfg.ff_factor, scaling=True,
                       ff_hidden=D * cfg.ff_factor - (cfg.icl_ff_reallocation if i == depth - 1 else 0)))
                for i in range(depth))
        else:
            self.blocks = nn.ModuleList(
                Block(D, cfg.icl_heads, cfg.ff_factor, scaling=True,
                      ff_hidden=D * cfg.ff_factor - (cfg.icl_ff_reallocation if i == depth - 1 else 0))
                for i in range(depth))
        self.norm = nn.RMSNorm(D)
        hub_len = cfg.n_thinking + cfg.icl_n_latents
        for blk in self.blocks:
            blk._icl_kv_heads = cfg.icl_kv_heads_test
            blk._icl_hub_len = hub_len

    def _effective_anchors(self, anchor_k=None):
        if anchor_k is not None:
            return max(2, int(anchor_k))
        if not self.training:
            env = os.environ.get("LIGHTPFN_ICL_ANCHORS")
            if env:
                return max(2, int(env))
        return self.n_latents

    def context(self, r, y_slots, label=None, y_order=None, *, anchor_seed=None, anchor_k=None):
        if self.mode == "hybrid_ha" or self.row_attention is not None:
            K = self._effective_anchors(anchor_k)
            if self.lowmem_context(r.shape[1], anchor_k=anchor_k):
                return self._hybrid_anchor_context_lowmem(r, label, y_slots, y_order, K, anchor_seed)
        if not self.training and r.dtype == torch.float16:
            r = r.float()  # keep the ICL residual stream in fp32 (tiny vs cell stages)
        B, n, D = r.shape
        T = self.thinking.shape[0]
        label = self.y_emb(y_slots) if label is None else label.to(r.dtype)
        x_ctx = r + label
        if self.row_attention is not None:
            return self._selected_dense(torch.cat([self.thinking.to(r.dtype).expand(B, -1, -1), x_ctx], 1))
        if self.mode == "latent":
            z = self.latents.to(r.dtype).expand(B, -1, -1)
            icl_kv = []
            for blk in self.blocks:
                kv_all = blk.keys_values(torch.cat([z, x_ctx], dim=1))
                z = blk(z, *kv_all)
                kz, vz = blk.keys_values(z)
                x_ctx = blk(x_ctx, kz, vz)
                icl_kv.append((kz.contiguous(), vz.contiguous()))
            return self.norm(x_ctx), icl_kv
        if self.mode == "isab":
            z = self.latents.to(r.dtype).expand(B, -1, -1)
            icl_kv = []
            for blk in self.blocks:
                z = blk.gather(z, x_ctx)
                kz, vz = blk.bcast_kv(z)
                x_ctx = blk.broadcast(x_ctx, kz, vz)
                icl_kv.append((kz.contiguous(), vz.contiguous()))
            return self.norm(x_ctx), icl_kv
        if self.mode == "hedgehog":
            x = torch.cat([self.thinking.to(r.dtype).expand(B, -1, -1), x_ctx], dim=1)
            icl_kv = []
            for blk in self.blocks:
                st = blk.build_state(x)
                x = blk(x, *st)
                icl_kv.append(st)
            return self.norm(x[:, T:]), icl_kv
        if self.mode == "hybrid_ha":
            K = self._effective_anchors(anchor_k)
            if n > K:
                order_key = y_slots if y_order is None else y_order
                perm, inv = _stratified_anchor_perm(B, n, K, r.device, order_key, training=self.training,
                                                    anchor_seed=anchor_seed)
                x_ctx = torch.gather(x_ctx, 1, perm[:, :, None].expand(B, n, D))
                x = torch.cat([self.thinking.to(r.dtype).expand(B, -1, -1), x_ctx], dim=1)
                hub_len = T + K
                icl_kv = []
                n_anchor = 0
                for blk in self.blocks:
                    if isinstance(blk, HedgehogBlock):
                        st = blk.build_state(x)
                        x = blk(x, *st)
                        icl_kv.append(st)
                    else:
                        if self.anchor_rotate and n_anchor > 0:
                            x = torch.cat([x[:, :T], torch.roll(x[:, T:], -K, dims=1)], dim=1)
                        n_anchor += 1
                        x, k_hub, v_hub = blk.forward_anchor_ctx(x, hub_len)
                        if not self.training:
                            k_hub = k_hub[:, : self.kv_heads_test].contiguous()
                            v_hub = v_hub[:, : self.kv_heads_test].contiguous()
                        icl_kv.append((k_hub, v_hub))
                h = self.norm(x[:, T:])
                if self.anchor_rotate and n_anchor > 1:
                    h = torch.roll(h, (n_anchor - 1) * K, dims=1)
                h = torch.gather(h, 1, inv[:, :, None].expand(B, n, D))
                return h, icl_kv
            x = torch.cat([self.thinking.to(r.dtype).expand(B, -1, -1), x_ctx], dim=1)
            icl_kv = []
            for blk in self.blocks:
                if isinstance(blk, HedgehogBlock):
                    st = blk.build_state(x)
                    x = blk(x, *st)
                    icl_kv.append(st)
                else:
                    x, k, v = blk.forward_self(x)
                    if not self.training:
                        k, v = k[:, : self.kv_heads_test].contiguous(), v[:, : self.kv_heads_test].contiguous()
                    icl_kv.append((k, v))
            return self.norm(x[:, T:]), icl_kv
        if self.mode == "head_hybrid":
            K = self._effective_anchors(anchor_k)
            if n > K:
                order_key = y_slots if y_order is None else y_order
                perm, inv = _stratified_anchor_perm(B, n, K, r.device, order_key, training=self.training,
                                                    anchor_seed=anchor_seed)
                x_ctx = torch.gather(x_ctx, 1, perm[:, :, None].expand(B, n, D))
                x = torch.cat([self.thinking.to(r.dtype).expand(B, -1, -1), x_ctx], dim=1)
                hub_len = T + K
                icl_kv = []
                for li, blk in enumerate(self.blocks):
                    if self.anchor_rotate and li > 0:
                        x = torch.cat([x[:, :T], torch.roll(x[:, T:], -K, dims=1)], dim=1)
                    if isinstance(blk, HybridHeadBlock):
                        x, (k_hub, v_hub, kv_st, k_mean) = blk.forward_ctx(x, hub_len)
                        if not self.training:
                            k_hub = k_hub[:, : self.kv_heads_test].contiguous()
                            v_hub = v_hub[:, : self.kv_heads_test].contiguous()
                        icl_kv.append((k_hub, v_hub, kv_st, k_mean))
                    else:
                        x, k_hub, v_hub = blk.forward_anchor_ctx(x, hub_len)
                        if not self.training:
                            k_hub = k_hub[:, : self.kv_heads_test].contiguous()
                            v_hub = v_hub[:, : self.kv_heads_test].contiguous()
                        icl_kv.append((k_hub, v_hub))
                h = self.norm(x[:, T:])
                if self.anchor_rotate and len(self.blocks) > 1:
                    h = torch.roll(h, (len(self.blocks) - 1) * K, dims=1)
                h = torch.gather(h, 1, inv[:, :, None].expand(B, n, D))
                return h, icl_kv
            x = torch.cat([self.thinking.to(r.dtype).expand(B, -1, -1), x_ctx], dim=1)
            icl_kv = []
            for blk in self.blocks:
                if isinstance(blk, HybridHeadBlock):
                    x, (k, v, kv_st, k_mean) = blk.forward_ctx(x, None)
                    if not self.training:
                        k = k[:, : self.kv_heads_test].contiguous()
                        v = v[:, : self.kv_heads_test].contiguous()
                    icl_kv.append((k, v, kv_st, k_mean))
                else:
                    x, k, v = blk.forward_self(x)
                    if not self.training:
                        k, v = k[:, : self.kv_heads_test].contiguous(), v[:, : self.kv_heads_test].contiguous()
                    icl_kv.append((k, v))
            return self.norm(x[:, T:]), icl_kv
        if self.mode == "anchor":
            K = self._effective_anchors(anchor_k)
            if n > K:
                order_key = y_slots if y_order is None else y_order
                perm, inv = _stratified_anchor_perm(B, n, K, r.device, order_key, training=self.training,
                                                    anchor_seed=anchor_seed)
                x_ctx = torch.gather(x_ctx, 1, perm[:, :, None].expand(B, n, D))
                x = torch.cat([self.thinking.to(r.dtype).expand(B, -1, -1), x_ctx], dim=1)
                hub_len = T + K
                icl_kv = []
                for li, blk in enumerate(self.blocks):
                    if self.anchor_rotate and li > 0:
                        x = torch.cat([x[:, :T], torch.roll(x[:, T:], -K, dims=1)], dim=1)
                    x, k_hub, v_hub = blk.forward_anchor_ctx(x, hub_len)
                    if not self.training:
                        k_hub = k_hub[:, : self.kv_heads_test].contiguous()
                        v_hub = v_hub[:, : self.kv_heads_test].contiguous()
                    icl_kv.append((k_hub, v_hub))
                h = self.norm(x[:, T:])
                if self.anchor_rotate and len(self.blocks) > 1:
                    h = torch.roll(h, (len(self.blocks) - 1) * K, dims=1)
                h = torch.gather(h, 1, inv[:, :, None].expand(B, n, D))
                return h, icl_kv
        # Default "dense" (and "anchor" when n <= K: exact dense attention)
        x = torch.cat([self.thinking.to(r.dtype).expand(B, -1, -1), x_ctx], dim=1)
        icl_kv = []
        for blk in self.blocks:
            x, k, v = blk.forward_self(x)
            if not self.training:  # the cache keeps only the heads test rows read
                k, v = k[:, : self.kv_heads_test].contiguous(), v[:, : self.kv_heads_test].contiguous()
            icl_kv.append((k, v))
        return self.norm(x[:, T:]), icl_kv

    def _hybrid_anchor_context_lowmem(self, r, label, y_slots, y_order, K, anchor_seed):
        """Inference hybrid_ha context for n > K with O(n * dim) memory: the same operations per row as the
        branch in context(), but the permuted residual stream is built chunk by chunk in one buffer (no fp32 copy of
        the rows, label embedding or their sum), the anchor rotation copies into one new buffer instead of roll +
        cat, the blocks overwrite their input chunk by chunk (Block.anchor_ctx_inplace,
        HedgehogBlock.forward_inplace), and the final roll and inverse permutation are one gather.
        LIGHTPFN_FUSE_DISABLE=iclchunk restores the branch."""
        B, n, D = r.shape
        T = self.thinking.shape[0]
        dtype = torch.float32 if r.dtype == torch.float16 else r.dtype  # the fp32 residual stream of context()
        order_key = y_slots if y_order is None else y_order
        perm, inv = _stratified_anchor_perm(B, n, K, r.device, order_key, training=False, anchor_seed=anchor_seed)
        x = r.new_empty(B, T + n, D, dtype=dtype)
        x[:, :T] = self.thinking.to(dtype)
        # x[:, T:] = (r.float() + label)[perm]: the same elementwise operations, per chunk of permuted rows
        step = max(_layers.ICL_CHUNK_MIN_ROWS, _layers.ICL_CHUNK_TOKENS // max(1, B))
        for i in range(0, n, step):
            p = perm[:, i : i + step]
            rc = torch.gather(r, 1, p[:, :, None].expand(-1, -1, D)).to(dtype)
            lc = (self.y_emb(torch.gather(y_slots, 1, p)) if label is None
                  else torch.gather(label, 1, p[:, :, None].expand(-1, -1, D)).to(dtype))
            x[:, T + i : T + i + p.shape[1]] = rc + lc
            del rc, lc
        del perm
        hub_len = T + K
        icl_kv = []
        n_anchor = 0
        for blk in self.blocks:
            if isinstance(blk, HedgehogBlock):
                st = blk.build_state_rows(x)
                x = blk.forward_inplace(x, *st)
                icl_kv.append(st)
            else:
                hub_start = (n_anchor * K) % n if (self.anchor_rotate and n_anchor > 0) else 0
                n_anchor += 1
                x, state = self._anchor_block(blk, x, hub_len, hub_start, T)
                icl_kv.append(state)
        h = torch.gather(x[:, T:], 1, inv[:, :, None].expand(B, n, D))
        del x
        return self.norm(h), icl_kv

    def stream_context(self, B, n, *, anchor_k=None):
        """Whether the encoder hands its rows to a LowmemICLStream: only when the fp32 rows of the ICL are large. Below
        that the plain lowmem context is as memory-safe and slightly faster (no scatter, no in-place rotation)."""
        return self.lowmem_context(n, anchor_k=anchor_k) and 4 * B * n * self.thinking.shape[1] >= ICL_STREAM_BYTES

    def lowmem_context(self, n, *, anchor_k=None):
        """Whether context() of n rows takes the low-memory path (see context)."""
        if self.row_attention is not None:
            return self.mode in ("hybrid_ha", "anchor") and n > self._effective_anchors(anchor_k)
        return (self.mode == "hybrid_ha" and n > self._effective_anchors(anchor_k) and not self.training
                and not torch.is_grad_enabled() and fuse_enabled("iclchunk")
                and all(isinstance(b, (Block, HedgehogBlock)) for b in self.blocks))

    def _query_triton_chained(self, x, icl_kv):
        """In-place chained Triton ICL query: eliminates per-block residual clones and fuses each block's
        residual-add + next-block RMSNorm into one res_add_rmsnorm_f32_f16 kernel."""
        dt = torch.get_autocast_dtype("cuda")
        blks = self.blocks
        nb = len(blks)
        kv_h = self.kv_heads_test
        nx = None
        for bi, (blk, kv) in enumerate(zip(blks, icl_kv)):
            if isinstance(blk, HedgehogBlock):
                x = blk(x, kv[0], kv[1])
                record_query_layer(blk, x)
                nx = None
                continue
            a = blk.attn
            if nx is None:
                nx = _triton.rmsnorm_f32_to_f16(x, blk.norm_q.eps, dt)
            q = blk._icl_q_proj(nx, kv[0].shape[2])
            if self.row_attention is not None:
                o4 = self.row_attention.replay(q, kv)
            else:
                k, v = kv[0][:, :kv_h], kv[1][:, :kv_h]
                if k.dtype != q.dtype:
                    k = k.to(q.dtype)
                if v.dtype != q.dtype:
                    v = v.to(q.dtype)
                if kv_h == 1 and fuse_enabled("mqa"):
                    o4 = _layers.sdpa(q, k.expand(-1, a.n_heads, -1, -1), v.expand(-1, a.n_heads, -1, -1))
                elif a.n_heads % kv_h == 0 and q.shape[0] <= SDPA_MAX_BATCH:
                    o4 = F.scaled_dot_product_attention(q, k.contiguous(), v.contiguous(), enable_gqa=True)
                else:
                    r = a.n_heads // kv_h
                    o4 = _layers.sdpa(q, k.repeat_interleave(r, dim=1), v.repeat_interleave(r, dim=1))
            Bo, H, Lo, Do = o4.shape
            delta1 = a.out(o4.transpose(1, 2).reshape(Bo, Lo, H * Do))
            x, nx_ff = _triton.res_add_rmsnorm_f32_f16(x, delta1, blk.norm_ff.eps, do_norm=True)
            delta2 = blk.mlp.fc2(_triton.gelu_inplace(blk.mlp.fc1(nx_ff)))
            nxt_ok = (bi + 1 < nb and type(blks[bi + 1]) is Block and blks[bi + 1]._can_triton_icl(x))
            if nxt_ok:
                x, nx = _triton.res_add_rmsnorm_f32_f16(x, delta2, blks[bi + 1].norm_q.eps, do_norm=True)
            else:
                x = _triton.res_add_rmsnorm_f32_f16(x, delta2, None, do_norm=False)
                nx = None
            record_query_layer(blk, x)
        return self.norm(x)

    def query(self, r, icl_kv, *, mask=None, lengths=None):
        fresh = not self.training and r.dtype == torch.float16
        x = r.float() if fresh else r
        if self.mode == "latent":
            for blk, (kz, vz) in zip(self.blocks, icl_kv):
                x = blk(x, kz, vz)
                record_query_layer(blk, x)
            return self.norm(x)
        if self.mode == "isab":
            for blk, (kz, vz) in zip(self.blocks, icl_kv):
                x = blk.broadcast(x, kz, vz)
                record_query_layer(blk, x)
            return self.norm(x)
        if self.mode == "hedgehog":
            for blk, (kv_state, k_mean) in zip(self.blocks, icl_kv):
                x = blk(x, kv_state, k_mean)
                record_query_layer(blk, x)
            return self.norm(x)
        if (self.mode in ("hybrid_ha", "dense", "anchor") and not self.training and not torch.is_grad_enabled()
                and mask is None and x.is_contiguous() and self.blocks
                and all(isinstance(b, HedgehogBlock) or (type(b) is Block and b._can_triton_icl(x))
                        for b in self.blocks)):
            return self._query_triton_chained(x if fresh else x.clone(), icl_kv)
        if self.row_attention is not None:
            for blk, state in zip(self.blocks, icl_kv, strict=True):
                if isinstance(blk, HedgehogBlock):
                    x = blk(x, *state)
                else:
                    x = blk.selected_query(x, self.row_attention, state, mask=mask, lengths=lengths)
                record_query_layer(blk, x)
            return self.norm(x)
        if self.mode == "hybrid_ha":
            for blk, kv in zip(self.blocks, icl_kv):
                if isinstance(blk, HedgehogBlock):
                    x = blk(x, kv[0], kv[1])
                else:
                    x = blk(x, kv[0], kv[1], kv_heads=self.kv_heads_test)
                record_query_layer(blk, x)
            return self.norm(x)
        if self.mode == "head_hybrid":
            for blk, kv in zip(self.blocks, icl_kv):
                if isinstance(blk, HybridHeadBlock):
                    x = blk.forward_qry(x, kv[0], kv[1], kv[2], kv[3], kv_heads=self.kv_heads_test)
                else:
                    x = blk(x, kv[0], kv[1], kv_heads=self.kv_heads_test)
                record_query_layer(blk, x)
            return self.norm(x)
        for blk, (k, v) in zip(self.blocks, icl_kv):
            x = blk(x, k, v, kv_heads=self.kv_heads_test)
            record_query_layer(blk, x)
        return self.norm(x)

    def _run_context_query_blocks(self, x, ctx_marker):
        # x is concatenated outside so x.shape[1] is a single SymInt (s_tot) and ctx_marker.shape[0]
        # is a single SymInt (L = T + n); their slices sum back to s_tot, avoiding Inductor CantSplit.
        L = ctx_marker.shape[0]
        for blk in self.blocks:
            k, v = blk.keys_values(x[:, :L].contiguous())
            x = blk.forward_split(x, None, k, v, self.kv_heads_test)
        h = self.norm(x)
        return h[:, :L], h[:, L:]

    def _run_anchor_context_query_blocks(self, x_ctx, x_qry, hub_marker):
        T = self.thinking.shape[0]
        hub_len = hub_marker.shape[0]
        for li, blk in enumerate(self.blocks):
            if self.anchor_rotate and li > 0:
                x_ctx = torch.cat([x_ctx[:, :T], x_ctx[:, hub_len:], x_ctx[:, T:hub_len]], dim=1)
            k_all, v_all = blk.keys_values(x_ctx)
            x_ctx, x_qry = blk.forward_anchor_split(x_ctx, x_qry, hub_len, k_all, v_all, self.kv_heads_test)
        return self.norm(x_ctx)[:, T:], self.norm(x_qry)

    def _run_latent_context_query_blocks(self, z, x, ctx_marker):
        n = ctx_marker.shape[0]
        for blk in self.blocks:
            if self.mode == "isab":
                z = blk.gather(z, x[:, :n].contiguous())
                kz, vz = blk.bcast_kv(z)
                x = blk.broadcast(x, kz, vz)
            else:
                kv_all = blk.keys_values(torch.cat([z, x[:, :n].contiguous()], dim=1))
                z = blk(z, *kv_all)
                kz, vz = blk.keys_values(z)
                x = blk(x, kz, vz)
        h = self.norm(x)
        return h[:, :n], h[:, n:]

    def _run_hedgehog_context_query_blocks(self, x, ctx_marker):
        L = ctx_marker.shape[0]
        for blk in self.blocks:
            st = blk.build_state(x[:, :L].contiguous())
            x = blk(x, *st)
        h = self.norm(x)
        return h[:, :L], h[:, L:]

    def _run_hybrid_anchor_context_query_blocks(self, x_ctx, x_qry, hub_marker):
        T = self.thinking.shape[0]
        hub_len = hub_marker.shape[0]
        n_anchor = 0
        for blk in self.blocks:
            if isinstance(blk, HedgehogBlock):
                st = blk.build_state(x_ctx)
                x_ctx = blk(x_ctx, *st)
                x_qry = blk(x_qry, *st)
            else:
                if self.anchor_rotate and n_anchor > 0:
                    x_ctx = torch.cat([x_ctx[:, :T], x_ctx[:, hub_len:], x_ctx[:, T:hub_len]], dim=1)
                n_anchor += 1
                k_all, v_all = blk.keys_values(x_ctx)
                x_ctx, x_qry = blk.forward_anchor_split(x_ctx, x_qry, hub_len, k_all, v_all, self.kv_heads_test)
        return self.norm(x_ctx)[:, T:], self.norm(x_qry)

    def _context_query_triton_chained(self, x, L, ctx_valid=None, attn_mask=None, ctx_lens=None):
        """Unified Triton-chained hybrid/dense context+query ICL pass: keeps [ctx, qry] in one contiguous
        fp32 buffer across all blocks, halving norms/Q/out/MLP launches and chaining res_add_rmsnorm_f32_f16."""
        dt = torch.get_autocast_dtype("cuda")
        kv_h = self.kv_heads_test
        B, S_tot, E = x.shape
        blks = self.blocks
        nb = len(blks)
        nx = None
        nk = L if ctx_lens is None else ctx_lens
        for bi, blk in enumerate(blks):
            if isinstance(blk, HedgehogBlock):
                st = blk.build_state(x[:, :L].contiguous(), valid_mask=ctx_valid)
                x = blk(x, *st)
                nx = None
                continue
            a = blk.attn
            if nx is None:
                nx = _triton.rmsnorm_f32_to_f16(x, blk.norm_q.eps, dt)
            kv = a.kv(nx[:, :L])
            if not kv.is_contiguous():
                kv = kv.contiguous()
            k, v = _triton.kv_split_2d(kv, a.n_heads, a.head_dim, k_col_off=0, v_col_off=E)
            q = blk._icl_q_proj(nx, nk)
            q_ctx = q[:, :, :L].contiguous()
            q_qry = q[:, :, L:].contiguous()
            o_ctx = _layers.sdpa(q_ctx, k, v, attn_mask)
            kq, vq = k[:, :kv_h], v[:, :kv_h]
            if kv_h == 1 and fuse_enabled("mqa"):
                o_qry = _layers.sdpa(q_qry, kq.expand(-1, a.n_heads, -1, -1),
                                     vq.expand(-1, a.n_heads, -1, -1), attn_mask)
            elif a.n_heads % kv_h == 0 and B <= SDPA_MAX_BATCH:
                o_qry = F.scaled_dot_product_attention(q_qry, kq.contiguous(), vq.contiguous(),
                                                       attn_mask=attn_mask, enable_gqa=True)
            else:
                r = a.n_heads // kv_h
                o_qry = _layers.sdpa(q_qry, kq.repeat_interleave(r, dim=1),
                                     vq.repeat_interleave(r, dim=1), attn_mask)
            o4 = torch.cat([o_ctx, o_qry], dim=2)
            delta1 = a.out(o4.transpose(1, 2).reshape(B, S_tot, E))
            x, nx_ff = _triton.res_add_rmsnorm_f32_f16(x, delta1, blk.norm_ff.eps, do_norm=True)
            delta2 = blk.mlp.fc2(_triton.gelu_inplace(blk.mlp.fc1(nx_ff)))
            nxt_ok = (bi + 1 < nb and type(blks[bi + 1]) is Block and blks[bi + 1]._can_triton_icl(x))
            if nxt_ok:
                x, nx = _triton.res_add_rmsnorm_f32_f16(x, delta2, blks[bi + 1].norm_q.eps, do_norm=True)
            else:
                x = _triton.res_add_rmsnorm_f32_f16(x, delta2, None, do_norm=False)
                nx = None
        return self.norm(x)

    def _run_hybrid_dense_context_query_blocks(self, x_ctx, x_qry, ctx_valid=None, ctx_mask=None, ctx_lens=None):
        T = self.thinking.shape[0]
        if not self.training and not torch.is_grad_enabled():
            L = x_ctx.shape[1]
            x = torch.cat([x_ctx, x_qry], dim=1)
            attn_mask = ctx_mask
            if ctx_mask is not None and x.is_cuda and torch.is_autocast_enabled("cuda"):
                dt_ac = torch.get_autocast_dtype("cuda")
                if dt_ac in (torch.float16, torch.bfloat16):
                    attn_mask = torch.zeros(ctx_mask.shape, device=x.device, dtype=dt_ac).masked_fill_(
                        ~ctx_mask, float("-inf"))
            if (x.is_contiguous() and self.blocks
                    and all(isinstance(b, HedgehogBlock)
                            or (type(b) is Block and b._can_triton_icl(x)
                                and type(b.norm_kv) is FoldedRMSNorm and b.norm_q.eps == b.norm_kv.eps)
                            for b in self.blocks)):
                h = self._context_query_triton_chained(x, L, ctx_valid=ctx_valid,
                                                       attn_mask=attn_mask, ctx_lens=ctx_lens)
                return h[:, T:L], h[:, L:]
            kv_h = self.kv_heads_test
            nk = L if ctx_lens is None else ctx_lens
            for blk in self.blocks:
                if isinstance(blk, HedgehogBlock):
                    st = blk.build_state(x[:, :L].contiguous(), valid_mask=ctx_valid)
                    x = blk(x, *st)
                elif (type(blk.norm_q) is FoldedRMSNorm and type(blk.norm_kv) is FoldedRMSNorm
                      and blk.norm_q.eps == blk.norm_kv.eps):
                    nx = blk.norm_q(x)
                    a = blk.attn
                    k, v = a.keys_values(nx[:, :L])
                    q = a.split(a.q(nx))
                    if hasattr(a, "q_norm"):
                        q = a.q_norm(q)
                    if a.scaling is not None:
                        q = a.scaling(q, nk)
                    if k.dtype != q.dtype:
                        k = k.to(q.dtype)
                    if v.dtype != q.dtype:
                        v = v.to(q.dtype)
                    q_ctx = q[:, :, :L].contiguous()
                    q_qry = q[:, :, L:].contiguous()
                    if kv_h == 1 and fuse_enabled("mqa") and (q.is_cuda or L >= 1024):
                        o_qry = _layers.sdpa(q_qry, k[:, :1].expand(-1, a.n_heads, -1, -1),
                                             v[:, :1].expand(-1, a.n_heads, -1, -1), attn_mask)
                    elif q.is_cuda and a.n_heads % kv_h == 0 and q.shape[0] <= SDPA_MAX_BATCH:
                        o_qry = F.scaled_dot_product_attention(q_qry, k[:, :kv_h].contiguous(),
                                                               v[:, :kv_h].contiguous(), attn_mask=attn_mask,
                                                               enable_gqa=True)
                    else:
                        r = a.n_heads // kv_h
                        o_qry = _layers.sdpa(q_qry, k[:, :kv_h].repeat_interleave(r, dim=1),
                                             v[:, :kv_h].repeat_interleave(r, dim=1), attn_mask)
                    o = torch.cat([_layers.sdpa(q_ctx, k, v, attn_mask), o_qry], dim=2)
                    Bo, H, Lo, Do = o.shape
                    x = x + a.out(o.transpose(1, 2).reshape(Bo, Lo, H * Do))
                    x = x + blk.mlp(blk.norm_ff(x))
                else:
                    k, v = blk.keys_values(x[:, :L].contiguous())
                    x = blk.forward_split(x, L, k, v, kv_h, mask=attn_mask, n_keys=ctx_lens)
            h = self.norm(x)
            return h[:, T:L], h[:, L:]
        for blk in self.blocks:
            if isinstance(blk, HedgehogBlock):
                st = blk.build_state(x_ctx, valid_mask=ctx_valid)
                x_ctx = blk(x_ctx, *st)
                x_qry = blk(x_qry, *st)
            else:
                k, v = blk.keys_values(x_ctx)
                x_ctx = blk(x_ctx, k, v, mask=ctx_mask, n_keys=ctx_lens)
                x_qry = blk(x_qry, k, v, mask=ctx_mask, kv_heads=self.kv_heads_test, n_keys=ctx_lens)
        return self.norm(x_ctx)[:, T:], self.norm(x_qry)

    def _run_head_hybrid_anchor_context_query_blocks(self, x_ctx, x_qry, hub_marker):
        T = self.thinking.shape[0]
        hub_len = hub_marker.shape[0]
        for li, blk in enumerate(self.blocks):
            if self.anchor_rotate and li > 0:
                x_ctx = torch.cat([x_ctx[:, :T], x_ctx[:, hub_len:], x_ctx[:, T:hub_len]], dim=1)
            if isinstance(blk, HybridHeadBlock):
                x_ctx, x_qry = blk.forward_pair_anchor(x_ctx, x_qry, hub_len, self.kv_heads_test)
            else:
                k_all, v_all = blk.keys_values(x_ctx)
                x_ctx, x_qry = blk.forward_anchor_split(x_ctx, x_qry, hub_len, k_all, v_all, self.kv_heads_test)
        return self.norm(x_ctx)[:, T:], self.norm(x_qry)

    def _run_head_hybrid_dense_context_query_blocks(self, x_ctx, x_qry):
        T = self.thinking.shape[0]
        for blk in self.blocks:
            if isinstance(blk, HybridHeadBlock):
                x_ctx, x_qry = blk.forward_pair_dense(x_ctx, x_qry, self.kv_heads_test)
            else:
                k, v = blk.keys_values(x_ctx)
                x_ctx = blk(x_ctx, k, v)
                x_qry = blk(x_qry, k, v, kv_heads=self.kv_heads_test)
        return self.norm(x_ctx)[:, T:], self.norm(x_qry)

    def context_query(self, r, n, y_slots, label=None, y_order=None, *, anchor_seed=None, anchor_k=None,
                      n_train_per_task=None):
        """(context(r[:, :n])[0], query(r[:, n:], its cache)) in one pass: the first n rows and
        the thinking tokens attend to each other, the other rows to them through the cached heads.
        n_train_per_task (optional, (B,) long): exact valid training row counts <= n for padded dense batches."""
        if self.row_attention is not None and n_train_per_task is None:
            support, states = self.context(
                r[:, :n], y_slots, label, y_order, anchor_seed=anchor_seed, anchor_k=anchor_k,
            )
            return support, self.query(r[:, n:], states)
        if not self.training and r.dtype == torch.float16:
            r = r.float()
        B, _, D = r.shape
        T = self.thinking.shape[0]
        label = self.y_emb(y_slots) if label is None else label.to(r.dtype)
        x_ctx = r[:, :n] + label
        # Clone query slice so stride[0] == n_qry*D (not N*D when B==1) and _base is None for torch.compile.
        x_qry = r[:, n:].clone(memory_format=torch.contiguous_format) if self.training else r[:, n:]
        if n_train_per_task is not None:
            if self.mode not in ("hybrid_ha", "dense", "anchor") or (
                    self.mode in ("hybrid_ha", "anchor") and n > self._effective_anchors(anchor_k)):
                raise ValueError("n_train_per_task in ICLStage.context_query requires dense or n <= anchor_k")
            nt = n_train_per_task.to(device=r.device, dtype=torch.long)
            row_valid = torch.arange(n, device=r.device)[None] < nt[:, None]
            ctx_valid = torch.cat([torch.ones(B, T, device=r.device, dtype=torch.bool), row_valid], dim=1)
            ctx_mask = ctx_valid[:, None, None, :]
            ctx_lens = nt + T
            x_ctx = torch.cat([self.thinking.to(r.dtype).expand(B, -1, -1), x_ctx], dim=1)
            if self.row_attention is not None:
                support, states = self._selected_dense(x_ctx, valid=ctx_valid, lengths=ctx_lens)
                return support, self.query(x_qry, states, mask=ctx_mask, lengths=ctx_lens)
            return self._run_hybrid_dense_context_query_blocks(x_ctx, x_qry, ctx_valid=ctx_valid,
                                                               ctx_mask=ctx_mask, ctx_lens=ctx_lens)
        if self.mode in ("latent", "isab"):
            z = self.latents.to(r.dtype).expand(B, -1, -1)
            x = torch.cat([x_ctx, x_qry], dim=1)
            fn = self._run_latent_context_query_blocks
            return fn(z, x, torch.empty(n, device=r.device, dtype=torch.bool))
        if self.mode == "hedgehog":
            x = torch.cat([self.thinking.to(r.dtype).expand(B, -1, -1), x_ctx, x_qry], dim=1)
            fn = self._run_hedgehog_context_query_blocks
            h_ctx, h_qry = fn(x, torch.empty(T + n, device=r.device, dtype=torch.bool))
            return h_ctx[:, T:], h_qry
        if self.mode == "hybrid_ha":
            K = self._effective_anchors(anchor_k)
            if n > K:
                order_key = y_slots if y_order is None else y_order
                perm, inv = _stratified_anchor_perm(B, n, K, r.device, order_key, training=self.training,
                                                    anchor_seed=anchor_seed)
                x_ctx = torch.gather(x_ctx, 1, perm[:, :, None].expand(B, n, D))
                x_ctx = torch.cat([self.thinking.to(r.dtype).expand(B, -1, -1), x_ctx], dim=1)
                fn = self._run_hybrid_anchor_context_query_blocks
                h_ctx, h_qry = fn(x_ctx, x_qry, torch.empty(T + K, device=r.device, dtype=torch.bool))
                n_anchor = len(self.blocks) - len(self.hybrid_layers)
                if self.anchor_rotate and n_anchor > 1:
                    h_ctx = torch.roll(h_ctx, (n_anchor - 1) * K, dims=1)
                h_ctx = torch.gather(h_ctx, 1, inv[:, :, None].expand(B, n, D))
                return h_ctx, h_qry
            x_ctx = torch.cat([self.thinking.to(r.dtype).expand(B, -1, -1), x_ctx], dim=1)
            fn = self._run_hybrid_dense_context_query_blocks
            return fn(x_ctx, x_qry)
        if self.mode == "head_hybrid":
            K = self._effective_anchors(anchor_k)
            if n > K:
                order_key = y_slots if y_order is None else y_order
                perm, inv = _stratified_anchor_perm(B, n, K, r.device, order_key, training=self.training,
                                                    anchor_seed=anchor_seed)
                x_ctx = torch.gather(x_ctx, 1, perm[:, :, None].expand(B, n, D))
                x_ctx = torch.cat([self.thinking.to(r.dtype).expand(B, -1, -1), x_ctx], dim=1)
                fn = self._run_head_hybrid_anchor_context_query_blocks
                h_ctx, h_qry = fn(x_ctx, x_qry, torch.empty(T + K, device=r.device, dtype=torch.bool))
                if self.anchor_rotate and len(self.blocks) > 1:
                    h_ctx = torch.roll(h_ctx, (len(self.blocks) - 1) * K, dims=1)
                h_ctx = torch.gather(h_ctx, 1, inv[:, :, None].expand(B, n, D))
                return h_ctx, h_qry
            x_ctx = torch.cat([self.thinking.to(r.dtype).expand(B, -1, -1), x_ctx], dim=1)
            fn = self._run_head_hybrid_dense_context_query_blocks
            return fn(x_ctx, x_qry)
        if self.mode == "anchor":
            K = self._effective_anchors(anchor_k)
            if n > K:
                order_key = y_slots if y_order is None else y_order
                perm, inv = _stratified_anchor_perm(B, n, K, r.device, order_key, training=self.training,
                                                    anchor_seed=anchor_seed)
                x_ctx = torch.gather(x_ctx, 1, perm[:, :, None].expand(B, n, D))
                x_ctx = torch.cat([self.thinking.to(r.dtype).expand(B, -1, -1), x_ctx], dim=1)
                fn = self._run_anchor_context_query_blocks
                h_ctx, h_qry = fn(x_ctx, x_qry, torch.empty(T + K, device=r.device, dtype=torch.bool))
                if self.anchor_rotate and len(self.blocks) > 1:
                    h_ctx = torch.roll(h_ctx, (len(self.blocks) - 1) * K, dims=1)
                h_ctx = torch.gather(h_ctx, 1, inv[:, :, None].expand(B, n, D))
                return h_ctx, h_qry
        x = torch.cat([self.thinking.to(r.dtype).expand(B, -1, -1), x_ctx, x_qry], dim=1)
        fn = self._run_context_query_blocks
        h_ctx, h_qry = fn(x, torch.empty(T + n, device=r.device, dtype=torch.bool))
        return h_ctx[:, T:], h_qry

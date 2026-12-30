# Adapted from LightPFN 2.0.1 (Apache-2.0); see ../NOTICE.
"""LightPFN-2 cell, column, row, in-context and retrieval stages.

The network owns the weights. Support encoding and query replay share
these stages, with separate schedules in support.py and query.py.
"""

import copy
import os
from functools import partial

import torch
from torch import nn

from ....nn._backends import fused_kernels_enabled, with_fused_kernels
from ..._lightpfn_shared.layers import (
    SoftmaxScaling,
    fuse_enabled,
    interleave_rotary,
)
from ..._lightpfn_shared.layers import (
    fold_norm as _fold_norm,
)
from ..._lightpfn_shared.regression import RegressionModules, normalize_targets
from ..configuration_lightpfn_v2 import LightPFNV2Architecture as Config, check_stride
from .blocks import (
    Block,
    HedgehogBlock,
    HybridHeadBlock,
    ISABBlock,
)
from .catstats import combined_stats, context_stats
from .cells import CatStatsEmbed, CellEmbedder
from .column import ColumnStage
from .icl import ICLStage, LowmemICLStream
from .query import encode_query_rows, try_joint_rows
from .retrieval import RetrievalDecoder
from .row import RowRefinement, RowStage
from .support import encode_support_rows
from .tables import Context, PermutedTable, token_count, token_sum

fold_norm = partial(_fold_norm, max_cuda_elements=1 << 30)


class LightPFN(nn.Module):
    def __init__(self, cfg=None):
        super().__init__()
        self.cfg = cfg = cfg or Config()
        self.fused_backend = "auto" if fused_kernels_enabled() else "torch"
        self.cells = CellEmbedder(cfg)
        self.col = ColumnStage(cfg)
        self.row = RowStage(cfg)
        self.icl = ICLStage(cfg)
        self.decoder = RetrievalDecoder(cfg)
        if cfg.row_refine:
            self.refine = RowRefinement(cfg)
            self.col_refine = ColumnStage(cfg)  # independent, target-aware, train-only cache
        if cfg.ccmm:
            self.ccmm_mask_token = nn.Parameter(torch.randn(cfg.col_dim) * 0.02)
            self.ccmm_head = nn.Sequential(nn.LayerNorm(cfg.col_dim), nn.Linear(cfg.col_dim, 32))
        if cfg.cat_adapter:
            self.cat_stats = CatStatsEmbed(cfg)
        self.reg = None
        if cfg.head == "quantiles":
            # Its own random stream (seeded by one draw inside fork_rng; the global CPU stream is restored):
            # every other initial tensor equals the classification model's at the same seed.
            with torch.random.fork_rng(devices=[]):
                # manual_seed() would also reset CUDA generators, which this CPU-only fork does not save.
                torch.random.default_generator.manual_seed(int(torch.randint(0, 2**62, (1,)).item()))
                self.reg = RegressionModules(cfg)

    def _stride(self, stride):
        """The token stride of a call: explicit, else Config.token_stride; at inference the environment variable
        LIGHTPFN_TOKEN_STRIDE replaces the Config value (evaluation of one checkpoint at several strides)."""
        if stride is None:
            stride = self.cfg.token_stride
            if not self.training and os.environ.get("LIGHTPFN_TOKEN_STRIDE"):
                stride = int(os.environ["LIGHTPFN_TOKEN_STRIDE"])
        return check_stride(stride, self.cfg.group_offsets)

    def _cat_inputs(self, X_train, y_train, d, slots, n_classes, cat, generator=None, perm=None, z=None, stride=1,
                    compact=False):
        """Grouped categorical mask, context statistics, their table and the class label embeddings, or
        None when the adapter is off or no column is categorical. z (B, n): regression, normalized targets
        (statistics of the mean target, read through the weight of the regression label embedding).
        compact=True keeps only the mc categorical columns (no zero-padded full (B, n, m, F) tensor)."""
        if cat is None or not self.cfg.cat_adapter:
            return None
        cat = cat.to(X_train.device).bool()
        if d is not None:
            cat = cat & (torch.arange(cat.shape[1], device=cat.device)[None] < d.to(cat.device)[:, None])
        if not bool(cat.any()):
            return None
        X_cat = X_train.materialize() if isinstance(X_train, PermutedTable) else X_train
        if z is not None:
            feats, table = context_stats(X_cat, z[..., None], cat, 1, self.cfg.cat_smooth, perm, generator,
                                         compact=compact)
            labels = self.reg.col_label.weight.T[None].expand(X_train.shape[0], -1, -1)  # (B, 1, E)
        else:
            feats, table = context_stats(X_cat, y_train, cat, n_classes, self.cfg.cat_smooth, perm, generator,
                                         compact=compact)
            labels = self.col.y_emb.weight[slots[:, :n_classes]]  # (B, C, E): class -> its label embedding
        out = dict(catg=self.cells.group_mask(cat, d, stride), table=table, labels=labels, compact=compact)
        if compact:
            tok = table["cols"] // stride
            out.update(feats=feats, tok=tok, tok_cpu=tok.cpu(), valid_cpu=table["valid"].cpu())
        else:
            out["feats"] = token_sum(feats, stride)
        return out

    def _add_cat_stats(self, cells, ci, row_slice, col_start, col_end):
        """Add categorical-statistics embeddings for rows row_slice and tokens [col_start, col_end)."""
        if ci is None:
            return cells
        if not ci.get("compact"):
            return cells + self.cat_stats(ci["feats"][:, row_slice, col_start:col_end], ci["labels"]).to(cells.dtype)
        in_slice = ci["valid_cpu"] & (ci["tok_cpu"] >= col_start) & (ci["tok_cpu"] < col_end)
        active = in_slice.any(0).nonzero(as_tuple=False).flatten()
        if active.numel() == 0:
            return cells
        B, nr, T_sub, E = cells.shape
        k_idx = active.to(cells.device)
        emb = self.cat_stats(ci["feats"][:, row_slice, k_idx], ci["labels"]).to(cells.dtype)
        mask = in_slice[:, active].to(cells.device)
        if not bool(in_slice[:, active].all()):
            emb = emb * mask[:, None, :, None]
        local_tok = (ci["tok"][:, k_idx] - col_start).clamp(0, T_sub - 1)
        return cells.scatter_add(2, local_tok[:, None, :, None].expand(B, nr, len(active), E), emb)

    @torch.no_grad()
    def folded(self):
        """A copy for prediction only that computes the same function faster: RMSNorm weights folded
        into the linear layers that read them, and the query/key dims of the rotary blocks interleaved
        so RoPE is one complex multiply. Outputs match the original up to float rounding; the copy is
        not meant for training or for saving as a checkpoint."""
        if getattr(self, "is_folded", False):
            return self
        m = copy.deepcopy(self).eval()
        m.is_folded = True
        for blk in (b for b in m.modules() if isinstance(b, (Block, HedgehogBlock, HybridHeadBlock))):
            blk.norm_q = fold_norm(blk.norm_q, blk.attn.q)
            blk.norm_kv = fold_norm(blk.norm_kv, blk.attn.kv)
            blk.norm_ff = fold_norm(blk.norm_ff, blk.mlp.fc1)
        for blk in (b for b in m.modules() if isinstance(b, ISABBlock)):
            blk.gather_norm_q = fold_norm(blk.gather_norm_q, blk.gather_attn.q)
            blk.gather_norm_kv = fold_norm(blk.gather_norm_kv, blk.gather_attn.kv)
            blk.bcast_norm_q = fold_norm(blk.bcast_norm_q, blk.bcast_attn.q)
            blk.bcast_norm_kv = fold_norm(blk.bcast_norm_kv, blk.bcast_attn.kv)
            blk.norm_ff = fold_norm(blk.norm_ff, blk.mlp.fc1)
        if m.reg is None:  # its output only feeds the decoder (the regression head also reads it)
            m.icl.norm = fold_norm(m.icl.norm, m.decoder.q, m.decoder.k)
        rotary = [m.row] + ([m.refine] if self.cfg.row_refine else [])
        for stage in rotary:
            for blk in (b for b in stage.modules() if isinstance(b, Block)):
                interleave_rotary(blk)
            stage.rope_interleaved = True
        for scaling in (s for s in m.modules() if isinstance(s, SoftmaxScaling)):
            scaling._clear_base_cache()
        return m

    @with_fused_kernels
    def encode(self, X_train, y_train, d=None, slots=None, n_classes=None, has_padding=None, chunk_cells=None,
               cat=None, cat_perm=None, regression=False, stride=None, stats=None, anchor_seed=None, anchor_k=None):
        """X_train: (B, n, m) float with NaN, y_train: (B, n) labels 0..C-1, d: (B,) true feature
        counts when features are zero-padded, slots: (B, label_slots) class -> label slot map.
        n_classes: total number of classes C. The default, max(y_train) + 1, is wrong when the
        highest classes have no training row: callers that know C must pass it (the sklearn
        wrapper and the training loop do). chunk_cells (inference): run the cell stages on about
        that many cells at a time, which keeps them in the CPU cache; the result is the same.
        cat: (B, m) bool categorical columns, used by the categorical adapter (ignored without it).
        cat_perm: (B, n) the row order of its ordered statistics; default: random from the global RNG in
        training mode, otherwise one fixed order, so inference is deterministic.
        regression (Config.head="quantiles"): y_train (B, n) finite float targets; the Context then holds the
        normalized targets as y and their mean and scale in extra; predict with predict_quantiles.
        stride: column tokens every `stride` features (Config.token_stride when None); the Context keeps it.
        stats: optional precomputed CellEmbedder.stats dict (shared across estimators on identical rows).
        anchor_k: optional inference override for the number of ICL anchors (None uses LIGHTPFN_ICL_ANCHORS or cfg)."""
        stride = self._stride(stride)
        if regression:
            return self._encode_regression(X_train, y_train, d, has_padding, chunk_cells, cat, cat_perm, stride,
                                           stats=stats, anchor_seed=anchor_seed, anchor_k=anchor_k)
        B = X_train.shape[0]
        n_classes = int(y_train.max()) + 1 if n_classes is None else n_classes
        if n_classes > self.cfg.label_slots:
            raise ValueError(f"{n_classes} classes, the model supports {self.cfg.label_slots}")
        if slots is None:
            slots = torch.arange(self.cfg.label_slots, device=X_train.device).expand(B, -1)
        y_slots = torch.gather(slots, 1, y_train)
        if stats is None:
            if isinstance(X_train, PermutedTable):
                stats = dict(self.cells.stats(X_train.rows_batch(slice(None))), perm=X_train.perm)
                if X_train.view is not None:
                    stats["view"] = X_train.view
            else:
                stats = self.cells.stats(X_train)
        gen = None if self.training else torch.Generator().manual_seed(0)
        compact = chunk_cells is not None
        ci = self._cat_inputs(X_train, y_train, d, slots, n_classes, cat, gen, cat_perm, stride=stride,
                              compact=compact)
        dt = token_count(d, stride)
        if chunk_cells is not None:
            if torch.is_grad_enabled():
                raise RuntimeError("chunk_cells is for inference: it writes into a shared buffer that autograd cannot track")
            n = X_train.shape[1]
            sink = None
            if self.icl.stream_context(X_train.shape[0], n, anchor_k=anchor_k):
                sink = LowmemICLStream(self.icl, y_slots, None, self.icl._effective_anchors(anchor_k), anchor_seed, n)
            rows, col_kv, col_refine_kv = encode_support_rows(self, X_train, stats, y_slots, d, has_padding, chunk_cells, ci,
                                                                   stride=stride, sink=None if sink is None else sink.add)
            if sink is not None:
                dec_k, icl_kv = sink.finish(self.decoder.keys)
                extra = dict(has_padding=has_padding, stride=stride)
                if ci is not None:
                    extra.update(catg=ci["catg"], cat_table=ci["table"], cat_labels=ci["labels"])
                return Context({k: v for k, v in stats.items() if k != "r_train"} if "r_train" in stats else stats,
                               col_kv, icl_kv, dec_k, y_train, slots, d, n_classes, extra=extra,
                               col_refine_kv=col_refine_kv)
        else:
            cells = self.cells(X_train, stats, d, catg=None if ci is None else ci["catg"], stride=stride)
            if ci is not None:
                cells = cells + self.cat_stats(ci["feats"], ci["labels"]).to(cells.dtype)
            col, col_kv = self.col.context(cells, y_slots)
            col_refine_kv = None
            if self.cfg.row_refine:
                col = self.refine(col, dt, has_padding)
                col, col_refine_kv = self.col_refine.context(col, y_slots)
            rows = self.row(col, dt, has_padding)
        h, icl_kv = self.icl.context(rows, y_slots, anchor_seed=anchor_seed, anchor_k=anchor_k)
        extra = dict(has_padding=has_padding, stride=stride)
        if ci is not None:
            extra.update(catg=ci["catg"], cat_table=ci["table"], cat_labels=ci["labels"])
        return Context({k: v for k, v in stats.items() if k != "r_train"} if "r_train" in stats else stats,
                       col_kv, icl_kv, self.decoder.keys(h), y_train, slots, d, n_classes,
                       extra=extra, col_refine_kv=col_refine_kv)

    def _encode_regression(self, X_train, y_train, d, has_padding, chunk_cells, cat, cat_perm, stride=1, stats=None,
                           anchor_seed=None, anchor_k=None):
        if self.reg is None:
            raise ValueError("regression needs a model with Config head='quantiles'")
        z, mean, scale = normalize_targets(y_train)
        zc = z[..., None]
        labels = (self.reg.col_label(zc), None if self.reg.refine_label is None else self.reg.refine_label(zc))
        if stats is None:
            if isinstance(X_train, PermutedTable):
                stats = dict(self.cells.stats(X_train.rows_batch(slice(None))), perm=X_train.perm)
                if X_train.view is not None:
                    stats["view"] = X_train.view
            else:
                stats = self.cells.stats(X_train)
        gen = None if self.training else torch.Generator().manual_seed(0)
        compact = chunk_cells is not None
        ci = self._cat_inputs(X_train, None, d, None, 1, cat, gen, cat_perm, z=z, stride=stride, compact=compact)
        dt = token_count(d, stride)
        if chunk_cells is not None:
            if torch.is_grad_enabled():
                raise RuntimeError("chunk_cells is for inference: it writes into a shared buffer that autograd cannot track")
            n = X_train.shape[1]
            sink = None
            if self.icl.stream_context(X_train.shape[0], n, anchor_k=anchor_k):
                stream = LowmemICLStream(self.icl, None, z, self.icl._effective_anchors(anchor_k), anchor_seed, n)

                def sink(r):
                    i = stream.filled
                    stream.add(r + self.reg.task.to(r.dtype), self.reg.icl_label(zc[:, i : i + r.shape[1]]))
            rows, col_kv, col_refine_kv = encode_support_rows(self, X_train, stats, None, d, has_padding, chunk_cells,
                                                                   ci, labels, stride, sink=sink)
            if sink is not None:
                half = fuse_enabled("halfdec")
                dec_k, icl_kv = stream.finish(lambda h: self.decoder.keys(h, keep_fp32=not half))
                extra = dict(has_padding=has_padding, regression=True, mean=mean, scale=scale, stride=stride)
                if ci is not None:
                    extra.update(catg=ci["catg"], cat_table=ci["table"], cat_labels=ci["labels"])
                return Context({k: v for k, v in stats.items() if k != "r_train"} if "r_train" in stats else stats,
                               col_kv, icl_kv, dec_k, z, None, d, 0, extra=extra, col_refine_kv=col_refine_kv)
        else:
            cells = self.cells(X_train, stats, d, catg=None if ci is None else ci["catg"], stride=stride)
            if ci is not None:
                cells = cells + self.cat_stats(ci["feats"], ci["labels"]).to(cells.dtype)
            col, col_kv = self.col.context(cells, None, labels[0])
            col_refine_kv = None
            if self.cfg.row_refine:
                col = self.refine(col, dt, has_padding)
                col, col_refine_kv = self.col_refine.context(col, None, labels[1])
            rows = self.row(col, dt, has_padding)
        extra = dict(has_padding=has_padding, regression=True, mean=mean, scale=scale, stride=stride)
        if ci is not None:
            extra.update(catg=ci["catg"], cat_table=ci["table"], cat_labels=ci["labels"])
        stats_out = {k: v for k, v in stats.items() if k != "r_train"} if "r_train" in stats else stats
        h, icl_kv = self.icl.context(rows + self.reg.task.to(rows.dtype), None, self.reg.icl_label(zc), y_order=z,
                                     anchor_seed=anchor_seed, anchor_k=anchor_k)
        return Context(stats_out, col_kv, icl_kv, self.decoder.keys(h, keep_fp32=not fuse_enabled("halfdec")), z, None,
                       d, 0, extra=extra, col_refine_kv=col_refine_kv)

    @with_fused_kernels
    def predict_logits(self, ctx, X_test, chunk_cells=None):
        """Logits (B, M, n_classes) for test rows; rows are independent, so X_test can be chunked.
        chunk_cells: run the cell stages on groups of about that many cells (same result)."""
        if ctx.extra.get("regression"):
            raise ValueError("a regression context: use predict_quantiles")
        h = self.icl.query(encode_query_rows(self, ctx, X_test, chunk_cells), ctx.icl_kv)
        return self.decoder(ctx.dec_k, ctx.y, h, ctx.n_classes)

    @with_fused_kernels
    def encode_predict_logits(self, X_train, y_train, X_test, slots=None, n_classes=None, cat=None, cat_perm=None,
                              stride=None, stats=None, anchor_seed=None, anchor_k=None, return_dec_k=False,
                              n_train_per_task=None):
        """predict_logits(encode(X_train, y_train, ...), X_test) without chunking, in one pass for inference
        (classification, no feature padding): training and test rows share the row-wise operations (cell
        embeddings, cell blocks of the column stages, row stages, ICL projections and MLPs), only the
        attention calls are separate. The same function up to float rounding, with about half the GPU
        kernel launches when the encoded context is used once (small tables are launch-bound).
        n_train_per_task (optional, (B,) long): valid training rows per task <= n (rows >= n_b padded with NaN)."""
        if self.training or torch.is_grad_enabled():
            raise RuntimeError("encode_predict_logits is for inference")
        if self.reg is not None:
            raise ValueError("a regression model: use encode(..., regression=True) and predict_quantiles")
        B, n = y_train.shape
        n_classes = int(y_train.max()) + 1 if n_classes is None else n_classes
        if n_classes > self.cfg.label_slots:
            raise ValueError(f"{n_classes} classes, the model supports {self.cfg.label_slots}")
        if slots is None:
            slots = torch.arange(self.cfg.label_slots, device=X_train.device).expand(B, -1)
        y_slots = torch.gather(slots, 1, y_train)
        if stats is None:
            if isinstance(X_train, PermutedTable):
                stats = dict(self.cells.stats(X_train.rows_batch(slice(None))), perm=X_train.perm)
                if X_train.view is not None:
                    stats["view"] = X_train.view
            else:
                stats = self.cells.stats(X_train)
        stride = self._stride(stride)
        catg = None
        cat_dev = None
        cat_mc = 0
        if cat is not None and self.cfg.cat_adapter:
            cat_dev = cat.to(X_train.device).bool()
            cat_mc = int(cat_dev.sum(1).max()) if cat_dev.numel() else 0
            if cat_mc > 0:
                catg = self.cells.group_mask(cat_dev, None, stride)
        if isinstance(X_train, PermutedTable) and isinstance(X_test, PermutedTable):
            X = X_train.concat_rows(X_test)
        else:
            X = torch.cat([X_train, X_test.to(X_train.dtype)], 1)
        nt_dev = None if n_train_per_task is None else n_train_per_task.to(device=X.device, dtype=torch.long)
        ind_mask = None if nt_dev is None else (torch.arange(n, device=X.device)[None] < nt_dev[:, None])
        rows = try_joint_rows(self, X, stats, n, y_slots, (None, None), cat_dev, cat_mc, catg,
                                       slots, n_classes, y_train, None, cat_perm, stride,
                                       n_train_per_task=nt_dev)
        if rows is None:
            cells = self.cells(X, stats, catg=catg, stride=stride)
            if catg is not None:
                X_cat = X.materialize() if isinstance(X, PermutedTable) else X
                cells = self._apply_combined_cat(cells, X_cat, y_train, None, slots, n_classes, n, cat_dev,
                                                 torch.Generator().manual_seed(0), cat_perm, stride, cat_mc=cat_mc,
                                                 n_train_per_task=nt_dev)
            col = self.col.context_query(cells, n, y_slots, ind_mask=ind_mask)
            if self.cfg.row_refine:
                col = self.col_refine.context_query(self.refine(col), n, y_slots, ind_mask=ind_mask)
            rows = self.row(col)
        h_train, h_test = self.icl.context_query(rows, n, y_slots, anchor_seed=anchor_seed, anchor_k=anchor_k,
                                                 n_train_per_task=nt_dev)
        dec_k = self.decoder.keys(h_train)
        logits = self.decoder(dec_k, y_train, h_test, n_classes, key_mask=ind_mask, n_keys=nt_dev)
        return (logits, dec_k) if return_dec_k else logits

    @with_fused_kernels
    def encode_predict_quantiles(self, X_train, y_train, X_test, cat=None, cat_perm=None, stride=None, stats=None,
                                 normalized=False, sort=True, anchor_seed=None, anchor_k=None):
        """predict_quantiles(encode(X_train, y_train, regression=True, ...), X_test) without chunking, in one
        pass (inference, no feature padding), as encode_predict_logits: (B, M, 999) float64 quantiles in the
        units of y_train, the same function up to float rounding. With normalized=True returns (q_norm_fp32,
        mean_fp64, scale_fp64)."""
        if self.training or torch.is_grad_enabled():
            raise RuntimeError("encode_predict_quantiles is for inference")
        if self.reg is None:
            raise ValueError("regression needs a model with Config head='quantiles'")
        n = y_train.shape[1]
        z, mean, scale = normalize_targets(y_train)
        zc = z[..., None]
        labels = (self.reg.col_label(zc), None if self.reg.refine_label is None else self.reg.refine_label(zc))
        if stats is None:
            if isinstance(X_train, PermutedTable):
                stats = dict(self.cells.stats(X_train.rows_batch(slice(None))), perm=X_train.perm)
                if X_train.view is not None:
                    stats["view"] = X_train.view
            else:
                stats = self.cells.stats(X_train)
        stride = self._stride(stride)
        catg = None
        cat_dev = None
        cat_mc = 0
        if cat is not None and self.cfg.cat_adapter:
            cat_dev = cat.to(X_train.device).bool()
            cat_mc = int(cat_dev.sum(1).max()) if cat_dev.numel() else 0
            if cat_mc > 0:
                catg = self.cells.group_mask(cat_dev, None, stride)
        if isinstance(X_train, PermutedTable) and isinstance(X_test, PermutedTable):
            X = X_train.concat_rows(X_test)
        else:
            X = torch.cat([X_train, X_test.to(X_train.dtype)], 1)
        rows = try_joint_rows(self, X, stats, n, None, labels, cat_dev, cat_mc, catg,
                                       None, 1, None, z, cat_perm, stride)
        if rows is None:
            cells = self.cells(X, stats, catg=catg, stride=stride)
            if catg is not None:
                X_cat = X.materialize() if isinstance(X, PermutedTable) else X
                cells = self._apply_combined_cat(cells, X_cat, None, None, None, 1, n, cat_dev,
                                                 torch.Generator().manual_seed(0), cat_perm, stride, z=z, cat_mc=cat_mc)
            col = self.col.context_query(cells, n, None, labels[0])
            if self.cfg.row_refine:
                col = self.col_refine.context_query(self.refine(col), n, None, labels[1])
            rows = self.row(col)
        h_train, h_test = self.icl.context_query(rows + self.reg.task.to(rows.dtype), n, None, self.reg.icl_label(zc),
                                                 y_order=z, anchor_seed=anchor_seed, anchor_k=anchor_k)
        dec_k = self.decoder.keys(h_train, keep_fp32=not fuse_enabled("halfdec"))
        mu_d, sd_d = self.decoder.moments(dec_k, z, h_test)
        # quantile head in float32 even under fp16 autocast, as predict_quantiles
        with torch.autocast(h_test.device.type, enabled=False):
            q = self.reg.head(h_test.float(), mu_d, sd_d, sort=sort)
        if normalized:
            return q, mean, scale
        return mean[:, None, None] + scale[:, None, None] * q.double()

    @with_fused_kernels
    def predict_quantiles(self, ctx, X_test, chunk_cells=None, normalized=False, sort=True):
        """Quantiles (B, M, 999) at levels 0.001..0.999 for the test rows of a regression context: float32 in
        the units of the normalized targets with normalized=True, else float64 in the original units."""
        if not ctx.extra.get("regression"):
            raise ValueError("a classification context: use predict_logits")
        return self.quantiles_from_rows(ctx, encode_query_rows(self, ctx, X_test, chunk_cells), normalized, sort)

    def quantiles_from_rows(self, ctx, rows, normalized=False, sort=True):
        """predict_quantiles from the row representations (B, M, D) of the query rows (the ICL and decoder only)."""
        h = self.icl.query(rows + self.reg.task.to(rows.dtype), ctx.icl_kv)
        mu_d, sd_d = self.decoder.moments(ctx.dec_k, ctx.y, h)
        # quantile head in float32 even under fp16 autocast (small, range-sensitive)
        with torch.autocast(h.device.type, enabled=False):
            q = self.reg.head(h.float(), mu_d, sd_d, sort=sort)
        if normalized:
            return q
        return ctx.extra["mean"][:, None, None] + ctx.extra["scale"][:, None, None] * q.double()

    def _apply_combined_cat(self, cells, X, y_train, d, slots, n_classes, n, cat, gen, cat_perm, stride,
                            *, z=None, cat_mc=None, n_train_per_task=None):
        """Sync-free compact categorical adapter path for one-pass training."""
        if cat is None or not self.cfg.cat_adapter:
            return cells
        cat_dev = cat.to(X.device).bool()
        if d is not None and cat_mc is None:
            cat_dev = cat_dev & (torch.arange(cat_dev.shape[1], device=cat_dev.device)[None] < d.to(cat_dev.device)[:, None])
        if cat_mc is None and not bool(cat_dev.any()):
            return cells
        if z is not None:
            with torch.no_grad():
                feats, cols, valid = combined_stats(X, z[..., None], cat_dev, 1, n, self.cfg.cat_smooth,
                                                    cat_perm, gen, mc=cat_mc, n_train_per_task=n_train_per_task)
            labels = self.reg.col_label.weight.T[None].expand(X.shape[0], -1, -1)
        else:
            with torch.no_grad():
                feats, cols, valid = combined_stats(X, y_train, cat_dev, n_classes, n, self.cfg.cat_smooth,
                                                    cat_perm, gen, mc=cat_mc, n_train_per_task=n_train_per_task)
            labels = self.col.y_emb.weight[slots[:, :n_classes]]
        if feats is None:
            return cells
        emb = self.cat_stats(feats, labels).to(cells.dtype) * valid[:, None, :, None]
        tok = cols if stride == 1 else cols // stride
        B, N, _, E = cells.shape
        return cells.scatter_add(2, tok[:, None, :, None].expand(B, N, cols.shape[1], E), emb)

    @with_fused_kernels
    def forward(self, X, y_train, d=None, slots=None, n_classes=None, has_padding=None, cat=None, stride=None):
        n_train = y_train.shape[1]
        ctx = self.encode(X[:, :n_train], y_train, d, slots, n_classes, has_padding, cat=cat, stride=stride)
        return self.predict_logits(ctx, X[:, n_train:])

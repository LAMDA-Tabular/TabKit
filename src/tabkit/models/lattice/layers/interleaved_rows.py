"""Alternate column attention over rows with row attention over feature groups.

The class tokens evolve through the stack and serve as the last row block's queries.
"""

from __future__ import annotations

from functools import partial
from typing import Optional

import torch
from torch import nn, Tensor
from torch.utils.checkpoint import checkpoint

from ....batching import batch_capacity, transformer_workspace_per_token
from ....fit_offload import fit_chunk_bytes, offloading_fit
from ....nn.kv_cache import KVCacheEntry
from .inference_config import _default_max_batch_cells
from .kv_cache import KVCache


def _cell_budget(embeddings, config):
    """Respect both the interleaved grid cap and the encoder workspace target."""
    if config is None:
        return _default_max_batch_cells()
    limit = config["max_batch_cells"] if "max_batch_cells" in config else _default_max_batch_cells()
    budget = config.get("memory_budget_mb")
    if not budget:
        return limit
    per_cell = transformer_workspace_per_token(embeddings.size(-1), embeddings.element_size())
    cells = max(1, int(budget * (1 << 20)) // per_cell)
    return min(cells, limit) if limit else cells


def _chunk_len(total: int, seq_len: int, budget: int, batch: int = 1) -> int:
    """Balance tiles while counting every member against the same cell limit."""
    if budget <= 0 or seq_len <= 0 or total <= 0:
        return total
    return batch_capacity(total, seq_len * max(1, batch), budget, balanced=True)


class InterleavedRowInteraction(nn.Module):
    """Switch between (batch, groups, rows, width) and (batch, rows, tokens, width)."""

    def __init__(
        self,
        col_blocks: nn.ModuleList,
        row_blocks: nn.ModuleList,
        cls_tokens: nn.Parameter,
        out_ln: nn.Module,
        rope: Optional[nn.Module],
        embed_dim: int,
        num_cls: int,
        recompute: bool = False,
    ) -> None:
        super().__init__()
        if len(col_blocks) != len(row_blocks):
            raise ValueError(
                "interleave requires equal column and row block counts, got "
                f"{len(col_blocks)} and {len(row_blocks)}."
            )
        if len(col_blocks) < 1:
            raise ValueError("interleave requires at least one block pair.")
        self.col_blocks = col_blocks
        self.row_blocks = row_blocks
        self.cls_tokens = cls_tokens
        self.out_ln = out_ln
        self.rope = rope
        self.embed_dim = embed_dim
        self.num_cls = num_cls
        self.num_blocks = len(col_blocks)
        self.recompute = recompute

    @property
    def _attention_rope(self):
        # The fused QK norms apply the rotation; keep rope registered for saving.
        return None if getattr(self, "_use_fused_rope", False) else self.rope

    def _column_pass(
        self, features: Tensor, train_size: Optional[int], index: int
    ) -> Tensor:
        """Mix rows within each feature group: (B, T, G, E) -> (B, T, G, E)."""
        src = features.transpose(1, 2)  # (B, G, T, E)
        src = self.col_blocks[index](src, train_size)
        return src.transpose(1, 2)

    def _column_pass_chunked(
        self,
        features: Tensor,
        train_size: Optional[int],
        index: int,
        budget: int,
        col_cache: Optional[KVCache] = None,
        use_cache: bool = False,
        store_cache: bool = False,
    ) -> Tensor:
        """Column block over feature-group chunks, written back in place.

        Every feature group owns its own inducing points, so a group's output
        does not depend on which other groups share the batch: splitting ``G``
        is exact. The per-chunk K/V entries of the cached path are re-assembled
        into the single per-block entry the rest of the pipeline expects.
        """
        B, T, G, _ = features.shape
        step = _chunk_len(G, T, budget, B)

        if step >= G and features.device == self.cls_tokens.device:
            src = features.transpose(1, 2)
            if col_cache is None:
                out = self.col_blocks[index](src, train_size)
            else:
                out = self.col_blocks[index].forward_with_cache(
                    src, col_cache, index, train_size, use_cache, store_cache
                )
            return out.transpose(1, 2)

        if col_cache is None:
            for g0 in range(0, G, step):
                chunk = features[:, :, g0 : g0 + step]
                src = chunk.to(self.cls_tokens.device).transpose(1, 2)
                out = self.col_blocks[index](src, train_size)
                chunk.copy_(out.transpose(1, 2))
            return features

        if use_cache:
            entry = col_cache.kv[index]
            # Entries keep the full batch shape: (B, G, num_heads, seq, head_dim).
            col_dim = entry.key.dim() - 4
            for g0 in range(0, G, step):
                g1 = min(g0 + step, G)
                shim = KVCache()
                shim.kv[index] = KVCacheEntry(
                    key=entry.key.narrow(col_dim, g0, g1 - g0),
                    value=entry.value.narrow(col_dim, g0, g1 - g0),
                )
                chunk = features[:, :, g0:g1]
                out = self.col_blocks[index].forward_with_cache(
                    chunk.to(self.cls_tokens.device).transpose(1, 2), shim, index, train_size, True, False
                )
                chunk.copy_(out.transpose(1, 2))
            return features

        entries = []
        for g0 in range(0, G, step):
            tmp = KVCache()
            chunk = features[:, :, g0 : g0 + step]
            out = self.col_blocks[index].forward_with_cache(
                chunk.to(self.cls_tokens.device).transpose(1, 2), tmp, index, train_size, False, True
            )
            chunk.copy_(out.transpose(1, 2))
            entries.append(tmp.kv[index])
        col_cache.kv[index] = KVCacheEntry.concat(entries, dim=entries[0].key.dim() - 4)
        return features

    def _row_round(
        self,
        block: nn.Module,
        cls: Tensor,
        features: Tensor,
        key_mask: Optional[Tensor],
        budget: int,
        last: bool,
    ) -> tuple[Tensor, Tensor]:
        """Row block over row chunks, written back in place.

        The row block only attends across the tokens of a single row, so rows
        are independent and splitting ``T`` is exact.
        """
        B, T, _, _ = cls.shape
        step = _chunk_len(T, features.shape[2] + self.num_cls, budget, B)

        if step >= T and features.device == cls.device:
            tokens = torch.cat((cls, features), dim=2)  # (B, T, C+G, E)
            if last:
                return (
                    block(q=cls, k=tokens, v=tokens, key_padding_mask=key_mask, rope=self._attention_rope),
                    features,
                )
            tokens = block(tokens, key_padding_mask=key_mask, rope=self._attention_rope)
            return tokens[..., : self.num_cls, :], tokens[..., self.num_cls :, :]

        for t0 in range(0, T, step):
            t1 = min(t0 + step, T)
            cls_chunk = cls[:, t0:t1]
            feat_chunk = features[:, t0:t1]
            mask = None if key_mask is None else key_mask[:, t0:t1]
            tokens = torch.cat((cls_chunk, feat_chunk.to(cls.device)), dim=2)
            if last:
                cls[:, t0:t1] = block(
                    q=cls_chunk, k=tokens, v=tokens, key_padding_mask=mask, rope=self._attention_rope
                )
            else:
                out = block(tokens, key_padding_mask=mask, rope=self._attention_rope)
                cls[:, t0:t1] = out[..., : self.num_cls, :]
                feat_chunk.copy_(out[..., self.num_cls :, :])
                del out
            del tokens
        return cls, features

    def _round(
        self,
        index: int,
        cls: Tensor,
        features: Tensor,
        key_mask: Optional[Tensor],
        train_size: Optional[int],
    ) -> tuple[Tensor, Tensor]:
        """One full interleaved round; the class tokens keep evolving."""
        features = self._column_pass(features, train_size, index)
        x = torch.cat((cls, features), dim=2)  # (B, T, C+G, E)
        x = self.row_blocks[index](x, key_padding_mask=key_mask, rope=self._attention_rope)
        return x[..., : self.num_cls, :], x[..., self.num_cls :, :]

    def _final_round(
        self,
        index: int,
        cls: Tensor,
        features: Tensor,
        key_mask: Optional[Tensor],
        train_size: Optional[int],
    ) -> Tensor:
        """Last round: the row block queries only with the class tokens."""
        features = self._column_pass(features, train_size, index)
        x = torch.cat((cls, features), dim=2)  # (B, T, C+G, E)
        return self.row_blocks[index](
            q=cls, k=x, v=x, key_padding_mask=key_mask, rope=self._attention_rope
        )

    def forward(
        self,
        embeddings: Tensor,
        d: Optional[Tensor] = None,
        mgr_config: Optional[dict] = None,
        train_size: Optional[int] = None,
    ) -> Tensor:
        """Map (B, T, num_cls + G, E) feature tokens to (B, T, num_cls * E).

        ``train_size`` restricts the column blocks' inducing-point
        keys/values to the leading rows, preserving the baseline's
        information-leak guard inside the interleaved schedule.
        """
        B, T, HC, E = embeddings.shape

        # Drop the reserved (-100) class-token slots: like the baseline, the
        # class tokens come from the learnable parameter, not the column pass.
        features = embeddings[:, :, self.num_cls :, :]  # (B, T, G, E)
        cls = self.cls_tokens.to(dtype=features.dtype).expand(B, T, self.num_cls, self.embed_dim)

        # Same padding-mask construction as RowInteraction (inactive when
        # d is None, e.g. the default --ignore_d True training configuration).
        key_mask: Optional[Tensor] = None
        if d is not None:
            d = d + self.num_cls
            indices = torch.arange(HC, device=embeddings.device).view(1, 1, HC)
            key_mask = indices.expand(B, T, HC) >= d.view(B, 1, 1)  # (B, T, HC)

        last = self.num_blocks - 1
        budget = _cell_budget(embeddings, mgr_config)
        if not self.training and (features.device != cls.device or (budget > 0 and not torch.is_grad_enabled())):
            # Chunked evaluation writes back into the same feature buffer, so the
            # footprint stays flat as the table grows in rows or columns instead
            # of scaling with ``T x G``.
            cls = cls.clone(memory_format=torch.contiguous_format)
            for i in range(self.num_blocks):
                features = self._column_pass_chunked(features, train_size, i, budget)
                cls, features = self._row_round(
                    self.row_blocks[i], cls, features, key_mask, budget, i == last
                )
            return self.out_ln(cls).flatten(-2)  # (B, T, C*E)

        for i in range(self.num_blocks):
            if i < last:
                if self.recompute:
                    cls, features = checkpoint(
                        partial(
                            self._round, i, key_mask=key_mask, train_size=train_size
                        ),
                        cls,
                        features,
                        use_reentrant=False,
                    )
                else:
                    cls, features = self._round(i, cls, features, key_mask, train_size)
            else:
                if self.recompute:
                    cls = checkpoint(
                        partial(
                            self._final_round,
                            i,
                            key_mask=key_mask,
                            train_size=train_size,
                        ),
                        cls,
                        features,
                        use_reentrant=False,
                    )
                else:
                    cls = self._final_round(i, cls, features, key_mask, train_size)

        return self.out_ln(cls).flatten(-2)  # (B, T, C*E)

    def _buffered_query(self, embeddings: Tensor, col_cache: KVCache, budget: int) -> Tensor:
        """Reuse one row-major token buffer across cached column and row blocks."""
        batch, rows, tokens, dim = embeddings.shape
        groups = tokens - self.num_cls
        col_step = _chunk_len(groups, rows, budget, batch)
        row_step = _chunk_len(rows, tokens, budget, batch)
        workspace = embeddings.new_empty((batch, rows, tokens, dim))
        workspace[:, :, :self.num_cls].copy_(self.cls_tokens)
        features = embeddings[:, :, self.num_cls:]
        destination = workspace[:, :, self.num_cls:]
        readout = embeddings.new_empty((batch, rows, self.num_cls, dim))

        for i, (col, row) in enumerate(zip(self.col_blocks, self.row_blocks)):
            entry = col_cache.kv[i]
            for g in range(0, groups, col_step):
                span = slice(g, g + col_step)
                kv = entry if col_step == groups else entry[:, span]
                col.replay_cached(features[:, :, span].transpose(1, 2), kv,
                                  out=destination[:, :, span].transpose(1, 2))
            features = destination
            for t in range(0, rows, row_step):
                span = slice(t, t + row_step)
                chunk = workspace[:, span]
                if i == self.num_blocks - 1:
                    row(q=chunk[:, :, :self.num_cls], k=chunk, v=chunk,
                        rope=self._attention_rope, out=readout[:, span])
                else:
                    row(chunk, rope=self._attention_rope, out=chunk)
        return self.out_ln(readout).flatten(-2)

    def forward_with_cache(
        self, embeddings, col_cache, *, train_size=None, use_cache=False, store_cache=True, mgr_config=None,
    ):
        """Reuse each interleaved column block's support-side inducing states."""
        if use_cache == store_cache or (store_cache and train_size is None):
            raise ValueError("Select one cache operation and provide train_size when storing")
        B, T, _, _ = embeddings.shape
        features = embeddings[:, :, self.num_cls :, :]
        cls = self.cls_tokens.to(dtype=features.dtype).expand(B, T, self.num_cls, self.embed_dim)
        last = self.num_blocks - 1
        budget = _cell_budget(embeddings, mgr_config)
        if store_cache and offloading_fit():
            limit = max(1, fit_chunk_bytes(cls.device) // (self.embed_dim * features.element_size()))
            budget = min(budget, limit) if budget > 0 else limit
        chunked = features.device != cls.device or (budget > 0 and not torch.is_grad_enabled())
        if (use_cache and chunked and not self.training and embeddings.is_cuda
                and embeddings.dtype == torch.float32 and embeddings.numel()
                and embeddings.shape[2] > self.num_cls and getattr(self, "_shared_query_tokens", False)
                and all(i in col_cache.kv and col_cache.kv[i].is_valid() for i in range(self.num_blocks))):
            try:
                return self._buffered_query(embeddings, col_cache, budget)
            except torch.cuda.OutOfMemoryError:
                # The chunked path below can run without a full row-major buffer.
                pass
        if chunked:
            # A single row can already be contiguous while aliasing the learned tokens.
            cls = cls.clone(memory_format=torch.contiguous_format)
        for i, (col, row) in enumerate(zip(self.col_blocks, self.row_blocks)):
            if chunked:
                features = self._column_pass_chunked(
                    features, train_size, i, budget, col_cache, use_cache, store_cache
                )
                cls, features = self._row_round(row, cls, features, None, budget, i == last)
                continue
            features = col.forward_with_cache(
                features.transpose(1, 2), col_cache=col_cache, block_idx=i,
                train_size=train_size, use_cache=use_cache, store_cache=store_cache,
            ).transpose(1, 2)
            tokens = torch.cat((cls, features), dim=2)
            if i == self.num_blocks - 1:
                cls = row(q=cls, k=tokens, v=tokens, rope=self._attention_rope)
            else:
                tokens = row(tokens, rope=self._attention_rope)
                cls, features = tokens[..., :self.num_cls, :], tokens[..., self.num_cls:, :]
        return self.out_ln(cls).flatten(-2)

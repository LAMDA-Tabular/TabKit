# Copyright 2026 H2O.ai, Inc.
# SPDX-License-Identifier: Apache-2.0
# Portions adapted from tabicl v2.1.1 (BSD-3-Clause); modified by H2O.ai.

import math

import torch
import torch.nn.functional as F
from torch import nn

from ....modeling_outputs import record_query_features
from ....nn.embeddings import mixed_radix_digits
from ....nn.readout import MLPReadout
from .config import LOGIT_SOFTCAP, TabH2OConfig
from .layers import Block, InducedBlock, ScaledStack, rope_angles, stage_norm

CHUNK_TOKENS = 1 << 18
NODE_TEMPERATURE = 0.9


def _chunks(n_items: int, tokens_per_item: int) -> list[slice]:
    """Split ``n_items`` into runs of at most ``CHUNK_TOKENS`` tokens."""
    size = max(1, CHUNK_TOKENS // tokens_per_item)
    return [
        slice(start, min(start + size, n_items)) for start in range(0, n_items, size)
    ]


def _softcap(logits: torch.Tensor) -> torch.Tensor:
    return LOGIT_SOFTCAP * torch.tanh(logits / LOGIT_SOFTCAP)


def balanced_groups(n_classes: int, max_classes: int) -> torch.Tensor:
    """The group of each of ``n_classes`` sorted classes, at most
    ``max_classes`` contiguous groups of nearly equal size."""
    n_groups = min(math.ceil(n_classes / max_classes), max_classes)
    groups, start = torch.empty(n_classes, dtype=torch.long), 0
    for group in range(n_groups):
        size = math.ceil((n_classes - start) / (n_groups - group))
        groups[start : start + size] = group
        start += size
    return groups


def _label_embedding(
    stage: nn.Module, y: torch.Tensor, n_classes: int | None
) -> torch.Tensor:
    """Embed labels with a stage's class (one-hot) or target encoder."""
    if n_classes is None:
        return stage.reg_y_encoder(y.unsqueeze(-1))
    encoder = stage.cls_y_encoder
    return encoder(F.one_hot(y.long(), encoder.in_features).float())


class ColEmbedding(nn.Module):
    """Embeds every cell from its feature group and the distribution of its
    column, with training labels added to the training rows."""

    def __init__(self, config: TabH2OConfig):
        super().__init__()
        dim = config.embed_dim
        self.group_size = config.col_feature_group_size
        self.in_linear = nn.Linear(self.group_size, dim)
        self.tf_col = ScaledStack(
            [
                InducedBlock(
                    dim, config.col_nhead, dim * config.ff_factor, config.col_num_inds
                )
                for _ in range(config.col_num_blocks)
            ]
        )
        self.cls_y_encoder = nn.Linear(config.max_classes, dim)
        self.reg_y_encoder = nn.Linear(1, dim)

    def group(self, X: torch.Tensor) -> torch.Tensor:
        """(B, T, H) tables to (B * H, T, group_size) columns: group j holds
        the features 1, 2, 4, ... places after feature j, cyclically."""
        index = torch.arange(X.shape[-1], device=X.device)
        offsets = [2**i for i in range(self.group_size)]
        grouped = torch.stack([X[..., (index + o) % X.shape[-1]] for o in offsets], -1)
        return grouped.transpose(1, 2).flatten(0, 1)

    def forward(self, columns: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """(N, T, group_size) columns and (N, n_train, dim) label embeddings
        to (N, T, dim) cell embeddings."""
        n_train = labels.shape[1]
        x = self.in_linear(columns)
        x[:, :n_train] += labels
        x0 = x
        for index, block in enumerate(self.tf_col.blocks):
            x = block(self.tf_col.scale(x, x0, index), n_train)
        return x


class RowInteraction(nn.Module):
    """Summarizes the cells of each row into CLS token outputs."""

    def __init__(self, config: TabH2OConfig):
        super().__init__()
        dim = config.embed_dim
        self.head_dim = dim // config.row_nhead
        blocks = [
            Block(dim, config.row_nhead, dim * config.ff_factor)
            for _ in range(config.row_num_blocks)
        ]
        self.tf_row = nn.ModuleDict({"blocks": nn.ModuleList(blocks)})
        self.cls_tokens = nn.Parameter(torch.empty(config.row_num_cls, dim))
        self.out_ln = nn.RMSNorm(dim)

    def forward(self, cells: torch.Tensor) -> torch.Tensor:
        """(N, H, dim) cells to (N, row_num_cls * dim) rows."""
        n_cls = len(self.cls_tokens)
        tokens = self.cls_tokens.to(cells.dtype).expand(len(cells), -1, -1)
        x = torch.cat([tokens, cells], dim=1)
        rope = rope_angles(x.shape[1], self.head_dim, x.device)
        *blocks, last = self.tf_row["blocks"]
        for block in blocks:
            x = block(x, rope=rope)
        return self.out_ln(last(x[:, :n_cls], context=x, rope=rope)).flatten(-2)


class ICLearning(nn.Module):
    """Predicts test rows by attending to the labeled training rows."""

    def __init__(self, config: TabH2OConfig):
        super().__init__()
        dim = config.icl_dim
        self.tf_icl = ScaledStack(
            [
                Block(dim, config.icl_nhead, dim * config.ff_factor, ssmax=True)
                for _ in range(config.icl_num_blocks)
            ]
        )
        self.ln = nn.RMSNorm(dim)
        self.cls_y_encoder = nn.Linear(config.max_classes, dim)
        self.reg_y_encoder = nn.Linear(1, dim)
        self.cls_decoder = MLPReadout(dim, config.max_classes)
        self.reg_decoder = MLPReadout(dim, config.num_quantiles)

    def forward(
        self, R: torch.Tensor, y: torch.Tensor, n_classes: int | None
    ) -> torch.Tensor:
        """(B, T, dim) rows, the first y.shape[1] of them labeled by ``y``, to
        (B, n_test, out) decoder outputs for the remaining rows."""
        n_train = y.shape[1]
        labels = _label_embedding(self, y, n_classes)
        x = torch.cat([R[:, :n_train] + labels, R[:, n_train:]], dim=1)
        x0 = x
        *blocks, last = self.tf_icl.blocks
        for index, block in enumerate(blocks):
            x = block(self.tf_icl.scale(x, x0, index), n_context=n_train)
        x = self.tf_icl.scale(x, x0, len(blocks))
        x = self.ln(last(x[:, n_train:], context=x[:, :n_train]))
        return (self.reg_decoder if n_classes is None else self.cls_decoder)(x)


class TabH2OModel(nn.Module):
    """Column embedding, row interaction and in-context learning."""

    def __init__(self, config: TabH2OConfig):
        super().__init__()
        self.config = config
        self.col_embedder = ColEmbedding(config)
        self.col_post_norm = nn.RMSNorm(config.embed_dim)
        self.row_interactor = RowInteraction(config)
        self.row_post_norm = nn.RMSNorm(config.icl_dim)
        self.icl_predictor = ICLearning(config)

    @property
    def device(self) -> torch.device:
        return self.col_post_norm.weight.device

    def forward(
        self, X: torch.Tensor, y: torch.Tensor, n_classes: int | None, amp: bool
    ) -> torch.Tensor:
        """Predict the rows of the (B, T, H) tables ``X`` after the first
        ``y.shape[1]``, which ``y`` labels: class indices for ``n_classes``,
        otherwise standardized targets.

        Returns float32 (B, n_test, n_classes) scores, softcapped logits or,
        above ``max_classes`` classes, log-probabilities; for regression the
        (B, n_test, num_quantiles) quantile grid. ``amp`` runs CUDA float16
        autocast.
        """
        with torch.autocast(self.device.type, dtype=torch.float16, enabled=amp):
            R = self._rows(X, y, n_classes, torch.float16 if amp else torch.float32)
            if n_classes is not None and n_classes > self.config.max_classes:
                hierarchy = [self._hierarchy(r, t, n_classes) for r, t in zip(R, y)]
                return torch.log(torch.stack(hierarchy) + 1e-6)
            out = torch.cat(
                [
                    self.icl_predictor(R[part], y[part], n_classes)
                    for part in _chunks(len(R), R.shape[1])
                ]
            )
            if n_classes is not None:
                out = _softcap(out[..., :n_classes])
        return out.float()

    def _rows(
        self,
        X: torch.Tensor,
        y: torch.Tensor,
        n_classes: int | None,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """(B, T, H) tables to (B, T, icl_dim) float32 row representations;
        the cell embeddings between the stages are kept in ``dtype``."""
        B, T, H = X.shape
        dim = self.row_interactor.cls_tokens.size(-1)
        columns = self.col_embedder.group(X)
        if n_classes is None or n_classes <= self.config.max_classes:
            labels = [_label_embedding(self.col_embedder, y, n_classes)]
        else:
            labels = [
                _label_embedding(self.col_embedder, digit, classes)
                for digit, classes in mixed_radix_digits(y, n_classes, self.config.max_classes)
            ]
        cells = torch.empty(B * H, T, dim, dtype=dtype, device=X.device)
        for part in _chunks(len(cells), T):
            tables = torch.arange(part.start, part.stop, device=X.device) // H
            embedded = (self.col_embedder(columns[part], e[tables]) for e in labels)
            cells[part] = sum(embedded) / len(labels)
        return self.interact_rows(cells.view(B, H, T, dim))

    def interact_rows(self, cells):
        B, H, T, _ = cells.shape
        n_cls = len(self.row_interactor.cls_tokens)
        record_query_features(self, cells)
        R = torch.empty(B * T, self.config.icl_dim, device=cells.device)
        for part in _chunks(len(R), H + n_cls):
            rows = torch.arange(part.start, part.stop, device=cells.device)
            row_cells = stage_norm(self.col_post_norm, cells[rows // T, :, rows % T])
            R[part] = self.row_interactor(row_cells)
        return stage_norm(self.row_post_norm, R.view(B, T, -1))

    def _hierarchy(
        self, R: torch.Tensor, y: torch.Tensor, n_classes: int
    ) -> torch.Tensor:
        """Class probabilities of the test rows of one (T, icl_dim) table
        whose labels outnumber ``max_classes``, from a tree of classifiers:
        each node splits its classes into at most ``max_classes`` groups."""
        test = R[len(y) :]

        def node(train: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
            classes = torch.unique(labels)
            local = torch.searchsorted(classes, labels)
            leaf = len(classes) <= self.config.max_classes
            if not leaf:
                groups = balanced_groups(len(classes), self.config.max_classes)
                local = groups.to(labels.device)[local]
            n_local = int(local.max()) + 1
            rows = torch.cat([train, test])[None]
            logits = self.icl_predictor(rows, local[None].float(), n_local)
            probs = torch.softmax(
                _softcap(logits[0, :, :n_local]) / NODE_TEMPERATURE, -1
            )
            if leaf:
                out = torch.zeros(len(test), n_classes, device=R.device)
                out[:, classes.long()] = probs.float()
                return out
            return sum(
                node(train[local == g], labels[local == g]) * probs[:, g : g + 1]
                for g in range(n_local)
            )

        return node(R[: len(y)], y)


class TabH2OReplay:
    """The fixed-support column and row passes shared by task heads and fitted members."""

    def __init__(self, network, class_count, cache_content, amp):
        self.network = network
        self.class_count = class_count
        self.cache_content = cache_content
        self.amp = amp

    def _rows(self, x, y, col_cache):
        net = self.network
        col = net.col_embedder
        batch, rows, width = x.shape
        columns = col.group(x)
        dtype = torch.float16 if (x.is_cuda if self.amp is None else self.amp) else torch.float32
        cells = x.new_empty((len(columns), rows, net.config.embed_dim), dtype=dtype)
        building = y is not None
        if building:
            labels = _label_embedding(col, y, self.class_count)
        for part in _chunks(len(columns), rows):
            h = col.in_linear(columns[part])
            if building:
                h = (
                    h
                    + labels[
                        torch.arange(part.start, part.stop, device=x.device) // width
                    ]
                )
            x0 = h
            for index, block in enumerate(col.tf_col.blocks):
                h = col.tf_col.scale(h, x0, index)
                cross = block.multihead_attn2
                if building:
                    latent = block.multihead_attn1(
                        block.ind_vectors.expand(len(h), -1, -1), context=h
                    )
                    kv = cross.attn.key_value(cross.norm1(latent))
                    col_cache[index].append(kv)
                else:
                    kv = tuple(t[part] for t in col_cache[index])
                h = cross(h, cached_kv=kv)
            cells[part] = h
        if building:
            for index, parts in enumerate(col_cache):
                col_cache[index] = tuple(
                    torch.cat(segments) for segments in zip(*parts, strict=True)
                )
        return net.interact_rows(cells.view(batch, width, rows, -1))

    def encode_support(self, support, labels):
        net = self.network
        columns = [[] for _ in net.col_embedder.tf_col.blocks]
        icl = net.icl_predictor
        with torch.autocast(
            support.device.type, dtype=torch.float16, enabled=support.is_cuda if self.amp is None else self.amp
        ):
            h = self._rows(support.float(), labels.float(), columns)
            h = h + _label_embedding(icl, labels.float(), self.class_count)
            x0, layers = h, []
            for index, block in enumerate(icl.tf_icl.blocks):
                h = icl.tf_icl.scale(h, x0, index)
                normalized = block.norm1(h)
                kv = block.attn.key_value(normalized)
                if self.cache_content != "repr":
                    kv = icl.row_attention.pack(kv)
                kv = icl.row_attention.calibrated_kv(
                    kv, normalized, project=lambda: block.attn.scaled_query(normalized)
                )
                layers.append((h, *kv[2:]) if self.cache_content == "repr" else kv)
                if index + 1 < len(icl.tf_icl.blocks):
                    h = block(h, cached_kv=kv)
        return {"column": columns, "icl": layers}

    def decode_query(self, query, layers):
        icl = self.network.icl_predictor
        with torch.autocast(
            query.device.type, dtype=torch.float16, enabled=query.is_cuda if self.amp is None else self.amp
        ):
            x0 = h = self._rows(query.float(), None, layers["column"])
            for index, (block, state) in enumerate(
                zip(icl.tf_icl.blocks, layers["icl"], strict=True)
            ):
                h = icl.tf_icl.scale(h, x0, index)
                if self.cache_content == "repr":
                    state = (*block.attn.key_value(block.norm1(state[0])), *state[1:])
                h = block(h, cached_kv=state)
            h = icl.ln(h)
            out = (
                icl.reg_decoder(h)
                if self.class_count is None
                else _softcap(icl.cls_decoder(h)[..., : self.class_count])
            )
        return out.float()

# Copyright 2026 Aiden-Jeon. Apache-2.0, see NOTICE for third-party attribution.
# Adapted for TabKit inference and native context management.
"""TabSil network with a joint validation path and reusable refit context."""

import torch
from torch import nn
from torch.nn import functional as F

from ...batching import transformer_chunk_cells
from ...modeling_outputs import record_query_layer, record_support_layer
from ...nn.fourier import fourier_chunk_rows, project_cell_rows
from ...nn.layernorm import LayerNorm
from ...nn.rmsnorm import RMSNorm
from .configuration_tabsil_v1_5 import N_QUANTILES, NetworkConfig
from .layers import (
    N_FOURIER,
    N_HARMONICS,
    Block,
    CellStats,
    FourierCellEncoder,
    InducedBlock,
    PreHeadMLP,
    RetrievalDecoder,
    TargetEncoder,
    _group,
    group_offsets,
)

TASKS = ("classification", "regression")
MAX_CHUNK_CELLS = 1 << 19


def _column_summaries(column, support, limit):
    """Tile (member, feature) in cache order, keeping all support rows for each column."""
    batch, rows, features, _ = support.shape
    width = max(1, limit // max(rows, len(column.inducing)))
    if batch * features <= width:
        return column.summary(support.transpose(1, 2).flatten(0, 1))
    # Slice before transposing to avoid a dense copy of the entire multi-member grid.
    return torch.cat([
        column.summary(tile.transpose(1, 2).flatten(0, 1))
        for members in support.split(max(1, width // features), dim=0)
        for tile in members.split(width, dim=2)
    ])


class TabSilNetwork(nn.Module):
    def __init__(self, config: NetworkConfig | None = None) -> None:
        super().__init__()
        self.config = config = config or NetworkConfig()
        e, g, d = (config.emsize, config.features_per_group, config.icl_dim)
        hidden = config.gate_hidden
        self.offsets = group_offsets(g)
        self.cell_encoder = FourierCellEncoder(g, e)
        self.cell_target = nn.ModuleDict(
            {t: TargetEncoder(t, config.n_out, e) for t in TASKS}
        )
        self.icl_target = nn.ModuleDict(
            {t: TargetEncoder(t, config.n_out, d) for t in TASKS}
        )
        self.cell_target_norm = LayerNorm(e)
        self.icl_target_norm = LayerNorm(d)
        self.column_blocks = nn.ModuleList(
            (
                InducedBlock(
                    e, config.column_heads, config.n_inducing, config.ff_factor, hidden
                )
                for _ in range(config.column_blocks)
            )
        )
        self.cls_tokens = nn.Parameter(
            nn.init.trunc_normal_(torch.empty(config.n_cls, e), std=0.02)
        )
        self.row_blocks = nn.ModuleList(
            (
                Block(
                    e,
                    config.row_heads,
                    config.ff_factor,
                    rope_base=config.rope_base,
                    zero_out=False,
                    temperature="gated_logscale",
                    gate_hidden=hidden,
                )
                for _ in range(config.row_blocks)
            )
        )
        self.row_norm = RMSNorm(e)
        self.icl_layers = nn.ModuleList(
            (
                Block(
                    d,
                    config.nhead,
                    config.ff_factor,
                    temperature="logscale",
                    gate_hidden=hidden,
                )
                for _ in range(config.nlayers)
            )
        )
        self.icl_norm = RMSNorm(d)
        self.pre_head = nn.ModuleDict(
            {t: PreHeadMLP(d, config.ff_factor) for t in TASKS}
        )
        self.heads = nn.ModuleDict(
            {
                "classification": RetrievalDecoder(
                    d,
                    config.decoder_heads,
                    config.decoder_head_dim,
                    config.n_out,
                    hidden,
                ),
                "regression": nn.Linear(d, N_QUANTILES),
            }
        )

    def _target(
        self,
        stage: str,
        task: str,
        y_train: torch.Tensor,
        rows: int,
        like: torch.Tensor,
    ):
        target = getattr(self, f"{stage}_target")[task](y_train, like.dtype)
        target = getattr(self, f"{stage}_target_norm")(target)
        return F.pad(target, (0, 0, 0, rows - y_train.shape[1]))

    def _encode_rows(self, x, labels, task, n_train, cache, saved):
        cfg = self.config
        b, r, c = x.shape
        stats = (
            CellStats(x, n_train)
            if cache is None
            else CellStats.from_fields(cache["stats"])
        )
        if saved is not None:
            saved["stats"] = vars(stats)
            saved["summaries"] = []
        limit = transformer_chunk_cells(x.device, cfg.emsize, MAX_CHUNK_CELLS, element_bytes=x.element_size())
        step = max(1, limit // (b * (c + cfg.n_cls)))
        embed_step = fourier_chunk_rows(
            x.device, min(r, max(1, limit // (b * c))), b * c,
            frequencies=cfg.features_per_group * (N_FOURIER + N_HARMONICS),
            width=cfg.emsize, dtype=x.dtype,
        )

        def cells(span):
            return self.cell_encoder(
                *(_group(t, self.offsets) for t in stats.features(x[:, span], None))
            )

        h = project_cell_rows(cells, r, embed_step)
        if labels is not None:
            h = h + self._target("cell", task, labels, r, h)[:, :, None]
        cls = self.cls_tokens.to(h.dtype).expand(b, r, -1, -1)
        for i, (column, row) in enumerate(
            zip(self.column_blocks, self.row_blocks, strict=True)
        ):
            if cache is None:
                summary = _column_summaries(column, h[:, :n_train], limit)
                if saved is not None:
                    saved["summaries"].append(summary)
            else:
                summary = cache["summaries"][i]
            last = i == len(self.row_blocks) - 1
            cls_parts, cells_parts = [], []
            for start in range(0, r, step):
                chunk = h[:, start : start + step]
                length = chunk.size(1)
                hc = chunk.transpose(1, 2).reshape(b * c, length, cfg.emsize)
                hc = column.spread(hc, summary)
                hr = hc.view(b, c, length, -1).transpose(1, 2)
                tokens = torch.cat(
                    (cls[:, start : start + step].to(hr.dtype), hr), dim=2
                )
                tokens = row(
                    tokens.flatten(0, 1), n_queries=cfg.n_cls if last else None
                )
                tokens = tokens.unflatten(0, (b, length))
                cls_parts.append(tokens[:, :, : cfg.n_cls])
                if not last:
                    cells_parts.append(tokens[:, :, cfg.n_cls :])
            cls = cls_parts[0] if r <= step else torch.cat(cls_parts, 1)
            if not last:
                h = cells_parts[0] if r <= step else torch.cat(cells_parts, 1)
        return self.row_norm(cls).reshape(b, r, cfg.icl_dim)

    def forward(self, x, y, task, policy, *, n_classes=None, cache=None, store=False):
        """Run either one joint episode, support encoding, or query-only replay."""
        if cache is None:
            n_train = y.shape[1]
            labels = y.remainder(self.config.n_out) if task == "classification" else y
        else:
            n_train = cache["stats"]["sorted"].shape[-1]
            labels = None
        saved = {"layers": []} if store else None
        rows = self._encode_rows(x, labels, task, n_train, cache, saved)
        if labels is not None:
            rows = rows + self._target("icl", task, labels, rows.size(1), rows)
        for i, layer in enumerate(self.icl_layers):
            kv = cache["layers"][i] if cache is not None else None
            rows, kv = layer.context_rows(rows, policy, n_train, kv, store=store)
            record_query_layer(layer, rows)
            if store:
                record_support_layer(i, rows)
                saved["layers"].append(kv)
        decoder = self.heads[task]
        if store and task == "regression":
            return saved
        # Joint inference keeps the release's projection shape across all rows.
        rows = self.pre_head[task](self.icl_norm(rows))
        if task == "classification" and cache is None:
            keys = decoder.keys(rows[:, :n_train])
            labels = F.one_hot(y.long(), max(self.config.n_out, n_classes or 0)).float()
            if store:
                saved.update(keys=keys, labels=labels)
        if store:
            return saved
        query = rows if cache is not None else rows[:, n_train:]
        if task == "regression":
            return decoder(query)
        if cache is not None:
            keys, labels = cache["keys"], cache["labels"]
        return decoder.from_keys(query, keys, labels, n_train)

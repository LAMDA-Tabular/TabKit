"""EXAONE Tabular 1.5 interleaves column and row attention before row-wise ICL."""

from math import prod

import torch
from torch import nn
from torch.nn import functional as F

from ..._cgroup_memory import host_memory_budget
from ..._projection import next_projection_group
from ...batching import (
    batch_capacity,
    chunk_memory_limit,
    cuda_available_bytes,
    transformer_chunk_cells,
    transformer_workspace_per_token,
)
from ...fit_offload import FitBuffer, fit_offload, offloading_fit
from ...member_cache import stage_layers
from ...modeling_outputs import FeatureSite, record_query_features, replaying_support
from ...modeling_utils import CachedSupportMixin, TabModel, categorical_mask_for
from ...nn.rmsnorm import rms_norm
from ...nn.rotary import reuse_rotary_tables
from .._table_views import with_table_views
from .configuration_exaone_tabular_v1_5 import EXAONETabularV15Config
from .layers import EPS, AttentionBlock, CellEncoder, ColumnLayer, column_statistics, embed_labels


COLUMN_TILE_SIZE = 524288
ROW_TILE_SIZE = 262144


def _checkpoint_key(key):
    key = key.replace("/", ".").replace("-", "_").removesuffix(".gain")
    for stage in ("row", "context"):
        if key.startswith(stage + ".") and not key.split(".")[1].isdigit():
            key = key.replace(".", "_", 1)
    return key


class OutputHead(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.context_width
        self.norm = nn.Parameter(torch.ones(width))
        self.hidden_in = nn.Linear(width, 2 * width, bias=False)
        self.hidden_out = nn.Linear(2 * width, width, bias=False)
        self.output = nn.Linear(width, 10 if config.task == "classification" else config.quantiles)
        self.rmsnorm_backend = config.rmsnorm_backend

    def forward(self, x):
        hidden = rms_norm(x, self.norm, EPS, backend=self.rmsnorm_backend)
        return self.output(x + self.hidden_out(F.gelu(self.hidden_in(hidden))))


def _token_grid(tokens, cells, previous):
    """Reuse a private layout, retaining the tokens updated by the previous layer."""
    if previous is None:
        return torch.cat((tokens, cells), dim=2) if tokens.size(2) else cells.contiguous()
    previous[:, :, tokens.size(2):].copy_(cells)
    return previous


def _encoder_workspace(shape, device):
    """Keep a single FP32 grid and reserve space for one attention tile."""
    size = prod(shape) * torch.float32.itemsize
    if offloading_fit():
        host = FitBuffer(shape, device, torch.float32)
    elif device.type != "cuda":
        return torch.empty(shape, device=device, dtype=torch.float32), max(ROW_TILE_SIZE, COLUMN_TILE_SIZE)
    else:
        available = cuda_available_bytes(device)
        budget = min(chunk_memory_limit(device), available // 2)
        if size + budget <= available:
            try:
                grid = torch.empty(shape, device=device, dtype=torch.float32)
            except torch.cuda.OutOfMemoryError:
                pass  # A contiguous allocation can fail even when allocator totals fit.
            else:
                tokens = budget // transformer_workspace_per_token(shape[-1], 4)
                return grid, tokens
        # Avoid moving a device OOM into the host allocator on multi-member fits.
        if size > 2 * host_memory_budget():
            raise torch.cuda.OutOfMemoryError("EXAONE encoder workspace exceeds available GPU and host budgets")
        with fit_offload("cpu", device):
            host = FitBuffer(shape, device, torch.float32)
    return host.data, host.budget // (shape[-1] * torch.float32.itemsize)


def _tile_step(items, batch, length, budget):
    # The flattened member/sequence axis must fit the attention launch grid.
    return batch_capacity(items, batch * length, min(budget, 65535 * length), balanced=True)


def _update_columns(column, cells, header, support, budget, store):
    """Update a feature slice at a time, preserving complete column sequences."""
    batch, rows, features, _ = cells.shape
    headers = header.size(2)
    length = max(rows + headers, len(column.summary_vectors))
    step = _tile_step(features, batch, length, min(COLUMN_TILE_SIZE, budget))
    for start in range(0, features, step):
        span = slice(start, start + step)
        view = cells[:, :, span]
        chunk = torch.cat((header[:, span], view.to(header.device).transpose(1, 2)), dim=2)
        values, summary = column(chunk.flatten(0, 1), headers + support, None, inplace=True)
        values = values.view_as(chunk)
        header[:, span].copy_(values[:, :, :headers])
        view.copy_(values[:, :, headers:].transpose(1, 2))
        if store is not None:
            # Replay indexes flattened (member, feature) pairs, not tile order.
            if start == 0:
                saved = summary.new_empty((batch, features, *summary.shape[1:]))
                store["columns"].append(saved.flatten(0, 1))
            saved[:, span].copy_(summary.unflatten(0, (batch, view.size(2))))
        del chunk, values, summary


class EXAONETabularV15Network(nn.Module):
    def __init__(self, config):
        super().__init__()
        labels = 10 if config.task == "classification" else 1
        self.cell = CellEncoder(config, labels)
        self.column_scale = nn.Linear(config.column_tokens * config.width, config.width)
        self.column_scale.tokens = nn.Parameter(torch.randn(config.column_tokens, config.width))
        self.column = nn.ModuleList(ColumnLayer(config) for _ in range(config.depth))
        self.row = nn.ModuleList(AttentionBlock(config, "row.features") for _ in range(config.depth))
        self.row_tokens = nn.Parameter(torch.randn(config.row_tokens, config.width))
        head = config.width // config.heads
        self.register_buffer("row_stored_rotary_frequencies", 100000.0 ** (-torch.arange(0, head, 2) / head))
        self.row_final_norm = nn.Parameter(torch.ones(config.width))
        self.context_label = nn.Linear(labels, config.context_width)
        self.context = nn.ModuleList(AttentionBlock(config, "icl.rows") for _ in range(config.context_depth))
        self.context_final_norm = nn.Parameter(torch.ones(config.context_width))
        self.head = OutputHead(config)
        self.rmsnorm_backend = config.rmsnorm_backend

    def _column_gain(self, header, cache, store):
        scale = self.column_scale(header.flatten(2)) if cache is None else cache["scale"]
        if store is not None:
            store["scale"] = scale
        return 1 + scale.float().unsqueeze(1)

    def _encode_rows(self, row, chunk, *, final, inplace):
        target = chunk[:, :len(self.row_tokens)] if final else chunk
        return row(target, row.prefix(chunk), frequencies=self.row_stored_rotary_frequencies, inplace=inplace)

    @reuse_rotary_tables
    def encode(self, x, y, flags, support, *, cache=None, store=None):
        """Keep learned column headers only during prefill. Row tokens follow each row."""
        stats = column_statistics(x[:, :support]) if cache is None else cache["stats"]
        if store is not None:
            store.update(stats=stats, columns=[])
        if cache is None and not torch.is_grad_enabled() and not torch.compiler.is_compiling():
            batch, rows, columns = x.shape
            limit = transformer_chunk_cells(x.device, self.row_tokens.size(1), ROW_TILE_SIZE)
            if offloading_fit() or batch * rows * (columns + len(self.row_tokens)) > limit:
                return self._encode_tiled(x, y, flags, stats, support, store)
        cells = self.cell(x, y, flags, stats, support)
        batch, rows, features, width = cells.shape
        headers = len(self.column_scale.tokens) if cache is None else 0
        tokens = len(self.row_tokens)
        row_tokens = self.row_tokens.expand(batch, rows, -1, width)
        header = self.column_scale.tokens[:headers].expand(batch, features, -1, width)
        # Alternate between column-major and row-major storage. With autograd
        # each layer instead owns its activations until backward has run.
        reuse = not torch.is_grad_enabled()
        column_grid = row_grid = None
        pairs = zip(self.column, self.row, strict=True)
        for i, (column, row) in enumerate(pairs):
            final = i + 1 == len(self.row)
            column_grid = _token_grid(header, cells.transpose(1, 2), column_grid if reuse else None)
            del cells
            columns = column_grid.flatten(0, 1)
            block_size = max(1, min(65535, COLUMN_TILE_SIZE // max(rows + headers, column.summary_vectors.size(0))))
            parts, summaries = [], []
            for start in range(0, len(columns), block_size):
                piece = slice(start, start + block_size)
                stored = None if cache is None else cache["columns"][i][piece]
                values, summary = column(columns[piece], headers + support, stored, inplace=reuse)
                if not reuse:
                    parts.append(values)
                if store is not None:
                    summaries.append(summary)
            if store is not None:
                store["columns"].append(summaries[0] if len(summaries) == 1 else torch.cat(summaries))
            if not reuse:
                column_grid = torch.cat(parts).view_as(column_grid)
            header = column_grid[:, :, :headers]
            cells = column_grid[:, :, headers:].transpose(1, 2)
            if final:
                gain = self._column_gain(header, cache, store)
                cells = cells.mul_(gain) if reuse else cells * gain
                record_query_features(self, cells)
            row_grid = _token_grid(row_tokens, cells, row_grid if reuse else None)
            step = max(1, min(65535, ROW_TILE_SIZE // (features + tokens)))
            parts = []
            for chunk in row_grid.flatten(0, 1).split(step):
                values = self._encode_rows(row, chunk, final=final, inplace=reuse)
                if not reuse:
                    parts.append(values)
            if not reuse:
                row_grid = torch.cat(parts).view(batch, rows, -1, width)
            row_tokens, cells = row_grid[:, :, :tokens], row_grid[:, :, tokens:]
        return rms_norm(row_tokens, self.row_final_norm, EPS, backend=self.rmsnorm_backend).flatten(2)

    def _encode_tiled(self, x, y, flags, stats, support, store):
        """Alternate whole columns and whole rows in one private, row-major grid."""
        batch, rows, features = x.shape
        tokens, width = self.row_tokens.shape
        grid, budget = _encoder_workspace((batch, rows, tokens + features, width), x.device)
        row_step = _tile_step(rows, batch, tokens + features, min(ROW_TILE_SIZE, budget))
        header = self.column_scale.tokens.expand(batch, features, -1, width).clone()
        grid[:, :, :tokens].copy_(self.row_tokens.to(grid.device))
        for start in range(0, rows, row_step):
            span = slice(start, start + row_step)
            # Rank denominators always use the full support, even on a mixed support/query tile.
            cells = self.cell(x[:, span], None, flags, stats, support)
            if start < support:
                labels = embed_labels(self.cell.label, y[:, span])
                cells[:, :labels.size(1)].add_(labels.unsqueeze(2))
            grid[:, span, tokens:].copy_(cells)
            del cells

        for i, (column, row) in enumerate(zip(self.column, self.row, strict=True)):
            final = i + 1 == len(self.row)
            _update_columns(column, grid[:, :, tokens:], header, support, budget, store)
            if final:
                gain = self._column_gain(header, None, store)
                output = x.new_empty((batch, rows, tokens, width), dtype=torch.float32)
            else:
                output = grid
            for start in range(0, rows, row_step):
                span = slice(start, start + row_step)
                tile = grid[:, span]
                chunk = tile.to(x.device).contiguous()
                if final:
                    chunk[:, :, tokens:].mul_(gain)
                    record_query_features(self, chunk[:, :, tokens:])
                values = self._encode_rows(row, chunk.flatten(0, 1), final=final, inplace=True)
                # A single-member tile can be contiguous and already updated in place.
                if final or chunk is not tile:
                    output[:, span].copy_(values.unflatten(0, (batch, -1)))
                del chunk, values
        return rms_norm(output, self.row_final_norm, EPS, backend=self.rmsnorm_backend).flatten(2)

    def replay(self, batches, flags, support, cache):
        """Encode a bounded window, then visit each support layer just once."""
        queries = [self.encode(x, None, flags, support, cache=cache) for x in batches]
        # Only column summaries are reused across encoder calls. Release them
        # before staging ICL layers, whose projections live for a single step.
        next_projection_group()
        context = cache.get("context_rows")
        layers = None if context is not None else stage_layers(cache["layers"], flags.device)
        for i, block in enumerate(self.context):
            prefix = block.prefix(context) if layers is None else next(layers)
            pair = block.project_kv(prefix)
            if context is not None and i + 1 < len(self.context):
                with replaying_support():
                    context = block(context, prefix, projected=pair)
            for j, rows in enumerate(queries):
                queries[j] = block(rows, prefix, projected=pair)
            del rows, pair, prefix
        for rows in queries:
            yield self._normalize(rows)

    def _normalize(self, rows):
        return rms_norm(rows, self.context_final_norm, EPS, backend=self.rmsnorm_backend)

    def forward(self, x, y_context, categorical_mask, *, store=None, compact=False):
        support = y_context.size(1)
        rows = self.encode(x, y_context, categorical_mask, support, store=store)
        rows[:, :support] += embed_labels(self.context_label, y_context)
        if store is not None:
            if compact:
                store["context_rows"] = rows
                return
            store["layers"] = []
        for i, block in enumerate(self.context):
            prefix = block.prefix(rows[:, :support])
            if store is not None:
                store["layers"].append(prefix)
            if i + 1 == len(self.context):
                if store is not None:
                    return
                rows = rows[:, support:]
            rows = block(rows, prefix)
        return self._normalize(rows)


class EXAONETabularV15Backbone(TabModel):
    component_paths = {
        "feature_encoder": "network.cell",
        "column_encoder": "network.column",
        "row_encoder": "network.row",
        "head": "network.head",
    }
    config_class = EXAONETabularV15Config
    feature_embedding_site = FeatureSite("network", explicit=True)
    icl_layer_path = "network.context"
    attention_readouts = {"last_icl": icl_layer_path + ".-1"}
    uses_categorical_mask = True
    supports_missing_values = True
    supports_input_grad = True

    def __init__(self, config):
        super().__init__(config)
        self.network = EXAONETabularV15Network(config)

    @classmethod
    def from_native_checkpoint(cls, path, **options):
        from safetensors.torch import load_file

        weights = {_checkpoint_key(k): v for k, v in load_file(str(path)).items()}
        task = "regression" if weights["cell.label.weight"].size(1) == 1 else "classification"
        if task != getattr(cls, "task", task) or task != options.pop("task", task):
            raise ValueError("EXAONE-Tabular-1.5 checkpoint does not match the requested task")
        return cls._from_network_state(cls.config_class(task=task, **options), weights, assign=True)

    def forward(self, x, y_context, categorical_mask=None):
        return self.network(x, y_context, categorical_mask_for(x, categorical_mask))


class _EXAONETabularV15Head(CachedSupportMixin, EXAONETabularV15Backbone):
    supports_member_scores = True
    tensor_query_requires = {}
    row_embedding_site = ("network.head", 0)

    def forward(self, x, y_context, categorical_mask=None):
        return self.network.head(super().forward(x, y_context, categorical_mask))

    def encode_support(self, support, labels, categorical_mask=None, *, compact=False):
        flags = categorical_mask_for(support, categorical_mask)
        state = {"flags": flags, "support_rows": support.size(1)}
        self.network(support, labels, flags, store=state, compact=compact)
        return state

    def decode_query(self, query, state):
        return next(self.decode_batches((query,), state))

    def decode_batches(self, batches, state):
        """Reuse each support projection across all batches in the current window."""
        for hidden in self.network.replay(batches, state["flags"], state["support_rows"], state):
            yield self.network.head(hidden)

    @with_table_views
    def prepare_context(self, x, y, *, categorical_columns=None, stream_from_cpu=False):
        return super().prepare_context(
            x, y, categorical_columns=categorical_columns, stream_from_cpu=stream_from_cpu,
        )

    @with_table_views
    @torch.no_grad()
    def prepare_support(self, x, y, *, categorical_columns=None):
        from .processing_exaone_tabular_v1_5 import prepare_support

        return prepare_support(self, x, y, categorical_columns)


class EXAONETabularV15ForTabClassification(_EXAONETabularV15Head):
    task = "classification"
    classification_output = "logits"
    class_capacity = 10


class EXAONETabularV15ForTabRegression(_EXAONETabularV15Head):
    task = "regression"
    regression_output = "quantiles"

"""EXAONE Tabular 1.5 interleaves column and row attention before row-wise ICL."""

import torch
from torch import nn
from torch.nn import functional as F

from ..._projection import next_projection_group
from ...member_cache import stage_layers
from ...modeling_outputs import FeatureSite, record_query_features, replaying_support
from ...modeling_utils import CachedSupportMixin, TabModel, categorical_mask_for
from ...nn.rmsnorm import rms_norm
from .._table_views import with_table_views
from .configuration_exaone_tabular_1_5 import EXAONETabular15Config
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


class EXAONE15Network(nn.Module):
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

    def encode(self, x, y, flags, support, *, cache=None, store=None):
        """Keep learned column headers only during prefill. Row tokens follow each row."""
        stats = column_statistics(x[:, :support]) if cache is None else cache["stats"]
        cells = self.cell(x, y, flags, stats, support)
        batch, rows, features, width = cells.shape
        headers = len(self.column_scale.tokens) if cache is None else 0
        tokens = len(self.row_tokens)
        row_tokens = self.row_tokens.expand(batch, rows, -1, width)
        header = self.column_scale.tokens[:headers].expand(batch, features, -1, width)
        if store is not None:
            store.update(stats=stats, columns=[])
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
                scale = self.column_scale(header.flatten(2)) if cache is None else cache["scale"]
                gain = 1 + scale.float().unsqueeze(1)
                cells = cells.mul_(gain) if reuse else cells * gain
                record_query_features(self, cells)
                if store is not None:
                    store["scale"] = scale
            row_grid = _token_grid(row_tokens, cells, row_grid if reuse else None)
            step = max(1, min(65535, ROW_TILE_SIZE // (features + tokens)))
            parts = []
            for chunk in row_grid.flatten(0, 1).split(step):
                target = chunk[:, :tokens] if final else chunk
                values = row(target, row.prefix(chunk), frequencies=self.row_stored_rotary_frequencies, inplace=reuse)
                if not reuse:
                    parts.append(values)
            if not reuse:
                row_grid = torch.cat(parts).view(batch, rows, -1, width)
            row_tokens, cells = row_grid[:, :, :tokens], row_grid[:, :, tokens:]
        return rms_norm(row_tokens, self.row_final_norm, EPS, backend=self.rmsnorm_backend).flatten(2)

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

    def forward(self, x, y, flags, *, store=None, compact=False):
        support = y.size(1)
        rows = self.encode(x, y, flags, support, store=store)
        rows[:, :support] += embed_labels(self.context_label, y)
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


class EXAONETabular15Backbone(TabModel):
    config_class = EXAONETabular15Config
    feature_embedding_site = FeatureSite("network", explicit=True)
    icl_layer_path = "network.context"
    attention_readouts = {"last_icl": icl_layer_path + ".-1"}
    uses_categorical_mask = True
    supports_missing_values = True
    supports_input_grad = True

    def __init__(self, config):
        super().__init__(config)
        self.network = EXAONE15Network(config)

    @classmethod
    def from_native_checkpoint(cls, path, **options):
        from safetensors.torch import load_file

        weights = {_checkpoint_key(k): v for k, v in load_file(str(path)).items()}
        task = "regression" if weights["cell.label.weight"].size(1) == 1 else "classification"
        if task != getattr(cls, "task", task) or task != options.pop("task", task):
            raise ValueError("EXAONE-Tabular-1.5 checkpoint does not match the requested task")
        return cls._from_network_state(cls.config_class(task=task, **options), weights, assign=True)

    def forward(self, x, y, categorical_mask=None):
        return self.network(x, y, categorical_mask_for(x, categorical_mask))


class _EXAONE15Head(CachedSupportMixin, EXAONETabular15Backbone):
    row_embedding_site = ("network.head", 0)

    def forward(self, x, y, categorical_mask=None):
        return self.network.head(super().forward(x, y, categorical_mask))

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
        from .processing_exaone_tabular_1_5 import prepare_support

        return prepare_support(self, x, y, categorical_columns)


class EXAONETabular15ForTabClassification(_EXAONE15Head):
    task = "classification"
    classification_output = "logits"
    class_capacity = 10


class EXAONETabular15ForTabRegression(_EXAONE15Head):
    task = "regression"
    regression_output = "quantiles"

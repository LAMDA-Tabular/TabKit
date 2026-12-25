"""Tensor forward for the released FTFM-1 classifier."""

# Adapted from the Apache-2.0 FTFM implementation by Prof. Dr. Josif Grabocka
# at 7e5e237daa26ef20f0faec1650d000b04de5122e. See LICENSE-FTFM.

import json
from contextlib import nullcontext
from pathlib import Path
from typing import NamedTuple

import torch
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from ...batching import batch_capacity, cuda_available_bytes, run_with_oom_backoff
from ...modeling_outputs import FeatureSite
from ...modeling_utils import SupportSetPredictionMixin, TabModel
from ...nn.attention import ICLRowAttention
from ...nn.transformer import GELUFeedForward
from .configuration_ftfm import FTFMConfig


def _add_support(x, labels):
    padding = [0, 0] * (labels.ndim - 2) + [0, x.shape[1] - labels.shape[1]]
    return x + F.pad(labels, padding)


def _rms(dim):
    return nn.RMSNorm(dim, eps=1e-6)


def _ffn(dim, expansion):
    return GELUFeedForward(dim, dim * expansion)


def _split_heads(x, heads):
    return x.unflatten(-1, (heads, -1)).transpose(-3, -2)


def _attention(q, k, v):
    if not q.is_cuda:
        return F.scaled_dot_product_attention(q, k, v)
    backends = (
        [SDPBackend.FLASH_ATTENTION]
        if q.dtype in (torch.float16, torch.bfloat16)
        else [SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]
    )
    with sdpa_kernel(backends):
        return F.scaled_dot_product_attention(q, k, v)


def _column_stats(x, ddof=0):
    finite = torch.isfinite(x)
    count = finite.sum(dim=1, keepdim=True)
    mean = torch.where(finite, x, 0).sum(dim=1, keepdim=True) / count.clamp_min(1)
    deviation = torch.where(finite, x - mean, 0)
    span = deviation.abs().amax(dim=1, keepdim=True).clamp_min(1e-30)
    unit_var = (deviation / span).square().sum(dim=1, keepdim=True) / (count - ddof).clamp_min(1)
    return mean, unit_var.sqrt() * span


class CellEmbedder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.group_size = config.feature_group_size
        self.outlier_threshold = config.outlier_threshold
        self.in_linear = nn.Linear(self.group_size, config.dim)
        self.label_proj = nn.Linear(config.max_classes, config.dim, bias=False)

    def feature_stats(self, support):
        mean, std = _column_stats(support)
        scale = std + 1e-6
        standardized = ((support - mean) / scale).clamp(-100, 100)
        center, spread = _column_stats(standardized, ddof=1)
        radius = self.outlier_threshold * spread.clamp_min(1e-6)
        keep = (standardized >= center - radius) & (standardized <= center + radius)
        clipped_center, clipped_spread = _column_stats(standardized.masked_fill(~keep, torch.nan), ddof=1)
        radius = self.outlier_threshold * clipped_spread.clamp_min(1e-6)
        return mean, scale, clipped_center - radius, clipped_center + radius

    def encode(self, x, mean, scale, low, high):
        # Mask before the logarithm so a missing input has a finite zero gradient.
        missing = x.isnan() if x.requires_grad else None
        if missing is not None:
            x = x.masked_fill(missing, 0)
        z = ((x - mean) / scale).clamp(-100, 100)
        soft = torch.log1p(z.abs())
        z = torch.maximum(-soft + low, torch.minimum(soft + high, z))
        z = torch.nan_to_num(z, nan=0, posinf=0, neginf=0)
        if missing is not None:
            z = z.masked_fill(missing, 0)
        columns = torch.arange(z.size(-1), device=z.device)
        groups = [z[..., (columns + (1 << i) - 1) % z.size(-1)] for i in range(self.group_size)]
        return self.in_linear(torch.stack(groups, dim=-1))

    def forward(self, support, query, labels):
        stats = self.feature_stats(support)
        cells = torch.cat((self.encode(support, *stats), self.encode(query, *stats)), dim=1)
        return _add_support(cells, self.label_proj(labels).to(cells.dtype).unsqueeze(2))


class SummaryAttention(nn.Module):
    """Reduce a sequence of cells to one latent per row or column."""

    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.q = nn.Parameter(torch.randn(dim) * 0.02)
        self.wk = nn.Linear(dim, dim, bias=False)
        self.wv = nn.Linear(dim, dim, bias=False)
        self.wo = nn.Linear(dim, dim, bias=False)

    def scores_and_values(self, x):
        # The learned query is fixed for all cells, so fold it into the key projection.
        kernel = self.wk.weight.view(self.heads, self.head_dim, -1)
        query = self.q.view(self.heads, self.head_dim, 1)
        folded = (kernel * query).sum(dim=1) * self.head_dim ** -0.5
        scores = x @ folded.to(x.dtype).T
        values = self.wv(x).unflatten(-1, (self.heads, self.head_dim))
        return scores, values

    def forward(self, x):
        scores, values = self.scores_and_values(x)
        weights = scores.softmax(dim=-2)
        return self.wo(torch.einsum("...sh,...shd->...hd", weights, values).flatten(-2))


class _StreamingSummary:
    """Accumulate a single column softmax over all support row chunks."""

    def __init__(self, summary):
        self.summary = summary
        self.maximum = None

    def add(self, cells):
        scores, values = self.summary.scores_and_values(cells)
        self.dtype = values.dtype
        if self.dtype in (torch.float16, torch.bfloat16):
            scores, values = scores.float(), values.float()
        maximum = scores.amax(dim=-2, keepdim=True)
        if self.maximum is None:
            self.total = 0
            self.weighted = 0
        else:
            maximum = torch.maximum(maximum, self.maximum)
            scale = (self.maximum - maximum).exp()
            self.total = self.total * scale
            self.weighted = self.weighted * scale.transpose(-2, -1)
        weights = (scores - maximum).exp()
        self.total = self.total + weights.sum(dim=-2, keepdim=True)
        self.weighted = self.weighted + torch.einsum("...sh,...shd->...hd", weights, values)
        self.maximum = maximum

    def finish(self):
        columns = self.weighted / self.total.transpose(-2, -1)
        return self.summary.wo(columns.flatten(-2).to(self.dtype))


class MultiheadAttention(nn.Module):
    row_attention = None

    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.wq = nn.Linear(dim, dim, bias=False)
        self.wk = nn.Linear(dim, dim, bias=False)
        self.wv = nn.Linear(dim, dim, bias=False)
        self.wo = nn.Linear(dim, dim, bias=False)

    def project_context(self, context, *, cache=False):
        kv = tuple(_split_heads(proj(context), self.heads) for proj in (self.wk, self.wv))
        if self.row_attention is None:
            return kv
        return self.row_attention.calibrated_kv(
            self.row_attention.pack(kv) if cache else kv, context,
            project=lambda: _split_heads(self.wq(context), self.heads),
        )

    def attend(self, query, context):
        q = _split_heads(self.wq(query), self.heads)
        if self.row_attention is None or self.row_attention.dispatch is None:
            out = _attention(q, *context)
        else:
            out = self.row_attention.replay(q, context)
        return self.wo(out.transpose(-3, -2).flatten(-2))

    def forward(self, query, context):
        return self.attend(query, self.project_context(context))


class LayerContext(NamedTuple):
    kv: tuple
    columns: torch.Tensor


class FactorizedLayer(nn.Module):
    """Update each cell from its row, its column, and their elementwise product."""

    def __init__(self, config):
        super().__init__()
        dim, heads = config.dim, config.num_heads
        self.y_encoder = nn.Linear(config.max_classes, dim)
        self.norm_cells = _rms(dim)
        self.row_summary = SummaryAttention(dim, heads)
        self.col_summary = SummaryAttention(dim, heads)
        self.norm_row = _rms(dim)
        self.row_mha = MultiheadAttention(dim, heads)
        self.norm_col = _rms(dim)
        self.col_mha = MultiheadAttention(dim, heads)
        self.norm_had_row = _rms(dim)
        self.norm_had_col = _rms(dim)
        self.cell_in_row = nn.Linear(dim, dim)
        self.cell_in_col = nn.Linear(dim, dim, bias=False)
        self.cell_in_prod = nn.Linear(dim, dim, bias=False)
        self.cell_out = nn.Linear(dim, dim)
        self.norm_ffn_cells = _rms(dim)
        self.ffn_cells = _ffn(dim, config.block_ffn)
        self.norm_ffn_row = _rms(dim)
        self.ffn_row = _ffn(dim, config.latent_ffn)
        self.norm_ffn_col = _rms(dim)
        self.ffn_col = _ffn(dim, config.latent_ffn)

    def _context(self, columns, support_queries, *, cache=True):
        col_queries = self.norm_col(columns)
        columns = columns + self.col_mha(col_queries, col_queries)
        columns = self.norm_had_col(columns + self.ffn_col(self.norm_ffn_col(columns)))
        return LayerContext(self.row_mha.project_context(support_queries, cache=cache), columns)

    def _update(self, cells, rows, queries, context):
        rows = rows + self.row_mha.attend(queries, context.kv)
        rows = self.norm_had_row(rows + self.ffn_row(self.norm_ffn_row(rows)))
        columns = context.columns
        row_term = self.cell_in_row(rows).unsqueeze(2)
        col_term = self.cell_in_col(columns).unsqueeze(1)
        product = rows.unsqueeze(2) * columns.unsqueeze(1)
        cells = cells + self.cell_out(F.gelu(row_term + col_term + self.cell_in_prod(product)))
        return cells + self.ffn_cells(self.norm_ffn_cells(cells))

    def encode(self, cells, labels, *, cache=True):
        n_support = labels.size(1)
        cells = _add_support(cells, self.y_encoder(labels).to(cells.dtype).unsqueeze(2))
        normalized = self.norm_cells(cells)
        rows = self.row_summary(normalized)
        queries = self.norm_row(rows)
        columns = self.col_summary(normalized[:, :n_support].transpose(1, 2))
        context = self._context(columns, queries[:, :n_support], cache=cache)
        return self._update(cells, rows, queries, context), context

    def encode_chunked(self, cells, labels, chunk_size):
        device = labels.device
        label_cells = self.y_encoder(labels).to(cells.dtype).unsqueeze(2)
        column_summary = _StreamingSummary(self.col_summary)
        # Collect global context before overwriting any part of the cell grid.
        rows = []
        for start in range(0, labels.size(1), chunk_size):
            span = slice(start, start + chunk_size)
            cells_part = cells[:, span].to(device) + label_cells[:, span]
            normalized = self.norm_cells(cells_part)
            rows.append(self.row_summary(normalized))
            column_summary.add(normalized.transpose(1, 2))
        rows = torch.cat(rows, dim=1)
        queries = self.norm_row(rows)
        context = self._context(column_summary.finish(), queries)
        del cells_part, normalized
        for start in range(0, labels.size(1), chunk_size):
            span = slice(start, start + chunk_size)
            cells_part = cells[:, span].to(device) + label_cells[:, span]
            updated = self._update(cells_part, rows[:, span], queries[:, span], context)
            cells[:, span].copy_(updated)
        return context

    def forward(self, cells, labels):
        return self.encode(cells, labels, cache=False)[0]

    def decode(self, cells, context):
        rows = self.row_summary(self.norm_cells(cells))
        return self._update(cells, rows, self.norm_row(rows), context)


class ReadoutContext(NamedTuple):
    kv: tuple
    vote_keys: torch.Tensor
    labels: torch.Tensor


class ClassificationReadout(nn.Module):
    def __init__(self, config):
        super().__init__()
        dim, self.heads = config.dim, config.num_heads
        self.norm_cells = _rms(dim)
        self.row_summary = SummaryAttention(dim, self.heads)
        self.y_encoder = nn.Linear(config.max_classes, dim, bias=False)
        self.norm_attn = _rms(dim)
        self.row_mha = MultiheadAttention(dim, self.heads)
        self.norm_ffn = _rms(dim)
        self.ffn = _ffn(dim, config.head_ffn)
        self.norm_out = _rms(dim)
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)

    def hidden_rows(self, cells, labels):
        rows = self.row_summary(self.norm_cells(cells))
        rows = _add_support(rows, self.y_encoder(labels).to(rows.dtype))
        query = self.norm_attn(rows)
        return self._mix(rows, query, self.row_mha.project_context(query[:, :labels.size(1)]))

    def _mix(self, rows, query, kv):
        rows = rows + self.row_mha.attend(query, kv)
        return self.norm_out(rows + self.ffn(self.norm_ffn(rows)))

    def _vote(self, query_rows, keys, labels):
        width = labels.size(-1)
        q = _split_heads(self.q_proj(query_rows), self.heads)
        device = q.device.type
        context = torch.autocast(device, enabled=False) if device in ("cpu", "cuda") else nullcontext()
        with context:
            # Support labels are the attention values. Pad their width for CUDA SDPA.
            v = labels.float().unsqueeze(1).expand(-1, self.heads, -1, -1)
            v = F.pad(v, (0, (-width) % 8)).contiguous()
            votes = _attention(q.float(), keys, v)[..., :width].mean(dim=1)
            return torch.log(votes.clamp_min(1e-5) + 3e-5)

    def forward(self, rows, labels):
        n_support = labels.size(1)
        keys = _split_heads(self.k_proj(rows[:, :n_support]), self.heads).float()
        return self._vote(rows[:, n_support:], keys, labels)

    def encode(self, cells, labels):
        rows = self.row_summary(self.norm_cells(cells))
        rows = rows + self.y_encoder(labels).to(rows.dtype)
        query = self.norm_attn(rows)
        kv = self.row_mha.project_context(query, cache=True)
        keys = _split_heads(self.k_proj(self._mix(rows, query, kv)), self.heads).float()
        return ReadoutContext(kv, keys, labels)

    def encode_chunked(self, cells, labels, chunk_size):
        rows = torch.cat([
            self.row_summary(self.norm_cells(part.to(labels.device)))
            for part in cells.split(chunk_size, dim=1)
        ], dim=1)
        rows = rows + self.y_encoder(labels).to(rows.dtype)
        query = self.norm_attn(rows)
        kv = self.row_mha.project_context(query, cache=True)
        keys = [
            _split_heads(self.k_proj(self._mix(row_part, query_part, kv)), self.heads).float()
            for row_part, query_part in zip(rows.split(chunk_size, dim=1),
                                            query.split(chunk_size, dim=1), strict=True)
        ]
        return ReadoutContext(kv, torch.cat(keys, dim=-2), labels)

    def decode(self, cells, context):
        rows = self.row_summary(self.norm_cells(cells))
        rows = self._mix(rows, self.norm_attn(rows), context.kv)
        return self._vote(rows, context.vote_keys, context.labels)


class TensorContext(NamedTuple):
    stats: tuple[torch.Tensor, ...]
    layers: tuple[LayerContext, ...]
    readout: ReadoutContext


class FTFMBackbone(TabModel):
    """FTFM-1 row representations for prepared numeric tensors of shape (B, N, F)."""
    component_paths = {
        "feature_encoder": "embedder",
        "head": "readout",
    }
    supports_input_grad = True
    feature_embedding_site = FeatureSite("readout.norm_cells")
    row_embedding_site = ("readout.norm_out", None)
    icl_layer_path = "layers"
    icl_row_path = "norm_had_row"
    config_class = FTFMConfig

    def __init__(self, config):
        super().__init__(config)
        self.embedder = CellEmbedder(config)
        self.layers = nn.ModuleList(FactorizedLayer(config) for _ in range(config.num_layers - 1))
        self.readout = ClassificationReadout(config)
        attention = ICLRowAttention.from_config(config)
        for layer in (*self.layers, self.readout):
            layer.row_mha.row_attention = attention

    def _encode(self, support, labels, query):
        one_hot = F.one_hot(labels.long(), self.config.max_classes).to(support.dtype)
        cells = self.embedder(support, query, one_hot)
        for layer in self.layers:
            cells = layer(cells, one_hot)
        return self.readout.hidden_rows(cells, one_hot), one_hot

    def forward(self, support, labels, query):
        rows, _ = self._encode(support, labels, query)
        return rows[:, labels.size(1):]

    def _forward_tables(self, x, y_context, categorical_mask):
        n_support = y_context.size(1)
        return self(x[:, :n_support], y_context, x[:, n_support:])

    @classmethod
    def from_native_checkpoint(cls, path, **options):
        path = Path(path)
        if path.is_dir():
            path = path / "model.safetensors"
        release = json.loads(path.with_name("config.json").read_text(encoding="utf-8"))
        config = cls.config_class.from_release(release["model"], **options)
        return cls._from_network_state(config, load_file(path), assign=True, whole_model=True)


class FTFMForTabClassification(SupportSetPredictionMixin, FTFMBackbone):
    """Return vote scores for each query row and checkpoint class slot."""

    task = "classification"
    tensor_query_requires = {}
    classification_output = "logits"
    supports_member_cache = True
    batches_queries_within_member = True

    def forward(self, support, labels, query):
        return self.readout(*self._encode(support, labels, query))

    def encode_support(self, support, labels):
        labels = F.one_hot(labels.long(), self.config.max_classes).to(support.dtype)
        stats = self.embedder.feature_stats(support)
        if not support.is_cuda or torch.is_grad_enabled():
            return self._encode_support_dense(support, labels, stats)

        chunk_size, grid_device, dense = self._support_plan(support)

        def encode(width):
            if dense and width == chunk_size:
                return self._encode_support_dense(support, labels, stats)
            # A failed device grid must not compete with the retry's workspace.
            device = grid_device if width == chunk_size else torch.device("cpu")
            return self._encode_support_chunked(support, labels, stats, width, device)

        if chunk_size == 1 and grid_device.type == "cuda":
            # A one-row tile cannot shrink, but the grid can still move to the host.
            try:
                return encode(1)
            except torch.OutOfMemoryError:
                pass
            return self._encode_support_chunked(support, labels, stats, 1, torch.device("cpu"))
        return run_with_oom_backoff(encode, chunk_size, device=support.device)[0]

    def _support_plan(self, support):
        batch, rows, columns = support.shape
        gib = 1 << 30
        available = cuda_available_bytes(support.device)
        grid_dtype = support.dtype
        if grid_dtype != torch.float64 and torch.is_autocast_enabled("cuda"):
            grid_dtype = torch.get_autocast_dtype("cuda")
        row_elements = batch * columns * self.config.dim
        grid_bytes = rows * row_elements * (torch.finfo(grid_dtype).bits // 8)
        kv_bytes = batch * rows * self.config.dim * 4 * (2 * len(self.layers) + 3)
        # Normalization and math attention may use FP32 even for a half-precision grid.
        workspace_row_bytes = row_elements * max(4, support.element_size())
        per_row = max(8 * workspace_row_bytes, 8 * batch * rows * self.config.num_heads)
        workspace = min(2 * gib, available // 8)
        chunk_size = batch_capacity(min(1024, rows), per_row, workspace)
        dense = 8 * rows * workspace_row_bytes + kv_bytes <= available // 2
        keep_grid = dense or grid_bytes + kv_bytes + workspace <= 3 * available // 4
        return chunk_size, support.device if keep_grid else torch.device("cpu"), dense

    def _encode_support_dense(self, support, labels, stats):
        cells = self.embedder.encode(support, *stats)
        cells = cells + self.embedder.label_proj(labels).to(cells.dtype).unsqueeze(2)
        contexts = []
        for layer in self.layers:
            cells, context = layer.encode(cells, labels)
            contexts.append(context)
        return TensorContext(stats, tuple(contexts), self.readout.encode(cells, labels))

    def _encode_support_chunked(self, support, labels, stats, chunk_size, grid_device):
        label_cells = self.embedder.label_proj(labels).unsqueeze(2)
        cells = None
        for start in range(0, support.size(1), chunk_size):
            span = slice(start, start + chunk_size)
            part = self.embedder.encode(support[:, span], *stats)
            part = part + label_cells[:, span].to(part.dtype)
            if cells is None:
                shape = (part.size(0), support.size(1), *part.shape[2:])
                cells = torch.empty(shape, dtype=part.dtype, device=grid_device)
            cells[:, span].copy_(part)
        del part
        contexts = tuple(layer.encode_chunked(cells, labels, chunk_size) for layer in self.layers)
        return TensorContext(stats, contexts, self.readout.encode_chunked(cells, labels, chunk_size))

    def decode_query(self, query, context):
        cells = self.embedder.encode(query, *context.stats)
        for layer, state in zip(self.layers, context.layers, strict=True):
            cells = layer.decode(cells, state)
        return self.readout.decode(cells, context.readout)

    def prepare_context(self, x_context, y_context, **options):
        from .processing_ftfm import prepare_table

        return prepare_table(self, x_context, y_context, **options)

    def prepare_support(self, x_context, y_context, **options):
        return self.prepare_context(x_context, y_context, cache=False, **options)

"""EXAONE 1.5 cell features and pre-normalized attention blocks."""

import math
from functools import cache

import torch
from torch import nn
from torch.nn import functional as F

from ..._projection import project_once, projection_enabled
from ...kernels.triton import can_fuse
from ...modeling_outputs import record_attention_heads
from ...nn._backends import observe
from ...nn.attention import attend_heads, configured_group_backend
from ...nn.query import try_scaled_query
from ...nn.residual import add_rms_norm
from ...nn.rmsnorm import rms_norm, rotary_rms_norm
from ...nn.rotary import rotary_tables

EPS = 2.0 ** -23
CELL_TILE_SIZE = 262144


def column_statistics(x):
    """Fit imputation values and up to 8192 empirical rank knots per support column."""
    x = x.transpose(1, 2).contiguous()
    rows = x.shape[-1]
    finite = torch.isfinite(x)
    mean = (x.masked_fill(~finite, 0).sum(-1, dtype=torch.float64) / finite.sum(-1).clamp_min(1)).float()
    ordered = torch.where(finite, x, mean.unsqueeze(-1)).sort(-1).values
    count = min(rows, 8192)
    index = torch.arange(count, device=x.device, dtype=torch.float32)
    ranks = F.pad((ordered[..., 1:] != ordered[..., :-1]).int().cumsum(-1, dtype=torch.int32), (1, 0))
    last = ranks[..., -1:]
    targets = (index * (last.double() / max(1, count - 1)).float()).round().int()
    positions = torch.searchsorted(ranks, targets)
    if rows > count:
        locations = (index * ((rows - 1) / (count - 1))).round().long()
        positions = torch.where(last >= count, locations, positions)
    knots = ordered.gather(-1, positions)
    lower = torch.searchsorted(ordered, knots)
    upper = torch.searchsorted(ordered, knots, right=True)
    return mean, knots, lower.float(), upper.float()


def empirical_rank(x, knots, lower, upper, rows):
    x = x.transpose(1, 2).contiguous()
    idx = torch.searchsorted(knots, x)
    left, right = (idx - 1).clamp_min(0), idx.clamp_max(knots.shape[-1] - 1)
    a, b = knots.gather(-1, left), knots.gather(-1, right)
    lo, hi = lower.gather(-1, right), upper.gather(-1, right)
    base = upper.gather(-1, left)
    fraction = (x - a) / torch.where(a == b, 1.0, b - a)
    rank = torch.where(x == b, (lo + hi) * 0.5, base + fraction * (lo - base))
    rank = torch.where(x < a, 0.0, torch.where(x > b, float(rows), rank))
    return (rank / rows).transpose(1, 2)


def embed_labels(layer, y):
    if layer.in_features == 1:
        return torch.addcmul(layer.bias, y.float().unsqueeze(-1), layer.weight[:, 0])
    return F.embedding(y.long(), layer.weight.T + layer.bias)


class PeriodicEmbedding(nn.Linear):
    def __init__(self, config):
        super().__init__(2 * config.frequencies, config.width, bias=False)
        self.frequencies = nn.Parameter(torch.randn(3, config.frequencies))


@cache
def _cell_kernel():
    try:
        from ._cells_triton import embed
    except ImportError:
        return None
    return embed


class CellEncoder(nn.Module):
    """Combine three cyclically shifted columns, then inject support labels."""

    def __init__(self, config, labels):
        super().__init__()
        self.value = nn.Linear(3, config.width)
        self.periodic_numerical = PeriodicEmbedding(config)
        self.periodic_categorical = PeriodicEmbedding(config)
        self.rank = nn.Linear(24, config.width, bias=False)
        self.missing = nn.Linear(3, config.width, bias=False)
        self.label = nn.Linear(labels, config.width)
        self.fused_backend = config.fused_backend

    def forward(self, x, y, flags, stats, support_rows):
        width = x.size(-1)
        numeric, categorical = self.periodic_numerical, self.periodic_categorical
        weights = torch.cat((numeric.weight, categorical.weight, self.rank.weight,
                             self.value.weight, self.missing.weight), dim=1)
        if (
            self.fused_backend == "auto" and can_fuse(x) and x.numel() and support_rows > 0
            and x.ndim == 3 and len(x) * width <= 65535
            and flags.shape == (len(x), width) and flags.dtype == torch.bool
            and stats[0].shape == flags.shape and len(stats) == 4
            and all(s.shape == (*flags.shape, min(support_rows, 8192)) for s in stats[1:])
            and (y is None or (y.shape == (len(x), support_rows) and support_rows <= x.size(1)))
            and x.dtype == weights.dtype == torch.float32 and weights.shape == (256, 158)
            and all(t.device == x.device for t in (flags, weights, *stats))
            and torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == torch.float16
            and _cell_kernel() is not None
        ):
            labels = embed_labels(self.label, y) if y is not None else None
            cells = _cell_kernel()(
                x, flags, stats, support_rows, weights, self.value.bias,
                numeric.frequencies, categorical.frequencies, labels,
            )
            if cells is not None:
                observe("cell_embedding", "triton")
                return cells

        observe("cell_embedding", "torch")
        offsets = torch.tensor([1, 2, 4], device=x.device)
        idx = (torch.arange(width, device=x.device)[:, None] + offsets) % width
        cat = flags[:, None, idx, None]
        freq = torch.where(cat, categorical.frequencies, numeric.frequencies)
        harmonics = torch.arange(1, 5, device=x.device, dtype=torch.float32) * math.pi

        def encode(part):
            values = torch.where(torch.isfinite(part), part, stats[0][:, None])
            rank = empirical_rank(values, *stats[1:], support_rows)
            v = values[:, :, idx]
            angles = v.unsqueeze(-1) * freq
            periodic = torch.cat((angles.sin(), angles.cos()), -1)
            phase = rank[:, :, idx, None] * harmonics
            channels = torch.cat((
                periodic.masked_fill(cat, 0).sum(-2),
                periodic.masked_fill(~cat, 0).sum(-2),
                torch.cat((phase.sin(), phase.cos()), -1).flatten(-2),
                v, part.isnan()[:, :, idx].float(),
            ), dim=-1)
            return F.linear(channels, weights, self.value.bias).float()

        step = max(1, CELL_TILE_SIZE // (len(x) * width))
        if x.size(1) <= step:
            cells = encode(x)
        elif torch.is_grad_enabled():
            cells = torch.cat([encode(part) for part in x.split(step, dim=1)], dim=1)
        else:
            cells = x.new_empty((*x.shape, self.value.out_features), dtype=torch.float32)
            for start in range(0, x.size(1), step):
                section = slice(start, start + step)
                cells[:, section].copy_(encode(x[:, section]))
        if y is not None:
            cells[:, :support_rows] += embed_labels(self.label, y).unsqueeze(2)
        return cells


class AttentionBlock(nn.Module):
    """Column summaries, feature interaction and ICL share the same residual block."""

    def __init__(self, config, site):
        super().__init__()
        icl = site == "icl.rows"
        width = config.context_width if icl else config.width
        self.heads = config.context_heads if icl else config.heads
        self.query_norm = nn.Parameter(torch.ones(width))
        self.context_norm = nn.Parameter(torch.ones(width))
        self.query_key_value = nn.Linear(width, 3 * width)
        self.attention_output = nn.Linear(width, width)
        self.feedforward_norm = nn.Parameter(torch.ones(width))
        self.feedforward_in = nn.Linear(width, 2 * width)
        self.feedforward_out = nn.Linear(2 * width, width)
        self.head_scale = None if site == "column.spread" else nn.Parameter(torch.ones(self.heads))
        if site == "row.features":
            self.gate_in = nn.Linear(width // self.heads, 64)
            self.gate_out = nn.Linear(64, width // self.heads)
        self.site = f"{config.model_type}.{site}"
        self.backend = configured_group_backend(config, "icl" if icl else "row_embedding", native="sdpa")
        self.chunk_size = config.attention_chunk_size
        self.rmsnorm_backend = config.rmsnorm_backend
        self.rotary_backend = config.rotary_backend

    def norm(self, x, weight):
        return rms_norm(x, weight, EPS, backend=self.rmsnorm_backend)

    def prefix(self, x):
        # One normalized representation per token replaces two projected K/V tensors.
        dtype = torch.get_autocast_dtype(x.device.type) if torch.is_autocast_enabled(x.device.type) else x.dtype
        return self.norm(x, self.context_norm).to(dtype)

    def project_kv(self, source):
        width = source.size(-1)
        projection = self.query_key_value
        k, v = F.linear(source, projection.weight[width:], projection.bias[width:]).chunk(2, -1)
        k, v = (t.unflatten(-1, (self.heads, -1)) for t in (k, v))
        k = rms_norm(k.float(), eps=1e-6, backend=self.rmsnorm_backend)
        if self.site.endswith(".column.spread") and projection_enabled():
            # The normalized key owns its storage. Retaining a view of the
            # packed value would also keep the original, unused key alive.
            v = v.contiguous()
        return k.to(v.dtype).transpose(1, 2), v.transpose(1, 2)

    def _rotate_head(self, head, tables, dtype):
        return rotary_rms_norm(
            head, tables, eps=1e-6, fp32_rotation=True, output_dtype=dtype,
            backend=self.rmsnorm_backend, rotary_backend=self.rotary_backend,
        )

    def _prepare_query(self, q, tables, length, *, gated):
        if self.head_scale is not None and (tables is None or self.rotary_backend in ("auto", "triton")):
            fused = try_scaled_query(
                q, self.head_scale, length, backend=self.rmsnorm_backend, rope=tables,
                gate=(self.gate_in, self.gate_out) if gated else None, fp32=True,
            )
            if fused is not None:
                return fused
        if tables is None:
            q = rms_norm(q.float(), eps=1e-6, backend=self.rmsnorm_backend)
        else:
            q = self._rotate_head(q, tables, torch.float32)
        if self.head_scale is None:
            return q
        scale = self.head_scale[:, None] * math.log(max(1, length))
        if gated:
            gate = self.gate_out(F.gelu(self.gate_in(q)))
            scale = scale * (1.0 + gate.float().tanh())
        return q * scale

    def forward(self, x, source, *, frequencies=None, replay=False, projected=None, inplace=False):
        width = x.size(-1)
        weights, bias = self.query_key_value.weight, self.query_key_value.bias
        q = F.linear(self.norm(x, self.query_norm), weights[:width], bias[:width])
        q = q.unflatten(-1, (self.heads, -1))
        tables = None
        if frequencies is None or projected is not None:
            if projected is None:
                projected = project_once(self, source, self.project_kv) if replay else self.project_kv(source)
            k, v = projected
        else:
            # Row attention depends on this query's cells and never enters the support cache.
            k, v = F.linear(source, weights[width:], bias[width:]).chunk(2, -1)
            k, v = (t.unflatten(-1, (self.heads, -1)) for t in (k, v))
            cos, sin = rotary_tables(k, frequencies, table_dtype=torch.float32)
            tables = cos[:q.size(1)], sin[:q.size(1)]
            k = self._rotate_head(k, (cos, sin), v.dtype).transpose(1, 2)
            v = v.transpose(1, 2)
        q = self._prepare_query(q, tables, source.size(1), gated=frequencies is not None)
        q = q.to(v.dtype).transpose(1, 2)
        record_attention_heads(self, q, k, backend=self.backend)
        out = attend_heads(
            self.backend, q, k, v, site=self.site, chunk_size=self.chunk_size,
        )
        del q, k, v, projected
        # Only private cell grids may be updated in place. Learned tokens,
        # cached support rows and differentiable inputs remain read-only.
        x, normalized = add_rms_norm(
            x, self.attention_output(out.transpose(1, 2).flatten(2)), self.feedforward_norm,
            EPS, backend=self.rmsnorm_backend, inplace=inplace,
        )
        del out
        update = self.feedforward_out(F.gelu(self.feedforward_in(normalized)))
        return x.add_(update) if inplace else x + update


class ColumnLayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.summary_vectors = nn.Parameter(torch.randn(config.summaries, config.width))
        self.gather = AttentionBlock(config, "column.gather")
        self.spread = AttentionBlock(config, "column.spread")

    def forward(self, columns, prefix, stored, *, inplace=False):
        replay = stored is not None
        if stored is None:
            summaries = self.summary_vectors.expand(len(columns), -1, -1)
            summaries = self.gather(summaries, self.gather.prefix(columns[:, :prefix]))
            stored = self.spread.prefix(summaries)
        return self.spread(columns, stored, replay=replay, inplace=inplace), stored

# Copyright 2026 Aiden-Jeon. Apache-2.0, see NOTICE for third-party attribution.
# Adapted for TabKit inference and native context management.
"""Cell encoding, interleaved column/row blocks and retrieval readout."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from ...modeling_outputs import record_attention_heads
from ...nn._backends import has_forward_hooks
from ...nn.attention import batched_sdpa
from ...nn.fourier import fourier_pairs
from ...nn.kv_cache import KVCacheEntry, prepare_context_kv
from ...nn.layernorm import LayerNorm
from ...nn.residual import add_rms_norm_layer
from ...nn.rmsnorm import RMSNorm, rmsnorm_output_dtype, rotary_rms_norm
from ...nn.rotary import apply_rotary, rotary_tables
from ...nn.transformer import GELUFeedForward

TEMPERATURES = ("none", "logscale", "gated_logscale")
N_FOURIER = 32
N_HARMONICS = 4
NAN_INDICATOR = -2.0
SDPA_MAX_BATCH = 65_535


def _mlp(dim, ff_factor):
    return GELUFeedForward(dim, ff_factor * dim, bias=False, zero_output=True)


def group_offsets(g: int) -> tuple[int, ...]:
    return tuple((2**k - 1 for k in range(g)))


def _group(t: torch.Tensor, offsets: tuple[int, ...]) -> torch.Tensor:
    c = t.shape[-1]
    idx = (
        torch.arange(c, device=t.device)[:, None]
        + torch.tensor(offsets, device=t.device)
    ) % c
    return t[..., idx]


class LogScale(nn.Module):
    def __init__(
        self, nhead: int, head_dim: int, hidden: int, gated: bool = False
    ) -> None:
        super().__init__()
        self.head_scale = nn.Parameter(torch.rand(nhead))
        self.gate = None
        if gated:
            self.gate = nn.Sequential(
                nn.Linear(head_dim, hidden), nn.GELU(), nn.Linear(hidden, head_dim)
            )
            nn.init.zeros_(self.gate[2].weight)
            nn.init.zeros_(self.gate[2].bias)

    def forward(self, q: torch.Tensor, n_keys: int) -> torch.Tensor:
        if torch.compiler.is_compiling():
            log_n = (torch.ones((), device=q.device) * n_keys).clamp(min=1).log()
        else:
            log_n = q.new_full((), math.log(max(n_keys, 1)), dtype=torch.float32)
        scale = (self.head_scale.float() * log_n).to(q.dtype).view(1, -1, 1, 1)
        out = q * scale
        if self.gate is not None:
            out = out * (1 + torch.tanh(self.gate(q)))
        return out


def _log_scale(
    temperature: str, nhead: int, head_dim: int, hidden: int
) -> LogScale | None:
    if temperature not in TEMPERATURES:
        raise ValueError(f"the temperature is one of {TEMPERATURES}: {temperature}")
    if temperature == "none":
        return None
    return LogScale(nhead, head_dim, hidden, gated=temperature == "gated_logscale")


def _scale_query(module: nn.Module, q: torch.Tensor, n_keys: int) -> torch.Tensor:
    if module.log_scale is not None:
        return module.log_scale(q, n_keys)
    return q


class Attention(nn.Module):
    def __init__(
        self,
        dim: int,
        nhead: int,
        *,
        temperature: str = "none",
        gate_hidden: int = 64,
        rope_base: float | None = None,
        zero_out: bool = True,
    ) -> None:
        super().__init__()
        self.nhead, self.rope_base = (nhead, rope_base)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.out = nn.Linear(dim, dim, bias=False)
        self.q_norm = RMSNorm(dim // nhead, elementwise_affine=False)
        self.k_norm = RMSNorm(dim // nhead, elementwise_affine=False)
        if zero_out:
            nn.init.zeros_(self.out.weight)
        self.log_scale = _log_scale(temperature, nhead, dim // nhead, gate_hidden)

    rotary_backend = "torch"

    def _heads(self, t: torch.Tensor) -> torch.Tensor:
        n, length, dim = t.shape
        return t.view(n, length, self.nhead, dim // self.nhead).transpose(1, 2)

    def _positioned(self, x, norm, tables):
        if (
            x.is_cuda and not torch.is_grad_enabled() and not torch.compiler.is_compiling()
            and self.rotary_backend in ("auto", "triton") and type(norm) is RMSNorm
            and norm.rmsnorm_backend in ("auto", "triton")
            and not has_forward_hooks(norm)
        ):
            return rotary_rms_norm(
                x, tables, norm.weight, norm.eps, sequence_dim=-2, norm_first=True,
                backend=norm.rmsnorm_backend, rotary_backend=self.rotary_backend,
                output_dtype=tables[0].dtype,
            )
        return apply_rotary(norm(x), tables, sequence_dim=-2, backend=self.rotary_backend)

    def forward(self, x, context=None):
        b, rows, dim = x.shape
        source = x if context is None else context
        qw, kw, vw = self.qkv.weight.chunk(3)
        q = self._heads(F.linear(x, qw))
        k = self._heads(F.linear(source, kw))
        v = self._heads(F.linear(source, vw))
        if self.rope_base is not None:
            d = q.size(-1)
            inv = self.rope_base ** (
                -torch.arange(0, d, 2, device=x.device, dtype=torch.float32) / d
            )
            tables = rotary_tables(
                k, inv, sequence_dim=-2, position_dtype=torch.float32,
                table_dtype=rmsnorm_output_dtype(k, self.k_norm.weight),
            )
            q = self._positioned(q, self.q_norm, tuple(t[:rows] for t in tables))
            k = self._positioned(k, self.k_norm, tables)
        else:
            q, k = self.q_norm(q), self.k_norm(k)
        out = batched_sdpa(
            _scale_query(self, q, k.size(2)), k, v, max_batch=SDPA_MAX_BATCH
        )
        return self.out(out.transpose(1, 2).reshape(b, rows, dim))

    def context_rows(self, x, policy, n_train, cached=None, *, store=False):
        """Support attends with all heads. Query rows use just the first K/V head."""
        b, rows, dim = x.shape
        qw, kw, vw = self.qkv.weight.chunk(3)
        q = self.q_norm(self._heads(F.linear(x, qw)))
        q = _scale_query(self, q, n_train)
        parts = []
        if cached is None:
            source = x[:, :n_train]
            k = self.k_norm(self._heads(F.linear(source, kw)))
            v = self._heads(F.linear(source, vw))
            if store:
                full, cached = prepare_context_kv(
                    (k.to(v.dtype), v),
                    policy.storage,
                    query_heads=1,
                    row_dim=-2,
                    site=policy.site,
                )
            else:
                full, cached = (k, v), (k[:, :1], v[:, :1])
            entry = KVCacheEntry(*cached)
            parts.append(policy.dispatch(
                q[:, :, :n_train], *full, calibration_rows=n_train, scale_cache=entry
            ))
            cached = entry.as_tuple()
            q = q[:, :, n_train:]
        if q.size(2):
            record_attention_heads(self, q, cached[0], backend=policy.backend)
            if policy.calibrate is not None:
                # Keep Q heads separate to replay their individual support scales.
                parts.append(policy.replay(q, cached))
            else:
                flat = q.reshape(b, 1, -1, q.size(-1))
                parts.append(policy.dispatch(flat, *cached).view_as(q))
        out = torch.cat(parts, dim=2) if len(parts) > 1 else parts[0]
        return self.out(out.transpose(1, 2).reshape(b, rows, dim)), cached


class Block(nn.Module):
    def __init__(self, dim: int, nhead: int, ff_factor: int, **attention) -> None:
        super().__init__()
        self.attention = Attention(dim, nhead, **attention)
        self.attention_norm = RMSNorm(dim)
        self.mlp = _mlp(dim, ff_factor)
        self.mlp_norm = RMSNorm(dim)

    def forward(self, h, n_queries=None):
        normed = self.attention_norm(h)
        update = self.attention(normed[:, :n_queries], context=normed)
        del normed
        h, normalized = add_rms_norm_layer(h[:, :n_queries], update, self.mlp_norm)
        del update
        return h + self.mlp(normalized)

    def context_rows(self, h, *args, **kwargs):
        delta, kv = self.attention.context_rows(self.attention_norm(h), *args, **kwargs)
        h, normalized = add_rms_norm_layer(h, delta, self.mlp_norm)
        del delta
        return h + self.mlp(normalized), kv


class InducedBlock(nn.Module):
    def __init__(
        self, dim: int, nhead: int, n_inducing: int, ff_factor: int, gate_hidden: int
    ) -> None:
        super().__init__()
        self.inducing = nn.Parameter(
            nn.init.trunc_normal_(torch.empty(n_inducing, dim), std=0.02)
        )
        self.summarize = Attention(
            dim, nhead, temperature="logscale", gate_hidden=gate_hidden
        )
        self.summarize_mlp = _mlp(dim, ff_factor)
        self.broadcast = Attention(dim, nhead, gate_hidden=gate_hidden)
        self.broadcast_mlp = _mlp(dim, ff_factor)
        self.norms = nn.ModuleDict(
            {
                name: RMSNorm(dim)
                for name in ("ind", "rows", "ind_mlp", "h", "hidden", "h_mlp")
            }
        )

    def summary(self, h_train: torch.Tensor) -> torch.Tensor:
        nm = self.norms
        ind = self.inducing.to(h_train.dtype).expand(h_train.shape[0], -1, -1)
        ind = ind + self.summarize(nm["ind"](ind), context=nm["rows"](h_train))
        return ind + self.summarize_mlp(nm["ind_mlp"](ind))

    def spread(self, h: torch.Tensor, ind: torch.Tensor) -> torch.Tensor:
        nm = self.norms
        update = self.broadcast(nm["h"](h), context=nm["hidden"](ind))
        h, normalized = add_rms_norm_layer(h, update, nm["h_mlp"])
        del update
        return h + self.broadcast_mlp(normalized)


class FourierCellEncoder(nn.Module):
    def __init__(self, g: int, dim: int) -> None:
        super().__init__()
        self.frequencies = nn.Parameter(torch.logspace(-1, 1, N_FOURIER))
        self.fourier = nn.Linear(g * 2 * N_FOURIER, dim)
        self.metadata = nn.Linear(g * (2 + 2 * N_HARMONICS), dim)
        self.norm = LayerNorm(dim)

    def forward(
        self, z: torch.Tensor, indicator: torch.Tensor, u: torch.Tensor
    ) -> torch.Tensor:
        b, r, c, g = z.shape
        k = torch.arange(1, N_HARMONICS + 1, device=u.device, dtype=u.dtype)
        harmonics = math.pi * u[..., None] * k
        meta = torch.cat(
            [z[..., None], indicator[..., None], fourier_pairs(harmonics)],
            dim=-1,
        ).reshape(b, r, c, -1)
        phase = z[..., None] * self.frequencies.to(z.dtype)
        fourier = fourier_pairs(phase).reshape(b, r, c, -1)
        del phase
        return self.norm(self.fourier(fourier) + self.metadata(meta))


class TargetEncoder(nn.Module):
    def __init__(self, task: str, n_classes: int, dim: int) -> None:
        super().__init__()
        self.task, self.n_classes = (task, n_classes)
        if task == "classification":
            self.encode = nn.Embedding(n_classes, dim)
            nn.init.orthogonal_(self.encode.weight)
        else:
            self.encode = nn.Linear(1, dim)

    def forward(self, y_train: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        if self.task == "classification":
            return self.encode(y_train.long().clamp(0, self.n_classes - 1)).to(dtype)
        return self.encode(y_train.to(dtype)[..., None])


class PreHeadMLP(nn.Module):
    def __init__(self, dim: int, ff_factor: int) -> None:
        super().__init__()
        self.norm = RMSNorm(dim)
        self.mlp = _mlp(dim, ff_factor)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return h + self.mlp(self.norm(h))


class CellStats:
    def __init__(self, x: torch.Tensor, n_train: int) -> None:
        train = x[:, :n_train]
        finite = torch.isfinite(train)
        t = torch.where(finite, train, torch.nan)
        self.mean = torch.nanmean(t, dim=1, keepdim=True)
        var = torch.nanmean(torch.square(t - self.mean), dim=1, keepdim=True)
        self.std = torch.sqrt(torch.nan_to_num(var, nan=0.0))
        self.used = (self.std > 1e-06).to(x.dtype)
        train = torch.where(finite, train.float(), torch.inf)
        self.sorted = train.transpose(1, 2).sort(-1).values.contiguous()
        self.n_valid = finite.sum(1).clamp_min(1)

    FIELDS = ("mean", "std", "used", "sorted", "n_valid")

    @classmethod
    def from_fields(cls, values: dict[str, torch.Tensor]) -> CellStats:
        stats = cls.__new__(cls)
        for name in cls.FIELDS:
            setattr(stats, name, values[name])
        return stats

    def features(
        self, x: torch.Tensor, cols: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:

        def pick(t: torch.Tensor) -> torch.Tensor:
            return t if cols is None else t[..., cols]

        mean, std, used = (pick(self.mean), pick(self.std), pick(self.used))
        missing = ~torch.isfinite(x)
        z = torch.where(missing, torch.nan, x)
        z = torch.nan_to_num((z - mean) / std.clamp_min(1e-06), nan=0.0).clamp(
            -100.0, 100.0
        )
        indicator = missing.to(z.dtype) * NAN_INDICATOR
        z = z * used
        sorted_train = self.sorted if cols is None else self.sorted[:, cols]
        n_valid = self.n_valid if cols is None else self.n_valid[:, cols]
        values = torch.where(~missing, x.float(), 0.0).transpose(1, 2).contiguous()
        left = torch.searchsorted(sorted_train, values, side="left")
        right = torch.searchsorted(sorted_train, values, side="right")
        u = ((left + right).float() / 2 / n_valid[..., None].float()).clamp(0, 1)
        u = torch.where(~missing, u.transpose(1, 2), 0.5).to(z.dtype)
        return (z, indicator, torch.where(used > 0, u, 0.5))


class RetrievalDecoder(nn.Module):
    def __init__(
        self, dim: int, heads: int, head_dim: int, n_classes: int, hidden: int
    ) -> None:
        super().__init__()
        self.heads, self.head_dim, self.n_classes = (heads, head_dim, n_classes)
        self.q_projection = nn.Linear(dim, heads * head_dim)
        self.k_projection = nn.Linear(dim, heads * head_dim)
        self.log_scale = _log_scale("logscale", heads, head_dim, hidden)

    def keys(self, h_train: torch.Tensor) -> torch.Tensor:
        b = h_train.shape[0]
        k = (
            self.k_projection(h_train)
            .view(b, -1, self.heads, self.head_dim)
            .transpose(1, 2)
        )
        return k.contiguous()

    def from_keys(
        self,
        h_test: torch.Tensor,
        keys: torch.Tensor,
        onehot: torch.Tensor,
        n_train: int,
    ) -> torch.Tensor:
        b = h_test.shape[0]
        q = (
            self.q_projection(h_test)
            .view(b, -1, self.heads, self.head_dim)
            .transpose(1, 2)
        )
        q = _scale_query(self, q, n_train)
        record_attention_heads(self, q, keys, backend="sdpa")
        p = _retrieve(q, keys, onehot).mean(1)
        return torch.log(p.clamp_min(1e-05) + 3e-05)


def _retrieve(q: torch.Tensor, k: torch.Tensor, onehot: torch.Tensor) -> torch.Tensor:
    b, heads, t, d = q.shape
    n, n_classes = onehot.shape[1:]
    pieces = math.ceil(n_classes / d)
    v = F.pad(onehot, (0, pieces * d - n_classes)).view(b, n, pieces, d)
    q, k = (q.float(), k.float())
    with torch.autocast(q.device.type, enabled=False):
        out = [
            F.scaled_dot_product_attention(
                q, k, v[:, None, :, j].expand(-1, heads, -1, -1)
            )
            for j in range(pieces)
        ]
    return torch.cat(out, dim=-1)[..., :n_classes]

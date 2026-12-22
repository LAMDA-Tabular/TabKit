# Copyright 2026 H2O.ai, Inc.
# SPDX-License-Identifier: Apache-2.0
# Portions adapted from tabicl v2.1.1 (BSD-3-Clause); modified by H2O.ai.

import math

import torch
import torch.nn.functional as F
from torch import nn

from ....compilation import compile_region
from ....modeling_outputs import record_attention_heads
from ....nn.kv_cache import KVCacheEntry
from .config import ROPE_BASE, SSMAX_BOUND, SSMAX_HIDDEN

Rope = tuple[torch.Tensor, torch.Tensor]


def rope_frequencies(head_dim: int) -> torch.Tensor:
    """The ``head_dim // 2`` rotary frequencies, computed on the CPU."""
    exponents = torch.arange(0, head_dim, 2)[: head_dim // 2].float() / head_dim
    return 1.0 / (ROPE_BASE**exponents)


def rope_angles(length: int, head_dim: int, device: torch.device) -> Rope:
    """Cosines and sines of rotary position embeddings for positions
    ``0..length-1``, in the half-split (non-interleaved) layout."""
    freqs = rope_frequencies(head_dim).to(device)
    angles = torch.arange(length, device=device, dtype=torch.float32)[:, None] * freqs
    return angles.cos().repeat(1, 2), angles.sin().repeat(1, 2)


def _rotate(x: torch.Tensor, rope: Rope) -> torch.Tensor:
    cos, sin = (t[: x.shape[-2]] for t in rope)
    half = x.shape[-1] // 2
    turned = torch.cat([-x[..., half:], x[..., :half]], dim=-1)
    return (x * cos + turned * sin).to(x.dtype)


def stage_norm(norm: nn.RMSNorm, x: torch.Tensor) -> torch.Tensor:
    """RMS-normalize between stages in ``x``'s dtype, outside autocast."""
    with torch.autocast(x.device.type, enabled=False):
        return F.rms_norm(x, norm.normalized_shape, norm.weight.to(x.dtype), norm.eps)


class BoundedQASSMax(nn.Module):
    """Query-aware scalable softmax with a bounded length term.

    Scales each query elementwise by ``b * tanh(base(log n) / b) *
    (1 + tanh(query(q)))``, where ``n`` is the number of keys and ``b`` is
    ``SSMAX_BOUND``.
    """

    def __init__(self, num_heads: int, head_dim: int):
        super().__init__()
        self.shape = (num_heads, 1, head_dim)
        self.base_mlp = nn.Sequential(
            nn.Linear(1, SSMAX_HIDDEN),
            nn.GELU(),
            nn.Linear(SSMAX_HIDDEN, num_heads * head_dim),
        )
        self.query_mlp = nn.Sequential(
            nn.Linear(head_dim, SSMAX_HIDDEN),
            nn.GELU(),
            nn.Linear(SSMAX_HIDDEN, head_dim),
        )

    def forward(self, q: torch.Tensor, n: int) -> torch.Tensor:
        logn = torch.full((1, 1), math.log(n), device=q.device, dtype=q.dtype)
        base = SSMAX_BOUND * torch.tanh(self.base_mlp(logn) / SSMAX_BOUND)
        return q * (base.view(self.shape) * (1 + torch.tanh(self.query_mlp(q))))


class Attention(nn.Module):
    """Multi-head attention over (batch, length, dim) tensors."""

    dispatch_heads = None

    def __init__(self, dim: int, num_heads: int, ssmax: bool):
        super().__init__()
        self.num_heads = num_heads
        self.in_proj_weight = nn.Parameter(torch.empty(3 * dim, dim))
        self.in_proj_bias = nn.Parameter(torch.empty(3 * dim))
        self.out_proj = nn.Linear(dim, dim)
        self.ssmax_layer = (
            BoundedQASSMax(num_heads, dim // num_heads) if ssmax else None
        )

    def _heads(self, x: torch.Tensor) -> torch.Tensor:
        return x.unflatten(-1, (self.num_heads, -1)).transpose(1, 2)

    def query_heads(self, x):
        dim = x.shape[-1]
        return self._heads(F.linear(x, self.in_proj_weight[:dim], self.in_proj_bias[:dim]))

    def scaled_query(self, x):
        q = self.query_heads(x)
        return q if self.ssmax_layer is None else self.ssmax_layer(q, x.size(1))

    def key_value(self, context):
        dim = context.shape[-1]
        k, v = F.linear(context, self.in_proj_weight[dim:], self.in_proj_bias[dim:]).chunk(2, -1)
        return self._heads(k), self._heads(v)

    def forward(
        self, x: torch.Tensor, context: torch.Tensor, rope: Rope | None = None, *, cached_kv=None
    ) -> torch.Tensor:
        """Queries from ``x``, keys and values from ``context``; ``context is
        x`` projects all three in one product."""
        if cached_kv is None and context is x:
            q, k, v = (self._heads(t) for t in F.linear(x, self.in_proj_weight, self.in_proj_bias).chunk(3, -1))
        else:
            q = self.query_heads(x)
            k, v = self.key_value(context) if cached_kv is None else cached_kv[:2]
        if rope is not None:
            q, k = _rotate(q, rope), _rotate(k, rope)
        if self.ssmax_layer is not None:
            q = self.ssmax_layer(q, k.shape[-2])
        if self.dispatch_heads is None:
            record_attention_heads(self, q, k, backend="native")
            out = F.scaled_dot_product_attention(q, k, v)
        else:
            out = self.dispatch_heads(
                q, k, v,
                readout=self, scale_cache=None if cached_kv is None else KVCacheEntry(*cached_kv),
                calibration_rows=k.shape[-2] if cached_kv is None else 0,
            )
        return self.out_proj(out.transpose(1, 2).flatten(-2))


class Block(nn.Module):
    """Pre-norm attention and GELU feed-forward block."""

    def __init__(self, dim: int, num_heads: int, ffn_dim: int, ssmax: bool = False):
        super().__init__()
        self.attn = Attention(dim, num_heads, ssmax)
        self.linear1 = nn.Linear(dim, ffn_dim)
        self.linear2 = nn.Linear(ffn_dim, dim)
        self.norm1 = nn.RMSNorm(dim)
        self.norm2 = nn.RMSNorm(dim)

    def forward(
        self,
        x: torch.Tensor,
        context: torch.Tensor | None = None,
        n_context: int | None = None,
        rope: Rope | None = None,
        *, cached_kv=None,
    ) -> torch.Tensor:
        """Attend from ``x`` to ``context``, or without a context to the first
        ``n_context`` rows of ``x`` (all rows when None)."""
        h = self.norm1(x)
        if context is not None:
            kv = self.norm1(context)
        else:
            kv = h if n_context is None else h[:, :n_context]
        x = x + self.attn(h, kv, rope, cached_kv=cached_kv)
        return self._finish(x)

    @compile_region
    def _finish(self, x):
        return x + self.linear2(F.gelu(self.linear1(self.norm2(x))))


class InducedBlock(nn.Module):
    """Induced set attention: inducing points summarize the training rows,
    then every row attends to that summary."""

    def __init__(self, dim: int, num_heads: int, ffn_dim: int, num_inds: int):
        super().__init__()
        self.multihead_attn1 = Block(dim, num_heads, ffn_dim, ssmax=True)
        self.multihead_attn2 = Block(dim, num_heads, ffn_dim, ssmax=True)
        self.ind_vectors = nn.Parameter(torch.empty(num_inds, dim))

    def forward(self, x: torch.Tensor, n_train: int) -> torch.Tensor:
        inds = self.ind_vectors.expand(x.shape[0], -1, -1)
        hidden = self.multihead_attn1(inds, context=x[:, :n_train])
        return self.multihead_attn2(x, context=hidden)


class ScaledStack(nn.Module):
    """Blocks with learned residual scaling: block ``i`` receives
    ``resid_lambdas[i] * x + x0_lambdas[i] * x0`` for the stack input ``x0``."""

    def __init__(self, blocks: list[nn.Module]):
        super().__init__()
        self.blocks = nn.ModuleList(blocks)
        self.resid_lambdas = nn.Parameter(torch.empty(len(blocks)))
        self.x0_lambdas = nn.Parameter(torch.empty(len(blocks)))

    def scale(self, x: torch.Tensor, x0: torch.Tensor, index: int) -> torch.Tensor:
        return self.resid_lambdas[index] * x + self.x0_lambdas[index] * x0

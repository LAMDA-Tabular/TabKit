# Adapted from Inpriora (dde547d), Copyright 2026 Ant Group. See ../NOTICE.
# Selects the ICL attention backend per model instance.
"""Attention layers and stacks."""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ...._projection import project_once
from ....modeling_outputs import capturing_support, record_query_layer, record_support_layer
from ....nn.attention import DEFAULT_FP8_MIN_CONTEXT, calibrated_queries
from ....nn.kv_cache import LayerInputCache, cache_projections, projection_input
from ....nn.residual import add_rms_norm_layer
from ....nn.rmsnorm import large_norm_batch
from .cache import LayerCache, StackCache
from .normalize import RMSNorm
from .ops import attend, rms_norm, swiglu, triton_disabled
from .scaling import BoundedQueryScaling


def _residual_norm(state, update, norm):
    # Small FP32 states already have a fast native RMSNorm.
    large_or_forced = large_norm_batch(state) or getattr(norm, "rmsnorm_backend", None) == "triton"
    return add_rms_norm_layer(state, update, norm, enabled=large_or_forced and not triton_disabled())


class FeedForward(nn.Module):
    """SwiGLU feed-forward network."""

    swiglu_backend = "torch"

    def __init__(self, width: int, hidden_width: int) -> None:
        super().__init__()
        self.expand = nn.Linear(width, 2 * hidden_width)
        self.contract = nn.Linear(hidden_width, width)

    def forward(self, value: Tensor) -> Tensor:
        return self.contract(swiglu(self.expand(value), backend=self.swiglu_backend))


class MultiHeadAttention(nn.Module):
    """Packed-projection multi-head attention."""

    rmsnorm_backend = "torch"

    def __init__(
        self,
        width: int,
        heads: int,
        scaling: Optional[BoundedQueryScaling] = None,
    ) -> None:
        super().__init__()
        if width % heads:
            raise ValueError("width must be divisible by heads.")
        self.width = width
        self.heads = heads
        self.head_dim = width // heads
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)
        self.scaling = scaling

    def _project(self, value: Tensor, start: int, count: int) -> Tensor:
        weight = self.qkv.weight[start * self.width : (start + count) * self.width]
        bias = self.qkv.bias
        if bias is not None:
            bias = bias[start * self.width : (start + count) * self.width]
        return F.linear(value, weight, bias)

    def _heads(self, value: Tensor) -> Tensor:
        return value.unflatten(-1, (self.heads, self.head_dim)).transpose(-3, -2)

    @staticmethod
    def _merge(value: Tensor) -> Tensor:
        return value.transpose(-3, -2).flatten(-2)

    def self_attention(self, value: Tensor) -> Tensor:
        query, key, val = self.qkv(value).chunk(3, dim=-1)
        attention = attend(
            self._heads(query),
            self._heads(key),
            self._heads(val),
            self.scaling,
            rmsnorm_backend=self.rmsnorm_backend,
        )
        return self.out(self._merge(attention))

    def project_key_value(self, value: Tensor) -> LayerCache:
        key, val = self._project(value, 1, 2).chunk(2, dim=-1)
        return LayerCache(self._heads(key), self._heads(val))

    def query_attention(self, query: Tensor, cache: LayerCache) -> Tensor:
        query_heads = self._heads(self._project(query, 0, 1))
        attention = attend(
            query_heads,
            cache.keys,
            cache.values,
            self.scaling,
            rmsnorm_backend=self.rmsnorm_backend,
        )
        return self.out(self._merge(attention))


class TransformerLayer(nn.Module):
    """Pre-norm transformer layer with self- and cross-attention paths."""

    def __init__(
        self,
        width: int,
        heads: int,
        hidden_width: int,
        scaling: Optional[BoundedQueryScaling] = None,
    ) -> None:
        super().__init__()
        self.attention_norm = RMSNorm(width)
        self.feedforward_norm = RMSNorm(width)
        self.attention = MultiHeadAttention(width, heads, scaling)
        self.feed_forward = FeedForward(width, hidden_width)

    def _residual(self, state: Tensor, attention_output: Tensor) -> Tensor:
        state, normalized = _residual_norm(state, attention_output, self.feedforward_norm)
        return state + self.feed_forward(normalized)

    def self_forward(self, value: Tensor) -> Tensor:
        output = self.attention.self_attention(self.attention_norm(value))
        return self._residual(value, output)

    def cross_forward(self, query: Tensor, cache: LayerCache) -> Tensor:
        output = self.attention.query_attention(
            self.attention_norm(query),
            cache,
        )
        return self._residual(query, output)

    def encode_cross(
        self,
        query: Tensor,
        source: Tensor,
    ) -> Tuple[Tensor, LayerCache]:
        cache = self.attention.project_key_value(self.attention_norm(source))
        return self.cross_forward(query, cache), cache


class SelfStack(nn.Module):
    """Stack of self-attention layers."""

    def __init__(
        self,
        num_layers: int,
        width: int,
        heads: int,
        hidden_width: int,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [TransformerLayer(width, heads, hidden_width) for _ in range(num_layers)]
        )

    def forward(self, value: Tensor) -> Tensor:
        output = value
        for layer in self.layers:
            output = layer.self_forward(output)
        return output

    def readout(self, value: Tensor, prefix: int) -> Tensor:
        """Run all but the last layer in self-attention, then read the prefix."""
        output = value
        for layer in self.layers[:-1]:
            output = layer.self_forward(output)
        last = self.layers[-1]
        cache = last.attention.project_key_value(last.attention_norm(output))
        return last.cross_forward(output[..., :prefix, :], cache)


class InducedLayer(nn.Module):
    """Induced-attention layer with separate Context and query paths."""

    def __init__(
        self,
        width: int,
        heads: int,
        hidden_width: int,
        num_inducing: int,
        scaling: Optional[BoundedQueryScaling] = None,
    ) -> None:
        super().__init__()
        self.inducing = nn.Parameter(torch.empty(num_inducing, width))
        nn.init.trunc_normal_(self.inducing, std=0.02)
        self.context_layer = TransformerLayer(width, heads, hidden_width, scaling)
        self.query_layer = TransformerLayer(width, heads, hidden_width)

    def _inducing(self, source: Tensor) -> Tensor:
        return self.inducing.expand(
            *source.shape[:-2],
            self.inducing.shape[0],
            source.shape[-1],
        )

    def encode(
        self,
        source: Tensor,
        context_size: int,
    ) -> Tuple[Tensor, LayerCache]:
        context = source[..., :context_size, :]
        hidden, _ = self.context_layer.encode_cross(self._inducing(source), context)
        return self.query_layer.encode_cross(source, hidden)

    def decode(self, query: Tensor, cache: LayerCache) -> Tensor:
        return self.query_layer.cross_forward(query, cache)


class InducedStack(nn.Module):
    """Stack of induced-attention layers."""

    def __init__(
        self,
        num_layers: int,
        width: int,
        heads: int,
        hidden_width: int,
        num_inducing: int,
        use_scaling: bool = False,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [
                InducedLayer(
                    width,
                    heads,
                    hidden_width,
                    num_inducing,
                    BoundedQueryScaling(heads, width // heads) if use_scaling else None,
                )
                for _ in range(num_layers)
            ]
        )

    def encode(
        self,
        source: Tensor,
        context_size: int,
    ) -> Tuple[Tensor, StackCache]:
        caches = []
        output = source
        for layer in self.layers:
            output, cache = layer.encode(output, context_size)
            caches.append(cache)
        return output, StackCache.from_layers(caches)

    def decode(self, query: Tensor, cache: StackCache) -> Tensor:
        output = query
        for index, layer in enumerate(self.layers):
            output = layer.decode(output, cache[index])
        return output

    def forward(self, source: Tensor, context_size: int) -> Tensor:
        return self.encode(source, context_size)[0]


class RoleLayer(nn.Module):
    """In-context learning layer with role-specific queries and shared cache."""

    rmsnorm_backend = "torch"
    site = "inpriora.icl.rows"
    fp8_min_context = DEFAULT_FP8_MIN_CONTEXT

    def __init__(self, width: int, heads: int, hidden_width: int) -> None:
        super().__init__()
        self.heads = heads
        self.head_dim = width // heads
        self.kv = nn.Linear(width, 2 * width)
        self.backend = "native"
        self.attention_chunk_size = 256
        self.context_q = nn.Linear(width, width)
        self.query_q = nn.Linear(width, width)
        self.context_out = nn.Linear(width, width)
        self.query_out = nn.Linear(width, width)
        self.attention_norm = RMSNorm(width)
        self.feedforward_norm = RMSNorm(width)
        self.feed_forward = FeedForward(width, hidden_width)
        self.query_scaling = BoundedQueryScaling(heads, self.head_dim)

    def _heads(self, value: Tensor) -> Tensor:
        return value.unflatten(-1, (self.heads, self.head_dim)).transpose(-3, -2)

    @staticmethod
    def _merge(value: Tensor) -> Tensor:
        return value.transpose(-3, -2).flatten(-2)

    def replay_scale(self, normalized: Tensor) -> Tensor | None:
        # The test and context projections have different weights. Calibrate
        # the test projection on support rows, without inspecting any test row.
        rows = normalized.size(-2)

        def project():
            q = self._heads(self.query_q(normalized))
            return self.query_scaling(rms_norm(q, backend=self.rmsnorm_backend), rows)

        _, scale = calibrated_queries(
            self.backend, normalized, rows, self.fp8_min_context, row_dim=-2,
            head_dim=self.head_dim, project=project, site=self.site,
        )
        return scale

    def _consume(
        self,
        state: Tensor,
        cache: LayerCache,
        *,
        support: Tensor | None = None,
    ) -> Tensor:
        if support is None:
            query = self._heads(self.query_q(self.attention_norm(state)))
            output_projection = self.query_out
        else:
            query = self._heads(self.context_q(support))
            output_projection = self.context_out
        attention = attend(
            query,
            cache.keys,
            cache.values,
            self.query_scaling,
            self.backend,
            self.attention_chunk_size,
            rmsnorm_backend=self.rmsnorm_backend,
            site=self.site,
            readout=self if support is None else None,
            scale_cache=cache if support is None else None,
            calibration_rows=0 if support is None else support.size(-2),
            fp8_min_context=self.fp8_min_context,
        )
        state, normalized = _residual_norm(state, output_projection(self._merge(attention)), self.feedforward_norm)
        return state + self.feed_forward(normalized)

    kv_cache_format = "native"

    def project_pair(self, normalized: Tensor):
        key, value = self.kv(normalized).chunk(2, dim=-1)
        return self._heads(key), self._heads(value)

    def project(self, normalized: Tensor) -> LayerCache:
        return LayerCache(*self.project_pair(normalized))

    def encode(self, context: Tensor, *, persist=False) -> Tuple[Tensor, LayerCache]:
        normalized = self.attention_norm(context)
        cache = self.project(normalized)
        if persist and self.kv_cache_format != "native":
            key = rms_norm(cache.keys, backend=self.rmsnorm_backend)
            cache = LayerCache(*cache_projections(
                (key, cache.values), self.kv_cache_format, row_dim=-2, site=self.site
            ))
        cache.query_scale = self.replay_scale(normalized)
        output = self._consume(context, cache, support=normalized)
        return output, cache

    def decode(self, query: Tensor, cache: LayerCache) -> Tensor:
        return self._consume(query, cache)


class RoleStack(nn.Module):
    """Stack of role-separated in-context learning layers."""

    def __init__(
        self, num_layers: int, width: int, heads: int, hidden_width: int
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [RoleLayer(width, heads, hidden_width) for _ in range(num_layers)]
        )

    def encode(self, context: Tensor, *, persist=False) -> Tuple[Tensor, StackCache]:
        caches = []
        output = context
        for layer in self.layers:
            output, cache = layer.encode(output, persist=persist)
            record_support_layer(len(caches), output)
            caches.append(cache)
        return output, StackCache.from_layers(caches)

    def layer_inputs(self, context: Tensor) -> LayerInputCache:
        cache = LayerInputCache()
        for index, layer in enumerate(self.layers):
            normalized = layer.attention_norm(context)
            rows = projection_input(normalized)
            cache.store(index, rows, layer.replay_scale(normalized))
            if index + 1 < len(self.layers) or capturing_support(index):
                context = layer._consume(context, layer.project(rows), support=normalized)
                record_support_layer(index, context)
        return cache

    def decode(self, query: Tensor, cache: StackCache | LayerInputCache) -> Tensor:
        output = query
        for index, layer in enumerate(self.layers):
            if isinstance(cache, LayerInputCache):
                saved = cache.kv[index]
                pair = project_once(layer, saved["rows"], layer.project_pair)
                entry = LayerCache(*pair, query_scale=saved.get("query_scale"))
            else:
                entry = cache[index]
            output = layer.decode(output, entry)
            record_query_layer(layer, output)
        return output

    def forward(self, source: Tensor, context_size: int) -> Tensor:
        context, query = source[..., :context_size, :], source[..., context_size:, :]
        context, cache = self.encode(context)
        query = self.decode(query, cache)
        return torch.cat((context, query), dim=-2)

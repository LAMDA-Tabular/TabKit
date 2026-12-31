# Copyright (c) 2026 Neuralk-AI
# SPDX-License-Identifier: Apache-2.0
# Adapted for TabKit from neuralk-oss 0.3.0.

"""Seldon's attention: the multi-head attention, the pre-norm block, and the column stage's induced block.

``MultiheadAttention`` adds to PyTorch's a RoPE (row blocks), an RMSNorm on
each head's q and k, and a query scaling by the attended-key count.
"""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.backends.cuda import SDPAParams, can_use_flash_attention, flash_sdp_enabled

from ...compilation import compile_region
from ...modeling_outputs import record_attention_heads
from ...nn.attention import CUDA_GRID_LIMIT, DEFAULT_FP8_MIN_CONTEXT, attend_context_heads, batched_sdpa
from ...nn.kv_cache import QuantizedProjection
from ...nn.query import scale_query, try_scaled_query
from ...nn.residual import try_add_autocast_rms_norm
from ...nn.rmsnorm import AutocastRMSNorm, autocast_rms_norm, try_packed_key_norm_
from ...nn.rotary import rotary_tables
from .architecture import BlockConfig

ROPE_THETA = 100_000
GATE_HIDDEN = 64
# Epsilon of the per-head RMSNorm on q and k.
HEAD_NORM_EPS = 1e-6

Scaling = Literal["none", "log", "gated"]


def make_norm(d_model: int, use_rmsnorm: bool, bias_free_ln: bool) -> nn.Module:
    """RMSNorm, else a LayerNorm without bias under ``bias_free_ln``."""
    if use_rmsnorm:
        return AutocastRMSNorm(d_model)
    return nn.LayerNorm(d_model, bias=not bias_free_ln)


class MultiheadAttention(nn.MultiheadAttention):
    """Attention with RoPE (row blocks), an RMSNorm on each head's q and k, and a query scaling by the attended-key count.

    Every input has shape ``(..., len, embed_dim)``.

    Parameters
    ----------
    embed_dim, num_heads : int
        Width, and number of heads.
    bias : bool, default=True
        If False, the in- and out-projections have no bias.
    scaling : {"none", "log", "gated"}, default="none"
        ``"log"`` scales the queries as ``q * log(n) * head_scale`` (column
        induce, ICL), ``"gated"`` times ``1 + tanh(gate(q))`` (row), ``n``
        being the number of attended keys.
    rope : bool, default=False
        Rotate q and k by their position (row blocks).

    """

    rmsnorm_backend = "torch"
    backend = "native"
    kv_cache_format = "native"
    fp8_min_context = DEFAULT_FP8_MIN_CONTEXT
    attention_chunk_size = 256
    site = "seldon.icl.rows"

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        bias: bool = True,
        *,
        scaling: Scaling = "none",
        rope: bool = False,
    ) -> None:
        super().__init__(embed_dim, num_heads, bias=bias, batch_first=True)
        self.scaling = scaling
        if scaling != "none":
            self.head_scale = nn.Parameter(torch.ones(num_heads))
        if scaling == "gated":
            self.gate = nn.Sequential(
                nn.Linear(self.head_dim, GATE_HIDDEN),
                nn.GELU(),
                nn.Linear(GATE_HIDDEN, self.head_dim),
            )
        # A buffer, loaded with the weights: the model was trained with these
        # frequencies, an ulp off rope_inv_freq's.
        self.register_buffer(
            "inv_freq", self.rope_inv_freq(self.head_dim) if rope else None
        )

    @staticmethod
    def rope_inv_freq(head_dim: int) -> Tensor:
        """The rotation frequency of each pair of channels, ``(head_dim // 2,)``."""
        arange = torch.arange(0, head_dim, 2, dtype=torch.float32)
        return 1.0 / (ROPE_THETA ** (arange / head_dim))

    @staticmethod
    def shared_rows(x: Tensor) -> Tensor | None:
        """The ``(len, E)`` rows ``x`` broadcasts over its batch dims (the inducing points), else None.

        They are normed and projected once rather than once per column.
        """
        lead = x.dim() - 2
        if lead > 0 and not any(x.stride()[:lead]):
            return x[(0,) * lead]
        return None

    def forward(self, query: Tensor, key: Tensor, value: Tensor) -> Tensor:
        """Multi-head attention of ``query`` over ``key`` and ``value``: ``(..., tgt_len, embed_dim)``.

        The query scaling's ``n`` is the number of keys.
        """
        if key.shape != value.shape:
            raise ValueError(
                f"key shape {key.shape} does not match value shape {value.shape}"
            )
        shared = self.shared_rows(query)
        q, k, v = F._in_projection_packed(
            query if shared is None else shared,
            key,
            value,
            self.in_proj_weight,
            self.in_proj_bias,
        )
        batch_shape = query.shape[:-2] if shared is not None else ()
        q = self._normalized_heads(q, num_keys=key.shape[-2], batch_shape=batch_shape)
        k, v = self._key_value_heads(k, v)
        return self._project_out(self._core(q, k, v))

    def key_value(
        self, key: Tensor, kv_heads: int | None = None
    ) -> tuple[Tensor, Tensor]:
        """The keys and values of the rows ``key`` ``(..., src_len, E)``, per head and ready to score: what ``attend`` reads.

        The same computation as ``forward``'s for ``key`` and ``value`` the same
        rows, done once for any number of query calls.
        """
        E = self.embed_dim
        bias = None if self.in_proj_bias is None else self.in_proj_bias[E:]
        kv = F.linear(key, self.in_proj_weight[E:], bias)
        heads = None
        if self.backend in ("native", "sdpa", "chunked_sdpa"):
            heads = try_packed_key_norm_(
                kv, self.num_heads, HEAD_NORM_EPS, backend=self.rmsnorm_backend,
                inv_freq=self.inv_freq, position_dtype=torch.float32,
            )
        if heads is None:
            kv = kv.unflatten(-1, (2, E)).movedim(-2, 0).contiguous()
            k, v = self._key_value_heads(kv[0], kv[1])
        else:
            k, v = heads[0].transpose(-3, -2), heads[1].transpose(-3, -2)
        if kv_heads is not None:
            k, v = k[..., :kv_heads, :, :], v[..., :kv_heads, :, :]
        if torch.is_autocast_enabled(k.device.type):
            # As _sdpa would cast them on every call.
            dtype = torch.get_autocast_dtype(k.device.type)
            k, v = k.to(dtype), v.to(dtype)
        return k, v

    def attend(self, query: Tensor, key_value, *, scale_cache, calibration_rows=0) -> Tensor:
        """Attention of ``query`` ``(..., tgt_len, E)`` over keys and values from ``key_value``: ``forward``'s output for their rows."""
        k, v = key_value
        E = self.embed_dim
        bias = None if self.in_proj_bias is None else self.in_proj_bias[:E]
        q = self._normalized_heads(F.linear(query, self.in_proj_weight[:E], bias), num_keys=k.shape[-2])
        if torch.is_autocast_enabled(q.device.type):
            q = q.to(torch.get_autocast_dtype(q.device.type))
        backend = self.backend
        if backend == "native":
            backend = "sdpa"
            if not isinstance(k, QuantizedProjection) and k.shape[-3] != q.shape[-3]:
                if not self._native_gqa(q, k, v):
                    repeats = q.shape[-3] // k.shape[-3]
                    k, v = k.repeat_interleave(repeats, -3), v.repeat_interleave(repeats, -3)
        record_attention_heads(self, q, k, backend=backend)
        out = attend_context_heads(
            backend, q, k, v, site=self.site, chunk_size=self.attention_chunk_size,
            fp8_min_context=self.fp8_min_context, calibration_rows=calibration_rows,
            scale_cache=scale_cache,
        )
        return self._project_out(out)

    def _key_value_heads(self, k: Tensor, v: Tensor) -> tuple[Tensor, Tensor]:
        v = v.unflatten(-1, (self.num_heads, self.head_dim))
        return self._normalized_heads(k), v.transpose(-3, -2)

    def _normalized_heads(self, projection: Tensor, *, num_keys=None, batch_shape=()) -> Tensor:
        """Rotate and normalize Q/K. Only queries receive the log-length gain."""
        x = projection.unflatten(-1, (self.num_heads, self.head_dim))
        tables = None
        if self.inv_freq is not None:
            tables = rotary_tables(x, self.inv_freq, position_dtype=torch.float32)
        scaled = num_keys is not None and self.scaling != "none"
        gate = self.gate if scaled and self.scaling == "gated" else None
        fused = None
        if scaled:
            fused = try_scaled_query(
                x, self.head_scale, num_keys, backend=self.rmsnorm_backend, rope=tables, gate=gate,
            )
        heads = fused if fused is not None else autocast_rms_norm(
            x, None, HEAD_NORM_EPS, backend=self.rmsnorm_backend, rope=tables,
        )
        heads = heads.transpose(-3, -2)
        if batch_shape:
            heads = heads.expand(*batch_shape, *heads.shape)
        if scaled and fused is None:
            return scale_query(heads, num_keys, self.head_scale, gate, heads_first=True)
        return heads

    def _core(self, q: Tensor, k: Tensor, v: Tensor) -> Tensor:
        """SDPA over the flattened batch dims, in slices FlashAttention takes: ``(..., nh, tgt_len, hs)``."""
        shape = q.shape
        q, k, v = (t.reshape(-1, *t.shape[-3:]) for t in (q, k, v))
        if torch.is_autocast_enabled(q.device.type):
            # PyTorch's head norms return q and k in fp32 under autocast; the
            # kernel choice must see the autocast dtype.
            dtype = torch.get_autocast_dtype(q.device.type)
            q, k, v = q.to(dtype), k.to(dtype), v.to(dtype)
        return batched_sdpa(q, k, v, max_batch=CUDA_GRID_LIMIT).view(shape)

    @staticmethod
    def _native_gqa(q: Tensor, k: Tensor, v: Tensor) -> bool:
        """Whether SDPA runs this grouped-query call without repeating k and v: on CPU, or on CUDA by FlashAttention."""
        if not q.is_cuda:
            return True
        params = SDPAParams(q, k, v, None, 0.0, False, True)
        return flash_sdp_enabled() and can_use_flash_attention(params)

    def _project_out(self, attn_output: Tensor) -> Tensor:
        """Merge the heads and apply the out-projection: ``(..., tgt_len, E)``."""
        attn_output = attn_output.transpose(-3, -2).contiguous()
        attn_output = attn_output.view(*attn_output.shape[:-2], self.embed_dim)
        return self.out_proj(attn_output)


class MultiheadAttentionBlock(nn.Module):
    """Pre-norm attention block with separate norms on the query (``norm1``) and on the keys/values (``norm_kv``), then a GELU feedforward.

    Parameters
    ----------
    config : BlockConfig
        Settings of the block.
    scaling : {"none", "log", "gated"}
        The attention's query scaling.
    rope : bool, default=False
        Whether the attention rotates q and k by their position.
    """

    def __init__(
        self, config: BlockConfig, *, scaling: Scaling, rope: bool = False
    ) -> None:
        super().__init__()
        d_model = config.d_model
        self.attn = MultiheadAttention(
            d_model, config.nhead, bias=config.bias, scaling=scaling, rope=rope
        )
        self.linear1 = nn.Linear(d_model, config.dim_feedforward, bias=config.bias)
        self.linear2 = nn.Linear(config.dim_feedforward, d_model, bias=config.bias)
        self.norm1 = make_norm(d_model, config.use_rmsnorm, config.bias_free_ln)
        self.norm2 = make_norm(d_model, config.use_rmsnorm, config.bias_free_ln)
        self.norm_kv = make_norm(d_model, config.use_rmsnorm, config.bias_free_ln)

    def forward(
        self,
        q: Tensor,
        k: Tensor | None = None,
        v: Tensor | None = None,
        train_size: int | None = None,
    ) -> Tensor:
        """The attention of ``q`` over ``k`` and ``v`` with its residual, then the feedforward with its: ``(..., tgt_len, d_model)``.

        Parameters
        ----------
        q : Tensor
            ``(..., tgt_len, d_model)``.
        k, v : Tensor | None, default=None
            ``(..., src_len, d_model)``; None uses ``q`` (self-attention).
        train_size : int | None, default=None
            When given, K/V are the first ``train_size`` positions of ``q``
            and ``k`` / ``v`` are ignored.
        """
        if train_size is not None:
            k = v = q[..., :train_size, :]
        else:
            k = q if k is None else k
            v = q if v is None else v
        kv = self.norm_kv(k)
        attn = self.attn(self._prenorm(q), kv, kv if v is k else self.norm_kv(v))
        del kv
        x, normalized = self._feedforward_input(q, attn)
        del attn
        return self._feed_forward(x, normalized)

    @compile_region
    def key_value(
        self, k: Tensor, kv_heads: int | None = None
    ) -> tuple[Tensor, Tensor]:
        """The attention's keys and values of the rows ``k``, computed once for any number of ``attend`` calls."""
        return self.attn.key_value(self.norm_kv(k), kv_heads)

    def attend(self, q: Tensor, key_value, *, scale_cache, calibration_rows=0) -> Tensor:
        """``forward(q, k, k)`` for the rows ``k`` of ``key_value(k)``."""
        x, normalized = self._feedforward_input(q, self.attn.attend(
            self._prenorm(q), key_value, scale_cache=scale_cache, calibration_rows=calibration_rows
        ))
        return self._feed_forward(x, normalized)

    def _feedforward_input(self, q: Tensor, attn: Tensor) -> tuple[Tensor, Tensor]:
        fused = try_add_autocast_rms_norm(attn, q, self.norm2, inplace=attn.dtype == q.dtype)
        if fused is not None:
            return fused
        x = _add(attn, q)
        return x, self.norm2(x)

    @compile_region
    def _feed_forward(self, x: Tensor, normalized: Tensor) -> Tensor:
        return _add(self.linear2(F.gelu(self.linear1(normalized))), x)

    def _prenorm(self, x: Tensor) -> Tensor:
        """The query's norm, computed once for rows shared over the batch dims (the inducing points)."""
        shared = MultiheadAttention.shared_rows(x)
        if shared is None:
            return self.norm1(x)
        return self.norm1(shared).expand(x.shape)


class InducedSelfAttentionBlock(nn.Module):
    """A column block: the inducing points attend to the column's context rows (``induce``), then every row attends to them (``expand``).

    Parameters
    ----------
    config : BlockConfig
        Settings of both attention blocks.
    num_inds : int
        Number of inducing points.

    References
    ----------
    .. [1] Lee et al. "Set Transformer: A Framework for Attention-based
           Permutation-Invariant Neural Networks", ICML 2019
    """

    def __init__(self, config: BlockConfig, num_inds: int) -> None:
        super().__init__()
        self.multihead_attn1 = MultiheadAttentionBlock(config, scaling="log")
        self.multihead_attn2 = MultiheadAttentionBlock(config, scaling="none")
        self.num_inds = num_inds
        self.ind_vectors = nn.Parameter(torch.empty(num_inds, config.d_model))
        nn.init.trunc_normal_(self.ind_vectors, std=0.02)

    def induce(self, context: Tensor) -> Tensor:
        """Stage 1: the inducing points attend to the context rows ``(..., train_size, d_model)``: ``(..., num_inds, d_model)``."""
        *batch_shape, _, d_model = context.shape
        ind_vectors = self.ind_vectors.expand(*batch_shape, self.num_inds, d_model)
        return self.multihead_attn1(ind_vectors, context, context)

    def expand(self, src: Tensor, induced: Tensor) -> Tensor:
        """Stage 2: every row of ``src`` attends to the induced set."""
        return self.multihead_attn2(src, induced, induced)

    def forward(self, src: Tensor, train_size: int) -> Tensor:
        """Both stages over ``src`` ``(..., seq_len, d_model)``, the first ``train_size`` rows the context."""
        return self.expand(src, self.induce(src[..., :train_size, :]))


class BlockStack(nn.Module):
    """A stage's attention ``blocks``."""

    def __init__(self, blocks: list[nn.Module]) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(blocks)


def _add(fresh: Tensor, other: Tensor) -> Tensor:
    """``fresh + other``, written into ``fresh`` (a block's own intermediate) when it already has the sum's dtype and shape."""
    if torch.compiler.is_compiling():
        return fresh + other
    if fresh.dtype == torch.result_type(
        fresh, other
    ) and fresh.shape == torch.broadcast_shapes(fresh.shape, other.shape):
        return fresh.add_(other)
    return fresh + other

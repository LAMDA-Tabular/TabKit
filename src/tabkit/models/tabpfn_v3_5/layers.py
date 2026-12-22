# Adapted from Prior Labs TabPFN e1a3550 for TabKit. See LICENSE and NOTICE.
# Copyright (c) Prior Labs GmbH 2026.
"""Cell embeddings, attention and transformer blocks used by the TabPFN-3.5 encoders."""

from __future__ import annotations

import math
from collections.abc import Callable
from functools import partial

import torch
from torch import nn
from typing_extensions import override

from ...compilation import compile_region
from ...nn.embeddings import InputDtypeLinear
from ...nn.layernorm import LayerNorm
from ...nn.rmsnorm import RMSNorm, large_norm_batch, rms_norm
from .._tabpfn_shared.layers import (
    MLP,
    ICLAttentionBase,
    ICLTransformerBlockBase,
    RotaryEmbedding,
    _batched_scaled_dot_product_attention,
)
from .._tabpfn_shared.runtime import (
    chunked_evaluate_maybe_inplace,
)


class _DtypeMatchingRMSNorm(RMSNorm):
    """Preserve the released gain precision and FP16 output under autocast."""

    @override
    def forward(self, input: torch.Tensor) -> torch.Tensor:
        half = input.dtype == torch.float16
        backend = self.rmsnorm_backend
        # The many short ICL calls rarely amortize the Triton dispatch cost.
        if backend == "auto" and not large_norm_batch(input):
            backend = "torch"
        # The FP16 residual can overflow before reduction. The shared explicit
        # output path accumulates in FP32 even when Triton is unavailable.
        weight = self.weight
        if not half and weight.dtype != input.dtype:
            weight = weight.to(input.dtype)
        return rms_norm(
            input, weight, self.eps,
            backend=backend, output_dtype=input.dtype if half else None,
        )


def _at_least_fp32(dtype: torch.dtype) -> torch.dtype:
    """The dtype the embedding math runs in: half dtypes are widened to fp32, and
    fp64 stays fp64, so a float64 forward is not silently rounded to fp32.
    """
    return torch.promote_types(dtype, torch.float32)


class FourierFeatureGroupEmbedder(nn.Module):
    """Fourier-feature embedding of a grouped feature block (TabFM-style).

    Maps `(..., G) -> (..., E)`: expands each grouped scalar into `[sin, cos]`
    against one learnable frequency bank shared by every cell, sums the features
    over the group, and projects with a shared linear. Summing before the linear
    (`Σ_g W·f_g = W·Σ_g f_g`) avoids materializing the per-group `(..., G, E)`
    projection. The frequency multiply and sin/cos run in fp32; the projection
    follows autocast.
    """

    def __init__(
        self,
        group_size: int,
        embed_dim: int,
        num_freq: int,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | str | None = None,
    ) -> None:
        super().__init__()
        kw = {"device": device, "dtype": dtype}
        # Bias-free: the summed embedding is LayerNorm'd (with a learnable bias)
        # in FourierPlusMetadataFeatureGroupEmbedder, so a per-linear bias is
        # redundant.
        self.frequencies = nn.Parameter(torch.randn(group_size, num_freq, **kw) * 2.0)
        self.in_linear = nn.Linear(num_freq * 2, embed_dim, bias=False, **kw)

    @override
    def forward(self, x_G: torch.Tensor) -> torch.Tensor:
        """Embed grouped cell values `(..., G)` into `(..., E)`."""
        dt = x_G.dtype
        compute = _at_least_fp32(dt)
        proj = x_G.unsqueeze(-1).to(compute) * self.frequencies.to(compute)
        feats_G = torch.cat([proj.sin(), proj.cos()], dim=-1).to(dt)  # (..., G, 2F)
        return self.in_linear(feats_G.sum(dim=-2))  # (..., E)


class FourierPlusMetadataFeatureGroupEmbedder(nn.Module):
    """Fourier-embed the grouped cell values; linearly embed the metadata; sum.

    Maps a grouped cell tensor `(..., G) -> (..., E)`, a drop-in replacement for
    the linear cell embedder. The leading `group_size` channels are the
    standard-scaled values, which both paths read; the input continues with the
    NaN indicators (when enabled) and the trailing `group_size` raw ECDF ranks.

    Two E-dim embeddings are summed:
    - the values through a `FourierFeatureGroupEmbedder` (frequencies in fp32,
      projection in bf16 under autocast);
    - the whole metadata block through one bias-free linear run in fp32, because
      bf16's 8-bit mantissa cannot keep high-cardinality ordinal categorical
      values distinct.

    A final `LayerNorm` normalizes the summed embedding to unit scale — matching
    the LayerNorm applied to the target-aware y-encoder output it is later summed
    with, and keeping the scale stable across `group_size` and `num_freq`.
    """

    def __init__(
        self,
        group_size: int,
        embed_dim: int,
        num_freq: int,
        *,
        ecdf_num_frequencies: int,
        row_chunk_size: int | None = None,
        device: torch.device | str | None = None,
        dtype: torch.dtype | str | None = None,
    ) -> None:
        super().__init__()
        kw = {"device": device, "dtype": dtype}
        self.group_size = group_size
        self.ecdf_num_frequencies = ecdf_num_frequencies
        self.row_chunk_size = row_chunk_size
        self.fourier = FourierFeatureGroupEmbedder(
            group_size, embed_dim, num_freq, **kw
        )
        # Each grouped value arrives with its NaN/Inf indicator.
        value_width = group_size * 2
        # One raw ECDF rank per group position on the way in; each is lifted to
        # 2K sin/cos features inside `_embed`, so the linear is wider than the
        # tensor the caller passes.
        self.input_width = value_width + group_size
        self.metadata_width = value_width + group_size * 2 * ecdf_num_frequencies
        self.metadata_linear = InputDtypeLinear(
            self.metadata_width, embed_dim, bias=False, **kw
        )
        self.layernorm = LayerNorm(embed_dim, elementwise_affine=True, **kw)

    @override
    def forward(self, x_grouped_G: torch.Tensor) -> torch.Tensor:
        """Embed a grouped cell tensor `(B, R, C, G)` into `(B, R, C, E)`."""
        # The Fourier expansions transiently materialize (..., G, 2F) and
        # (..., G, 2K) features per cell across the whole row axis (dim=1) at
        # once. Chunking the rows bounds that peak to `row_chunk_size` rows;
        # rows are independent here, so chunk-and-concat is exact. This matters
        # at scale: the per-column inducing-hidden pass embeds all train rows at
        # once (only columns are chunked there), so a tall table would otherwise
        # blow up the transient along the row axis.
        # Skipped under torch.compile: inductor plans its own recomputation, and
        # a Python row loop over a dynamic row count would force graph breaks.
        if (
            self.row_chunk_size is None
            or torch.compiler.is_compiling()
            or x_grouped_G.shape[1] <= self.row_chunk_size
        ):
            return self._embed(x_grouped_G)
        parts = [
            self._embed(x_grouped_G[:, start : start + self.row_chunk_size])
            for start in range(0, x_grouped_G.shape[1], self.row_chunk_size)
        ]
        return torch.cat(parts, dim=1)

    def _embed(self, x_grouped_G: torch.Tensor) -> torch.Tensor:
        dt = x_grouped_G.dtype
        fourier_out = self.fourier(x_grouped_G[..., : self.group_size])  # (..., E)
        # Slice the trailing raw ECDF ranks out of the metadata block and put them
        # back as 2K sin/cos features each, which is why the linear is wider than
        # the tensor that arrives. Lifting here rather than before grouping bounds
        # the (..., G, 2K) expansion by the row chunk and keeps grouping to one
        # channel per group position instead of 2K.
        ranks_G = x_grouped_G[..., -self.group_size :]
        metadata_G = torch.cat(
            [
                x_grouped_G[..., : -self.group_size],
                _ecdf_fourier_features(ranks_G, self.ecdf_num_frequencies).flatten(-2),
            ],
            dim=-1,
        )
        # The metadata projection runs at fp32 or above even under bf16 autocast.
        # Cast the weight too so this holds under bf16 parameters, not just bf16
        # inputs.
        compute = _at_least_fp32(dt)
        with torch.autocast(device_type=x_grouped_G.device.type, enabled=False):
            metadata_out = self.metadata_linear(metadata_G.to(compute))  # (..., E)
        return self.layernorm((fourier_out.to(compute) + metadata_out).to(dt))


# ---------------------------------------------------------------------------
# Attention modules
# ---------------------------------------------------------------------------


class Attention(nn.Module):
    """Multi-head self-attention with RoPE."""

    def __init__(
        self,
        embedding_size: int,
        num_heads: int,
        head_dim: int,
        *,
        norm_factory: Callable[[int], nn.Module],
        device: torch.device | str | None = None,
        dtype: torch.dtype | str | None = None,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        kw = {"device": device, "dtype": dtype, "bias": False}

        self.q_projection = nn.Linear(embedding_size, head_dim * num_heads, **kw)
        self.k_projection = nn.Linear(embedding_size, head_dim * num_heads, **kw)
        self.v_projection = nn.Linear(embedding_size, head_dim * num_heads, **kw)
        self.out_projection = nn.Linear(head_dim * num_heads, embedding_size, **kw)

        torch.nn.init.xavier_uniform_(self.q_projection.weight)
        torch.nn.init.xavier_uniform_(self.k_projection.weight)
        torch.nn.init.xavier_uniform_(self.v_projection.weight)
        torch.nn.init.zeros_(self.out_projection.weight)

        self.q_norm = norm_factory(head_dim)
        self.k_norm = norm_factory(head_dim)

    @override
    def forward(self, x_BSE: torch.Tensor, rope: RotaryEmbedding) -> torch.Tensor:
        B, S, _ = x_BSE.shape
        q = self.q_projection(x_BSE).view(B, S, -1, self.head_dim)
        k = self.k_projection(x_BSE).view(B, S, -1, self.head_dim)
        v = self.v_projection(x_BSE).view(B, S, -1, self.head_dim)

        q = rope.rotate_queries_or_keys(q.transpose(1, 2)).transpose(1, 2)
        k = rope.rotate_queries_or_keys(k.transpose(1, 2)).transpose(1, 2)
        q = self.q_norm(q)
        k = self.k_norm(k)

        out = _batched_scaled_dot_product_attention(q, k, v).reshape(
            B, S, self.head_dim * self.num_heads
        )
        return self.out_projection(out)


class CrossAttention(nn.Module):
    """Multi-head cross-attention (query attends to key/value sequence)."""

    def __init__(
        self,
        embedding_size: int,
        num_heads: int,
        head_dim: int,
        softmax_scaling_layer: nn.Module | None = None,
        *,
        norm_factory: Callable[[int], nn.Module],
        device: torch.device | str | None = None,
        dtype: torch.dtype | str | None = None,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.softmax_scaling_layer = softmax_scaling_layer
        kw = {"device": device, "dtype": dtype, "bias": False}

        self.q_projection = nn.Linear(embedding_size, head_dim * num_heads, **kw)
        self.k_projection = nn.Linear(embedding_size, head_dim * num_heads, **kw)
        self.v_projection = nn.Linear(embedding_size, head_dim * num_heads, **kw)
        self.out_projection = nn.Linear(head_dim * num_heads, embedding_size, **kw)

        torch.nn.init.xavier_uniform_(self.q_projection.weight)
        torch.nn.init.xavier_uniform_(self.k_projection.weight)
        torch.nn.init.xavier_uniform_(self.v_projection.weight)
        torch.nn.init.zeros_(self.out_projection.weight)

        self.q_norm = norm_factory(head_dim)
        self.k_norm = norm_factory(head_dim)

    @override
    def forward(
        self,
        x_for_query_BQE: torch.Tensor,
        x_for_key_and_value_BVE: torch.Tensor,
    ) -> torch.Tensor:
        B, Q, _ = x_for_query_BQE.shape
        _, V, _ = x_for_key_and_value_BVE.shape
        q = self.q_projection(x_for_query_BQE).view(B, Q, -1, self.head_dim)
        k = self.k_projection(x_for_key_and_value_BVE).view(B, V, -1, self.head_dim)
        v = self.v_projection(x_for_key_and_value_BVE).view(B, V, -1, self.head_dim)

        q = self.q_norm(q)
        k = self.k_norm(k)

        out = _batched_scaled_dot_product_attention(
            q,
            k,
            v,
            softmax_scaling_layer=self.softmax_scaling_layer,
        )

        return self.out_projection(out.reshape(B, Q, self.head_dim * self.num_heads))


class ICLAttention(ICLAttentionBase):
    """ICL attention: all rows attend to train-only keys/values.

    In v2, the ICL transformer restricts keys/values to training rows so that
    test rows cannot attend to each other or to future labels.

    When `num_kv_heads_test` is set, test rows use fewer KV heads than train
    rows (GQA / MQA for the test partition only), reducing the KV-cache at
    inference time.
    """

    cache_site = "tabpfn_v3_5.icl.rows"

    def __init__(
        self,
        embedding_size: int,
        num_heads: int,
        head_dim: int,
        softmax_scaling_layer: nn.Module | None = None,
        num_kv_heads: int | None = None,
        num_kv_heads_test: int | None = None,
        *,
        norm_factory: Callable[[int], nn.Module],
        device: torch.device | str | None = None,
        dtype: torch.dtype | str | None = None,
    ):
        super().__init__(
            embedding_size,
            num_heads,
            head_dim,
            softmax_scaling_layer,
            num_kv_heads,
            num_kv_heads_test,
            device=device,
            dtype=dtype,
        )
        # q/k RMSNorm is applied per head (over head_dim), so it commutes with the
        # test-head slicing below; the KV cache stores the already-normed keys.
        self.q_norm = norm_factory(head_dim)
        self.k_norm = norm_factory(head_dim)

    def _project_query(self, x):
        return self.q_norm(super()._project_query(x))

    def _project_context(self, x):
        k, v = super()._project_context(x)
        return self.k_norm(k), v


# ---------------------------------------------------------------------------
# Transformer blocks
# ---------------------------------------------------------------------------


class CrossAttentionBlock(nn.Module):
    """Cross-attention block with pre-norm and MLP."""

    def __init__(
        self,
        *,
        emsize: int,
        nhead: int,
        dim_feedforward: int,
        norm_factory: Callable[[int], nn.Module],
        softmax_scaling_layer: nn.Module | None = None,
        device: torch.device | str | None = None,
        dtype: torch.dtype | str | None = None,
    ) -> None:
        super().__init__()
        assert emsize % nhead == 0
        kw = {"device": device, "dtype": dtype}

        self.attn = CrossAttention(
            embedding_size=emsize,
            num_heads=nhead,
            head_dim=emsize // nhead,
            softmax_scaling_layer=softmax_scaling_layer,
            norm_factory=norm_factory,
            **kw,
        )
        self.mlp = MLP(emsize, dim_feedforward, **kw)
        self.layernorm_q = norm_factory(emsize)
        self.layernorm_kv = norm_factory(emsize)
        self.layernorm2 = norm_factory(emsize)

    @override
    @compile_region(mark_dynamic=True)
    def forward(
        self,
        x_BQE: torch.Tensor,
        context_BVE: torch.Tensor,
    ) -> torch.Tensor:
        attn_out = self.attn(
            self.layernorm_q(x_BQE),
            self.layernorm_kv(context_BVE),
        )
        x_BQE = x_BQE + attn_out
        mlp_out = self.mlp(self.layernorm2(x_BQE))
        return x_BQE + mlp_out


class TransformerBlock(nn.Module):
    """Standard pre-norm transformer block used in ColumnAggregator."""

    def __init__(
        self,
        *,
        emsize: int,
        nhead: int,
        dim_feedforward: int,
        norm_factory: Callable[[int], nn.Module],
        device: torch.device | str | None = None,
        dtype: torch.dtype | str | None = None,
    ) -> None:
        super().__init__()
        kw = {"device": device, "dtype": dtype}
        assert emsize % nhead == 0
        self.attention = Attention(
            embedding_size=emsize,
            num_heads=nhead,
            head_dim=emsize // nhead,
            norm_factory=norm_factory,
            **kw,
        )
        self.layernorm = norm_factory(emsize)
        self.layernorm_mlp = norm_factory(emsize)
        self.mlp = MLP(emsize, dim_feedforward, **kw)

    @override
    def forward(
        self,
        x_BRCE: torch.Tensor,
        rope: RotaryEmbedding,
        save_peak_memory_factor: int | None = None,
        *,
        enable_torch_compile: bool = False,
    ) -> torch.Tensor:
        x_BRCE = chunked_evaluate_maybe_inplace(
            partial(self._attention_delta, enable_torch_compile=enable_torch_compile),
            x_BRCE,
            save_peak_memory_factor=save_peak_memory_factor,
            residual=True,
            batch_dims=2,
            rope=rope,
        )
        return chunked_evaluate_maybe_inplace(
            partial(self._mlp_delta, enable_torch_compile=enable_torch_compile),
            x_BRCE,
            save_peak_memory_factor=save_peak_memory_factor,
            residual=True,
            batch_dims=3,
        )

    @compile_region(mark_dynamic=True)
    def _attention_delta(
        self,
        x: torch.Tensor,
        rope: RotaryEmbedding,
    ) -> torch.Tensor:
        return self.attention(self.layernorm(x), rope=rope)

    @compile_region(mark_dynamic=True)
    def _mlp_delta(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(self.layernorm_mlp(x))

    @compile_region(mark_dynamic=True, row_dim=1)
    def forward_cross(
        self,
        query_BRQE: torch.Tensor,
        context_BRCE: torch.Tensor,
        rope: RotaryEmbedding,
    ) -> torch.Tensor:
        """Cross-attention variant: query attends to context.

        Used in ColumnAggregator for the last CLS-readout block.
        """
        B, R, Q, _ = query_BRQE.shape
        _, _, V, E = context_BRCE.shape

        # Fold rows into batch for attention (per-row cross-attn over features)
        norm_q = self.layernorm(query_BRQE)
        q_flat = norm_q.view(B * R, Q, E)
        c_flat = self.layernorm(context_BRCE).view(B * R, V, E)
        q_proj = self.attention.q_projection(q_flat).view(
            B * R, Q, -1, self.attention.head_dim
        )
        k_flat = self.attention.k_projection(c_flat).view(
            B * R, V, -1, self.attention.head_dim
        )
        v_flat = self.attention.v_projection(c_flat).view(
            B * R, V, -1, self.attention.head_dim
        )

        q_proj = rope.rotate_queries_or_keys(q_proj.transpose(1, 2)).transpose(1, 2)
        k_flat = rope.rotate_queries_or_keys(k_flat.transpose(1, 2)).transpose(1, 2)
        q_proj = self.attention.q_norm(q_proj)
        k_flat = self.attention.k_norm(k_flat)

        attn_out = _batched_scaled_dot_product_attention(q_proj, k_flat, v_flat)
        attn_out = attn_out.reshape(
            B * R, Q, self.attention.head_dim * self.attention.num_heads
        )
        attn_out = self.attention.out_projection(attn_out).view(B, R, Q, E)

        x_out = query_BRQE + attn_out
        mlp_out = self.mlp(self.layernorm_mlp(x_out))
        return x_out + mlp_out


class ICLTransformerBlock(ICLTransformerBlockBase):
    """ICL transformer block with train-only keys and optional softmax scaling."""

    def __init__(
        self,
        *,
        emsize: int,
        nhead: int,
        dim_feedforward: int,
        norm_factory: Callable[[int], nn.Module],
        softmax_scaling_layer: nn.Module | None = None,
        num_kv_heads: int | None = None,
        num_kv_heads_test: int | None = None,
        device: torch.device | str | None = None,
        dtype: torch.dtype | str | None = None,
    ) -> None:
        super().__init__()
        kw = {"device": device, "dtype": dtype}
        assert emsize % nhead == 0
        self.icl_attention = ICLAttention(
            embedding_size=emsize,
            num_heads=nhead,
            head_dim=emsize // nhead,
            softmax_scaling_layer=softmax_scaling_layer,
            num_kv_heads=num_kv_heads,
            num_kv_heads_test=num_kv_heads_test,
            norm_factory=norm_factory,
            **kw,
        )
        self.layernorm = norm_factory(emsize)
        self.layernorm_mlp = norm_factory(emsize)
        self.mlp = MLP(emsize, dim_feedforward, **kw)


def _ecdf_fourier_features(u: torch.Tensor, num_frequencies: int) -> torch.Tensor:
    """Low-frequency sin/cos features of ECDF values in [0, 1]: `(...) -> (..., 2K)`.

    Uses half-period phases (pi * k * u, k = 1..num_frequencies) so u=0 and u=1
    stay distinguishable at every frequency parity (no wrap-around at k=1).
    """
    k = torch.arange(1, num_frequencies + 1, device=u.device, dtype=u.dtype)
    phase = u.unsqueeze(-1) * (math.pi * k)
    return torch.cat([phase.sin(), phase.cos()], dim=-1)

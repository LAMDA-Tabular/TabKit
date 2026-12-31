# Adapted from TabICL v2 (https://github.com/soda-inria/tabicl).
# Copyright (c) 2025 Soda team @ Inria. BSD 3-Clause License.
# See ../NOTICE and LICENSE.

from __future__ import annotations

from typing import Optional, Tuple, Union

import torch
from torch import Tensor, nn

from ....compilation import compile_region
from ....nn.kv_cache import KVCacheEntry
from ....nn.layernorm import LayerNorm
from ....nn.residual import add_layer_norm
from ....nn.rotary import RotaryEmbedding
from ....nn.set_transformer import CachedInducedSelfAttentionBlock
from ....nn.swiglu import PackedGateUp, packed_swiglu, silu_mul
from ....nn.transformer import zero_residual_projections
from .attention import MultiheadAttention


class SwiGLU(nn.Module):
    """SwiGLU feedforward block: ``W_down(SiLU(W_gate x) * W_up x)``.

    Replaces the standard ``Linear -> GELU -> Linear`` MLP at the same hidden
    width. Note that the gated form has three weight matrices, so it holds
    1.5x the parameters of the two-layer MLP with the same ``dim_feedforward``.
    """

    swiglu_backend = "torch"

    def __init__(
        self, d_model: int, dim_feedforward: int, dropout: float = 0.0, *, pack_gate_up: bool = False,
    ) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_model, dim_feedforward)
        self.w_up = nn.Linear(d_model, dim_feedforward)
        self.w_down = nn.Linear(dim_feedforward, d_model)
        self.dropout = nn.Dropout(dropout)
        self._gate_up = PackedGateUp() if pack_gate_up else None

    def _apply(self, fn, recurse=True):
        if self._gate_up is not None:
            self._gate_up.clear()
        return super()._apply(fn, recurse=recurse)

    @compile_region
    def forward(self, x: Tensor) -> Tensor:
        backend = self.swiglu_backend
        packed = None
        if backend != "torch" and not self.training and self._gate_up is not None:
            packed = self._gate_up.project(x, self.w_gate, self.w_up)
        if packed is None:
            hidden = silu_mul(self.w_gate(x), self.w_up(x), backend=backend)
        else:
            hidden = packed_swiglu(packed, gate_first=True, backend=backend, round_silu=True)
        return self.w_down(self.dropout(hidden))


class MultiheadAttentionBlock(nn.TransformerEncoderLayer):
    """Attention block supporting RoPE, scalable softmax, and KV caching.

    Parameters
    ----------
    d_model : int
        Model dimension.

    nhead : int
        Number of attention heads.

    dim_feedforward : int
        Dimension of the feedforward network.

    dropout : float, default=0.0
        Dropout probability.

    activation : str or unary callable, default="gelu"
        The activation function used in the feedforward network, can be
        either string ("relu" or "gelu") or unary callable. Ignored when
        ``ffn_impl="swiglu"`` (SwiGLU hard-codes SiLU).

    norm_first : bool, default=True
        If True, uses pre-norm architecture (LayerNorm before attention and feedforward).

    bias_free_ln : bool, default=False
        If True, removes bias from all LayerNorm layers.

    ssmax : bool or str, default=False
        Type of scalable softmax to use in attention.
        If True, equivalent to "qassmax-mlp-elementwise".
        If False, equivalent to "none".
        If a string, uses the specified scalable softmax type.
        Options include:

        - "none": No scaling applied.
        - "ssmax": :math:`q_{\\text{scaled}} = q \\cdot (s \\cdot \\log n)` where
          :math:`s` is a learnable per-head parameter.
        - "ssmax-mlp": Uses MLP to compute scaling factors based on sequence length.
        - "ssmax-mlp-elementwise": Elementwise scaling per head dimension using MLP.
        - "qassmax-mlp": Query-aware scaling:
          :math:`\\text{scale} = \\text{base\\_mlp}(\\log n) \\cdot (1 + \\tanh(\\text{query\\_mlp}(q)))`.
        - "qassmax-mlp-elementwise": Elementwise query-aware scaling.

    ffn_impl : str, default="mlp"
        Feedforward implementation. "mlp" keeps the standard two-layer MLP;
        "swiglu" replaces it with a gated ``W_down(SiLU(W_gate x) * W_up x)``
        at the same hidden width.

    sandwich_post_norm : bool, default=False
        If True, adds a sandwich post-norm: the attention and feedforward
        sublayer outputs are normalized (with a LayerNorm of the same flavour
        as the pre-norms, honouring ``bias_free_ln``) before the residual
        add, i.e. ``x = x + post_norm(sublayer(pre_norm(x)))``. Requires
        ``norm_first=True``.

    qk_norm : bool, default=False
        If True, applies a learnable-gain per-head RMS normalization
        (``QKRMSNorm``) to the projected queries and keys (after RoPE), before
        the attention scores and before K/V caching.
    """

    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int,
        dropout: float = 0.0,
        activation: str | callable = "gelu",
        norm_first: bool = True,
        bias_free_ln: bool = False,
        ssmax: Union[bool, str] = False,
        zero_init: bool = True,
        ffn_impl: str = "mlp",
        sandwich_post_norm: bool = False,
        qk_norm: bool = False,
        attention_cls=MultiheadAttention,
    ):
        if sandwich_post_norm and not norm_first:
            raise ValueError("sandwich_post_norm requires norm_first=True.")
        super().__init__(
            d_model, nhead, dim_feedforward, dropout, activation=activation, norm_first=norm_first, batch_first=True
        )
        self.norm1 = LayerNorm(d_model, bias=not bias_free_ln)
        self.norm2 = LayerNorm(d_model, bias=not bias_free_ln)

        # Sandwich post-norm: normalize each sublayer output before the
        # residual add, using the same LayerNorm flavour as the pre-norms.
        if sandwich_post_norm:
            self.post_attn_norm = nn.LayerNorm(d_model, bias=not bias_free_ln)
            self.post_ff_norm = nn.LayerNorm(d_model, bias=not bias_free_ln)
        else:
            self.post_attn_norm = nn.Identity()
            self.post_ff_norm = nn.Identity()
        self.sandwich_post_norm = sandwich_post_norm

        if ffn_impl == "swiglu":
            del self.linear1
            del self.linear2
            self.ffn = SwiGLU(d_model, dim_feedforward, dropout=dropout)
        elif ffn_impl != "mlp":
            raise ValueError(f"Unknown ffn_impl: {ffn_impl!r}. Expected 'mlp' or 'swiglu'.")
        self.ffn_impl = ffn_impl

        del self.self_attn
        self.attn = attention_cls(d_model, nhead, dropout, ssmax, qk_norm=qk_norm)
        if zero_init:
            self.init_weights()

    def init_weights(self):
        """Initialize projection layers to zero for stable training."""
        output = self.ffn.w_down if self.ffn_impl == "swiglu" else self.linear2
        zero_residual_projections(self.attn.out_proj, output)

    def forward(
        self,
        q: Tensor,
        k: Optional[Tensor] = None,
        v: Optional[Tensor] = None,
        cached_kv: Optional[KVCacheEntry] = None,
        key_padding_mask: Optional[Tensor] = None,
        attn_mask: Optional[Tensor] = None,
        train_size: Optional[int] = None,
        rope: Optional[RotaryEmbedding] = None,
        need_kv: bool = False,
        need_weights: bool = False,
        out: Optional[Tensor] = None,
    ) -> Union[Tensor, Tuple[Tensor, ...]]:
        """Process input through attention.

        Parameters
        ----------
        q : Tensor
            Query tensor of shape (..., tgt_len, d_model).

        k : Optional[Tensor], default=None
            Key tensor of shape (..., src_len, d_model).
            If None, uses ``q`` for self-attention.

        v : Optional[Tensor], default=None
            Value tensor of shape (..., src_len, d_model).
            If None, uses ``q`` for self-attention.

        cached_kv : Optional[KVCacheEntry], default=None
            Pre-computed K/V projections for caching. When provided,
            ``k`` and ``v`` parameters are ignored.

        key_padding_mask : Optional[Tensor], default=None
            Mask of shape (..., src_len) that identifies padding elements
            in the key sequence to be ignored:

            - For binary masks: True values indicate positions to ignore.
            - For float masks: Values are directly added to attention scores.

        attn_mask : Optional[Tensor], default=None
            Attention mask of shape (tgt_len, src_len) or
            (..., num_heads, tgt_len, src_len).

        train_size : Optional[int], default=None
            When provided (requires k=None and v=None for self-attention), the full
            sequence is used as query while only the first ``train_size`` positions
            serve as key/value. Useful in the ICL transformer where only training
            samples provide context.

        rope : Optional[RotaryEmbedding]
            Rotary positional encoding.

        need_kv : bool, default=False
            If True, also returns the computed K and V projections along with
            the output. Useful for caching K/V for subsequent calls.

        need_weights : bool, default=False
            If True, also returns the pre-softmax attention scores of shape
            (..., num_heads, tgt_len, src_len) along with the output.
            Incompatible with ``cached_kv`` and dropout.

        Returns
        -------
        Union[Tensor, Tuple[Tensor, Tensor, Tensor]]
            If ``need_kv`` is False:
                Output tensor of shape (..., tgt_len, d_model).
            If ``need_kv`` is True:
                Tuple of (output, k, v) where:

                - output: shape (..., tgt_len, d_model)
                - k: shape (..., num_heads, src_len, head_dim)
                - v: shape (..., num_heads, src_len, head_dim)
        """

        if train_size is None:
            k = q if k is None else k
            v = q if v is None else v
        else:
            assert k is None and v is None, "k and v must be None when train_size is provided"
            k = v = q[..., :train_size, :]

        k_proj, v_proj = None, None
        scores = None
        use_cache = cached_kv is not None

        if self.norm_first:
            # Pre-norm: normalize first, then apply attention
            q_normed = self.norm1(q)
            if use_cache:
                attn = self._attn_block(
                    q_normed, cached_kv=cached_kv, key_padding_mask=key_padding_mask, attn_mask=attn_mask, rope=rope
                )
            else:
                if train_size is None:
                    k_normed = self.norm1(k) if k is not q else q_normed
                    v_normed = self.norm1(v) if v is not k else k_normed
                else:
                    k_normed = v_normed = q_normed[..., :train_size, :]

                attn_result = self._attn_block(
                    q_normed,
                    k_normed,
                    v_normed,
                    key_padding_mask=key_padding_mask,
                    attn_mask=attn_mask,
                    rope=rope,
                    need_kv=need_kv,
                    need_weights=need_weights,
                )

                if need_kv and isinstance(attn_result, tuple):
                    attn, k_proj, v_proj = attn_result
                elif need_weights and isinstance(attn_result, tuple):
                    attn, scores = attn_result
                else:
                    attn = attn_result
                del attn_result, k_normed, v_normed

            del q_normed
            x, normalized = add_layer_norm(q, self.post_attn_norm(attn), self.norm2)
            del attn
            ff = self.post_ff_norm(self._ff_block(normalized))
            x = torch.add(x, ff, out=out)
        else:
            # Post-norm: attention first, then normalize
            if use_cache:
                attn = self._attn_block(
                    q, cached_kv=cached_kv, key_padding_mask=key_padding_mask, attn_mask=attn_mask, rope=rope
                )
            else:
                attn_result = self._attn_block(
                    q, k, v, key_padding_mask=key_padding_mask, attn_mask=attn_mask, rope=rope, need_kv=need_kv,
                    need_weights=need_weights,
                )

                if need_kv and isinstance(attn_result, tuple):
                    attn, k_proj, v_proj = attn_result
                elif need_weights and isinstance(attn_result, tuple):
                    attn, scores = attn_result
                else:
                    attn = attn_result
                del attn_result

            x = self.norm1(q + attn)
            del attn
            x = self.norm2(x + self._ff_block(x))
            if out is not None:
                x = out.copy_(x)

        if need_kv and k_proj is not None:
            return x, k_proj, v_proj

        if need_weights and scores is not None:
            return x, scores

        return x

    def _attn_block(
        self,
        q: Tensor,
        k: Optional[Tensor] = None,
        v: Optional[Tensor] = None,
        cached_kv: Optional[KVCacheEntry] = None,
        key_padding_mask: Optional[Tensor] = None,
        attn_mask: Optional[Tensor] = None,
        rope: Optional[RotaryEmbedding] = None,
        need_kv: bool = False,
        need_weights: bool = False,
    ) -> Union[Tensor, Tuple[Tensor, ...]]:
        result = self.attn(
            q,
            k,
            v,
            cached_kv=cached_kv,
            key_padding_mask=key_padding_mask,
            attn_mask=attn_mask,
            rope=rope,
            need_kv=need_kv,
            need_weights=need_weights,
        )
        if need_kv and isinstance(result, tuple):
            attn, k_proj, v_proj = result
            return self.dropout1(attn), k_proj, v_proj
        if need_weights and isinstance(result, tuple):
            attn, scores = result
            return self.dropout1(attn), scores
        return self.dropout1(result)

    def _ff_block(self, x: Tensor) -> Tensor:
        if self.ffn_impl == "swiglu":
            return self.ffn(x)
        return super()._ff_block(x)


class InducedSelfAttentionBlock(CachedInducedSelfAttentionBlock):
    """The interleaved row stack can write cached attention into a reusable buffer."""

    unpadded_replay = False

    def replay_cached(self, src: Tensor, entry: KVCacheEntry, out: Optional[Tensor] = None) -> Tensor:
        """Apply cached inducing attention and restore padding before reusing the buffer."""
        if self.unpadded_replay:
            return self.multihead_attn2(src, cached_kv=entry, out=out)
        # Compute the mask before writing the residual when src and out alias.
        skip_mask = (src == self.skip_value).all(dim=(-2, -1))
        result = self.multihead_attn2(src, cached_kv=entry, out=out)
        return result.masked_fill_(skip_mask[..., None, None], self.skip_value)

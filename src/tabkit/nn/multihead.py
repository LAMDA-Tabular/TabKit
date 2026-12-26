# Copyright (c) 2025, Soda team @ Inria. BSD 3-Clause License.
# Copyright (c) 2025 Lexsi.ai. MIT. See ../models/orionmsp/LICENSE.
# Copyright (c) 2026 TabAbax. See ../models/tababax/NOTICE and
# ../models/tababax/LICENSES/BSD-3-Clause.txt.
# Adapted from TabICL, Lattice and TabTune. See ../models/tabicl_v2/LICENSE-TabICL.txt,
# ../models/lattice/NOTICE and ../models/orionmsp/NOTICE.
"""Packed multi-head attention for batches of tables, rows or columns."""

from __future__ import annotations

from torch import Tensor, nn
from torch.nn import functional as F

from .attention import DEFAULT_FP8_MIN_CONTEXT, sdpa_with_flattened_batch
from .kv_cache import KVCacheEntry, ReplayedQueryScale, prepare_context_kv
from .rotary import RotaryEmbedding
from .ssmax import create_ssmax_layer


def attention_mask(query, heads, source_rows, attn_mask, key_padding_mask):
    """Combine PyTorch exclusion masks into [..., heads, queries, keys]."""
    if attn_mask is None and key_padding_mask is None:
        return None
    *batch, rows, _ = query.shape
    shape = (*batch, heads, rows, source_rows)
    padding = F._canonical_mask(
        mask=key_padding_mask,
        mask_name="key_padding_mask",
        other_type=F._none_or_dtype(attn_mask),
        other_name="attn_mask",
        target_type=query.dtype,
    )
    mask = F._canonical_mask(
        mask=attn_mask,
        mask_name="attn_mask",
        other_type=None,
        other_name="",
        target_type=query.dtype,
        check_other=False,
    )
    if mask is not None:
        if mask.shape not in (shape[-2:], shape):
            raise ValueError(f"Expected attn_mask shape {shape[-2:]} or {shape}, got {mask.shape}")
        mask = mask.expand(shape)
    if padding is not None:
        expected = (*batch, source_rows)
        if padding.shape != expected:
            raise ValueError(f"Expected key_padding_mask shape {expected}, got {padding.shape}")
        padding = padding[..., None, None, :].expand(shape)
        mask = padding if mask is None else mask + padding
    return mask


def split_heads(x, heads):
    """View [..., rows, width] as [..., heads, rows, head_dim]."""
    return x.unflatten(-1, (heads, -1)).transpose(-3, -2)


def merge_heads(x):
    """Restore the packed feature axis before the output projection."""
    return x.transpose(-3, -2).contiguous().flatten(-2)


def project_query(layer, query):
    """Read only the Q slice of a packed PyTorch projection during KV replay."""
    width = layer.embed_dim
    bias = layer.in_proj_bias
    return F.linear(query, layer.in_proj_weight[:width], None if bias is None else bias[:width])


class TabMultiheadAttention(nn.MultiheadAttention):
    """Packed table attention with RoPE, optional query scaling and support KV replay.

    Models with a different operation order can compose the functions above
    with the attention dispatcher in their own forward pass.
    """

    backend = "native"
    site = None
    kv_cache_format = "native"
    fp8_min_context = DEFAULT_FP8_MIN_CONTEXT
    attention_chunk_size = 256

    def __init__(self, embed_dim, num_heads, dropout=0.0, ssmax=False, *, bias=True):
        super().__init__(embed_dim, num_heads, dropout, bias=bias, batch_first=True)
        self.ssmax_layer = create_ssmax_layer(ssmax, num_heads, embed_dim)

    def project_qkv(self, query, key, value):
        return F._in_projection_packed(query, key, value, self.in_proj_weight, self.in_proj_bias)

    def forward(
        self,
        query: Tensor,
        key: Tensor | None = None,
        value: Tensor | None = None,
        cached_kv: KVCacheEntry | None = None,
        key_padding_mask: Tensor | None = None,
        attn_mask: Tensor | None = None,
        rope: RotaryEmbedding | None = None,
        need_kv: bool = False,
        need_weights: bool = False,
    ):
        """Optionally return projected K/V or pre-softmax scores alongside the output."""
        if need_weights and cached_kv is not None:
            raise ValueError("need_weights is not supported together with cached_kv.")
        if need_weights and need_kv:
            raise ValueError("need_weights and need_kv cannot be combined.")

        replay = cached_kv is not None and cached_kv.is_valid()
        if replay:
            q = split_heads(project_query(self, query), self.num_heads)
            k, v = cached_kv.key, cached_kv.value
        else:
            if key is None or value is None:
                raise ValueError("key and value must be provided without a populated KV cache")
            if key.shape != value.shape or key.shape[:-2] != query.shape[:-2]:
                raise ValueError(
                    "Expected matching key and value shapes and query batch dimensions"
                )
            q, k, v = self.project_qkv(query, key, value)
            q, k, v = (split_heads(x, self.num_heads) for x in (q, k, v))

        if rope is not None:
            q = rope.rotate_queries_or_keys(q)
            if not replay:
                k = rope.rotate_queries_or_keys(k)
        if need_kv and not replay:
            (k, v), _ = prepare_context_kv((k, v), self.kv_cache_format, row_dim=-2, site=self.site)

        rows = k.shape[-2]
        mask = attention_mask(query, self.num_heads, rows, attn_mask, key_padding_mask)
        result = sdpa_with_flattened_batch(
            q,
            k,
            v,
            mask,
            self.dropout if self.training else 0.0,
            ssmax_layer=self.ssmax_layer,
            readout=self,
            need_weights=need_weights,
            backend=self.backend,
            site=self.site,
            attention_chunk_size=self.attention_chunk_size,
            fp8_min_context=self.fp8_min_context,
            scale_cache=cached_kv,
            calibration_rows=0 if replay or isinstance(cached_kv, ReplayedQueryScale) else rows,
        )
        heads = result[0] if need_weights else result
        output = self.out_proj(merge_heads(heads))
        if need_kv and not replay:
            return output, k, v
        if need_weights:
            return output, result[1]
        return output

# SPDX-FileCopyrightText: Copyright 2026 NVIDIA Corporation & Affiliates, Google LLC
# SPDX-License-Identifier: Apache-2.0
"""Shared blocks for families with packed QKV weights and independently reusable KV."""

import torch
from torch import nn
from torch.nn import functional as F

from ..compilation import compile_region


class PackedAttention(nn.Module):
    """Project only the requested side of attention, retaining native parameter names."""

    def __init__(self, width, heads):
        super().__init__()
        if width % heads:
            raise ValueError("width must be divisible by heads")
        self.heads = heads
        self.qkv_lin = nn.Linear(width, 3 * width)
        self.out_lin = nn.Linear(width, width)
        self.query_transform = nn.Identity()
        self.key_transform = nn.Identity()

    def project_query(self, rows):
        width = rows.size(-1)
        q = F.linear(rows, self.qkv_lin.weight[:width], self.qkv_lin.bias[:width])
        return q.unflatten(-1, (self.heads, -1))

    def query(self, rows):
        return self.query_transform(self.project_query(rows))

    def key_value(self, rows):
        width = rows.size(-1)
        kv = F.linear(rows, self.qkv_lin.weight[width:], self.qkv_lin.bias[width:])
        return self._key_value_heads(kv)

    def _key_value_heads(self, kv):
        key, value = (t.unflatten(-1, (self.heads, -1)) for t in kv.chunk(2, -1))
        return self.key_transform(key).to(value.dtype).contiguous(), value.contiguous()


class ProjectedTransformerBlock(nn.Module):
    """Pre-norm residual block with separate support and query projections.

    Subclasses supply the attention operation and any post-projection scaling.
    Normalization, MLP and projection modules live at their original checkpoint paths.
    """

    @compile_region
    def projections(self, rows):
        return self.attn.key_value(self.key_value_norm(rows))

    def query_projection(self, rows, length):
        return self.attn.query(self.query_norm(rows))

    def attend(self, query, kv, mask, query_scale):
        raise NotImplementedError

    def forward(
        self, rows, kv, mask=None, *, out=None, projected_query=None, query_scale=None
    ):
        q = (
            self.query_projection(rows, kv[0].shape[-3])
            if projected_query is None
            else projected_query
        )
        attention = self.attend(q, kv, mask, query_scale)
        x = torch.add(rows, attention, out=out)
        return torch.add(x, self.feed_forward(x), out=out)

    @compile_region
    def feed_forward(self, x):
        return self.mlp(x)


class GELUFeedForward(nn.Sequential):
    """GELU projection pair with sequential checkpoint slots 0 and 2."""

    def __init__(
        self, width, hidden, *, bias=True, zero_output=False, device=None, dtype=None
    ):
        options = {"device": device, "dtype": dtype, "bias": bias}
        super().__init__(
            nn.Linear(width, hidden, **options),
            nn.GELU(),
            nn.Linear(hidden, width, **options),
        )
        if zero_output:
            nn.init.zeros_(self[2].weight)
            if bias:
                nn.init.zeros_(self[2].bias)

    @compile_region
    def forward(self, x):
        return super().forward(x)


@compile_region
def encoder_feed_forward(block, x):
    """Feed-forward part of a PyTorch TransformerEncoderLayer, preserving dropout order."""
    x = block.linear2(block.dropout(block.activation(block.linear1(x))))
    return block.dropout2(x)


def zero_residual_projections(attention, feed_forward):
    """Start each residual branch at zero, retaining the native parameter layout."""
    for layer in (attention, feed_forward):
        nn.init.zeros_(layer.weight)
        if layer.bias is not None:
            nn.init.zeros_(layer.bias)

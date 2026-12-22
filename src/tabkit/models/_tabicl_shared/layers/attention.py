# Copyright (c) 2025, Soda team @ Inria. BSD-3-Clause. See models/tabicl_v2/LICENSE-TabICL.txt.
from __future__ import annotations

import torch
from torch.nn import functional as F


def linear_over_tokens(x, weight, bias):
    """Fold strided tokens into one matrix and round the product before adding bias."""
    projected = F.linear(x.reshape(-1, x.size(-1)), weight)
    if bias is not None:
        projected.add_(bias.to(projected.dtype))
    return projected.view(*x.shape[:-1], weight.size(0))


def _fold_kv(key, weight, sdm_numerics):
    return (
        not sdm_numerics and key.is_cuda and not key.is_contiguous()
        and not weight.requires_grad and not torch.is_grad_enabled() and not torch.is_autocast_enabled("cuda")
    )


def project_support(key, weight, bias, *, sdm_numerics):
    width = key.shape[-1]
    b = None if bias is None else bias[width:]
    folded = _fold_kv(key, weight, sdm_numerics)
    linear = linear_over_tokens if folded else F.linear
    kv = linear(key, weight[width:], b)
    if sdm_numerics:
        return kv.chunk(2, dim=-1)
    return kv.unflatten(-1, (2, width)).movedim(-2, 0).contiguous().unbind()


def project_qkv(query, key, value, in_proj_weight, in_proj_bias, *, sdm_numerics):
    """Preserve the release's rounding order for SDM and strided CUDA inputs."""
    embed_dim = query.size(-1)
    fold_kv = _fold_kv(key, in_proj_weight, sdm_numerics)
    project_query = (
        linear_over_tokens if fold_kv and not query.is_contiguous() else F.linear
    )
    if sdm_numerics and query is key is value:
        q, k, v = F.linear(query, in_proj_weight, in_proj_bias).chunk(3, dim=-1)
    elif key is value and query is not key and (sdm_numerics or fold_kv):
        query_bias = None if in_proj_bias is None else in_proj_bias[:embed_dim]
        q = project_query(query, in_proj_weight[:embed_dim], query_bias)
        k, v = project_support(key, in_proj_weight, in_proj_bias, sdm_numerics=sdm_numerics)
    elif fold_kv and key is not value and not value.is_contiguous():
        wq, wk, wv = in_proj_weight.chunk(3)
        bq, bk, bv = (
            in_proj_bias.chunk(3) if in_proj_bias is not None else (None,) * 3
        )
        q = project_query(query, wq, bq)
        k = linear_over_tokens(key, wk, bk)
        v = linear_over_tokens(value, wv, bv)
    else:
        q, k, v = F._in_projection_packed(
            query, key, value, in_proj_weight, in_proj_bias
        )
    return q, k, v

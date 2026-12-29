# Copyright (c) 2026 Neuralk-AI
# SPDX-License-Identifier: Apache-2.0
# Adapted for TabKit from neuralk-oss 0.3.0.

"""The ICL stage: every row attends to the labelled context rows, then the head."""

from __future__ import annotations

from typing import TypedDict

import torch
from torch import Tensor, nn

from ..._projection import project_once
from ...modeling_outputs import record_query_layer, record_support_layer
from ...nn.kv_cache import KVCacheEntry, QuantizedProjection, prepare_context_kv
from ...nn.readout import MLPReadout
from .architecture import BlockConfig, SeldonArchitecture
from .attention import BlockStack, MultiheadAttentionBlock, make_norm

Projection = Tensor | QuantizedProjection


class LayerContext(TypedDict, total=False):
    """Either rows or projected K/V, plus an optional support-calibrated Q scale."""

    rows: Tensor
    kv: tuple[Projection, Projection]
    query_scale: Tensor


class ICLearning(nn.Module):
    """Labels on the context rows, attention blocks with the log query scaling, norm and head.

    With ``num_icl_key_value_heads_for_query`` set, the query rows attend to
    the context rows with the reduced key/value heads.
    """

    def __init__(self, config: SeldonArchitecture, block: BlockConfig) -> None:
        super().__init__()
        self.max_classes = config.max_classes
        self.num_quantiles = config.num_quantiles
        self.kv_heads = config.num_icl_key_value_heads_for_query
        self.fp32_head = config.fp32_head
        d_model = block.d_model
        self.y_encoder = (
            nn.Embedding(self.max_classes, d_model)
            if self.max_classes > 0
            else nn.Linear(1, d_model, bias=False)
        )
        self.tf_icl = BlockStack(
            [
                MultiheadAttentionBlock(block, scaling="log")
                for _ in range(config.icl.num_blocks)
            ]
        )
        self.ln = make_norm(d_model, block.use_rmsnorm, block.bias_free_ln)
        self.decoder = MLPReadout(d_model, self.max_classes or self.num_quantiles)

    def _encode_targets(self, y: Tensor) -> Tensor:
        if self.max_classes > 0:
            return self.y_encoder(y.long())
        return self.y_encoder(y.float().unsqueeze(-1))

    def encode_context(
        self, R: Tensor, y: Tensor, *, project_kv=False
    ) -> list[LayerContext]:
        """Save layer inputs or the projected keys and values read by queries."""
        context = R + self._encode_targets(y).to(R.dtype)
        states = []
        for block in self.tf_icl.blocks:
            # Project once. Only the retained KV heads are needed during GQA replay.
            full, retained = prepare_context_kv(
                block.key_value(context),
                block.attn.kv_cache_format if project_kv else None,
                query_heads=self.kv_heads if project_kv else None,
                row_dim=-2,
                site=block.attn.site,
            )
            if project_kv and block.attn.kv_cache_format == "native":
                retained = tuple(t.contiguous() for t in retained)
            state: LayerContext = {"kv": retained} if project_kv else {"rows": context}
            scale = KVCacheEntry()
            context = block.attend(
                context, full, scale_cache=scale, calibration_rows=context.size(1)
            )
            record_support_layer(len(states), context)
            if scale.query_scale is not None:
                state["query_scale"] = scale.query_scale
            states.append(state)
            del full, retained
        return states

    def _query_rows(
        self, R: Tensor, context: list[LayerContext], chunk_size: int | None = None
    ) -> Tensor:
        """Outputs ``(B, T, out_dim)`` of the query rows ``R``, each block's queries attending to its context state.

        Each block's keys and values are computed once, then the query rows
        attend to them ``chunk_size`` rows at a time (all at once by default).
        """
        if R.shape[1] == 0:
            return R
        step = chunk_size or R.shape[1]
        for block, state in zip(self.tf_icl.blocks, context, strict=True):
            key_value = (
                state["kv"]
                if "kv" in state
                else project_once(block, state["rows"], lambda rows: block.key_value(rows, self.kv_heads))
            )
            scale = KVCacheEntry(query_scale=state.get("query_scale"))
            R = torch.cat(
                [
                    block.attend(R[:, t : t + step], key_value, scale_cache=scale)
                    for t in range(0, R.shape[1], step)
                ],
                dim=1,
            )
            del key_value
            record_query_layer(block, R)
        return R

    def forward(
        self, R: Tensor, context: list[LayerContext], chunk_size: int | None = None
    ) -> Tensor:
        hidden = self.represent(R, context, chunk_size)
        if self.fp32_head:
            with torch.autocast(hidden.device.type, enabled=False):
                return self.decoder(hidden)
        return self.decoder(hidden)

    def represent(
        self, R: Tensor, context: list[LayerContext], chunk_size: int | None = None
    ) -> Tensor:
        x = self._query_rows(R, context, chunk_size)
        if self.fp32_head:
            with torch.autocast(x.device.type, enabled=False):
                return self.ln(x.float())
        return self.ln(x)

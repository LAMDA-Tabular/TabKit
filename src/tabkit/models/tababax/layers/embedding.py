# This file is based on TabICL v2 and has been modified by TabAbax.
# https://github.com/soda-inria/tabicl
#
# Original copyright:
# Copyright (c) 2025, Soda team @ Inria
#
# TabAbax modifications:
# Copyright (c) 2026 TabAbax
#
# The original TabICL-derived portions remain under BSD-3-Clause.
# See NOTICE and LICENSES/BSD-3-Clause.txt.

from __future__ import annotations

import math
from collections.abc import Callable

import torch
from torch import Tensor, nn

from ....nn.embeddings import ScaledBiasLinear
from ....nn.set_transformer import CachedSetTransformer
from ..._tabicl_shared.layers.embedding import ColEmbedding as TabICLColEmbedding
from ....stage_batching import EncoderStages, StageRunner
from .layers import MultiheadAttentionBlock


class FourierFeatureEmbedding(nn.Module):
    """Causilo-style learnable Fourier embedding for one feature group."""

    def __init__(
        self,
        group_size: int,
        embed_dim: int,
        num_frequencies: int = 16,
        skip_value: float = -100.0,
    ) -> None:
        super().__init__()

        self.group_size = group_size
        self.skip_value = skip_value

        # Shape: [3, 16] for TabICLv2 feature grouping.
        self.frequencies = nn.Parameter(torch.empty(group_size, num_frequencies))

        # Each scalar becomes [sin, cos] × 16 = 32 dimensions.
        self.projection = ScaledBiasLinear(
            2 * num_frequencies, embed_dim, bias_scale=math.sqrt(group_size)
        )

        nn.init.normal_(self.frequencies)

    def forward(self, src: Tensor) -> Tensor:
        """
        Parameters
        ----------
        src:
            Shape (..., group_size), normally (..., 3).

        Returns
        -------
        Tensor:
            Shape (..., embed_dim), normally (..., 128).
        """

        # TabAbax uses -100 to mark the reserved CLS positions.
        skip_mask = (src == self.skip_value).all(dim=-1)

        # Phase and trigonometric functions must remain FP32.
        #
        # This overrides the outer FP16/BF16 autocast only for this small part.
        # Gradients still propagate into self.frequencies.
        with torch.autocast(
            device_type=src.device.type,
            enabled=False,
        ):
            phase = 2.0 * math.pi * src.float().unsqueeze(-1) * self.frequencies.float()

            fourier = torch.cat(
                (phase.sin(), phase.cos()),
                dim=-1,
            )

        # Equivalent to:
        #
        #   self.projection(fourier).sum(dim=-2) / sqrt(group_size)
        #
        # but avoids materializing (..., group_size, embed_dim), which is
        # important for Stage 2/3 with long tables.
        magnitude = math.sqrt(self.group_size)
        fourier = fourier.sum(dim=-2) / magnitude

        out = self.projection(fourier.to(src.dtype))

        # Preserve SkippableLinear's original behavior.
        return out.masked_fill(
            skip_mask.unsqueeze(-1),
            self.skip_value,
        )


class ColInteraction(nn.Module):
    """Apply the second column pass to both class and feature tokens."""

    def __init__(
        self,
        embed_dim: int,
        num_blocks: int,
        nhead: int,
        dim_feedforward: int,
        num_inds: int,
        dropout: float = 0.0,
        activation: str | Callable = "gelu",
        norm_first: bool = True,
        bias_free_ln: bool = False,
        ssmax: bool | str = False,
        zero_init: bool = True,
        recompute: bool = False,
    ) -> None:
        super().__init__()

        self.embed_dim = embed_dim

        self.tf_col = CachedSetTransformer(
            MultiheadAttentionBlock,
            num_blocks=num_blocks,
            d_model=embed_dim,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            num_inds=num_inds,
            dropout=dropout,
            activation=activation,
            norm_first=norm_first,
            bias_free_ln=bias_free_ln,
            ssmax=ssmax,
            zero_init=zero_init,
            recompute=recompute,
        )

        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.out_ln = nn.LayerNorm(embed_dim, bias=not bias_free_ln)
        self.inference_mgr = StageRunner(
            enc_name="tf_col", out_dim=embed_dim, out_no_seq=False
        )

    def _compute_chunk(self, src, train_size, col_cache):
        encoded = self.tf_col(src, train_size=train_size, col_cache=col_cache)
        return self.out_ln(self.out_proj(encoded))

    def forward(self, embeddings, train_size, *, mgr_config=None, col_cache=None):
        if embeddings.ndim != 4 or embeddings.size(-1) != self.embed_dim:
            raise ValueError(
                f"Expected (batch, rows, columns, {self.embed_dim}) embeddings"
            )
        if train_size is not None and not 0 < train_size <= embeddings.size(1):
            raise ValueError("The support prefix must fit in the table")
        inputs = dict(
            src=embeddings.transpose(1, 2), train_size=train_size, col_cache=col_cache
        )
        if self.training and col_cache is None:
            out = self._compute_chunk(**inputs)
        else:
            if mgr_config is None:
                mgr_config = EncoderStages().COL_CONFIG
            self.inference_mgr.configure(**mgr_config)
            out = self.inference_mgr(self._compute_chunk, inputs=inputs)
        return out.transpose(1, 2)


class ColEmbedding(TabICLColEmbedding):
    """First column pass with Fourier features and the TabAbax execution policy."""

    projection_cls = FourierFeatureEmbedding
    attention_block = MultiheadAttentionBlock
    norm_cls = nn.LayerNorm
    manager_cls = StageRunner

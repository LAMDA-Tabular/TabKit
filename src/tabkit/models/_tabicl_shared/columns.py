# Copyright (c) 2025, Soda team @ Inria. BSD-3-Clause. See ../tabicl_v2/LICENSE-TabICL.txt.
# Adapted from TabICL, Lattice and TabAbax (c) 2026 TabAbax. See the family notices.
"""Cell projection, support labels and column batching for TabICL-style encoders."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ...fit_offload import offloading_fit, record_fit_buffer
from ...nn.embeddings import (
    OneHotAndLinear,
    SkippableLinear,
    group_features,
    mixed_radix_digits,
)
from ...nn.kv_cache import KVCache


class ColumnStage(nn.Module):
    """Project tables to (batch, rows, columns, width) with optional column attention.

    Families supply a projection and an execution manager. Interleaved networks
    run column attention later and only need the projected cells here.
    """

    sdm_numerics = False
    norm_cls = nn.LayerNorm
    manager_cls: type
    config_cls: type

    def __init__(
        self,
        embed_dim: int,
        *,
        cell_projection: nn.Module,
        column_encoder: nn.Module | None = None,
        norm_first: bool,
        bias_free_ln: bool,
        affine: bool,
        feature_group: str | bool,
        feature_group_size: int,
        target_aware: bool,
        max_classes: int,
        reserve_cls_tokens: int,
        mixed_radix_ensemble: bool = True,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.reserve_cls_tokens = reserve_cls_tokens
        self.feature_group = feature_group
        self.feature_group_size = feature_group_size
        self.target_aware = target_aware
        self.max_classes = max_classes
        self.affine = affine
        self.mixed_radix_ensemble = mixed_radix_ensemble
        self.in_linear = cell_projection
        self.tf_col = column_encoder
        if target_aware:
            self.y_encoder = (
                OneHotAndLinear(max_classes, embed_dim)
                if max_classes > 0
                else nn.Linear(1, embed_dim)
            )
        if affine:
            self.out_w = SkippableLinear(embed_dim, embed_dim)
            self.ln_w = (
                self.norm_cls(embed_dim, bias=not bias_free_ln)
                if norm_first
                else nn.Identity()
            )
            self.out_b = SkippableLinear(embed_dim, embed_dim)
            self.ln_b = (
                self.norm_cls(embed_dim, bias=not bias_free_ln)
                if norm_first
                else nn.Identity()
            )
        self.inference_mgr = self.manager_cls(enc_name="tf_col", out_dim=embed_dim)

    def map_feature_shuffle(
        self, reference_pattern: list[int], other_pattern: list[int]
    ) -> list[int]:
        """Map feature shuffle pattern from the reference table to another table."""

        # The uncached v1 release gathers by the inverse permutation.
        if not self.sdm_numerics:
            reference_pattern, other_pattern = other_pattern, reference_pattern
        positions = {feature: idx for idx, feature in enumerate(reference_pattern)}
        return [positions[feature] for feature in other_pattern]

    def feature_grouping(self, X: Tensor) -> Tensor:
        return group_features(X, self.feature_group, self.feature_group_size)

    def project_features(self, features: Tensor) -> Tensor:
        return self.in_linear(features)

    def _columns(self, x: Tensor, padding_value: float = -100.0) -> Tensor:
        groups = self.feature_grouping(x) if self.feature_group else x.unsqueeze(-1)
        if self.reserve_cls_tokens:
            groups = F.pad(
                groups, (0, 0, self.reserve_cls_tokens, 0), value=padding_value
            )
        return groups.transpose(1, 2)

    def _column_inputs(self, x, y, cache):
        return {"features": self._columns(x)}

    def _condition(self, src, labels, train_size, cache):
        if labels is not None:
            target = labels.float() if self.max_classes > 0 else labels.unsqueeze(-1)
            support = src[..., : labels.size(-1), :]
            support.add_(self.y_encoder(target))
        if self.tf_col is None:
            return src
        return self.tf_col(src, train_size=train_size, col_cache=cache)

    def _project(
        self, features, y_train, train_size, num_classes, col_cache=None, **metadata
    ):
        src = self.project_features(features, **metadata)
        if num_classes and num_classes > self.max_classes:
            digits = mixed_radix_digits(y_train, num_classes, self.max_classes)
            total = torch.zeros_like(src)
            for digit, _ in digits:
                # Label conditioning writes the support prefix. Each digit's backward
                # pass needs its own copy of the conditioned cells.
                total = total + self._condition(src.clone(), digit, train_size, None)
            src = total / len(digits)
        else:
            src = self._condition(src, y_train, train_size, col_cache)
        if not self.affine:
            return src
        return features * self.ln_w(self.out_w(src)) + self.ln_b(self.out_b(src))

    def _variable_columns(self, inputs, counts):
        if self.feature_group:
            raise ValueError("Variable column counts require ungrouped features")
        features = inputs["features"]
        width = features.size(1)
        valid = (
            torch.arange(width, device=features.device)
            < counts[:, None] + self.reserve_cls_tokens
        )
        cells = self._project(
            **{k: v[valid] if isinstance(v, Tensor) else v for k, v in inputs.items()}
        )
        out = cells.new_zeros(*valid.shape, *cells.shape[1:])
        out[valid] = cells
        return out

    def _shuffled(self, inputs, shuffles):
        # The members differ only by column order. Project the first table once.
        first = {k: v[0] if isinstance(v, Tensor) else v for k, v in inputs.items()}
        cells = self.inference_mgr(
            self._project, inputs=first
        )
        out = cells.unsqueeze(0).repeat(len(shuffles), 1, 1, 1)
        prefix = self.reserve_cls_tokens
        for i, pattern in enumerate(shuffles[1:], 1):
            indices = self.map_feature_shuffle(shuffles[0], pattern)
            out[i] = cells[list(range(prefix)) + [j + prefix for j in indices]]
        return out

    def forward(
        self,
        X: Tensor,
        y_train: Tensor | None,
        d: Tensor | None = None,
        embed_with_test: bool = False,
        feature_shuffles: list[list[int]] | None = None,
        mgr_config=None,
        *,
        col_cache: KVCache | None = None,
        fixed_class_width: bool = False,
        **metadata,
    ) -> Tensor:
        """Use the same feature and target projection for joint, prefill and query passes."""
        if y_train is None and col_cache is None:
            raise ValueError(
                "Column attention requires support labels or a populated cache"
            )
        inputs = self._column_inputs(X, y_train, col_cache, **metadata)
        train_size = None if y_train is None else y_train.size(1)
        labels, classes = None, 0
        if self.target_aware and y_train is not None:
            labels = y_train.unsqueeze(1).expand(-1, inputs["features"].size(1), -1)
            if self.max_classes > 0 and not fixed_class_width:
                classes = int(y_train.max().item()) + 1
                if classes > self.max_classes and (
                    col_cache is not None or not self.mixed_radix_ensemble
                ):
                    raise ValueError(
                        "Mixed-radix labels require uncached column attention with ensembling"
                    )
        if col_cache is not None and self.tf_col is not None:
            inputs["col_cache"] = col_cache
        if embed_with_test and col_cache is None:
            train_size = None
        inputs.update(y_train=labels, train_size=train_size, num_classes=classes)

        if self.training and col_cache is None:
            out = (
                self._project(**inputs)
                if d is None
                else self._variable_columns(inputs, d)
            )
        else:
            if mgr_config is None:
                mgr_config = self.config_cls().COL_CONFIG
            self.inference_mgr.configure(**mgr_config)
            if (
                not self.feature_group
                and feature_shuffles is not None
                and col_cache is None
            ):
                out = self._shuffled(inputs, feature_shuffles)
            else:
                out = self.inference_mgr(self._project, inputs=inputs)
        if offloading_fit():
            record_fit_buffer(out)
        return out.transpose(1, 2)

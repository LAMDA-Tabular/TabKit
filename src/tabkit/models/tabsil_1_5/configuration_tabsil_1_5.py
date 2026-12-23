# Copyright 2026 Aiden-Jeon. Apache-2.0, see NOTICE for third-party attribution.
# Adapted for TabKit inference and native context management.
"""TabSil 1.5 network dimensions and inference settings."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ...configuration import MemberSamplingMixin, MemberwiseConfig
from ...nn.attention import FP8ICLConfigMixin
from ...preprocessing.context import DEFAULT_MEMBER_ROWS, validate_context_limit

DEFAULT_MEMBER_KINDS = ("standard", "power", "robust", "quantile")
N_QUANTILES = 999
MAX_CLASSES = 160


@dataclass(frozen=True)
class NetworkConfig:
    emsize: int = 256
    features_per_group: int = 3
    n_inducing: int = 256
    column_blocks: int = 6
    column_heads: int = 4
    n_cls: int = 4
    row_blocks: int = 6
    row_heads: int = 4
    rope_base: float = 100000.0
    nlayers: int = 24
    nhead: int = 16
    ff_factor: int = 2
    decoder_heads: int = 6
    decoder_head_dim: int = 64
    gate_hidden: int = 64
    n_out: int = 10
    max_features: int = 100

    def __post_init__(self) -> None:
        for name in (
            "nhead",
            "row_heads",
            "column_heads",
            "nlayers",
            "emsize",
            "n_cls",
            "n_out",
            "n_inducing",
            "features_per_group",
        ):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        if self.column_blocks != self.row_blocks or self.row_blocks < 1:
            raise ValueError(
                f"the interleaved column/row stages need as many column blocks as row blocks (at least one): column_blocks {self.column_blocks}, row_blocks {self.row_blocks}"
            )
        for name, heads, dim in (
            ("column_heads", self.column_heads, self.emsize),
            ("row_heads", self.row_heads, self.emsize),
            ("nhead", self.nhead, self.icl_dim),
        ):
            if dim % heads:
                raise ValueError(f"{name} {heads} does not divide the width {dim}")
        if self.emsize // self.row_heads % 2:
            raise ValueError("RoPE needs an even row-stage head dim")

    @property
    def icl_dim(self) -> int:
        return self.n_cls * self.emsize

    @classmethod
    def tiny(cls, **changes: Any) -> NetworkConfig:
        values = {
            "emsize": 16,
            "n_inducing": 4,
            "column_blocks": 1,
            "column_heads": 2,
            "n_cls": 2,
            "row_blocks": 1,
            "row_heads": 2,
            "nlayers": 2,
            "nhead": 2,
            "decoder_heads": 2,
            "decoder_head_dim": 8,
            "gate_hidden": 8,
            "n_out": 3,
        }
        return cls(**values | changes)


@dataclass(frozen=True, kw_only=True)
class TabSil15Config(FP8ICLConfigMixin, MemberSamplingMixin, MemberwiseConfig):
    sampling_strategies = (*MemberSamplingMixin.sampling_strategies, "shared")
    member_fields = {
        "context_sampling": "config.context_sampling",
        "transforms": "config.member_kinds",
    }
    model_type = "tabsil_1_5"
    member_kinds: tuple[str, ...] = DEFAULT_MEMBER_KINDS
    postprocessing_defaults = {"average_logits": False, "temperature": 1.0}

    network: dict = field(default_factory=dict)
    seed: int = 0
    rmsnorm_backend: str = "torch"
    layernorm_backend: str = "torch"
    rotary_backend: str = "torch"
    num_estimators: int = 8
    estimator_batch_size: int = 1
    cache_traversal: str = "member_first"
    max_context: int | None = DEFAULT_MEMBER_ROWS
    max_features_per_member: int = 768

    def processing_defaults(self, context):
        if self.preprocessing is not None:
            return {}
        return {
            "transform_option": "member_kinds",
            "features": {
                "transforms": self.member_kinds,
                "max_features": self.max_features_per_member,
            },
            "member_target": "class_permutation"
            if self.task == "classification"
            else "alternating_power",
        }

    def __post_init__(self):
        super().__post_init__()
        validate_context_limit(self.max_context)
        if (
            not isinstance(self.member_kinds, (tuple, list))
            or not self.member_kinds
            or any(kind not in DEFAULT_MEMBER_KINDS for kind in self.member_kinds)
        ):
            raise ValueError(
                f"member_kinds must select transforms from {DEFAULT_MEMBER_KINDS}"
            )
        object.__setattr__(self, "member_kinds", tuple(self.member_kinds))
        if self.estimator_batch_size < 1 or self.max_features_per_member < 1:
            raise ValueError("Member batch size and feature limit must be positive")

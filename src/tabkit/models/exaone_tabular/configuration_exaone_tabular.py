"""Cross-axis Summary Transformer dimensions and its released inference recipe."""

from dataclasses import dataclass

from ...configuration import QueryRowLimitMixin, NativeViewConfig

NUMERIC_RULES = ("identity", "asinh", "power", "rank_gaussian")


@dataclass(frozen=True, kw_only=True)
class EXAONETabularConfig(QueryRowLimitMixin, NativeViewConfig):
    architecture_fields = (
        "width", "head_count", "block_count", "feedforward_widths", "columns_per_group",
        "item_summary_count", "feature_summary_count", "feature_attention_repeats",
        "class_capacity", "quantile_count", "decoder_hidden_width",
    )
    model_type = "exaone_tabular"
    transform_names = NUMERIC_RULES
    attention_groups = {"icl": ("icl.rows",)}
    width: int = 192
    head_count: int = 6
    block_count: int = 12
    feedforward_widths: int | tuple[int, ...] = 768
    columns_per_group: int = 1
    item_summary_count: int = 3
    feature_summary_count: int = 32
    feature_attention_repeats: int = 2
    class_capacity: int = 10
    quantile_count: int = 999
    decoder_hidden_width: int = 384
    member_batch_size: int = 1
    num_estimators: int = 8

    row_limit = 100_000

    def processing_defaults(self, context):
        if self.preprocessing is not None or context.get("recipe") == "common":
            return {}
        return {
            "transform_option": "member_transforms",
            "features": {
                "transforms": self.member_transforms or NUMERIC_RULES,
                "input_encoding": "category_codes",
                "max_features": self.feature_limit,
                "max_rows": self.row_limit,
                "max_support_cells": context.get("max_support_cells"),
            }
        }

    @property
    def feature_limit(self):
        return 100 if self.task == "classification" else 1024

    def __post_init__(self):
        super().__post_init__()
        widths = self.feedforward_widths
        widths = (
            (widths,) * self.block_count if isinstance(widths, int) else tuple(widths)
        )
        if (
            len(widths) != self.block_count
            or self.block_count < 1
            or self.head_count < 1
            or self.width % self.head_count
            or min(
                self.width,
                *widths,
                self.columns_per_group,
                self.item_summary_count,
                self.feature_summary_count,
                self.feature_attention_repeats,
                self.member_batch_size,
                self.decoder_hidden_width,
            )
            < 1
            or min(self.class_capacity, self.quantile_count) < 2
        ):
            raise ValueError("Invalid EXAONE-Tabular dimensions")
        object.__setattr__(self, "feedforward_widths", widths)

    @property
    def head_width(self):
        return self.width // self.head_count

    @property
    def max_classes(self):
        return self.class_capacity


@dataclass(frozen=True)
class AttentionScorer:
    aggregation: str
    layer_reduce: str


@dataclass(frozen=True)
class FeatureSelectionConfig:
    target_feature_count: int = 100
    pre_pass_row_limit: int = 512
    scorers: tuple = (
        AttentionScorer("y_attn", "last"),
        AttentionScorer("sumi_to_feat", "mean"),
    )
    seed: int = 42


FEATURE_SELECTION = FeatureSelectionConfig()


@dataclass(frozen=True)
class RegressionConfig:
    quantile_count: int = 999
    decoder_hidden_width: int = 384
    point_estimate: str = "trimmed"
    n_svd: int = 16
    svd_gate: bool = False
    svd_split: bool = True
    member_weighting: str = "nnls"
    nnls_shrinkage: float = 0.75
    nnls_validation_fraction: float = 0.2
    nnls_min_validation_rows: int = 2000


@dataclass(frozen=True)
class RuntimeConfig:
    ensemble_count: int
    compute_dtype: str
    seed: int
    feature_limit: int
    support_row_limit: int
    query_batch_limit: int = 1024
    support_cache_offload: bool = True


@dataclass(frozen=True)
class InferenceManifest:
    model: EXAONETabularConfig
    runtime: RuntimeConfig
    regression: RegressionConfig | None

    @property
    def output_width(self):
        return (
            self.model.class_capacity
            if self.regression is None
            else self.regression.quantile_count
        )

    @property
    def decoder_hidden_width(self):
        return (
            self.model.feedforward_widths[-1]
            if self.regression is None
            else self.regression.decoder_hidden_width
        )

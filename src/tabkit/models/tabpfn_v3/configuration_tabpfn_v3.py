# Adapted from Prior Labs TabPFN e1a3550. See LICENSE and NOTICE.
# Copyright (c) Prior Labs GmbH 2026.
"""Architecture and inference configuration for task-specific TabPFN-3 weights."""

from dataclasses import dataclass, field, fields

from ...nn.attention import FP8ICLConfigMixin
from .._tabpfn_shared.cache import TABPFN_KV_CACHE_DTYPES
from .._tabpfn_shared.configuration import TabPFNProcessingConfig


@dataclass
class TabPFNV3Config:
    """Configuration for the TabPFN-3 architecture."""

    max_num_classes: int = 160
    num_buckets: int = 5000
    name: str = "TabPFN-v3"

    # ---- Distribution embedder (per-column induced self-attention) ----
    embed_dim: int = 128
    """Base embedding dimension used throughout the model."""

    dist_embed_num_blocks: int = 3
    """Number of induced-self-attention blocks in the distribution embedder."""

    dist_embed_num_heads: int = 8
    """Number of attention heads in the distribution embedder."""

    dist_embed_num_inducing_points: int = 128
    """Number of inducing points in the distribution embedder."""

    feature_group_size: int = 3
    """Number of features per circular-shift group in the distribution embedder."""

    # ---- Feature aggregation (cross-feature interaction via CLS tokens) ----
    feat_agg_num_blocks: int = 3
    """Number of transformer blocks in the feature aggregation stage."""

    feat_agg_num_heads: int = 8
    """Number of attention heads in the feature aggregation stage."""

    feat_agg_num_cls_tokens: int = 4
    """Number of CLS tokens used to aggregate per-row feature information."""

    feat_agg_rope_base: float = 100_000
    """RoPE base in the feature aggregation transformer."""

    use_rope: bool = True
    """If True, use RoPE in the attention layers."""

    # ---- ICL transformer ----
    nlayers: int = 24
    """Number of transformer blocks in the ICL stage."""

    icl_num_heads: int = 8
    """Number of attention heads in the ICL stage."""

    icl_num_kv_heads: int | None = None
    """GQA: number of KV heads in the ICL stage. None = standard MHA.
    Must divide icl_num_heads."""

    icl_num_kv_heads_test: int | None = None
    """Number of KV heads used by test rows in the ICL stage.
    None = same as train rows (i.e. icl_num_kv_heads / standard MHA).
    Any value that divides icl_num_heads is valid (1 = MQA, other = GQA)."""

    # ---- Output decoder (many-class for multiclass, MLP for regression) ----
    decoder_head_dim: int = 64
    """Head dimension for the many-class decoder attention."""

    decoder_num_heads: int = 6
    """Number of attention heads for the many-class decoder."""

    decoder_use_softmax_scaling: bool = False
    """If True, apply softmax scaling in the many-class decoder."""

    # ---- Shared ----
    ff_factor: int = 2
    """Feed-forward expansion factor used throughout the model."""

    dropout: float = 0.0
    """Dropout probability (currently unused, kept for config compatibility)."""

    softmax_scaling_mlp_hidden_dim: int = 64
    """Number of hidden units in the MLPs for the SoftmaxScalingMLP layer."""

    # ---- Norm ----
    layernorm_elementwise_affine: bool = True
    """Whether the normalization layers use learnable affine parameters."""

    use_nan_indicators: bool = True
    """If True, concatenate NaN/Inf indicator features to the cell values before
    embedding, matching the TabPFN v2.5 preprocessing. Doubles the input size
    of the cell embedder."""

    # ---- Memory-efficient inference ----
    inference_chunk_cells: int = 2048 * 768
    """Maximum cells per Stage 0-2 inference chunk, summed over the batch.

    CUDA inference can lower this ceiling to fit the operation budget. Rows
    per chunk depend on the batch size and input column count.
    """

    max_batched_estimator_rows: int = 32_768
    """Rows one forward pass may carry summed over batched estimators.

    Bounds the ICL activations of a batch; longer contexts run one estimator at a
    time.
    """

    max_batched_estimator_cells: int = 768_000_000
    """Cells (rows times prepared columns) one forward pass may carry summed over
    batched estimators.

    Bounds the stage 0-2 activations; the default is the widest and tallest table
    a single estimator supports.
    """

    inference_col_chunk_size: int = 4
    """Max output groups per chunk for inducing hidden state computation."""

    def __post_init__(self) -> None:
        """Validate config constraints."""
        if self.icl_num_kv_heads is not None and (
            self.icl_num_heads % self.icl_num_kv_heads != 0
        ):
            raise ValueError(
                f"icl_num_heads ({self.icl_num_heads}) must be divisible by "
                f"icl_num_kv_heads ({self.icl_num_kv_heads})"
            )
        if self.icl_num_kv_heads_test is not None:
            if self.icl_num_heads % self.icl_num_kv_heads_test != 0:
                raise ValueError(
                    f"icl_num_heads ({self.icl_num_heads}) must be divisible by "
                    f"icl_num_kv_heads_test ({self.icl_num_kv_heads_test})"
                )
            effective_kv = (
                self.icl_num_kv_heads
                if self.icl_num_kv_heads is not None
                else self.icl_num_heads
            )
            if self.icl_num_kv_heads_test > effective_kv:
                raise ValueError(
                    f"icl_num_kv_heads_test ({self.icl_num_kv_heads_test}) must be "
                    f"<= the number of train KV heads ({effective_kv})"
                )

    @property
    def is_classification(self) -> bool:
        """Whether this config describes a classifier."""
        return self.max_num_classes >= 2


@dataclass(frozen=True, kw_only=True)
class TabPFN3Config(FP8ICLConfigMixin, TabPFNProcessingConfig):
    transform_names = TabPFNProcessingConfig.transform_names + (
        "quantile_uni", "squashing_scaler_default",
    )
    kv_cache_dtypes = TABPFN_KV_CACHE_DTYPES
    model_type = "tabpfn_v3"
    architecture: dict = field(default_factory=dict)
    inference_config: dict = field(default_factory=dict)
    estimator_batch_size: int = 1

    def table_recipe(self):
        from .inference import release_recipe

        return self.inference_config or release_recipe({}, self.task)

    def __post_init__(self):
        super().__post_init__()
        if self.estimator_batch_size < 1:
            raise ValueError("TabPFN-3 requires a positive estimator batch size")

    def network_config(self):
        keys = {f.name for f in fields(TabPFNV3Config)}
        options = {k: v for k, v in self.architecture.items() if k in keys}
        options.setdefault("max_num_classes", 0 if self.task == "regression" else 160)
        config = TabPFNV3Config(**options)
        if config.is_classification != (self.task != "regression"):
            raise ValueError(
                "The TabPFN-3 checkpoint task does not match the requested task"
            )
        return config

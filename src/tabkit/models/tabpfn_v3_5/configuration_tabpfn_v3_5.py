# Adapted from Prior Labs TabPFN e1a3550 for TabKit. See LICENSE and NOTICE.
# Copyright (c) Prior Labs GmbH 2026.
"""TabPFN-3.5 standard and Fast share one multitask architecture."""

from dataclasses import dataclass, field, fields

from ...nn.attention import FP8ICLConfigMixin
from .._tabpfn_shared.cache import TABPFN_KV_CACHE_DTYPES
from .._tabpfn_shared.configuration import TabPFNProcessingConfig


@dataclass
class TabPFNV3p5Config:
    """Configuration for the released TabPFN v3.5 network.

    The defaults are the v3.5 pre-release checkpoint's config, so the only keys a
    caller has to supply are the head sizes `max_num_classes` and `num_buckets`,
    which the checkpoint carries.
    """

    name: str = "TabPFN-v3.5"
    max_num_classes: int = 160
    num_buckets: int = 5000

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

    feat_agg_num_cls_tokens: int = 8
    """Number of CLS tokens used to aggregate per-row feature information."""

    feat_agg_rope_base: float = 100_000
    """RoPE base in the feature aggregation transformer."""

    # ---- ICL transformer ----
    nlayers: int = 24
    """Number of transformer blocks in the ICL stage."""

    icl_num_heads: int = 16
    """Number of attention heads in the ICL stage."""

    icl_num_kv_heads: int | None = None
    """GQA: number of KV heads in the ICL stage. None = standard MHA.
    Must divide icl_num_heads."""

    icl_num_kv_heads_test: int | None = 1
    """Number of KV heads used by test rows in the ICL stage.
    None = same as train rows (i.e. icl_num_kv_heads / standard MHA).
    Any value that divides icl_num_heads is valid (1 = MQA, other = GQA)."""

    # ---- Output decoder (many-class for multiclass, MLP for regression) ----
    decoder_head_dim: int = 64
    """Head dimension for the many-class decoder attention."""

    decoder_num_heads: int = 6
    """Number of attention heads for the many-class decoder."""

    decoder_use_softmax_scaling: bool = True
    """If True, apply softmax scaling in the many-class decoder."""

    # ---- Shared ----
    ff_factor: int = 2
    """Feed-forward expansion factor used throughout the model."""

    softmax_scaling_mlp_hidden_dim: int = 64
    """Number of hidden units in the MLPs for the SoftmaxScalingMLP layer."""

    # ---- Fourier cell embedding ----
    fourier_encoding_num_frequencies: int = 32
    """Number of learnable Fourier frequencies per grouped cell value. Each value
    channel is expanded into twice this many sin/cos features."""

    cell_ecdf_num_frequencies: int = 4
    """Number of Fourier frequencies for the per-cell ECDF channel; each cell
    contributes twice this many metadata features."""

    cell_ecdf_num_buckets: int = 8192
    """Number of bucket edges the per-cell ECDF ranks against, per column.

    Caps the ECDF context at `num_buckets` values per column instead of one per
    train row, which is what keeps the inference cache from growing with the
    table. A column with at most this many distinct values is ranked exactly;
    above it, ranks between two edges are interpolated. Set it to at least the
    train-row count to rank every table exactly."""

    cell_embed_row_chunk_size: int | None = 2048
    """Row-chunk size for the Fourier cell embedder. When set, the embedder splits
    the row axis into chunks of this size, bounding the peak memory of the Fourier
    expansion's `(..., G, 2F)` features to one chunk. Matters most on tall tables,
    where the per-column inducing-hidden pass embeds all train rows at once. None
    disables chunking. Ignored under torch.compile, which plans its own
    recomputation."""

    # ---- Memory-efficient inference ----
    inference_chunk_cells: int = 2048 * 768
    """Cells per Stage 0-2 chunk during inference, summed over the batch.

    Rows per chunk are this divided by the batch size times the column count, so
    narrower inputs and smaller batches get more rows per chunk.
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
        for name in (
            "fourier_encoding_num_frequencies",
            "cell_ecdf_num_frequencies",
        ):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be >= 1, got {getattr(self, name)}")
        # A single bucket leaves no interval to interpolate over.
        if self.cell_ecdf_num_buckets < 2:
            raise ValueError(
                f"cell_ecdf_num_buckets must be >= 2, got {self.cell_ecdf_num_buckets}"
            )
        if (
            self.cell_embed_row_chunk_size is not None
            and self.cell_embed_row_chunk_size <= 0
        ):
            raise ValueError(
                "cell_embed_row_chunk_size must be > 0 or None, got "
                f"{self.cell_embed_row_chunk_size}"
            )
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


@dataclass(frozen=True, kw_only=True)
class TabPFN35Config(FP8ICLConfigMixin, TabPFNProcessingConfig):
    kv_cache_dtypes = TABPFN_KV_CACHE_DTYPES
    model_type = "tabpfn_v3_5"
    size: str = "standard"
    rmsnorm_backend: str = "torch"
    layernorm_backend: str = "torch"
    rotary_backend: str = "torch"
    architecture: dict = field(default_factory=dict)
    inference_config: dict = field(default_factory=dict)
    estimator_batch_size: int = 1

    def __post_init__(self):
        # Programmatically constructed heads use the released table recipe too.
        import json
        from importlib.resources import files

        defaults = json.loads(files(__package__).joinpath("inference_config.json").read_text())
        defaults["N_ESTIMATORS"] = 4 if self.size == "fast" else 8
        object.__setattr__(self, "inference_config", defaults | self.inference_config)
        super().__post_init__()
        if self.size not in ("standard", "fast") or self.estimator_batch_size < 1:
            raise ValueError(
                "Expected standard or fast and a positive estimator batch size"
            )

    def network_config(self):
        # Release files contain training-only and retired keys; upstream ignores them.
        options = {"nlayers": 8 if self.size == "fast" else 24, **self.architecture}
        return TabPFNV3p5Config(
            **{
                f.name: options[f.name]
                for f in fields(TabPFNV3p5Config)
                if f.name in options
            }
        )

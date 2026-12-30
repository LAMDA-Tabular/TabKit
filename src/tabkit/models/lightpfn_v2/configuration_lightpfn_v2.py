# Adapted from LightPFN 2.0.1 (Apache-2.0). See NOTICE.
"""Network and ensemble defaults for LightPFN-2."""

from dataclasses import dataclass

from ...configuration import CacheTraversalMixin, ReleasedNetworkConfig
from ...nn.attention import FP8ICLConfigMixin


MAX_FEATURES = 500

NETWORK_DEFAULTS = dict(
    col_dim=128,
    col_blocks=3,
    row_blocks=4,
    icl_blocks=12,
    n_thinking=32,
    row_mode="summary",
    row_refine=True,
    row_refine_rounds=4,
    icl_drop_blocks=1,
    cat_adapter=True,
    icl_mode="hybrid_ha",
    icl_n_latents=2048,
    icl_anchor_rotate=True,
    icl_hybrid_layers=(5,),
)


@dataclass(frozen=True, kw_only=True)
class LightPFNV2Config(CacheTraversalMixin, FP8ICLConfigMixin, ReleasedNetworkConfig):
    model_type = "lightpfn_v2"
    num_estimators: int = 8
    fused_backend: str = "torch"
    member_batch_size: int | None = None
    seed: int = 0

    def processing_defaults(self, context):
        if self.preprocessing is not None:
            return {}
        return {
            "features": {
                "max_features": context.get("max_features", MAX_FEATURES),
                "feature_shuffle": self.num_estimators > 1,
                "categorical": "auto",
                "max_context": context.get("max_context", "auto"),
            },
            "member_target": context.get("multiclass", "decomp")
            if self.task == "classification"
            else {"log_skew": context.get("log_skew", 1.0), "fallback": "sign_flip"},
        }


@dataclass
class LightPFNV2Architecture:
    """LightPFN-2 network dimensions and optional checkpoint components."""

    col_dim: int = 64
    col_blocks: int = 2
    col_heads: int = 4
    n_inducing: int = 64
    row_blocks: int = 3
    row_heads: int = 4
    n_cls: int = 4  # ICL width = n_cls * col_dim
    icl_blocks: int = 8
    icl_heads: int = 8
    icl_kv_heads_test: int = 1
    n_thinking: int = 16
    ff_factor: int = 2
    n_freq: int = 16
    n_ecdf_freq: int = 4
    group_offsets: tuple = (0, 1, 3)
    label_slots: int = 16
    decoder_heads: int = 4
    rope_base: float = 10000.0
    cell_embed: str = "fourier"
    ccmm: bool = False  # Mask token and rank-bin readout for masked cells.
    ccmm_mask_fraction: float = 0.15
    row_mode: str = "self_attention"
    row_refine: bool = False
    row_refine_rounds: int = 3
    icl_drop_blocks: int = 0
    icl_ff_reallocation: int = 0  # Hidden units removed from the last retained ICL MLP.
    cat_adapter: bool = False  # Separate cell embeddings and ordered target statistics.
    cat_smooth: float = 1.0  # Prior strength in rows.
    head: str = "classification"
    # Token t covers the circular feature indices t * token_stride + group_offsets.
    token_stride: int = 1
    # Checkpoints can mix global Hedgehog heads with attention over rotating anchor rows.
    icl_mode: str = "dense"
    icl_n_latents: int = 128
    icl_anchor_rotate: bool = False
    icl_hedgehog_dim: int = 128
    icl_hedgehog_heads: int = 2
    icl_hybrid_layers: tuple[int, ...] = ()  # Empty selects layers automatically.

    def __post_init__(self):
        self.icl_hybrid_layers = tuple(self.icl_hybrid_layers)
        if self.icl_mode not in ("dense", "anchor", "latent", "isab", "hedgehog", "hybrid_ha", "head_hybrid"):
            raise ValueError("icl_mode must be dense, anchor, latent, isab, hedgehog, hybrid_ha, or head_hybrid")
        if isinstance(self.icl_n_latents, bool) or not isinstance(self.icl_n_latents, int) or self.icl_n_latents < 2:
            raise ValueError("icl_n_latents must be an integer >= 2")
        if self.icl_mode == "hedgehog" and self.icl_n_latents % 2 != 0:
            raise ValueError("icl_n_latents must be even for icl_mode='hedgehog'")
        if (isinstance(self.icl_hedgehog_dim, bool) or not isinstance(self.icl_hedgehog_dim, int)
                or self.icl_hedgehog_dim < 2 or self.icl_hedgehog_dim % 2 != 0):
            raise ValueError("icl_hedgehog_dim must be an even integer >= 2")
        if self.icl_mode == "head_hybrid":
            if (isinstance(self.icl_hedgehog_heads, bool) or not isinstance(self.icl_hedgehog_heads, int)
                    or not 1 <= self.icl_hedgehog_heads < self.icl_heads):
                raise ValueError("icl_hedgehog_heads must be in 1..icl_heads-1 for icl_mode='head_hybrid'")
            n_sm = self.icl_heads - self.icl_hedgehog_heads
            if self.icl_kv_heads_test < n_sm and n_sm % self.icl_kv_heads_test != 0:
                raise ValueError("icl_kv_heads_test must divide (icl_heads - icl_hedgehog_heads) or be >= it for head_hybrid")
        if self.head not in ("classification", "quantiles"):
            raise ValueError("head must be classification or quantiles")
        check_stride(self.token_stride, self.group_offsets)
        if self.cell_embed not in ("fourier", "rbf"):
            raise ValueError("cell_embed must be fourier or rbf")
        if self.cat_adapter and self.cell_embed != "fourier":
            raise ValueError("cat_adapter needs the fourier cell embedding")
        if not self.cat_smooth > 0:
            raise ValueError("cat_smooth must be positive")
        if self.row_mode not in ("self_attention", "summary"):
            raise ValueError("row_mode must be self_attention or summary")
        if not 0 <= self.ccmm_mask_fraction <= 1:
            raise ValueError("ccmm_mask_fraction must be in [0, 1]")
        if self.row_refine_rounds < 1:
            raise ValueError("row_refine_rounds must be positive")
        if not 0 <= self.icl_drop_blocks < self.icl_blocks:
            raise ValueError("icl_drop_blocks must leave at least one ICL block")
        if not 0 <= self.icl_ff_reallocation < self.icl_dim * self.ff_factor:
            raise ValueError("icl_ff_reallocation must leave a nonempty ICL MLP")

    @property
    def icl_dim(self):
        return self.n_cls * self.col_dim


def check_stride(stride, offsets):
    """Every feature must be a group member of some token: the offsets cover all residues modulo stride."""
    if isinstance(stride, bool) or not isinstance(stride, int) or stride < 1:
        raise ValueError("token_stride must be a positive integer")
    if {o % stride for o in offsets} != set(range(stride)):
        raise ValueError(f"token_stride {stride} leaves features without a token with group_offsets {tuple(offsets)}")
    return stride

"""Dimensions of the two released FirePFN networks."""

from dataclasses import dataclass

from ...configuration import MemberwiseConfig
from ...nn.attention import ROW_ICL_ATTENTION_GROUPS


@dataclass(frozen=True, kw_only=True)
class FirePFNConfig(MemberwiseConfig):
    model_type = "firepfn"
    member_fields = {"transforms": "preprocessing.transforms"}
    attention_groups = ROW_ICL_ATTENTION_GROUPS
    architecture_fields = (
        "cell_channels", "num_embedding_layers", "num_inducing_points",
        "num_readout_tokens", "layer_pattern", "head_dim", "num_heads", "hidden_size",
    )
    exchange_readouts = False
    kv_cache_format = "native"
    rmsnorm_backend: str = "torch"
    gated_delta_backend: str = "torch"
    mamba3_backend: str = "torch"
    num_estimators: int = 2
    member_batch_size: int = 2
    max_features: int = 200
    cell_channels: int = 256
    num_embedding_layers: int = 6
    num_inducing_points: int = 256
    num_readout_tokens: int = 4
    num_heads: int = 4
    head_dim: int = 64
    hidden_size: int = 256
    layer_pattern: tuple[str, ...] | None = None

    @property
    def width(self):
        return self.num_readout_tokens * self.cell_channels

    def __post_init__(self):
        super().__post_init__()
        pattern = self.layer_pattern
        if pattern is None:
            pattern = (
                ("ssm",) * 6 if self.task == "regression"
                else ("ssm", "ssm", "attn", "ssm", "deltanet", "attn")
            )
        if not pattern or set(pattern) - {"ssm", "attn", "deltanet"}:
            raise ValueError("Expected a nonempty sequence of ssm, attn or deltanet blocks")
        object.__setattr__(self, "layer_pattern", tuple(pattern))
        for key in (*self.architecture_fields, "member_batch_size", "max_features"):
            if key != "layer_pattern" and (type(getattr(self, key)) is not int or getattr(self, key) < 1):
                raise ValueError(f"{key} must be a positive integer")
        if self.cell_channels % 8 or self.width % (2 * self.head_dim) or self.width % self.num_heads:
            raise ValueError("Incompatible FirePFN encoder, scan or cross-attention head dimensions")

"""Dimensions and execution options for EXAONE Tabular 1.5."""

from dataclasses import dataclass

from ...configuration import MemberSamplingMixin, MemberwiseConfig, NativeViewConfig


@dataclass(frozen=True, kw_only=True)
class EXAONETabular15Config(MemberSamplingMixin, MemberwiseConfig, NativeViewConfig):
    member_fields = {**NativeViewConfig.member_fields, "context_sampling": "config.context_sampling"}
    sampling_strategies = ("native", *MemberSamplingMixin.sampling_strategies)
    context_sampling: str = "native"
    transform_names = ("identity", "power", "robust")
    model_type = "exaone_tabular_1_5"
    architecture_fields = (
        "width", "heads", "depth", "context_heads", "context_depth",
        "row_tokens", "column_tokens", "summaries", "frequencies", "quantiles",
    )
    attention_groups = {
        "row_embedding": ("column.gather", "column.spread", "row.features"),
        "icl": ("icl.rows",),
    }
    width: int = 256
    heads: int = 8
    depth: int = 6
    context_heads: int = 16
    context_depth: int = 24
    row_tokens: int = 4
    column_tokens: int = 8
    summaries: int = 256
    frequencies: int = 32
    quantiles: int = 999
    max_features: int = 500
    max_context: int = 100_000
    num_estimators: int = 32
    estimator_batch_size: int = 1
    rmsnorm_backend: str = "torch"
    rotary_backend: str = "torch"
    fused_backend: str = "torch"

    @property
    def context_width(self):
        return self.width * self.row_tokens

    @property
    def ensemble_group_size(self):
        # Statistical groups share transforms and label draws, independent of execution batches.
        return self.num_estimators // 2 if self.num_estimators % 8 == 0 else self.num_estimators

    def group_views(self, offset=0):
        count = self.ensemble_group_size
        if cycle := self.member_view_indices:
            return tuple(cycle[(offset + i) % len(cycle)] for i in range(count))
        # The release assigns 25% power, 25% identity and 50% robust in each group.
        if count == 1:
            return (2,)
        return tuple((1, 0, 2, 2)[4 * i // count] for i in range(count))

    def processing_defaults(self, context):
        if self.preprocessing is not None:
            return {}
        return {
            "transform_option": "member_transforms",
            "features": {
                "transforms": self.member_transforms or tuple(self.transform_names[i] for i in self.group_views()),
                "max_rows": self.max_context, "max_features": self.max_features,
            },
        }

    def __post_init__(self):
        super().__post_init__()
        sizes = [getattr(self, key) for key in self.architecture_fields]
        if (min(*sizes, self.max_context, self.max_features, self.estimator_batch_size) < 1
                or self.width % (2 * self.heads) or self.context_width % self.context_heads):
            raise ValueError("Invalid EXAONE-Tabular-1.5 dimensions or batch limits")

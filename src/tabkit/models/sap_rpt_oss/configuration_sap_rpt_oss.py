"""Configuration of SAP-RPT-OSS's jointly pretrained task heads."""

from dataclasses import dataclass
from typing import ClassVar

from ...configuration import QueryRowLimitMixin, TabProcessingConfig


@dataclass(frozen=True, kw_only=True)
class SAPRPTOSSConfig(QueryRowLimitMixin, TabProcessingConfig):
    architecture_fields = (
        "size",
    )
    model_type: ClassVar[str] = "sap_rpt_oss"
    postprocessing_defaults = {"average_logits": False}
    size: str = "base"
    seed: int = 42
    label_seed: int = 42
    num_estimators: int = 8
    auto_bagging: bool = False
    max_context_size: int = 8192
    max_query_rows: int = 1000
    drop_constant_columns: bool = True
    text_encoder_path: str | None = None

    def processing_defaults(self, context):
        if self.preprocessing is not None:
            return {}
        return {
            "features": {
                "input_encoding": "tokenizer",
                "drop_constant_columns": self.drop_constant_columns,
                "auto_bagging": self.auto_bagging,
                "max_context_size": self.max_context_size,
            },
            "member_target": {"label_seed": self.label_seed},
        }

    def __post_init__(self):
        super().__post_init__()
        if self.attention_backend != "native":
            raise ValueError("SAP-RPT-OSS provides its own row and column attention")
        if self.size not in ("base", "tiny"):
            raise ValueError("Expected SAP-RPT-OSS base or an initialized tiny model")
        if self.max_context_size < 1 or min(self.seed, self.label_seed) < 0:
            raise ValueError("SAP-RPT-OSS requires a positive context size and nonnegative seeds")

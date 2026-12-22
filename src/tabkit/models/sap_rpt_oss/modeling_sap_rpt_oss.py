"""Local SAP-RPT-OSS target-column backbone and task heads."""

import torch

from ...modeling_utils import SupportSetPredictionMixin, TabModel
from .._table_views import with_table_views
from .configuration_sap_rpt_oss import SAPRPTOSSConfig
from .constants import QUANTILE_DIMENSION_DEFAULT


class SAPRPTOSSBackbone(TabModel):
    """Target-column embeddings for a tokenized support/query table."""

    config_class = SAPRPTOSSConfig
    supports_input_grad = True

    def __init__(self, config):
        super().__init__(config)
        from .constants import ModelSize
        from .layers.torch_model import RPT

        self.network = RPT(ModelSize[config.size])

    def forward(self, data):
        hidden = self.network.encode(data, self.config.task == "regression")
        return hidden[data["target"] <= -99]

    def _forward_tables(self, x, y_context, categorical_mask):
        """Encode anonymous numeric episodes without invoking the semantic tokenizer.

        RPT processes one table per call. The final column is the masked target.
        Text and date channels carry no information for already encoded numbers.
        """
        from .data.tokenizer import Tokenizer

        rows, columns = x.size(1), x.size(2) + 1
        support = y_context.size(1)
        if self.config.task == "classification":
            limit = QUANTILE_DIMENSION_DEFAULT - 2
            if ((y_context < 0) | (y_context >= limit)).any():
                raise ValueError(f"Expected SAP-RPT-OSS class IDs in [0, {limit})")
        elif (y_context <= -99).any():
            raise ValueError("Standardize regression targets before using the RPT mask sentinel")
        outputs = []
        for features, labels in zip(x, y_context, strict=True):
            numbers = torch.nan_to_num(features, nan=-100, posinf=-100, neginf=-100)
            data = {
                "number_normalized": torch.nn.functional.pad(numbers, (0, 1), value=-100),
                "target": torch.nn.functional.pad(labels, (0, rows - support), value=-100),
                "column_embeddings": x.new_zeros(columns, Tokenizer.embedding_dim),
                "text_embeddings": x.new_zeros(rows, columns, Tokenizer.embedding_dim),
                "date_year_month_day_weekday": x.new_zeros(rows, columns, 4, dtype=torch.long),
            }
            hidden = self.network.encode(data, self.config.task == "regression")[support:]
            if hasattr(self, "task"):
                hidden = self.network.forward_heads(hidden, self.task == "regression")
            outputs.append(hidden)
        return torch.stack(outputs)

    @classmethod
    def from_native_checkpoint(cls, path, **options):
        return cls.from_native_checkpoint_on_device(path, device="cpu", **options)

    @classmethod
    def from_native_checkpoint_on_device(cls, path, *, device, **options):
        if cls is not SAPRPTOSSBackbone:
            options.setdefault("task", cls.task)
        from .inference import network_state

        model = cls._from_network_state(cls.config_class(**options), network_state(path))
        device = torch.device(device)
        dtype = torch.float32
        if device.type == "cuda":
            dtype = torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16
        return model.to(device=device, dtype=dtype)


class _SAPRPTTaskHead(SupportSetPredictionMixin, SAPRPTOSSBackbone):
    def forward(self, data):
        return self.network(data, self.task == "regression")

    @with_table_views
    def prepare_support(self, x, y, *, categorical_columns=None, recipe="official", query_chunk_size=None):
        from .processing_sap_rpt_oss import prepare_support

        return prepare_support(self, x, y, categorical_columns, recipe, query_chunk_size)

    supports_member_cache = True

    @with_table_views
    def prepare_context(self, x, y, *, categorical_columns=None, recipe="official",
                        query_chunk_size=None, stream_from_cpu=False):
        from .processing_sap_rpt_oss import prepare_support

        fitted = prepare_support(self, x, y, categorical_columns, recipe, query_chunk_size)
        fitted.kind = fitted._state.build_cache(stream_from_cpu)
        return fitted


class SAPRPTOSSForTabClassification(_SAPRPTTaskHead):
    class_capacity = QUANTILE_DIMENSION_DEFAULT - 2
    classification_output = "logits"
    task = "classification"


class SAPRPTOSSForTabRegression(_SAPRPTTaskHead):
    regression_output = "mean"
    task = "regression"

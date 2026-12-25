"""Local SAP-RPT-OSS target-column backbone and task heads."""

import torch

from ...modeling_outputs import FeatureSite
from ...modeling_utils import SupportSetPredictionMixin, TabModel
from .._table_views import with_table_views
from .configuration_sap_rpt_oss import SAPRPTOSSConfig
from .constants import QUANTILE_DIMENSION_DEFAULT


class SAPRPTOSSBackbone(TabModel):
    """Target-column embeddings for a tokenized support/query table."""

    component_paths = {
        "feature_encoder": "network.embeddings",
        "head": {
            "classification": "network.output_head_classif",
            "regression": "network.output_head_reg",
        },
    }
    config_class = SAPRPTOSSConfig
    serial_table_layers = True
    feature_embedding_site = FeatureSite("network.embeddings", suffix_tokens=1)
    icl_layer_path = "network.in_context_encoder"
    supports_input_grad = True

    def _icl_rows(self, state):
        return state[..., -1, :]

    def __init__(self, config):
        super().__init__(config)
        from .constants import ModelSize
        from .layers.torch_model import RPT

        self.network = RPT(ModelSize[config.size])

    def forward(self, data):
        hidden = self.network.encode(data, self.config.task == "regression")
        return hidden[data["target"] <= -99]

    @staticmethod
    def _numeric_inputs(features, labels, *, column_embeddings=None):
        """Mask query labels and use the fitted column embeddings when available."""
        from .data.tokenizer import Tokenizer

        rows, columns = len(features), features.size(1) + 1
        if column_embeddings is None:
            column_embeddings = features.new_zeros(columns, Tokenizer.embedding_dim)
        numbers = torch.nan_to_num(features, nan=-100, posinf=-100, neginf=-100)
        return {
            "number_normalized": torch.nn.functional.pad(numbers, (0, 1), value=-100),
            "target": torch.nn.functional.pad(labels, (0, rows - len(labels)), value=-100),
            "column_embeddings": column_embeddings,
            "text_embeddings": features.new_zeros(rows, columns, Tokenizer.embedding_dim),
            "date_year_month_day_weekday": features.new_zeros(rows, columns, 4, dtype=torch.long),
        }

    def _check_targets(self, y_context):
        if self.config.task == "classification":
            limit = QUANTILE_DIMENSION_DEFAULT - 2
            if ((y_context < 0) | (y_context >= limit)).any():
                raise ValueError(f"Expected SAP-RPT-OSS class IDs in [0, {limit})")
        elif (y_context <= -99).any():
            raise ValueError("Standardize regression targets before using the RPT mask sentinel")

    def _forward_tables(self, x, y_context, categorical_mask):
        self._check_targets(y_context)
        support = y_context.size(1)
        outputs = []
        for features, labels in zip(x, y_context, strict=True):
            data = self._numeric_inputs(features, labels)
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
    tensor_query_requires = {}

    def encode_support(self, support, labels):
        self._check_targets(labels)
        layers = [
            self.network.encode_support(self._numeric_inputs(x, y), self.task == "regression")
            for x, y in zip(support, labels, strict=True)
        ]
        return labels <= -99, layers

    def decode_query(self, query, state):
        masks, layers = state
        labels = query.new_empty(0, dtype=torch.long if self.task == "classification" else query.dtype)
        return torch.stack([
            self.network.decode_query(self._numeric_inputs(x, labels), self.task == "regression", cache, mask)
            for x, mask, cache in zip(query, masks, layers, strict=True)
        ])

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
    row_embedding_site = ("network.dense_classif", 0)
    classification_output = "logits"
    task = "classification"


class SAPRPTOSSForTabRegression(_SAPRPTTaskHead):
    row_embedding_site = ("network.dense_reg", 0)
    regression_output = "mean"
    task = "regression"

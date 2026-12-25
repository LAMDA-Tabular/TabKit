"""Local Nori FeaturesTransformer and native quantile-regression interface."""

from pathlib import Path

import torch

from ...modeling_outputs import FeatureSite
from ...modeling_utils import SupportSetPredictionMixin, TabModel
from .configuration_nori import NoriConfig


class NoriBackbone(TabModel):
    """Return query-row representations from the local FeaturesTransformer."""

    component_paths = {
        "feature_encoder": "network.encoder_x",
        "icl_predictor": "network.transformer_encoder",
        "head": "network.reg_y_decoder",
    }
    supports_input_grad = True
    config_class = NoriConfig

    def __init__(self, config):
        super().__init__(config)
        if config.architecture is None:
            raise ValueError("Nori needs a released checkpoint or its architecture configuration")
        from .layers.layer import RMSNorm
        from .utils.loading import build_model

        self.network = build_model(dict(config.architecture, device=None, mask_prediction=False))
        for module in self.network.modules():
            if isinstance(module, RMSNorm):
                module.use_native = True

    def forward(self, x, y_context):
        end = y_context.size(1)
        hidden = self.network(x, y_context, eval_pos=end, task_type="reg", return_embeddings=True)
        return hidden[:, end:]

    def _forward_tables(self, x, y_context, categorical_mask):
        if self.training:
            return self(x, y_context)
        from .processing_nori import feature_positions

        with feature_positions(x.device, self.config.seed):
            return self(x, y_context)

    @classmethod
    def from_native_checkpoint(cls, path, *, size=None, **options):
        from .utils.loading import get_stored_inference_config

        path = Path(path)
        if path.is_dir():
            path = path / "nori.pt"
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if "model_config" in payload:
            architecture = payload["model_config"]
            weights = payload.get("ema_state_dict") or payload["model_state_dict"]
        else:
            architecture, weights = payload["config"], payload["state_dict"]
        if size is None:
            size = {128: "6m", 224: "30m"}.get(architecture.get("embed_dim"))
        config = cls.config_class(
            size=size, architecture=architecture,
            stored_inference=get_stored_inference_config(payload, path), **options,
        )
        state = {name.removeprefix("_orig_mod."): value for name, value in weights.items()}
        return cls._from_network_state(config, state)


class NoriForTabRegression(SupportSetPredictionMixin, NoriBackbone):
    """Run the pinned Nori regression recipe and expose its quantile head."""
    row_embedding_site = ("network.reg_y_decoder", 0)
    icl_layer_path = "network.transformer_encoder.layers"
    feature_embedding_site = FeatureSite("network.encoder_out_norm", grouped=True, suffix_tokens=1)

    def _icl_rows(self, state):
        return state[:, :, -1]

    task = "regression"
    regression_output = "quantiles"
    supports_distribution = True

    def output_levels(self, width, device):
        levels = getattr(self.network, "regression_quantiles", None)
        if levels is None or not len(levels):
            return super().output_levels(width, device)
        return torch.as_tensor(levels, dtype=torch.float32, device=device)

    def forward(self, x, y_context):
        output = self.network(x, y_context, eval_pos=y_context.size(1), task_type="reg")
        return output["reg_output"] if isinstance(output, dict) else output

    context_kind = "kv"

    def can_cache_support(self):
        settings = self.network.preprocess_config_x
        return settings.get("normalize_on_train_only", True) or not (
            settings.get("normalize_x", False) or settings.get("remove_outliers", False)
        )

    def encode_support(self, support, labels):
        """Reuse the same random feature positions as an evaluation forward."""
        from .processing_nori import feature_positions

        if not self.can_cache_support():
            raise ValueError("Nori needs query rows to normalize this table")
        with feature_positions(support.device, self.config.seed):
            return vars(self.network.build_context_cache(support, labels.float()))

    def decode_query(self, query, state):
        from .layers.transformer import ContextCache

        return self.network.apply_context_cache(query, ContextCache(**state))

    def prepare_support(self, x, y, *, categorical_columns=None, recipe="official"):
        from .processing_nori import prepare_support

        if self.config.preprocessing is not None:
            return self._common_support(x, y, categorical_columns, cache=False)
        return prepare_support(self, x, y, categorical_columns, recipe)

    supports_member_cache = True
    tensor_query_requires = {"preprocessing": {"backend": "torch"}}

    def _common_support(self, x, y, categorical, *, cache, stream_from_cpu=False):
        from ...context import PreparedContext
        from .processing_nori import CommonNoriSupport

        state = CommonNoriSupport(self, x, y, categorical)
        kind = state.build_cache(stream_from_cpu) if cache else "support"
        return PreparedContext(state, kind=kind, rows=len(x), owner=self)

    @torch.no_grad()
    def prepare_context(self, x, y, *, categorical_columns=None, stream_from_cpu=False, recipe=None):
        if recipe == "official" and self.config.preprocessing is None:
            fitted = self.prepare_support(x, y, categorical_columns=categorical_columns)
            sample = x.iloc[:1] if hasattr(x, "iloc") else x[:1]
            fitted.kind = fitted._state.build_cache(sample, stream_from_cpu)
            return fitted
        return self._common_support(x, y, categorical_columns, cache=True, stream_from_cpu=stream_from_cpu)

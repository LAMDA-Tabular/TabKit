"""LightPFN context construction and direct tensor inference."""

from ...context import PreparedContext
from ...modeling_outputs import FeatureSite
from .._released_table import ReleasedTabBackbone
from .._table_views import with_table_views
from .precision import inference_net_reductions
from .weights import read_lightpfn_checkpoint


class LightPFNFamilyBackbone(ReleasedTabBackbone):
    supports_member_scores = True
    component_paths = {
        "column_encoder": "network.col",
        "row_encoder": "network.row",
        "icl_predictor": "network.icl",
        "head": {
            "classification": "network.decoder",
            "regression": "network.reg.head",
        },
    }
    tensor_query_requires = {}
    supports_training = True
    feature_embedding_site = FeatureSite("network.refine")

    uses_categorical_mask = True
    supports_tab_tensor = True
    icl_layer_path = "network.icl.blocks"
    explicit_query_layers = True
    supports_member_cache = True
    read_checkpoint = staticmethod(read_lightpfn_checkpoint)
    restore_fp16 = True

    def encode_support(self, support, labels, categorical_mask=None):
        """Build the column, ICL and retrieval state for one encoded table batch."""
        if self.config.task == "regression":
            return self.network.encode(support, labels, cat=categorical_mask, regression=True)
        return self.network.encode(support, labels, cat=categorical_mask, n_classes=int(labels.max()) + 1)

    def decode_query(self, query, state):
        if self.config.task == "regression":
            return self.network.predict_quantiles(state, query)
        return self.network.predict_logits(state, query)

    def forward(self, x, y_context, categorical_mask=None):
        boundary = y_context.size(1)
        state = self.encode_support(x[:, :boundary], y_context, categorical_mask)
        return self.decode_query(x[:, boundary:], state)

    def table_backend(self, **options):
        options.setdefault("device", str(self.device))
        options["random_state"] = self.config.seed
        options["n_estimators"] = self.config.num_estimators
        return self.table_processing.build_ensemble(self, options)

    def table_embedding_networks(self, backend):
        # Both releases may build a folded or half-precision inference copy.
        if self.task == "regression":
            engine = backend.regressor_
        else:
            if getattr(backend, "coded", False) or getattr(backend, "hier_", None) is not None:
                raise NotImplementedError("Output coding has no single aligned member axis")
            engine = getattr(backend, "estimator", backend)
        return (engine._inference_net(),)

    def checkpoint_execution_reductions(self):
        return inference_net_reductions(self.network, restore_fp16=self.restore_fp16)

    @with_table_views
    def prepare_context(
        self, x, y, *, categorical_columns=None, stream_from_cpu=False, **options
    ):
        options["cache_context"] = True
        fitted = self.prepare_support(
            x, y, categorical_columns=categorical_columns, **options
        )
        state = self.table_processing.cache_members(self, fitted._state, stream_from_cpu=stream_from_cpu)
        if state is None:
            return fitted
        return PreparedContext(state, kind="kv", rows=len(x), owner=self)

"""LightPFN context construction and direct tensor inference."""

from ...modeling_outputs import FeatureSite
from ...context import PreparedContext
from .._released_table import ReleasedTabBackbone
from .._table_views import with_table_views
from .precision import inference_net_reductions
from .weights import read_lightpfn_checkpoint


class LightPFNFamilyBackbone(ReleasedTabBackbone):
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

    def forward(self, x, y, categorical_mask=None):
        """Encode the labeled prefix once, then score every query in input order."""
        support, query = x[:, : y.size(1)], x[:, y.size(1) :]
        if self.config.task == "regression":
            context = self.network.encode(support, y, cat=categorical_mask, regression=True)
            return self.network.predict_quantiles(context, query)
        context = self.network.encode(support, y, cat=categorical_mask, n_classes=int(y.max()) + 1)
        return self.network.predict_logits(context, query)

    def table_backend(self, **options):
        options.setdefault("device", str(self.device))
        options.setdefault("random_state", self.config.seed)
        options.setdefault("n_estimators", self.config.num_estimators)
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

# Adapted from Lexsi-Labs/TabTune 0.1.18 (MIT). See LICENSE and NOTICE.
"""Orion-MSP v1.5 column embedding, sparse row interaction, and ICL."""

import torch

from ...modeling_outputs import FeatureSite
from ...context import PreparedContext
from ...modeling_utils import SupportSetPredictionMixin, TabModel
from .configuration_orionmsp import OrionMSPConfig
from .inference import checkpoint_path
from .layers.embedding import ColEmbedding
from ...stage_batching import EncoderStages
from .layers.interaction import RowInteraction
from .layers.learning import ICLearning


class OrionMSPBackbone(TabModel):
    component_paths = {
        "column_encoder": "col_embedder",
        "row_encoder": "row_interactor",
        "icl_predictor": "icl_predictor",
        "head": "icl_predictor.decoder",
    }
    supports_input_grad = True
    feature_embedding_site = FeatureSite("col_embedder", prefix_tokens=True)
    row_embedding_site = ("icl_predictor.decoder", 0)
    icl_layer_path = "icl_predictor.tf_icl.blocks"

    config_class = OrionMSPConfig

    def __init__(self, config):
        super().__init__(config)
        arch = config.network_config()
        width = arch.embed_dim
        icl_width = width * arch.row_num_cls
        self.max_classes = arch.max_classes
        self.embed_dim = width
        options = {
            "dropout": arch.dropout,
            "activation": arch.activation,
            "norm_first": arch.norm_first,
        }
        self.col_embedder = ColEmbedding(
            embed_dim=width,
            num_blocks=arch.col_num_blocks,
            nhead=arch.col_nhead,
            num_inds=arch.col_num_inds,
            dim_feedforward=width * arch.ff_factor,
            reserve_cls_tokens=arch.row_num_cls + arch.row_num_global,
            feature_pos_emb=arch.feature_pos_emb,
            **options,
        )
        self.row_interactor = RowInteraction(
            embed_dim=width,
            num_blocks=arch.row_num_blocks,
            nhead=arch.row_nhead,
            dim_feedforward=width * arch.ff_factor,
            num_cls=arch.row_num_cls,
            num_global=arch.row_num_global,
            rope_base=arch.row_rope_base,
            features_per_group=arch.features_per_group,
            scales=arch.row_scales,
            window=arch.row_window,
            num_random=arch.row_num_random,
            group_mode=arch.row_group_mode.lower(),
            scale_combine_method=arch.scale_combine_method,
            **options,
        )
        self.row_interactor.inference_mask_seed = config.seed
        self.icl_predictor = ICLearning(
            max_classes=arch.max_classes,
            d_model=icl_width,
            num_blocks=arch.icl_num_blocks,
            nhead=arch.icl_nhead,
            dim_feedforward=icl_width * arch.ff_factor,
            perc_num_latents=arch.perc_num_latents,
            perc_layers=arch.perc_layers,
            num_thinking_tokens=arch.num_thinking_tokens,
            num_memory_heads=arch.num_memory_heads,
            use_memory_gating=arch.use_memory_gating,
            **options,
        )

    @classmethod
    def from_native_checkpoint(
        cls, path=None, *, allow_auto_download=True, **config_overrides
    ):
        path = checkpoint_path(path, allow_auto_download=allow_auto_download)
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(checkpoint, dict) or not all(
            isinstance(checkpoint.get(key), dict) for key in ("config", "state_dict")
        ):
            raise ValueError("Expected an Orion-MSP config and state_dict checkpoint")
        config = cls.config_class(architecture=checkpoint["config"], **config_overrides)
        return cls._from_network_state(config, checkpoint["state_dict"], whole_model=True)

    def forward(
        self,
        x,
        y_context,
        *,
        feature_counts=None,
        feature_shuffles=None,
        embed_with_test=False,
        return_logits=True,
        softmax_temperature=0.9,
        inference_config=None,
    ):
        support_rows = y_context.shape[1]
        if not 0 < support_rows < x.shape[1]:
            raise ValueError("Orion-MSP requires both context and query rows")
        train_size = None if embed_with_test else support_rows
        if self.training:
            if feature_counts is not None and (
                feature_counts.numel() == 1 or (feature_counts == x.shape[-1]).all()
            ):
                feature_counts = None
            embeddings = self.col_embedder(x, d=feature_counts, train_size=train_size)
            rows = self.row_interactor(embeddings, d=feature_counts)
            return self.icl_predictor(rows, y_train=y_context)

        config = inference_config or EncoderStages.for_device(
            x.device, use_amp=self.config.use_amp and x.is_cuda
        )
        # Each manager controls AMP for its own stage. In particular, the
        # column position projection runs outside AMP, as in TabArena.
        with torch.autocast(x.device.type, enabled=False):
            embeddings = self.col_embedder(
                x,
                train_size=train_size,
                feature_shuffles=feature_shuffles,
                mgr_config=config.COL_CONFIG,
            )
            rows = self.row_interactor(embeddings, mgr_config=config.ROW_CONFIG)
            return self.icl_predictor(
                rows,
                y_train=y_context,
                return_logits=return_logits,
                softmax_temperature=softmax_temperature,
                mgr_config=config.ICL_CONFIG,
            )


class OrionMSPForTabClassification(SupportSetPredictionMixin, OrionMSPBackbone):
    tensor_query_requires = {}
    task = "classification"
    classification_output = "logits"

    def _encode_rows(self, rows, labels, cfg):
        net = self.icl_predictor
        with torch.autocast(rows.device.type, enabled=rows.is_cuda and cfg.ICL_CONFIG.use_amp):
            latents = None
            if net.memory.has_memory():
                latents = net.memory.write(rows)
                rows = net.memory.read(rows, latents)
            rows = rows + net.y_encoder(labels.float())
            if net.thinking_tokens is not None:
                rows = torch.cat((rows, net.thinking_tokens.expand(len(rows), -1, -1)), 1)
            layers = []
            for block in net.tf_icl.blocks:
                layers.append(rows)
                if len(layers) < len(net.tf_icl.blocks):
                    rows = block(rows, attn_mask=rows.shape[1])
        return {"memory": latents, "layers": layers}

    def _decode_rows(self, rows, tree, cfg):
        net = self.icl_predictor
        with torch.autocast(rows.device.type, enabled=rows.is_cuda and cfg.ICL_CONFIG.use_amp):
            if tree["memory"] is not None:
                rows = net.memory.read(rows, tree["memory"])
            for block, support in zip(net.tf_icl.blocks, tree["layers"], strict=True):
                rows = block(rows, support, support)
            return net.decoder(net.ln(rows))

    def encode_support(self, support, labels):
        count = len(labels[0].unique())
        if count > self.max_classes:
            raise ValueError("Use forward_tables for hierarchical Orion-MSP classification")
        cfg = EncoderStages.for_device(support.device, use_amp=self.config.use_amp and support.is_cuda)
        with torch.autocast(support.device.type, enabled=False):
            cells = self.col_embedder(support, train_size=support.size(1), mgr_config=cfg.COL_CONFIG)
            rows = self.row_interactor(cells, mgr_config=cfg.ROW_CONFIG)
        return support, self._encode_rows(rows, labels, cfg), cfg, count

    def decode_query(self, query, state):
        # The column encoder still needs the support values. Only the ICL stack is cached.
        support, tree, cfg, count = state
        with torch.autocast(query.device.type, enabled=False):
            cells = self.col_embedder(
                torch.cat((support, query), 1), train_size=support.size(1), mgr_config=cfg.COL_CONFIG
            )
            rows = self.row_interactor(cells[:, support.size(1):], mgr_config=cfg.ROW_CONFIG)
        return self._decode_rows(rows, tree, cfg)[..., :count]

    def prepare_support(
        self, x_context, y_context, *, categorical_columns=None, **options
    ):
        from .processing_orionmsp import OrionMSPSupport

        state = OrionMSPSupport(
            self, x_context, y_context, categorical_columns, **options
        )
        return PreparedContext(state, kind="support", rows=len(x_context), owner=self)

    supports_member_cache = True

    @torch.no_grad()
    def prepare_context(self, x_context, y_context, *, categorical_columns=None, stream_from_cpu=False, **options):
        fitted = self.prepare_support(x_context, y_context, categorical_columns=categorical_columns, **options)
        fitted.kind = fitted._state.build_cache(stream_from_cpu)
        return fitted

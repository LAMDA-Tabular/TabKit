# Adapted from Prior Labs TabPFN e1a3550 for TabKit. See LICENSE and NOTICE.
# Copyright (c) Prior Labs GmbH 2026.
"""TabPFN-3.5 multitask network, query embeddings and pretrained task heads."""

from __future__ import annotations

import json
from functools import partial

import torch
from safetensors import safe_open
from torch import nn

from ...context import icl_cache_content
from ...modeling_outputs import FeatureSite
from ...nn._backends import configure_operators
from ...nn.attention import group_setting
from ...nn.layernorm import LayerNorm
from .._tabpfn_shared.encoding import embed_targets
from .._tabpfn_shared.layers import SoftmaxScalingMLP, TrainableOrthogonalEmbedding
from .._tabpfn_shared.modeling import TabPFNTaskMixin, TabPFNV3Base
from .._tabpfn_shared.runtime import MemberBatchBudget
from .._tabpfn_shared.v3_backbone import TabPFNV3Forward
from .configuration_tabpfn_v3_5 import TabPFNV35Architecture, TabPFNV35Config
from .heads import MultiTaskHeads
from .layers import (
    ICLTransformerBlock,
    _DtypeMatchingRMSNorm,
)
from .row_encoder import TabPFNV35RowEncoder


class TabPFNV35Network(TabPFNV3Forward, TabPFNV35RowEncoder):
    """Encode column distributions, aggregate row tokens and run the multitask ICL decoder.

    Publisher inputs are [rows, batch, features]. The encoders use batch-first row
    states internally. Both checkpoint sizes share the same dual-task network.
    """

    icl_block_class = ICLTransformerBlock
    head_class = MultiTaskHeads

    def __init__(self, *, config: TabPFNV35Architecture, device=None, dtype=None):
        super().__init__(config=config, device=device, dtype=dtype)
        self.ff_factor = config.ff_factor
        self.icl_emsize = config.embed_dim * config.feat_agg_num_cls_tokens
        self.max_num_classes = config.max_num_classes
        kw = {"device": device, "dtype": dtype}
        norm_factory = partial(_DtypeMatchingRMSNorm, **kw)

        # ---- ICL target encoder (one per task type) ----
        self.icl_y_encoder = nn.ModuleDict(
            {
                "multiclass": TrainableOrthogonalEmbedding(
                    config.max_num_classes,
                    self.icl_emsize,
                ),
                "regression": nn.Linear(1, self.icl_emsize, bias=True, **kw),
            }
        )
        self.icl_y_layernorm = LayerNorm(self.icl_emsize, **kw)

        # ---- ICL transformer ----
        self.icl_blocks = nn.ModuleList(
            self.icl_block_class(
                emsize=self.icl_emsize,
                nhead=config.icl_num_heads,
                dim_feedforward=self.icl_emsize * config.ff_factor,
                norm_factory=norm_factory,
                num_kv_heads=config.icl_num_kv_heads,
                num_kv_heads_test=config.icl_num_kv_heads_test,
                softmax_scaling_layer=SoftmaxScalingMLP(
                    num_heads=config.icl_num_heads,
                    head_dim=self.icl_emsize // config.icl_num_heads,
                    n_hidden=config.softmax_scaling_mlp_hidden_dim,
                ),
                **kw,
            )
            for _ in range(config.nlayers)
        )

        # ---- Output norm + multi-task heads ----
        self.output_norm = norm_factory(self.icl_emsize)
        decoder_softmax_scaling = (
            SoftmaxScalingMLP(
                num_heads=config.decoder_num_heads,
                head_dim=config.decoder_head_dim,
                n_hidden=config.softmax_scaling_mlp_hidden_dim,
            )
            if config.decoder_use_softmax_scaling
            else None
        )
        self.heads = self.head_class(
            input_size=self.icl_emsize,
            max_num_classes=config.max_num_classes,
            num_buckets=config.num_buckets,
            decoder_head_dim=config.decoder_head_dim,
            decoder_num_heads=config.decoder_num_heads,
            decoder_softmax_scaling_layer=decoder_softmax_scaling,
            mlp_dim_feedforward=self.icl_emsize * config.ff_factor,
            norm_factory=norm_factory,
            device=device,
            dtype=dtype,
        )
        self.member_batch_budget = MemberBatchBudget(
            rows=config.max_batched_estimator_rows,
            cells=config.max_batched_estimator_cells,
        )

    @property
    def regression_borders(self) -> torch.Tensor:
        """The regression head's bucket borders, exposed for API compatibility."""
        return self.heads.regression_borders

    @staticmethod
    def _resolve_task(task_type):
        if task_type not in ("multiclass", "regression"):
            raise ValueError(f"Unsupported task type: {task_type}")
        return task_type

    def _class_count(self, y):
        count = torch.nan_to_num(y, nan=0.0).max().item() + 1 if y.numel() else 1
        if not self.training and (count > self.max_num_classes or (y < 0).any()):
            raise ValueError(
                "Target is out of range. Make sure to use an ordinal encoded target. "
                f"Expected target values between 0 and {self.max_num_classes - 1}, "
                "but got values outside this range."
            )
        return int(count)

    def _embed_icl_y(self, labels, task_type):
        return self.icl_y_layernorm(
            embed_targets(self.icl_y_encoder[task_type], labels, task_type)
        )

    def decode(self, table, task_type, cache):
        keys = None
        if task_type == "multiclass":
            keys = table.decoder_keys(cache, self.heads.project_decoder_keys)
        scores = self.heads(
            keys,
            table.query,
            table.labels,
            task_type=task_type,
            num_present_classes=table.num_classes,
        )
        return scores, keys


class TabPFNV35Backbone(TabPFNV3Base):
    component_paths = {
        "column_encoder": "network.feature_distribution_embedder",
        "row_encoder": "network.column_aggregator",
        "head": "network.heads",
    }
    config_class = TabPFNV35Config
    network_class = TabPFNV35Network

    def __init__(self, config):
        super().__init__(config)
        configure_operators(self.network, config)

    @property
    def release_member_class(self):
        from .processing_tabpfn_v3_5 import TabPFNV35Member

        return TabPFNV35Member

    @classmethod
    def build_network(cls, arch):
        return cls.network_class(config=arch)

    @classmethod
    def from_native_checkpoint(cls, path, *, size="standard", **options):
        with safe_open(path, framework="pt", device="cpu") as file:
            metadata = file.metadata() or {}
            if json.loads(metadata.get("architecture_name", "null")) != "tabpfn_v3_5":
                raise ValueError(
                    "Expected a Prior Labs TabPFN-3.5 multitask safetensors checkpoint"
                )
            architecture = json.loads(metadata["config"])
            layers = architecture["nlayers"]
            # The released Fast weights have eight ICL blocks. Read all other
            # dimensions from the file, including the standard model's depth.
            if (size == "fast") != (layers == 8):
                raise ValueError(
                    f"Checkpoint has {layers} ICL layers, incompatible with {size!r}"
                )
            recipe = json.loads(metadata["inference_config"])
            options.setdefault("num_estimators", recipe["N_ESTIMATORS"])
            task = options.pop("task", getattr(cls, "task", "classification"))
            config = cls.config_class(
                task=task,
                size=size,
                architecture=architecture,
                inference_config=recipe,
                **options,
            )
            weights = {name: file.get_tensor(name) for name in file.keys()}
        return cls._from_network_state(config, weights, assign=True)


class _TabPFNV35Task(TabPFNTaskMixin):
    feature_embedding_site = FeatureSite(
        "network.feature_distribution_embedder", grouped=True
    )

    default_table_recipe = "official"

    def _cache_content(self, cache_content):
        attn = self.network.icl_blocks[0].icl_attention
        return icl_cache_content(
            cache_content,
            attn.num_heads,
            attn.num_kv_heads_test or attn.num_kv_heads,
            kv_format=group_setting(self.config.kv_cache_format, "icl"),
        )

    def prepare_context(
        self,
        x,
        y,
        *,
        categorical_columns=None,
        stream_from_cpu=False,
        cache_content="auto",
        recipe=None,
    ):
        mode = self._cache_content(cache_content)
        return self._prepare_table(
            x, y, categorical_columns, recipe, cache_content=mode, stream_from_cpu=stream_from_cpu
        )


class TabPFNV35ForTabClassification(_TabPFNV35Task, TabPFNV35Backbone):
    task = "classification"
    class_capacity = TabPFNV35Architecture.max_num_classes
    attention_readouts = {
        **TabPFNV3Base.attention_readouts,
        "decoder": "network.heads.many_class_decoder",
    }


class TabPFNV35ForTabRegression(_TabPFNV35Task, TabPFNV35Backbone):
    task = "regression"
    supports_distribution = True

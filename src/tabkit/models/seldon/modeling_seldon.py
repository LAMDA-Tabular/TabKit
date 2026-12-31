# Copyright (c) 2026 Neuralk-AI
# SPDX-License-Identifier: Apache-2.0
# Adapted for TabKit from neuralk-oss 0.3.0.

"""Seldon tensor forward and tabular task heads."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Literal, TypedDict

import torch
from safetensors.torch import load_file
from torch import Tensor, nn

from ...batching import batch_capacity, chunk_memory_limit, cuda_available_bytes, transformer_workspace_per_token
from ...fit_offload import FitBuffer, offloading_fit
from ...context import PreparedContext, icl_cache_content
from ...kernels.triton import can_fuse
from ...modeling_outputs import FeatureSite
from ...modeling_utils import TabModel, categorical_mask_for
from ...nn.attention import configure_attention_layer
from ...nn._backends import configure_operators
from ...nn.fourier import fourier_chunk_rows
from ...nn.rotary import reuse_rotary_tables
from .._tabicl_shared import TABICL_COMPONENTS
from .configuration_seldon import SeldonConfig
from .inference import REVISIONS, checkpoint_spec

if TYPE_CHECKING:
    from .architecture import BlockConfig, SeldonArchitecture
    from .icl import LayerContext

__all__ = [
    "SeldonNetwork",
    "SeldonBackbone",
    "SeldonForTabClassification",
    "SeldonForTabRegression",
]


class Context(TypedDict):
    """What ``predict_query`` needs of the context rows, as ``encode_context`` returns it."""

    mean: Tensor
    """Each feature's context mean, ``(B, 1, H)``."""
    induced: list[Tensor]
    """Each column block's induced set, ``(B, H, num_inds, E)``."""
    icl: list[LayerContext]
    """Each ICL block's layer input or its projected query-time K/V pair."""


class SeldonNetwork(nn.Module):
    """Interleave column and row blocks, then decode queries against fitted ICL states.

    Parameters
    ----------
    config : SeldonArchitecture
        Every architecture setting (see ``neuralk_oss.model.config``).

    Attributes
    ----------
    VERSION : str
        The architecture's version, stored in a checkpoint's config.
    """

    VERSION = "0.2"
    rmsnorm_backend = "torch"
    # Keep the default stage imports lazy for installations without Seldon extras.
    column_encoder_class = None
    row_encoder_class = None
    icl_predictor_class = None

    def __init__(self, config: SeldonArchitecture) -> None:
        from .col import ColEmbedding
        from .icl import ICLearning
        from .row import RowInteraction

        super().__init__()
        self.config = config
        self.col_embedder = (self.column_encoder_class or ColEmbedding)(config, self.block_config(config, "col"))
        self.row_interactor = (self.row_encoder_class or RowInteraction)(config, self.block_config(config, "row"))
        self.icl_predictor = (self.icl_predictor_class or ICLearning)(config, self.block_config(config, "icl"))

    @staticmethod
    def block_config(
        config: SeldonArchitecture, stage: Literal["col", "row", "icl"]
    ) -> BlockConfig:
        """The settings of every attention block of ``stage``."""
        from .architecture import FF_FACTOR, BlockConfig

        if stage == "col":
            group, width = config.col, config.embed_dim
        elif stage == "row":
            group, width = config.row, config.embed_dim
        elif stage == "icl":
            group, width = config.icl, config.icl_width
        else:
            raise ValueError(f"unknown stage {stage!r}")
        return BlockConfig(
            d_model=width,
            nhead=group.nhead,
            dim_feedforward=FF_FACTOR * width,
            use_rmsnorm=config.use_rmsnorm,
            bias_free_ln=group.bias_free_ln,
            bias=not config.bias_free_linear,
        )

    @property
    def max_classes(self) -> int:
        return self.config.max_classes

    @property
    def num_quantiles(self) -> int:
        return self.config.num_quantiles

    @reuse_rotary_tables
    def encode_context(
        self,
        X: Tensor,
        y: Tensor,
        categorical_mask: Tensor | None = None,
        *,
        project_kv=False,
    ) -> Context:
        """The context rows through every layer: what ``predict_query`` reads of them.

        Parameters
        ----------
        X : Tensor
            Features of the context rows, ``(B, T, H)``; a NaN cell takes its
            feature's mean over them.
        y : Tensor
            Their labels, ``(B, T)``: class indices below ``max_classes``, or
            standardized targets for a regressor.
        categorical_mask : Tensor, optional
            Which columns are categorical, ``(B, H)``; none by default.
        """
        col, row = self.col_embedder, self.row_interactor
        col.check_classes(y)
        categorical_mask = categorical_mask_for(X, categorical_mask)
        B, T, H = X.shape
        device = X.device.type
        dtype = (
            torch.get_autocast_dtype(device)
            if torch.is_autocast_enabled(device)
            else col.num_lin.weight.dtype
        )
        # One state, each stage written into it in place, a slice at a time: a
        # slice's output keeps the state's dtype, and reads only its own rows (or columns).
        # Allocated first, so that the slices are sized to the memory left beside it.
        shape = (B, T, row.num_cls + H, self.config.embed_dim)
        workspace = FitBuffer(shape, X.device, dtype) if offloading_fit() else None
        state = workspace.data if workspace else X.new_empty(shape, dtype=dtype)
        embed_step, col_step, row_step = self._context_steps(X)
        if workspace:
            embed_step = min(embed_step, workspace.step(-3))
            col_step = min(col_step, workspace.step(-2))
            row_step = min(row_step, workspace.step(-3))
        mean = col.context_mean(X)
        for t in range(0, max(T, 1), embed_step):
            cells = col.embed(
                X[:, t : t + embed_step],
                mean,
                categorical_mask,
                y[:, t : t + embed_step],
            )
            state[:, t : t + embed_step] = row.state(cells)
        induced = []
        blocks = col.tf_col.blocks
        # Backward needs the inputs of both blocks intact. Ordinary inference
        # can reuse the same allocation for every stage.
        keep_inputs = torch.is_grad_enabled()
        for i, block in enumerate(blocks):
            # A column block reads all context rows of a column, the inducing
            # points over them: the slices are of columns.
            cells, summaries = self._cells(state), []
            next_state = state.clone() if keep_inputs else state
            target = self._cells(next_state)
            for h in range(0, max(H, 1), col_step):
                column = self._column_input(cells[:, h : h + col_step].to(X.device))
                summaries.append(block.induce(column))
                target[:, h : h + col_step] = block.expand(column, summaries[-1])
            state = next_state
            induced.append(summaries[0] if len(summaries) == 1 else torch.cat(summaries, dim=1))
            if i < len(blocks) - 1:
                next_state = torch.empty_like(state) if keep_inputs else state
                for t in range(0, max(T, 1), row_step):
                    next_state[:, t : t + row_step] = row.block(
                        i, state[:, t : t + row_step].to(X.device)
                    )
                state = next_state
        parts = [row(part.to(X.device)) for part in state.split(row_step, dim=1)]
        R = parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)
        return Context(
            mean=mean,
            induced=induced,
            icl=self.icl_predictor.encode_context(R, y, project_kv=project_kv),
        )

    def _embedding_step(self, x, budget=None):
        from .architecture import FEATURE_GROUP_SIZE

        batch, rows, columns = x.shape
        # The phase and its paired features are FP32 even under autocast.
        return fourier_chunk_rows(
            x.device, rows, batch * columns, frequencies=FEATURE_GROUP_SIZE * self.config.num_frequencies,
            width=self.config.embed_dim, dtype=torch.float32, budget=budget,
        )

    def _context_steps(self, X: Tensor) -> tuple[int, int, int]:
        """Plan cell, column and row tiles against the same workspace snapshot."""
        B, T, H = X.shape
        E, K = self.config.embed_dim, self.row_interactor.num_cls
        cuda = X.device.type
        size = (
            torch.get_autocast_dtype(cuda).itemsize
            if torch.is_autocast_enabled(cuda)
            else X.element_size()
        )
        if X.device.type != "cuda" or torch.is_grad_enabled() or torch.compiler.is_compiling():
            return max(T, 1), max(H, 1), max(T, 1)
        budget = min(chunk_memory_limit(X.device), cuda_available_bytes(X.device))
        block = B * transformer_workspace_per_token(E, size)
        return (
            self._embedding_step(X, budget),
            batch_capacity(H, T * block, budget, balanced=True),
            batch_capacity(T, (K + H) * block, budget, balanced=True),
        )

    def predict_query(
        self,
        X: Tensor,
        context: Context,
        categorical_mask: Tensor | None = None,
        chunk_size: int | None = None,
    ) -> Tensor:
        """Decode queries against an already encoded support table."""
        rows = self._query_rows(X, context, categorical_mask, chunk_size)
        return self.icl_predictor(rows, context["icl"], chunk_size)

    @reuse_rotary_tables
    def _query_rows(self, x, context, categorical_mask, chunk_size=None):
        mask = categorical_mask_for(x, categorical_mask)
        limit = self._embedding_step(x)
        chunk_size = limit if chunk_size is None else min(limit, chunk_size)
        if x.size(1) <= chunk_size:
            return self._represent(x, context, mask)
        return torch.cat(
            [self._represent(part, context, mask) for part in x.split(chunk_size, dim=1)],
            dim=1,
        )

    def _represent(
        self, X: Tensor, context: Context, categorical_mask: Tensor
    ) -> Tensor:
        """The row representations ``(B, T, icl_width)`` of the query rows ``X``, through the column and row stages."""
        col, row = self.col_embedder, self.row_interactor
        state = row.state(col.embed(X, context["mean"], categorical_mask))
        blocks = col.tf_col.blocks
        for i, (block, summary) in enumerate(
            zip(blocks, context["induced"], strict=True)
        ):
            # In place, as encode_context: the column block's output keeps the state's dtype.
            cells = self._column_input(self._cells(state))
            if torch.is_grad_enabled():
                state = state.clone()
            self._cells(state)[:] = block.expand(cells, summary)
            if i < len(blocks) - 1:
                state = row.block(i, state)
        return row(state)

    def _split_table(self, x, y, categorical_mask):
        support_size = y.size(1)
        context = self.encode_context(x[:, :support_size], y, categorical_mask)
        return x[:, support_size:], context

    def query_embeddings(self, x, y, categorical_mask=None, *, chunk_size=None):
        """Final ICL states of the query rows before the task decoder."""
        query, context = self._split_table(x, y, categorical_mask)
        rows = self._query_rows(query, context, categorical_mask)
        return self.icl_predictor.represent(rows, context["icl"], chunk_size)

    def forward(self, x: Tensor, y_context: Tensor, categorical_mask: Tensor | None = None) -> Tensor:
        """Score the query rows following the labeled support prefix."""
        query, context = self._split_table(x, y_context, categorical_mask)
        return self.predict_query(query, context, categorical_mask)

    def _cells(self, state: Tensor) -> Tensor:
        """The cells of the state ``(B, T, K+H, E)``, per column: ``(B, H, T, E)``."""
        return state[:, :, self.row_interactor.num_cls :].transpose(1, 2)

    def _column_input(self, cells):
        # Fused norms read the view directly. Both eager projections share one dense copy.
        if (
            self.config.use_rmsnorm and self.rmsnorm_backend in ("auto", "triton")
            and can_fuse(cells) and torch.is_autocast_enabled("cuda")
        ):
            return cells
        return cells.contiguous()


class SeldonBackbone(TabModel):
    component_paths = TABICL_COMPONENTS
    supports_input_grad = True
    config_class = SeldonConfig
    network_class = SeldonNetwork
    uses_categorical_mask = True

    def __init__(self, config):
        from .architecture import SeldonArchitecture

        if not config.architecture:
            from huggingface_hub import hf_hub_download

            path = hf_hub_download(
                f"Neuralk-AI/{config.size}",
                "config.json",
                revision=REVISIONS[config.size],
            )
            spec, _ = checkpoint_spec(path, config.task, config.size)
            config = replace(config, architecture=spec)
        super().__init__(config)
        arch = SeldonArchitecture.model_validate(config.architecture)
        if arch.head.task != config.task:
            raise ValueError("Seldon checkpoint task and task head disagree")
        self.network = self.network_class(arch)
        configure_operators(self.network, config)
        for block in self.network.icl_predictor.tf_icl.blocks:
            configure_attention_layer(block.attn, config)

    @classmethod
    def from_native_checkpoint(cls, path, *, size="seldon", **options):
        path = Path(path)
        task = getattr(cls, "task", options.pop("task", None))
        directory = path if path.is_dir() else path.parent
        spec, filename = checkpoint_spec(
            directory / "config.json", task, size, None if path.is_dir() else path.name
        )
        path = directory / filename
        config = cls.config_class(
            size=size, task=task or spec["head"]["task"], architecture=spec, **options
        )
        return cls._from_network_state(config, load_file(str(path)), assign=True)

    def forward(self, x, y_context, categorical_mask=None):
        """Normalized query representations before the task decoder."""
        return self.network.query_embeddings(
            x, y_context, categorical_mask, chunk_size=self.config.max_query_rows
        )


class _SeldonHead(SeldonBackbone):
    supports_member_scores = True
    can_capture_support = True
    row_embedding_site = ("network.icl_predictor.decoder", 0)
    feature_embedding_site = FeatureSite(
        "network.row_interactor", prefix_tokens=True, use_input=True
    )
    icl_layer_path = "network.icl_predictor.tf_icl.blocks"
    attention_readouts = {"last_icl": icl_layer_path + ".-1.attn"}
    explicit_query_layers = True
    classification_output = "logits"
    class_capacity = 10
    regression_output = "quantiles"
    supports_member_cache = True
    tensor_query_requires = {}

    def forward(self, x, y_context, categorical_mask=None):
        return self.network(x, y_context, categorical_mask=categorical_mask)

    def _cache_content(self, requested):
        icl = self.network.icl_predictor
        attention = icl.tf_icl.blocks[0].attn
        return icl_cache_content(
            requested, attention.num_heads, icl.kv_heads, kv_format=attention.kv_cache_format
        )

    def encode_support(self, support, labels, categorical_mask=None, *, cache_content="auto"):
        mask = categorical_mask_for(support, categorical_mask)
        project_kv = self._cache_content(cache_content) == "kv"
        return mask, self.network.encode_context(support, labels, mask, project_kv=project_kv)

    def decode_query(self, query, state):
        mask, context = state
        return self.network.predict_query(query, context, mask, chunk_size=self.config.max_query_rows)

    @torch.no_grad()
    def prepare_context(
        self,
        x_context,
        y_context,
        *,
        categorical_columns=None,
        stream_from_cpu=False,
        recipe=None,
        cache_content="auto",
        max_cache_gb="config",
    ):
        from .processing_seldon import SeldonContext

        mode = self._cache_content(cache_content)
        state = SeldonContext(
            self,
            x_context,
            y_context,
            categorical_columns,
            stream_from_cpu,
            recipe,
            project_kv=mode == "kv",
            max_cache_gb=max_cache_gb,
        )
        return PreparedContext(state, kind=state.kind, rows=len(x_context), owner=self)

    @torch.no_grad()
    def predict(self, task, **options):
        from .processing_seldon import SeldonContext

        state = SeldonContext(
            self,
            task.x_context,
            task.y_context,
            task.categorical_columns,
            stream_from_cpu=False,
            cache_context=False,
        )
        return state.predict(task.x_query, **options)


class SeldonForTabClassification(_SeldonHead):
    task = "classification"


class SeldonForTabRegression(_SeldonHead):
    supports_distribution = True
    task = "regression"

"""Task adapters joining the tabular model's encoder boundaries."""

from __future__ import annotations

from copy import copy

import torch
from torch import nn

from .configuration_exaone_tabular import EXAONETabularConfig, RegressionConfig
from ...configuration import resolve_view_recipe
from ...modeling_outputs import FeatureSite
from ...modeling_utils import CachedSupportMixin, TabModel
from .layers.runtime import FULL_FEATURE_ATTENTION_ROWS
from .layers.encoders import FeatureEncoder, LabelEncoder, RegressionLabelEncoder
from .layers.memory import PeakMemoryEstimate, PeakMemoryMode, estimated_peak
from .layers.transformer import CrossAxisSummaryTransformer


class _CASTNetwork(nn.Module):
    """Assemble feature, label, and cross-axis summary modules."""

    supports_query_chunk_cache = True
    label_encoder_class = LabelEncoder

    def __init__(
        self,
        config: EXAONETabularConfig,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
        output_width: int | None = None,
        decoder_hidden_width: int | None = None,
    ) -> None:
        super().__init__()
        if not isinstance(config, EXAONETabularConfig):
            raise TypeError("config must be a EXAONETabularConfig")
        if dtype is not None and (
            not isinstance(dtype, torch.dtype) or not dtype.is_floating_point
        ):
            raise TypeError("dtype must be a floating torch dtype or None")

        # Validate the device before allocating any children.
        resolved_device = None if device is None else torch.device(device)
        self.feature_encoder = FeatureEncoder(
            config.columns_per_group, config.width, bias=False
        )
        self.label_encoder = self.label_encoder_class(config.width, bias=True)
        self.transformer = CrossAxisSummaryTransformer(
            config,
            initial_head_scale=0.43,
            output_width=output_width,
            decoder_hidden_width=decoder_hidden_width,
            device=resolved_device,
            dtype=dtype,
        )
        self.class_capacity = (
            config.class_capacity if output_width is None else output_width
        )
        self.columns_per_group = config.columns_per_group
        self.config = config
        self.to(device=resolved_device, dtype=dtype)

    def forward(
        self,
        x_support: torch.Tensor,
        y_support: torch.Tensor,
        x_query: torch.Tensor,
        *,
        feedforward_token_chunk: int,
        feature_attention_row_chunk: int = FULL_FEATURE_ATTENTION_ROWS,
        decoder_chunk_size: int | None = None,
        cache_support: bool = False,
        cache_support_to_cpu: bool = False,
        use_cached_support: bool = False,
        compact_cached_support: bool = False,
        trusted_internal_inputs: bool = False,
        embeddings: bool = False,
    ) -> torch.Tensor:
        if not isinstance(trusted_internal_inputs, bool):
            raise TypeError("trusted_internal_inputs must be bool")
        if not trusted_internal_inputs:
            self._validate_inputs(
                x_support,
                y_support,
                x_query,
                feedforward_token_chunk=feedforward_token_chunk,
                feature_attention_row_chunk=feature_attention_row_chunk,
                decoder_chunk_size=decoder_chunk_size,
                cache_support=cache_support,
                cache_support_to_cpu=cache_support_to_cpu,
                use_cached_support=use_cached_support,
                compact_cached_support=compact_cached_support,
            )
        parameter = next(self.parameters())
        x_support = x_support.to(device=parameter.device)
        y_support = y_support.to(device=parameter.device)
        x_query = x_query.to(device=parameter.device)
        ensemble_size, support_size, feature_count = x_support.shape
        query_size = x_query.shape[1]
        row_count = support_size + query_size

        joined = torch.cat((x_support, x_query), dim=1)
        remainder = feature_count % self.columns_per_group
        if remainder:
            padding = joined.new_zeros(
                ensemble_size, row_count, self.columns_per_group - remainder
            )
            joined = torch.cat((joined, padding), dim=2)
        group_count = joined.shape[2] // self.columns_per_group
        grouped = joined.reshape(
            ensemble_size, row_count, group_count, self.columns_per_group
        )

        # FeatureEncoder's public boundary is row-major, so members are kept
        # separate and then restored to batch-first transformer form.
        feature_states = [
            self.feature_encoder(grouped[index], support_size)
            for index in range(ensemble_size)
        ]
        feature_state = torch.stack(feature_states, dim=0)

        labels = y_support.transpose(0, 1).unsqueeze(-1)
        placeholders = y_support.new_full((query_size, ensemble_size, 1), float("nan"))
        label_state = self.label_encoder(
            torch.cat((labels, placeholders), dim=0), support_size
        ).transpose(0, 1)
        state = torch.cat((feature_state, label_state.unsqueeze(2)), dim=2)
        return self.transformer(
            state,
            support_size,
            feedforward_token_chunk=feedforward_token_chunk,
            feature_attention_row_chunk=feature_attention_row_chunk,
            output="embeddings" if embeddings else "standard",
            cache_support=cache_support,
            cache_support_to_cpu=cache_support_to_cpu,
            use_cached_support=use_cached_support,
            compact_cached_support=compact_cached_support,
            decoder_chunk_size=decoder_chunk_size,
        )

    def for_replay(self):
        """Isolate only the CAST layers that own per-table cache slots."""
        def fork(module, **children):
            # K/V are nonpersistent buffers. Isolate their slots as well as
            # the child registry without copying weights or packed projections.
            replica = copy(module)
            replica._modules = {**module._modules, **children}
            replica._buffers = module._buffers.copy()
            replica._non_persistent_buffers_set = module._non_persistent_buffers_set.copy()
            return replica

        layers = nn.ModuleList(
            fork(layer, item_attention=fork(layer.item_attention))
            for layer in self.transformer.layers
        )
        return fork(self, transformer=fork(self.transformer, layers=layers))

    def encode_group(self, support, labels):
        try:
            with torch.autocast(support.device.type, enabled=False):
                self(support.float(), labels.float(), support[:, :0].float(), cache_support=True,
                    trusted_internal_inputs=True, feedforward_token_chunk=524288)
            return [layer.support_cache() for layer in self.transformer.layers]
        finally:
            self.clear_support_cache()

    def decode_group(self, support, labels, query, layers):
        try:
            for layer, state in zip(self.transformer.layers, layers, strict=True):
                layer.restore_support_cache(state)
            with torch.autocast(support.device.type, enabled=False):
                return self(support.float(), labels.float(), query.float(), use_cached_support=True,
                           compact_cached_support=True, trusted_internal_inputs=True,
                           feedforward_token_chunk=524288)
        finally:
            self.clear_support_cache()

    def clear_support_cache(self) -> None:
        self.transformer.clear_cache()

    def load_support_cache(self, device: torch.device | str) -> None:
        """Reload an offloaded support cache onto ``device`` before the query phase."""
        self.transformer.load_cached_context(device)

    def estimated_peak(
        self,
        *,
        support_rows: int,
        query_rows: int,
        feature_count: int,
        members: int,
        feedforward_token_chunk: int,
        mode: PeakMemoryMode | str,
        max_vram_bytes: int,
        feature_attention_row_chunk: int = FULL_FEATURE_ATTENTION_ROWS,
        baseline_allocated_bytes: int = 0,
        baseline_reserved_bytes: int = 0,
        free_bytes: int | None = None,
    ) -> PeakMemoryEstimate:
        """Return the shape-derived peak for one inference phase."""
        parameter = next(self.parameters())
        return estimated_peak(
            self.config,
            support_rows=support_rows,
            query_rows=query_rows,
            feature_count=feature_count,
            members=members,
            feedforward_token_chunk=feedforward_token_chunk,
            feature_attention_row_chunk=feature_attention_row_chunk,
            dtype=parameter.dtype,
            mode=mode,
            max_vram_bytes=max_vram_bytes,
            baseline_allocated_bytes=baseline_allocated_bytes,
            baseline_reserved_bytes=baseline_reserved_bytes,
            free_bytes=free_bytes,
            output_width=self.class_capacity,
            decoder_hidden_width=(
                self.transformer.classification_heads["standard"][0].out_features
            ),
        )

    @staticmethod
    def can_cache_support(x_support: torch.Tensor) -> bool:
        """Whether query rows cannot alter support feature encoding.

        FeatureEncoder packs varying coordinates and rescales them by the
        active coordinate count.  Reuse is safe when every coordinate is
        already both retained and active from support rows alone; query rows
        can then change neither decision.
        """
        if not isinstance(x_support, torch.Tensor) or x_support.ndim != 3:
            return False
        if x_support.shape[1] <= 1:
            return False
        with torch.no_grad():
            finite = torch.isfinite(x_support)
            counts = finite.sum(dim=1).clamp_min(1)
            means = torch.where(finite, x_support, 0).sum(dim=1) / counts
            replaced = torch.where(finite, x_support, means[:, None, :])
            centered = replaced - replaced.mean(dim=1, keepdim=True)
            deviations = replaced.std(dim=1, correction=1, keepdim=True)
            deviations = torch.where(
                deviations == 0, torch.ones_like(deviations), deviations
            )
            normalized = (centered / (deviations + 1e-16)).clamp(-100, 100)
            normalized = torch.nan_to_num(
                normalized, nan=0.0, posinf=100.0, neginf=-100.0
            )
            retained = (x_support[:, 1:] != x_support[:, :1]).any(dim=1)
            active = (normalized[:, 1:] != normalized[:, :1]).any(dim=1)
            return bool((retained & active).all())

    def can_cache_query_chunks(
        self, x_support: torch.Tensor, x_query: torch.Tensor, query_rows: int
    ) -> bool:
        """Whether every query chunk selects the same feature groups.

        For one-coordinate groups, support encoding can depend on query values
        only through the retained-group mask. Comparing that mask across chunks
        safely admits common support-constant columns without forcing all such
        datasets down the uncached path.
        """
        if (
            not isinstance(x_support, torch.Tensor)
            or not isinstance(x_query, torch.Tensor)
            or x_support.ndim != 3
            or x_query.ndim != 3
            or x_support.shape[0] != x_query.shape[0]
            or x_support.shape[2] != x_query.shape[2]
            or x_support.shape[1] <= 1
            or self.columns_per_group != 1
            or isinstance(query_rows, bool)
            or not isinstance(query_rows, int)
            or query_rows <= 0
        ):
            return False
        if x_query.shape[1] <= query_rows:
            return False
        with torch.no_grad():
            first = x_support[:, :1]
            support_retained = (x_support[:, 1:] != first).any(dim=1)
            expected: torch.Tensor | None = None
            # Include a short remainder: its retained-feature mask must agree
            # with the cache-building chunk just like every full chunk.
            for start in range(0, x_query.shape[1], query_rows):
                query_retained = (x_query[:, start : start + query_rows] != first).any(
                    dim=1
                )
                signature = support_retained | query_retained
                if expected is None:
                    expected = signature
                elif not torch.equal(signature, expected):
                    return False
            return True

    @staticmethod
    def _validate_inputs(
        x_support: object,
        y_support: object,
        x_query: object,
        *,
        feedforward_token_chunk: object,
        decoder_chunk_size: object,
        feature_attention_row_chunk: object = FULL_FEATURE_ATTENTION_ROWS,
        cache_support: object = False,
        cache_support_to_cpu: object = False,
        use_cached_support: object = False,
        compact_cached_support: object = False,
    ) -> None:
        if not all(
            isinstance(value, torch.Tensor) for value in (x_support, y_support, x_query)
        ):
            raise TypeError("model inputs must be torch tensors")
        assert isinstance(x_support, torch.Tensor)
        assert isinstance(y_support, torch.Tensor)
        assert isinstance(x_query, torch.Tensor)
        if x_support.dtype not in (torch.float32, torch.float64):
            raise TypeError("feature dtype must be float32 or float64")
        if x_query.dtype not in (torch.float32, torch.float64):
            raise TypeError("feature dtype must be float32 or float64")
        if y_support.dtype not in (torch.float32, torch.float64):
            raise TypeError("label dtype must be float32 or float64")
        if x_support.ndim != 3 or x_query.ndim != 3 or y_support.ndim != 2:
            raise ValueError("model inputs have invalid ranks")
        e, s, f = x_support.shape
        if e <= 0 or s <= 0 or f <= 0 or x_query.shape[1] <= 0:
            raise ValueError("model input axes must be nonempty")
        if x_query.shape[0] != e or x_query.shape[2] != f or y_support.shape != (e, s):
            raise ValueError("model input shapes do not agree")
        if x_support.device != x_query.device or x_support.device != y_support.device:
            raise ValueError("model inputs must share a device")
        if x_support.dtype != x_query.dtype:
            raise ValueError("feature tensors must share a dtype")
        if not bool(torch.isfinite(y_support).all()):
            raise ValueError("support labels must be finite")
        if not bool((y_support == torch.trunc(y_support)).all()):
            raise ValueError("support labels must be integral")
        if not bool((y_support >= 0).all()):
            raise ValueError("support labels must be non-negative")
        if decoder_chunk_size is not None and (
            isinstance(decoder_chunk_size, bool)
            or not isinstance(decoder_chunk_size, int)
            or decoder_chunk_size <= 0
        ):
            raise ValueError("decoder_chunk_size must be a positive integer or None")
        if (
            isinstance(feedforward_token_chunk, bool)
            or not isinstance(feedforward_token_chunk, int)
            or feedforward_token_chunk <= 0
        ):
            raise ValueError("feedforward_token_chunk must be a positive integer")
        if (
            isinstance(feature_attention_row_chunk, bool)
            or not isinstance(feature_attention_row_chunk, int)
            or feature_attention_row_chunk <= 0
        ):
            raise ValueError("feature_attention_row_chunk must be a positive integer")
        if (
            not isinstance(cache_support, bool)
            or not isinstance(cache_support_to_cpu, bool)
            or not isinstance(use_cached_support, bool)
            or not isinstance(compact_cached_support, bool)
        ):
            raise TypeError("cache options must be bool")
        if cache_support and use_cached_support:
            raise ValueError("cache options are mutually exclusive")
        if cache_support_to_cpu and not cache_support:
            raise ValueError("CPU offload requires cache_support")
        if compact_cached_support and not use_cached_support:
            raise ValueError("compact cache execution requires use_cached_support")


class _QuantileNetwork(_CASTNetwork):
    """Cross-axis summary model with a direct quantile regression readout."""

    label_encoder_class = RegressionLabelEncoder

    def __init__(
        self,
        config: EXAONETabularConfig,
        regression: RegressionConfig,
        *,
        device=None,
        dtype=None,
        fs_cfg=None,
    ) -> None:
        if fs_cfg is not None:
            raise ValueError("fs_cfg is unavailable for regression")
        if not isinstance(regression, RegressionConfig):
            raise TypeError("regression must be a RegressionConfig")
        super().__init__(
            config,
            output_width=regression.quantile_count,
            decoder_hidden_width=regression.decoder_hidden_width,
            device=device,
            dtype=dtype,
        )
        parameter = next(self.parameters())
        levels = torch.linspace(
            1 / (regression.quantile_count + 1),
            regression.quantile_count / (regression.quantile_count + 1),
            regression.quantile_count,
            device=parameter.device,
            dtype=torch.float32,
        )
        self.register_buffer("quantile_levels", levels)
        self.regression_config = regression
        self.output_width = regression.quantile_count

    @property
    def median_index(self) -> int:
        return self.regression_config.quantile_count // 2

    @staticmethod
    def _validate_inputs(x_support, y_support, x_query, **options) -> None:
        if not all(
            isinstance(value, torch.Tensor) for value in (x_support, y_support, x_query)
        ):
            raise TypeError("model inputs must be torch tensors")
        if x_support.ndim != 3 or x_query.ndim != 3 or y_support.ndim != 2:
            raise ValueError("model inputs have invalid ranks")
        members, rows, width = x_support.shape
        if members < 1 or rows < 1 or width < 1 or x_query.shape[1] < 1:
            raise ValueError("model input axes must be nonempty")
        if (
            x_query.shape[0] != members
            or x_query.shape[2] != width
            or y_support.shape != (members, rows)
        ):
            raise ValueError("model input shapes do not agree")
        if not all(
            value.is_floating_point() for value in (x_support, y_support, x_query)
        ):
            raise TypeError("model inputs must have floating dtypes")
        if not bool(torch.isfinite(y_support).all()):
            raise ValueError("regression targets must be finite")
        chunk = options.get("feedforward_token_chunk")
        if isinstance(chunk, bool) or not isinstance(chunk, int) or chunk <= 0:
            raise ValueError("feedforward_token_chunk must be positive")
        row_chunk = options.get(
            "feature_attention_row_chunk", FULL_FEATURE_ATTENTION_ROWS
        )
        if (
            isinstance(row_chunk, bool)
            or not isinstance(row_chunk, int)
            or row_chunk <= 0
        ):
            raise ValueError("feature_attention_row_chunk must be positive")


class EXAONETabularBackbone(TabModel):
    """Encode each cell and support label, then alternate attention over rows and features."""

    component_paths = {
        "feature_encoder": "network.feature_encoder",
        "icl_predictor": "network.transformer",
        "head": "network.transformer.classification_heads.standard",
    }
    supports_input_grad = True
    config_class = EXAONETabularConfig

    def __init__(self, config):
        super().__init__(config)
        if config.task == "classification":
            self.network = _CASTNetwork(config)
        else:
            self.network = _QuantileNetwork(
                config,
                RegressionConfig(
                    quantile_count=config.quantile_count,
                    decoder_hidden_width=config.decoder_hidden_width,
                ),
            )

    def _context_buffers(self):
        # Packed projections and per-call query caches are built lazily. Only the
        # released buffers (attention scales and quantile levels) identify this fit.
        for module in self.modules():
            for name, tensor in module.named_buffers(recurse=False):
                if name not in module._non_persistent_buffers_set:
                    yield tensor

    def _episode(self, x, y, *, embeddings):
        n = y.size(1)
        # CAST projects FP32 inputs to the checkpoint dtype at its encoder boundary.
        # Ambient autocast would widen layer normalization before the next attention.
        with torch.autocast(x.device.type, enabled=False):
            return self.network(
                x[:, :n].float(),
                y.float(),
                x[:, n:].float(),
                feedforward_token_chunk=524288,
                embeddings=embeddings,
            )

    def forward(self, x, y_context):
        return self._episode(x, y_context, embeddings=True)

    @classmethod
    def from_native_checkpoint(cls, path, **options):
        from safetensors.torch import load_file

        config = cls.config_class(
            **{"task": getattr(cls, "task", "classification"), **options}
        )
        head = cls(config)
        state = load_file(str(path))
        if config.task == "regression" and not torch.equal(
            state.get("quantile_levels", torch.empty(0)), head.network.quantile_levels
        ):
            raise ValueError(
                "Checkpoint does not contain the EXAONE regression quantile grid"
            )
        head.network.load_state_dict(state, strict=True)
        return head

    @classmethod
    def from_native_checkpoint_on_device(
        cls, path, *, device, compute_dtype=None, **options
    ):
        head = cls.from_native_checkpoint(path, **options)
        default = "float16" if torch.device(device).type == "cuda" else "float32"
        dtype = {
            "float16": torch.float16,
            "float32": torch.float32,
            "bfloat16": torch.bfloat16,
        }[compute_dtype or default]
        if torch.device(device).type == "cpu" and dtype == torch.float16:
            dtype = torch.float32
        # Quantile levels retain their published FP32 grid on every device.
        for module in (
            head.network.feature_encoder,
            head.network.label_encoder,
            head.network.transformer,
        ):
            module.to(device=device, dtype=dtype)
        return head.to(device)


class _EXAONEHead(CachedSupportMixin, EXAONETabularBackbone):
    supports_member_scores = True
    tensor_query_requires = {"preprocessing": {"backend": "torch"}}
    row_embedding_site = ("network.transformer.classification_heads.standard", 0)
    classification_output = "logits"
    regression_output = "quantiles"
    icl_layer_path = "network.transformer.layers"
    feature_embedding_site = FeatureSite(
        "network.transformer.layers.0", grouped=True, suffix_tokens=1
    )

    def _icl_rows(self, state):
        return state[:, :, -1]

    def output_levels(self, width, device):
        return self.network.quantile_levels

    def forward(self, x, y_context):
        return self._episode(x, y_context, embeddings=False)

    def encode_support(self, support, labels):
        if not self.network.can_cache_support(support.float()):
            raise ValueError("CAST feature selection may depend on the query. Use forward_tables instead.")
        net = self.network.for_replay()
        return support, labels, net.encode_group(support, labels)

    def decode_query(self, query, state):
        support, labels, layers = state
        return self.network.for_replay().decode_group(support, labels, query, layers)

    def prepare_support(
        self, x, y, *, categorical_columns=None, recipe=None, **options
    ):
        recipe = resolve_view_recipe(recipe, self.config.member_transforms)
        from .processing_exaone_tabular import prepare_support

        return prepare_support(self, x, y, categorical_columns, recipe, **options)


class EXAONETabularForTabClassification(_EXAONEHead):
    task = "classification"


class EXAONETabularForTabRegression(_EXAONEHead):
    task = "regression"

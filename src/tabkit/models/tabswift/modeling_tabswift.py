# Adapted from MIT-licensed TabSwift and TabArena; see NOTICE.
"""Native row projection, gated ICL encoder and task heads for TabSwift."""

import torch
from torch import nn
from torch.nn import functional as F

from ...activation_offload import MemoryEstimator
from ...batching import chunk_memory_limit, cuda_available_bytes, predict_chunks
from ...context import PreparedContext, icl_cache_mode
from ...modeling_utils import SupportSetPredictionMixin, TabModel
from ...nn.attention import (
    DEFAULT_FP8_MIN_CONTEXT,
    configure_attention_layer,
    sdpa_with_flattened_batch,
)
from ...nn.kv_cache import KVCacheEntry, prepare_context_kv
from ...nn.readout import MLPReadout, hierarchical_probabilities
from ...nn.transformer import zero_residual_projections
from .configuration_tabswift import TabSwiftConfig


class GatedAttention(nn.MultiheadAttention):
    def __init__(self, width, config):
        super().__init__(width, config.icl_nhead, config.dropout, batch_first=True)
        self.backend = "sdpa"
        self.fp8_min_context = DEFAULT_FP8_MIN_CONTEXT
        self.kv_cache_dtype = "native"
        self.query_chunk_size = 256
        self.headwise = config.use_headwise_gate
        if self.headwise or config.use_elementwise_gate:
            self.attn_gate = nn.Linear(
                width, self.num_heads if self.headwise else width
            )
        else:
            self.attn_gate = None

    def project_support(self, rows):
        width = rows.size(-1)
        kv = F.linear(rows, self.in_proj_weight[width:], self.in_proj_bias[width:])
        return tuple(
            t.unflatten(-1, (self.num_heads, self.head_dim)).transpose(1, 2)
            for t in kv.chunk(2, dim=-1)
        )

    def forward(
        self, x, support_length, *, cached_kv=None, store=None, cache_mode="kv"
    ):
        batch, length, width = x.shape
        heads = self.num_heads
        # Match the packed, single-matrix QKV projection used by the release.
        projected = F.linear(x, self.in_proj_weight, self.in_proj_bias)
        q, k, v = projected.unflatten(-1, (3, width)).movedim(-2, 0).contiguous()
        q, k, v = (
            t.view(batch, length, heads, self.head_dim).transpose(1, 2)
            for t in (q, k, v)
        )
        gate = None
        if self.attn_gate is not None:
            gate_width = 1 if self.headwise else self.head_dim
            gate = (
                self.attn_gate(x).view(batch, length, heads, gate_width).transpose(1, 2)
            )

        output = x.new_empty(x.shape)
        keys, values = (
            cached_kv[:2]
            if cached_kv is not None
            else (k[..., :support_length, :], v[..., :support_length, :])
        )
        entry = KVCacheEntry(*cached_kv) if cached_kv is not None else KVCacheEntry()
        if store is not None and cache_mode == "kv":
            (keys, values), retained = prepare_context_kv(
                (keys.contiguous(), values.contiguous()),
                self.kv_cache_dtype,
                row_dim=-2,
                site="tabswift.icl.rows",
            )
            entry.key, entry.value = retained
        for rows in (slice(0, support_length), slice(support_length, length)):
            if rows.start == rows.stop:
                continue
            result = sdpa_with_flattened_batch(
                q[..., rows, :],
                keys,
                values,
                dropout_p=self.dropout if self.training else 0.0,
                backend=self.backend,
                site="tabswift.icl.rows",
                readout=self,
                query_chunk_size=self.query_chunk_size,
                fp8_min_context=self.fp8_min_context,
                calibration_rows=support_length if rows.start == 0 else 0,
                scale_cache=entry,
            )
            if gate is not None:
                result = result * torch.sigmoid(gate[..., rows, :])
            output[:, rows] = self.out_proj(
                result.transpose(1, 2).reshape(batch, -1, width)
            )
        if store is not None:
            if cache_mode == "repr":
                store.append(
                    (x,) if entry.query_scale is None else (x, entry.query_scale)
                )
            else:
                store.append(entry.as_tuple())
        return output


class GatedBlock(nn.TransformerEncoderLayer):
    def __init__(self, width, config):
        super().__init__(
            width,
            config.icl_nhead,
            width * config.ff_factor,
            config.dropout,
            config.activation,
            norm_first=config.norm_first,
            batch_first=True,
        )
        del self.self_attn
        self.attn = GatedAttention(width, config)
        zero_residual_projections(self.attn.out_proj, self.linear2)

    def forward(
        self, x, support_length, *, cached_kv=None, store=None, cache_mode="kv"
    ):
        output = self.attn(
            self.norm1(x) if self.norm_first else x,
            support_length,
            cached_kv=cached_kv,
            store=store,
            cache_mode=cache_mode,
        )
        x = x + self.dropout1(output)
        if self.norm_first:
            return x + self._ff_block(self.norm2(x))
        x = self.norm1(x)
        return self.norm2(x + self._ff_block(x))


class SwiftEncoder(nn.Module):
    def __init__(self, width, config):
        super().__init__()
        self.register_tokens = config.register_tokens
        self.blocks = nn.ModuleList(
            GatedBlock(width, config) for _ in range(config.icl_num_blocks)
        )
        if self.register_tokens:
            # Released weights replace all registers. Preserve the reference's
            # RNG state for the randomized wide-table SVD at fit time.
            with torch.random.fork_rng(devices=[]):
                self.register_token_values = nn.Parameter(
                    torch.empty(self.register_tokens, width)
                )
                nn.init.normal_(self.register_token_values, std=0.02)

    def forward(self, rows, support_length, *, store=None, cache_mode="kv"):
        if self.register_tokens:
            registers = self.register_token_values.expand(rows.shape[0], -1, -1)
            rows = torch.cat((registers, rows), dim=1)
        for block in self.blocks:
            rows = block(
                rows,
                support_length + self.register_tokens,
                store=store,
                cache_mode=cache_mode,
            )
        return rows


def _regression_batch_size(rows):
    if not rows.is_cuda:
        return len(rows)
    budget = min(chunk_memory_limit(rows.device), cuda_available_bytes(rows.device))
    return min(len(rows), MemoryEstimator.estimate_batch_size(
        rows.size(1), budget / (1 << 20), "tf_icl", include_inputs=False,
    ))


class SwiftICL(nn.Module):
    def __init__(self, width, config):
        super().__init__()
        self.max_classes = config.max_classes
        self.tf_icl = SwiftEncoder(width, config)
        if config.norm_first:
            self.ln = nn.LayerNorm(width)
        self.y_encoder = nn.Linear(1, width)
        self.y_encoder_reg = nn.Linear(1, width)
        self.decoder = MLPReadout(width, self.max_classes)
        self.reg_decoder = MLPReadout(width, 1)

    def _decode(self, rows, targets, regression):
        length = targets.shape[1]
        encoder = self.y_encoder_reg if regression else self.y_encoder
        decoder = self.reg_decoder if regression else self.decoder
        encoded = rows[:, :length] + encoder(targets.to(rows.dtype).unsqueeze(-1))
        # OOM retries re-use the input tensors, so keep the original rows intact.
        hidden = self.tf_icl(torch.cat((encoded, rows[:, length:]), dim=1), length)
        if hasattr(self, "ln"):
            hidden = self.ln(hidden)
        return decoder(hidden)[:, self.tf_icl.register_tokens + length :]

    def prefill(self, rows, targets, regression, cache_mode):
        encoder = self.y_encoder_reg if regression else self.y_encoder
        support = rows + encoder(targets.to(rows.dtype).unsqueeze(-1))
        cache = []
        self.tf_icl(support, targets.shape[1], store=cache, cache_mode=cache_mode)
        return cache

    def query(self, rows, cache, regression, cache_mode):
        for block, state in zip(self.tf_icl.blocks, cache, strict=True):
            kv = (
                (*block.attn.project_support(state[0]), *state[1:])
                if cache_mode == "repr"
                else state
            )
            rows = block(rows, 0, cached_kv=kv)
        if hasattr(self, "ln"):
            rows = self.ln(rows)
        return (self.reg_decoder if regression else self.decoder)(rows)

    def _regression(self, rows, targets, use_amp):
        def predict(r, y):
            with torch.autocast("cuda", enabled=use_amp and r.is_cuda):
                return self._decode(r, y, regression=True)

        if self.training or torch.is_grad_enabled():
            return predict(rows, targets)
        parts = list(predict_chunks(
            lambda part: predict(rows[part], targets[part]),
            rows=len(rows), batch_size=_regression_batch_size(rows), device=rows.device,
            retry_if=lambda error: isinstance(error, torch.OutOfMemoryError),
        ))
        return parts[0] if len(parts) == 1 else torch.cat(parts).to(rows.dtype)

    @staticmethod
    def class_count(targets):
        counts = {len(y.unique()) for y in targets}
        if len(counts) != 1:
            raise ValueError("TabSwift batches must have the same number of classes")
        return counts.pop()

    def _classify(self, rows, targets, count):
        # The reference classification forward always uses CUDA autocast on CUDA.
        with torch.autocast("cuda", enabled=rows.is_cuda and not self.training):
            return self._decode(rows, targets, regression=False)[..., :count]

    def _predict_node(self, rows, labels, width):
        # The release fixes the node temperature independently of the final logits.
        return (self._classify(rows, labels, width) / 0.9).softmax(-1)

    def forward(
        self, rows, targets, *, regression, return_logits, temperature, use_amp
    ):
        if regression:
            return self._regression(rows, targets, use_amp)
        count = self.class_count(targets)
        if count <= self.max_classes:
            logits = self._classify(rows, targets, count)
            return logits if return_logits else (logits / temperature).softmax(-1)
        probabilities = torch.stack(
            [
                hierarchical_probabilities(
                    r,
                    y,
                    num_classes=count,
                    max_classes=self.max_classes,
                    predict=self._predict_node,
                )
                for r, y in zip(rows, targets, strict=True)
            ]
        )
        return (
            temperature * (probabilities + 1e-6).log()
            if return_logits
            else probabilities
        )


class TabSwiftNetwork(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.max_dim = config.max_dim
        width = config.embed_dim * config.row_num_cls
        self.x_linear = nn.Linear(config.proj_dim, width)
        self.icl_predictor = SwiftICL(width, config)

    def encode_rows(self, x):
        features = x.shape[-1]
        if not 0 < features <= self.max_dim:
            raise ValueError(f"TabSwift expects 1 to {self.max_dim} encoded features")
        # The published estimator casts its ICL encoder, but not the row projection.
        with torch.autocast(x.device.type, enabled=False):
            scaled = x / (features / self.max_dim)
            return self.x_linear(F.pad(scaled, (0, self.max_dim - features)))

    def forward(self, x, y, **options):
        return self.icl_predictor(self.encode_rows(x), y, **options)


class TabSwiftBackbone(TabModel):
    component_paths = {
        "feature_encoder": "network.x_linear",
        "icl_predictor": "network.icl_predictor",
        "head": {
            "classification": "network.icl_predictor.decoder",
            "regression": "network.icl_predictor.reg_decoder",
        },
    }
    config_class = TabSwiftConfig
    supports_input_grad = True
    icl_layer_path = "network.icl_predictor.tf_icl.blocks"
    attention_readouts = {"last_icl": icl_layer_path + ".-1.attn"}

    @property
    def icl_prefix_tokens(self):
        return self.network.icl_predictor.tf_icl.register_tokens

    def __init__(self, config):
        super().__init__(config)
        self.network = TabSwiftNetwork(config.network_config())
        for block in self.network.icl_predictor.tf_icl.blocks:
            # The reference uses PyTorch SDPA even if the machine has FlashAttention 3.
            configure_attention_layer(block.attn, config)
            if block.attn.backend == "native":
                block.attn.backend = "sdpa"

    @classmethod
    def from_native_checkpoint(cls, path, **options):
        payload = torch.load(path, map_location="cpu", weights_only=True)
        cfg = cls.config_class(
            task=getattr(cls, "task", "classification"),
            architecture=payload["config"],
            **options,
        )
        return cls._from_network_state(cfg, payload["state_dict"])

    def forward(self, x, y):
        return self.network.encode_rows(x)[:, y.shape[1] :]


class _TabSwiftHead(SupportSetPredictionMixin, TabSwiftBackbone):
    tensor_query_requires = {}
    supports_member_cache = True

    def _cache_mode(self, requested):
        attention = self.network.icl_predictor.tf_icl.blocks[0].attn
        return icl_cache_mode(requested, attention.num_heads, kv_dtype=attention.kv_cache_dtype)

    def _cached_rows(self, values, *, labels=None, layers=None, mode):
        rows = self.network.encode_rows(values)
        predictor = self.network.icl_predictor
        regression = self.task == "regression"
        amp = self.config.use_amp if regression else not self.training
        with torch.autocast("cuda", enabled=rows.is_cuda and amp):
            if labels is not None:
                return predictor.prefill(rows, labels, regression, mode)
            return predictor.query(rows, layers, regression, mode)

    def encode_support(self, support, labels, *, cache_mode="auto"):
        mode = self._cache_mode(cache_mode)
        count = None
        if self.task == "classification":
            count = self.network.icl_predictor.class_count(labels)
            if count > self.network.icl_predictor.max_classes:
                raise ValueError("Use forward_tables for hierarchical TabSwift classification")
        return mode, count, self._cached_rows(support, labels=labels, mode=mode)

    def decode_query(self, query, state):
        mode, count, layers = state
        scores = self._cached_rows(query, layers=layers, mode=mode)
        return scores if count is None else scores[..., :count]

    def forward(self, x, y, *, return_logits=True, temperature=0.9):
        return self.network(
            x,
            y,
            regression=self.task == "regression",
            return_logits=return_logits,
            temperature=temperature,
            use_amp=self.config.use_amp,
        )

    def prepare_support(
        self, x_context, y_context, *, categorical_columns=None, **options
    ):
        from .processing_tabswift import TabSwiftSupport

        state = TabSwiftSupport(
            self, x_context, y_context, categorical_columns, **options
        )
        return PreparedContext(state, kind="support", rows=len(x_context), owner=self)

    @torch.no_grad()
    def prepare_context(
        self,
        x_context,
        y_context,
        *,
        categorical_columns=None,
        stream_from_cpu=False,
        cache_mode="auto",
        **options,
    ):
        from .processing_tabswift import TabSwiftSupport

        state = TabSwiftSupport(
            self, x_context, y_context, categorical_columns, **options
        )
        mode = self._cache_mode(cache_mode)
        kind = state.build_cache(stream_from_cpu, mode)
        return PreparedContext(state, kind=kind, rows=len(x_context), owner=self)


class TabSwiftForTabClassification(_TabSwiftHead):
    row_embedding_site = ("network.icl_predictor.decoder", 0)
    classification_output = "logits"
    task = "classification"


class TabSwiftForTabRegression(_TabSwiftHead):
    row_embedding_site = ("network.icl_predictor.reg_decoder", 0)
    regression_output = "mean"
    task = "regression"

"""FirePFN's frozen Kumo encoder, bidirectional support backbone and query decoder."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from ...context import PreparedContext, icl_cache_content
from ...modeling_outputs import FeatureSite, record_attention_heads
from ...modeling_utils import TabModel
from ...nn._backends import configure_operators
from ...nn.attention import attend_table, configured_group_backend
from .._member_icl import MaskedSupportMixin, ProjectedCacheNetwork
from .._table_views import with_table_views
from ..kumo.layers import RowEmbedding
from .configuration_firepfn import FirePFNConfig
from .layers import SupportBlock


def _normalize(x, n, cache):
    """Fit the encoder's second normalization and two-pass bounds on support only."""
    x = x.float()
    if n:
        support = x[..., :n, :]
        valid = support.isfinite()

        def moments(values, mask, correction):
            count = mask.sum(-2, keepdim=True).clamp_min(1)
            mean = values.masked_fill(~mask, 0).sum(-2, keepdim=True) / count
            ss = (values - mean).masked_fill(~mask, 0).square().sum(-2, keepdim=True)
            return mean, (ss / (count - correction).clamp_min(1)).clamp_min(1e-12).sqrt()

        mean, std = moments(support, valid, 0)
        scale = std + 1e-6
        z = ((support - mean) / scale).clamp(-100, 100)
        center, spread = moments(z, valid, 1)
        center, spread = moments(z, valid & ((z - center).abs() <= 4 * spread), 1)
        lo, hi = center - 4 * spread, center + 4 * spread
        if cache is not None:
            cache["normalization"] = mean, scale, lo, hi
    else:
        mean, scale, lo, hi = cache["normalization"]
    z = ((x - mean) / scale).clamp(-100, 100)
    margin = z.abs().log1p()
    return z.clamp(lo - margin, hi + margin)


class CrossAttention(nn.Module):
    """Independent query rows attend to the support, optionally retrieving target moments."""

    def __init__(self, config, *, moments=False):
        super().__init__()
        width = config.width
        self.heads = config.num_heads
        self.norm_q = nn.LayerNorm(width)
        self.norm_kv = nn.LayerNorm(width)
        self.q_proj = nn.Linear(width, width)
        self.k_proj = nn.Linear(width, width)
        self.len_temp_alpha = nn.Parameter(torch.full((self.heads,), 1 / math.log(1024)))
        self.moments = moments
        if not moments:
            self.v_proj = nn.Linear(width, width)
            self.out_proj = nn.Linear(width, width)
        self.backend = configured_group_backend(config, "icl", native="sdpa")
        self.site = "firepfn.icl.moments" if moments else "firepfn.icl.rows"
        self.chunk = config.attention_chunk_size

    def project(self, context):
        hidden = self.norm_kv(context)
        key = self.k_proj(hidden).unflatten(-1, (self.heads, -1))
        if self.moments:
            return key
        return key, self.v_proj(hidden).unflatten(-1, (self.heads, -1))

    def forward(self, query, projections, targets=None, *, row_shifts=None):
        q = self.q_proj(self.norm_q(query)).unflatten(-1, (self.heads, -1))
        k = projections if self.moments else projections[0]
        scale = math.log(max(2, min(200_000, k.size(-3))))
        q = q * (self.len_temp_alpha * scale).to(q.dtype).unsqueeze(-1)
        if self.moments:
            values = torch.stack((targets, targets.square()), -1).unsqueeze(-2)
            # An aligned value width keeps the FP32 retrieval on memory-efficient SDPA.
            v = F.pad(values, (0, 6)).expand(*k.shape[:-1], 8)
            with torch.autocast(q.device.type, enabled=False):
                out = self._attend(q.float(), k.float(), v.float())[..., :2].mean(-2)
            mean, second = out.split(1, -1)
            return mean, (second - mean.square()).clamp_min(1e-6).sqrt()
        # Only the readout needs the original support order. Prediction uses the cached keys unchanged.
        keys = k if row_shifts is None else torch.stack(
            [part.roll(shift, 0) for part, shift in zip(k, row_shifts, strict=True)]
        )
        record_attention_heads(self, q, keys, backend=self.backend, rows_first=True)
        return query + self.out_proj(self._attend(q, k, projections[1]).flatten(-2))

    def _attend(self, q, k, v):
        return attend_table(self.backend, q, k, v, site=self.site, chunk_size=self.chunk)


class QuantileHead(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.norm = nn.LayerNorm(config.width)
        self.fc1 = nn.Linear(config.width + 2, config.hidden_size)
        self.fc2 = nn.Linear(config.hidden_size, 999)

    def forward(self, hidden, mean, std):
        with torch.autocast(hidden.device.type, enabled=False):
            x = torch.cat((self.norm(hidden.float()), mean, std), -1)
            residual = self.fc2(F.gelu(self.fc1(x)))
            return (mean + std * residual).sort(-1).values


class FirePFNNetwork(ProjectedCacheNetwork):
    def __init__(self, config):
        super().__init__()
        width = config.width
        self.regression = config.task == "regression"
        self.table_encoder = RowEmbedding(config).requires_grad_(False)
        for col in self.table_encoder.col_blocks:
            col.inducing_block.attn.sdpa.query_scaling.length_cap = 100_000 if self.regression else 65_536
        self.blocks = nn.ModuleList(SupportBlock(config, kind) for kind in config.layer_pattern)
        self.norm_f = nn.LayerNorm(width)
        self.context_proj = nn.Linear(width, width)
        self.query_proj = nn.Linear(width, width)
        self.query_layers = nn.ModuleList([CrossAttention(config)])
        if self.regression:
            self.col_label = nn.Linear(1, width)
            self.task = nn.Parameter(torch.zeros(width))
            self.retrieval = CrossAttention(config, moments=True)
            self.head = QuantileHead(config)
        else:
            self.col_y_encoder = nn.Linear(10, width)
            self.head = nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, 10))

    def _support(self, rows, y):
        if self.regression:
            rows = rows + self.col_label(10 * torch.tanh(y[..., None] / 10)) + self.task
        else:
            rows = rows + self.col_y_encoder(F.one_hot(y.long(), 10).float())
        shape = rows.shape
        rows = rows.reshape(-1, *shape[-2:])
        for block in self.blocks:
            rows = block(rows)
        return self.context_proj(self.norm_f(rows.reshape(shape)))

    def _project(self, context):
        return (
            self.query_layers[0].project(context),
            self.retrieval.project(context) if self.regression else None,
        )

    def forward(
        self, x, y_context, categorical_mask=None, *, cache=None, cache_content="repr", embeddings=False
    ):
        n = y_context.size(-1)
        x = _normalize(x, n, cache)
        # The release sends ordinal codes through the numeric Fourier path.
        mask = x.new_zeros((*x.shape[:-2], x.size(-1)), dtype=torch.bool)
        rows = self.table_encoder(x, y_context, mask, cache=cache).float()
        if n:
            context = self._support(rows[..., :n, :], y_context)
            state = context if cache_content == "repr" else self._project(context)
            if cache is not None:
                cache["context"] = state
                if self.regression:
                    cache["targets"] = y_context
                if n == x.size(-2):
                    return
        else:
            state = cache["context"]
            if self.regression:
                y_context = cache["targets"]
        kv, retrieval = self._project(state) if cache_content == "repr" else state
        query = rows[..., n:, :]
        query = self.query_proj(query + self.task if self.regression else query)
        shifts = cache.get("readout_shifts") if cache is not None else None
        hidden = self.query_layers[0](query, kv, row_shifts=shifts)
        if embeddings:
            return hidden
        if self.regression:
            return self.head(hidden, *self.retrieval(query, retrieval, y_context))
        logits = self.head(hidden)
        return logits - logits.mean(-1, keepdim=True)


def _network_state(state, network):
    """Reverse the published Kumo renaming and flatten the per-mixer namespaces."""
    weights = {}
    for name, tensor in state.items():
        if name.startswith("table_encoder."):
            name = name.replace("readout_tokens", "readout_token").replace(".cell.", ".cell_embedding.")
            name = name.replace(".kv_norm.", ".key_value_norm.").replace(".qkv.", ".attn.qkv_lin.")
            name = name.replace(".out.", ".attn.out_lin.").replace(".out_norm.", ".norm.")
            name = name.replace(".query_scaling.", ".attn.sdpa.query_scaling.")
        else:
            name = name.removeprefix("backbone.").removeprefix("reg.")
            name = name.replace("decoder.", "head.").replace(".mixer.deltanet.gdn.", ".mixer.")
            name = name.replace("cross_attn.", "query_layers.0.")
            name = name.replace(".mixer.ssm.", ".mixer.").replace(".mixer.attn.", ".mixer.")
        weights[name] = tensor
    for name, tensor in network.state_dict().items():
        if name.endswith(".inv_freq"):
            weights[name] = tensor
    return weights


class FirePFNBackbone(TabModel):
    config_class = FirePFNConfig
    supports_input_grad = True
    supports_missing_values = True
    component_paths = {
        "row_encoder": "network.table_encoder", "icl_layers": "network.blocks",
        "icl_predictor": "network.query_layers.0", "head": "network.head",
    }

    def __init__(self, config):
        super().__init__(config)
        self.network = FirePFNNetwork(config)
        configure_operators(self.network, config)

    def forward(self, x, y_context):
        return self.network(x, y_context, embeddings=True)


class _FirePFNHead(MaskedSupportMixin, FirePFNBackbone):
    supports_member_scores = True
    supports_member_cache = True
    row_embedding_site = ("network.head", 0)
    feature_embedding_site = FeatureSite("network.table_encoder.col_blocks.-1", columns_first=True)
    # The six support mixers never see queries. Only this layer exposes query states.
    icl_layer_path = "network.query_layers"
    attention_readouts = {"last_icl": icl_layer_path + ".-1"}

    @classmethod
    def from_native_checkpoint(cls, path, **options):
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        if ckpt.get("format") != "firepfn-v1":
            raise ValueError("Expected a FirePFN release checkpoint")
        release = ckpt["config"]
        regression = release.get("regression_head") == "quantiles"
        if regression != (cls.task == "regression"):
            raise ValueError(f"Expected a FirePFN {cls.task} checkpoint")
        config = cls.config_class(task=cls.task, **options)
        if tuple(release["layer_pattern"]) != config.layer_pattern or release["emsize"] != config.width:
            raise ValueError("FirePFN checkpoint architecture disagrees with the configuration")
        model = cls(config)
        model.network.load_state_dict(_network_state(ckpt["state_dict"], model.network), strict=True)
        return model.eval()

    def forward(self, x, y_context):
        return self.network(x, y_context)

    def _cache_content(self, requested):
        return icl_cache_content(requested, self.config.num_heads)

    @torch.no_grad()
    @with_table_views
    def prepare_context(self, x, y, *, categorical_columns=None, stream_from_cpu=False, cache_content="auto"):
        from .processing_firepfn import prepare

        state = prepare(self, x, y, categorical_columns, stream_from_cpu, self._cache_content(cache_content))
        return PreparedContext(state, kind=state.cache_content, rows=len(x), owner=self)

    @torch.no_grad()
    def predict(self, task, **options):
        from .processing_firepfn import prepare

        if self.config.preprocessing is not None:
            with self.prepare_context(
                task.x_context, task.y_context, categorical_columns=task.categorical_columns
            ) as context:
                return context.predict(task.x_query, **options)
        state = prepare(self, task.x_context, task.y_context, task.categorical_columns, False, None)
        return state.predict_once(task.x_query, **options)


class FirePFNForTabClassification(_FirePFNHead):
    task = "classification"
    classification_output = "logits"
    class_capacity = 10


class FirePFNForTabRegression(_FirePFNHead):
    task = "regression"
    supports_distribution = True
    regression_output = "quantiles"

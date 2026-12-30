"""LimiX-2-1016 prediction layers, adapted from StableAI LimiX (see NOTICE)."""

import torch
from torch import nn
from torch.nn import functional as F

from ...compilation import compile_region
from ...nn.rmsnorm import RMSNorm, rms_norm


class _LimiXNorm(RMSNorm):
    """The release accumulates in FP32 and writes back to the input dtype."""

    def forward(self, x):
        return rms_norm(
            x, self.weight, self.eps, backend=self.rmsnorm_backend, output_dtype=x.dtype
        )


def norm(width, affine=True):
    return _LimiXNorm(width, eps=1e-5, elementwise_affine=affine)


class FeatureEmbedding(nn.Module):
    """Normalize on support rows, embed scalar cells, then fuse adjacent pairs."""

    def __init__(self, width):
        super().__init__()
        half = width // 2
        self.mask_embedding = nn.Embedding(1, width)
        self.numeric_mlp = nn.Sequential(
            nn.Linear(1, half),
            norm(half),
            nn.ReLU(),
            nn.Linear(half, width),
            norm(width),
            nn.ReLU(),
        )
        self.fusion_network = nn.Sequential(
            nn.Linear(2 * width, width),
            norm(width),
            nn.ReLU(),
            nn.Linear(width, width),
            norm(width),
        )

    @staticmethod
    def _statistics(support):
        count = (~support.isnan()).sum(1, keepdim=True).clamp_min(1)
        fill = support.nansum(1, keepdim=True) / count
        support = torch.where(support.isfinite(), support, fill)
        count = (~support.isnan()).sum(1, keepdim=True).clamp_min(1)
        mean = support.nansum(1, keepdim=True) / count
        std = (
            (mean - support).square().nansum(1, keepdim=True) / (count - 1)
        ).sqrt() + 1e-20
        if support.size(1) == 1:
            std = torch.ones_like(std)
        return fill, mean, std

    def forward(self, x, support_rows, *, store=None, cache=None):
        x = F.pad(x, (0, x.size(-1) % 2)).unflatten(-1, (-1, 2))
        missing = x.isnan()
        if cache is None:
            fill, mean, std = self._statistics(x[:, :support_rows])
        else:
            fill, mean, std, scale = cache["statistics"]
        x = ((torch.where(x.isfinite(), x, fill) - mean) / std).clamp(-100, 100)
        if cache is None:
            valid = ~(x[:, :support_rows] == x[:, :1]).all(1, keepdim=True)
            scale = (2 / valid.sum(-1, keepdim=True).clamp_min(1)).sqrt()
            if store is not None:
                store["statistics"] = (fill, mean, std, scale)
        x = x * scale
        missing = missing | x.isnan()
        cells = self.numeric_mlp(x.masked_fill(missing, 0).unsqueeze(-1))
        cells = torch.where(missing.unsqueeze(-1), self.mask_embedding.weight[0], cells)
        return self.fusion_network(cells.flatten(-2))


class Attention(nn.Module):
    """Length-scaled multi-head SDPA shared by the row and feature routes."""

    def __init__(self, width, heads, *, feature=False):
        super().__init__()
        self.heads = heads
        self.temp_bound, self.base_bound = (0.4, 1.0) if feature else (0.5, 5.0)
        self.q_proj = nn.Linear(width, width)
        self.k_proj = nn.Linear(width, width)
        self.v_proj = nn.Linear(width, width)
        self.q_norm = norm(width // heads)
        self.k_norm = norm(width // heads)
        self.scale_linear = nn.Linear(1, heads)

    def forward(self, queries, context, *, kv=None, store=None):
        query = self.q_norm(self.q_proj(queries).unflatten(-1, (self.heads, -1)))
        if kv is None:
            key = self.k_norm(self.k_proj(context).unflatten(-1, (self.heads, -1)))
            value = self.v_proj(context).unflatten(-1, (self.heads, -1))
            if store is not None:
                store.append((key, value))
        else:
            key, value = kv
        temp = (
            self.temp_bound
            / 2
            * torch.tanh((2 / self.temp_bound) * self.scale_linear.weight)
            + self.temp_bound / 2
        )
        base = (
            self.base_bound
            / 2
            * torch.tanh((self.scale_linear.bias * 2) / self.base_bound)
            + self.base_bound / 2
        )
        log_n = (
            torch.tensor(float(key.size(1)), device=query.device)
            .log()
            .to(query)
            .reshape(1, 1)
        )
        scale = ((temp @ log_n).flatten() + 1) * base.to(query)
        query = query * scale.view(1, 1, -1, 1)
        out = F.scaled_dot_product_attention(
            query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2)
        )
        return out.transpose(1, 2).flatten(-2)


class SwiGLU(nn.Module):
    def __init__(self, width, hidden):
        super().__init__()
        self.gate_proj = nn.Linear(width, hidden)
        self.up_proj = nn.Linear(width, hidden)
        self.down_proj = nn.Linear(hidden, width)

    @compile_region
    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class LimiXV2Layer(nn.Module):
    """Row attention over support, separate X/Y FFNs, then within-row attention."""

    def __init__(self, config):
        super().__init__()
        d, h, t = config.width, config.heads, config.target_tokens
        self.tokens = t
        self.x_row = Attention(d, h)
        self.y_row = Attention(t * d, t * h)
        self.x_row_out = nn.Linear(d, d)
        self.y_row_out = nn.Linear(t * d, t * d)
        self.x_ffn = SwiGLU(d, config.ffn_width)
        self.y_ffn = SwiGLU(t * d, t * config.ffn_width)
        self.x_feature = Attention(d, h, feature=True)
        self.y_feature = Attention(d, h, feature=True)
        self.x_feature_out = nn.Linear(d, d)
        self.y_feature_out = nn.Linear(t * d, t * d)
        self.norm = norm(d, False)

    def forward(self, cells, support_rows, *, kv=None, store=None):
        batch, rows, _, width = cells.shape
        features, targets = cells[:, :, : -self.tokens], cells[:, :, -self.tokens :]
        x = self.norm(features).transpose(1, 2).reshape(-1, rows, width)
        y = self.norm(targets).flatten(-2)
        layer_cache = [] if store is not None else None
        x = self.x_row_out(self.x_row(x, x[:, :support_rows], kv=None if kv is None else kv[0], store=layer_cache))
        y = self.y_row_out(self.y_row(y, y[:, :support_rows], kv=None if kv is None else kv[1], store=layer_cache))
        if store is not None:
            store.append(layer_cache)
        features = (
            self.norm(x.reshape(batch, -1, rows, width).transpose(1, 2)) + features
        )
        targets = self.norm(y.reshape_as(targets)) + targets
        features = self.norm(self.x_ffn(self.norm(features))) + features
        targets = (
            self.norm(self.y_ffn(self.norm(targets).flatten(-2)).reshape_as(targets))
            + targets
        )

        # Both routes read this same pre-update feature representation.
        x = self.norm(features).flatten(0, 1)
        y = self.norm(targets).flatten(0, 1)
        x_update = self.x_feature_out(self.x_feature(x, torch.cat((x, y), dim=1)))
        y_update = self.y_feature_out(self.y_feature(y, x).flatten(1))
        return torch.cat(
            (
                self.norm(x_update.reshape_as(features)) + features,
                self.norm(y_update.reshape_as(targets)) + targets,
            ),
            dim=2,
        )

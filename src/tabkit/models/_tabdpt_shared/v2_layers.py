"""Released TabDPT 1.2 and 1.3 transformer layers."""

import math

import torch
from torch import nn
from torch.nn import LayerNorm, Linear

from ...modeling_outputs import record_query_layer
from ...nn.rmsnorm import rms_norm
from ...nn.swiglu import packed_swiglu
from .attention import TabDPTRowLayer
from .utils import flash_context, normalized_rows


class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-8):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normalized = rms_norm(x.float(), eps=self.eps)
        return normalized.to(x.dtype) * self.weight


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, ff_dim: int, bias: bool = False):
        super().__init__()
        self.up = Linear(d_model, 2 * ff_dim, bias=bias)
        self.down = Linear(ff_dim, d_model, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(packed_swiglu(self.up(x), gate_first=True))


class TransformerEncoderLayer(TabDPTRowLayer):
    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        ff_dim: int,
        base_len: int,
        max_len: int,
        y_encoder_dim: int,
    ) -> None:
        """
        Args:
            embed_dim (int): Dimension of the embedding.
            num_heads (int): Number of attention heads.
            ff_dim (int): Dimension of the feed-forward network.
            base_len (int): Base length for attention scaling.
            max_len (int): Maximum length for attention scaling. If equal to base_len, attention scaling is disabled.
            y_encoder_dim (int): Dimension of per-layer y embedding; v_proj input is embed_dim + y_encoder_dim.
        """
        super().__init__()
        self.embed_dim = embed_dim
        self.head_dim = embed_dim // num_heads
        self.num_heads = num_heads
        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.q_gate = nn.Linear(embed_dim, num_heads, bias=False)
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.v_proj = nn.Linear(embed_dim + y_encoder_dim, embed_dim, bias=False)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.attn_norm = LayerNorm(embed_dim)
        self.ff_norm = LayerNorm(embed_dim)
        self.ff = SwiGLU(embed_dim, ff_dim, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)

        # Attention temperature stuff
        # If base_len == max_len, disable attention scaling (kappa = 0 ensures scale is always 1.0)
        self.disable_attention_scaling = base_len == max_len
        dk = float(self.head_dim)
        self.register_buffer("n0", torch.tensor(float(base_len)))
        self.register_buffer("max_len_f", torch.tensor(float(max_len)))
        if self.disable_attention_scaling:
            # Set kappa to 0 to ensure scaling is always 1.0
            self.register_buffer("kappa", torch.tensor(0.0))
        else:
            self.register_buffer(
                "kappa",
                torch.tensor((math.sqrt(dk) - 1.0) / math.log(max_len / base_len)),
            )

        # Zero-init output projections so residual branch is identity at start (attn=0, ff=0)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.q_gate.weight)
        nn.init.zeros_(self.ff.down.weight)

    def get_scale_param(self, eval_pos: int, *, device, dtype) -> torch.Tensor:
        if self.disable_attention_scaling:
            return torch.tensor(1.0, device=device, dtype=dtype)
        n = torch.as_tensor(eval_pos, device=device, dtype=dtype)
        n = torch.minimum(n, self.max_len_f.to(dtype))
        beta = 1.0 + self.kappa.to(dtype) * torch.clamp(
            torch.log(n / self.n0.to(dtype)), min=0.0
        )
        return beta

    def forward(
        self, x: torch.Tensor, y: torch.Tensor, eval_pos: int, *, kv=None, store=None
    ) -> torch.Tensor:
        """Compute the residual for this layer.

        Args:
            x (torch.tensor): Input tensor of shape (L, B, D).
            y (torch.tensor): Target embedding for the context region of shape (eval_pos, B, y_encoder_dim).
            eval_pos (int): Number of context positions (length of y and K/V).
        Returns:
            torch.tensor: Residual tensor to be added to input (same shape as input).
        """
        # switch to (B, L, D) for attention computation
        x = x.transpose(0, 1)
        B, L, _ = x.size()

        h = self.attn_norm(x)
        q = self.q_proj(h)
        gate = torch.sigmoid(self.q_gate(q))
        q = self.q_norm(q.view(B, L, self.num_heads, self.head_dim).transpose(1, 2))
        if kv is None:
            h_ctx = h[:, :eval_pos]
            k = (
                self.k_proj(h_ctx)
                .view(B, eval_pos, self.num_heads, self.head_dim)
                .transpose(1, 2)
            )
            k = self.k_norm(k)
            v = self.v_proj(torch.cat([h_ctx, y.transpose(0, 1)], dim=-1))
            v = v.view(B, eval_pos, self.num_heads, self.head_dim).transpose(1, 2)
        else:
            k, v = kv[:2]
        beta = self.get_scale_param(eval_pos, device=q.device, dtype=q.dtype)
        default_scale = 1.0 / math.sqrt(self.head_dim)
        custom_scale = default_scale * beta

        if self.row_attention.calibrate is not None:
            # Fold the length-dependent gain into Q before calibration, without a host sync.
            q, custom_scale = q * beta, None
        attn = self.attend_rows(q, k, v, store=store, cached=kv, scale=custom_scale)
        attn = attn * gate.unsqueeze(-1)
        attn = self.out_proj(attn.reshape(B, L, self.num_heads * self.head_dim))
        residual = attn + self.ff(self.ff_norm(x + attn))

        # back to (L, B, D) for output
        return residual.transpose(0, 1)


def scalar_encoders(count, width, hidden):
    """Per-layer encoders of scalar labels, in the released state-dict order."""
    return nn.ModuleList(
        nn.Sequential(
            nn.Linear(1, hidden),
            nn.GELU(),
            nn.Linear(hidden, width),
            nn.LayerNorm(width, elementwise_affine=False),
        )
        for _ in range(count)
    )


class StackedTabDPTNetwork(nn.Module):
    """Shared row transformer for Turbo and 1.3. Each release supplies its target encoders."""

    block_class = TransformerEncoderLayer

    def __init__(self, config, defaults):
        super().__init__()
        checkpoint = config.network.get("cfg", defaults)
        model = checkpoint["model"]
        self.n_out = model["max_num_classes"]
        self.regression_bin_count = model["regression_bin_count"]
        self.regression_bin_min = model["regression_bin_min"]
        self.regression_bin_max = model["regression_bin_max"]
        if (
            self.regression_bin_count < 3
            or self.regression_bin_min >= self.regression_bin_max
        ):
            raise ValueError(
                "Expected at least three regression bins with increasing limits"
            )
        self.ninp = model["emsize"]
        self.nlayers = model["nlayers"]
        self.n_thinking_rows = model["n_thinking_rows"]
        self.num_features = model["max_num_features"]
        self.use_flash = False
        self.clip_sigma = config.clip_sigma

        width = model["y_encoder_dim"]
        hidden = model["ff_dim"]
        self.transformer_encoder = nn.ModuleList(
            self.block_class(
                embed_dim=self.ninp,
                num_heads=model["nhead"],
                ff_dim=hidden,
                base_len=model["min_eval_context"],
                max_len=model["max_eval_context"],
                y_encoder_dim=width,
            )
            for _ in range(self.nlayers)
        )
        self.encoder = nn.Linear(self.num_features, self.ninp)
        self.enc_norm = nn.LayerNorm(self.ninp, elementwise_affine=False)
        self.dropout = nn.Dropout(p=checkpoint["training"]["dropout"])
        self._init_target_encoders(width)
        self.head = nn.Sequential(
            nn.Linear(self.ninp, hidden),
            nn.GELU(),
            nn.Linear(hidden, self.n_out + self.regression_bin_count),
        )
        if self.n_thinking_rows:
            self.thinking_embed = nn.Parameter(
                torch.empty(self.n_thinking_rows, self.ninp)
            )
            nn.init.normal_(self.thinking_embed, std=0.02)

    def _init_target_encoders(self, width):
        raise NotImplementedError

    @flash_context
    def forward(self, x_src, y_src, is_cls, *, store=None, kv=None):
        """Normalize the joint table, then predict only the query rows in row-first order."""
        x = x_src.transpose(0, 1)
        if kv is None:
            support = y_src.size(1)
            labels, encoders = self._targets(y_src, is_cls, x)
            labels = labels.transpose(0, 1)
        else:
            support = kv["rows"]
            if y_src is not None:  # The retrieval recipe supplies the full episode.
                x = x[support:]
        x = normalized_rows(x, support, self.clip_sigma, store=store, cache=kv)
        x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        rows = self.enc_norm(self.encoder(x))

        extra = self.n_thinking_rows
        if extra and kv is None:
            prefix = self.thinking_embed[:, None].expand(-1, rows.size(1), -1)
            rows = torch.cat((prefix, rows))
        split = support + extra
        layers = store["layers"] if store is not None else None
        for index, layer in enumerate(self.transformer_encoder):
            targets = None
            if kv is None:
                targets = encoders[index](labels)
                if extra:
                    prefix = targets.new_zeros(extra, *targets.shape[1:])
                    targets = torch.cat((prefix, targets))
            cached = kv["layers"][index] if kv is not None else None
            rows = rows + layer(rows, targets, split, kv=cached, store=layers)
            record_query_layer(layer, rows)
        query = rows if kv is not None else rows[split:]
        return self.head(query.float())

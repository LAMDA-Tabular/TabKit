"""FirePFN support mixers. See LICENSE-FirePFN.txt and LICENSE-Hydra.txt."""

import torch
from torch import nn
from torch.nn import functional as F

from ...nn import gated_delta_rule, mamba3_siso


def _directions(x):
    """Stack the forward and reversed parameter sequences on the batch axis."""
    forward, backward = x.chunk(2, dim=-1)
    return torch.cat((forward, backward.flip(1)))


def _merge(x):
    # Drop the current row from both directional updates.
    forward, backward = F.pad(x[:, :-1], (0, 0, 1, 0)).chunk(2)
    return forward + backward.flip(1)


class Hydra(nn.Module):
    """Bidirectional Mamba-3 SISO with a shared value stream and no rotary angles."""

    mamba3_backend = "torch"

    def __init__(self, width, dim):
        super().__init__()
        inner = 2 * width
        self.dim = dim
        heads = inner // dim
        channels = inner + 4 * dim
        self.in_proj = nn.Linear(width, inner + channels, bias=False)
        self.conv1d = nn.Conv1d(channels, channels, 7, padding=3, groups=channels)
        self.dt_proj = nn.Linear(width, 2 * heads, bias=False)
        self.A_proj = nn.Linear(width, 2 * heads, bias=False)
        self.trap_proj = nn.Linear(width, 2 * heads, bias=False)
        self.dt_bias = nn.Parameter(torch.full((heads,), -4.0))
        self.B_bias = nn.Parameter(torch.zeros(1, dim))
        self.C_bias = nn.Parameter(torch.zeros(1, dim))
        self.fc_D = nn.Linear(inner, heads, bias=False)
        self.D = nn.Parameter(torch.ones(heads))
        self.norm = nn.RMSNorm(inner, eps=1e-5)
        self.out_proj = nn.Linear(inner, width, bias=False)

    def forward(self, x):
        gate, packed = self.in_proj(x).split((self.fc_D.in_features, self.conv1d.in_channels), -1)
        mixed = F.silu(self.conv1d(packed.transpose(1, 2)).transpose(1, 2))
        values, bc = mixed.split((self.fc_D.in_features, 4 * self.dim), -1)
        k, q = _directions(bc).chunk(2, -1)
        v = values.unflatten(-1, (-1, self.dim))
        dt = F.softplus(_directions(self.dt_proj(x)).float() + self.dt_bias).clamp_max(1)
        decay = -F.softplus(_directions(self.A_proj(x)).float()).clamp_min(1e-4) * dt
        trap = _directions(self.trap_proj(x)).float()
        out = mamba3_siso(
            q.unsqueeze(2), k.unsqueeze(2), torch.cat((v, v.flip(1))), decay, dt, trap,
            q_bias=self.C_bias, k_bias=self.B_bias, backend=self.mamba3_backend,
        )
        skip = F.linear(values, self.fc_D.weight, self.D).unsqueeze(-1) * v
        y = _merge(out.flatten(-2)) + skip.flatten(-2)
        return self.out_proj(self.norm(y.float()) * F.silu(gate.float()))


class LinearAttention(nn.Module):
    """Non-causal, gated linear attention over all support rows."""

    def __init__(self, width, dim):
        super().__init__()
        self.dim = dim * 2
        for name in ("q", "k", "v", "g", "decay", "o"):
            setattr(self, f"{name}_proj", nn.Linear(width, width, bias=False))
        self.out_norm = nn.RMSNorm(self.dim, eps=1e-5)

    def forward(self, x):
        def project(layer):
            return layer(x).unflatten(-1, (-1, self.dim)).transpose(1, 2)

        q = F.normalize(F.elu(project(self.q_proj)) + 1, dim=-1, eps=1e-6)
        k = F.normalize(F.elu(project(self.k_proj)) + 1, dim=-1, eps=1e-6)
        k = k * project(self.decay_proj).sigmoid()
        v = project(self.v_proj) * project(self.g_proj).sigmoid()
        denom = (q * k.sum(-2, keepdim=True)).sum(-1, keepdim=True)
        floor = 0.05 * denom.detach().float().flatten(1).median(-1).values
        out = (q @ (k.transpose(-1, -2) @ v)) / denom.clamp_min(floor[:, None, None, None])
        return self.o_proj(self.out_norm(out.float()).transpose(1, 2).flatten(-2))


class GatedDeltaNet(nn.Module):
    """Shared causal convolutions and a gated delta rule in both directions."""

    gated_delta_backend = "torch"

    def __init__(self, width, dim):
        super().__init__()
        self.dim = dim
        heads = width // (2 * dim)
        for name, channels in (("q", width // 2), ("k", width // 2), ("v", width)):
            setattr(self, f"{name}_proj", nn.Linear(width, channels, bias=False))
            setattr(self, f"{name}_conv1d", nn.Conv1d(channels, channels, 4, groups=channels, bias=False))
        self.a_proj = nn.Linear(width, heads, bias=False)
        self.b_proj = nn.Linear(width, heads, bias=False)
        self.A_log = nn.Parameter(torch.zeros(heads))
        self.dt_bias = nn.Parameter(torch.full((heads,), -4.0))
        self.g_proj = nn.Linear(width, width, bias=False)
        self.o_norm = nn.RMSNorm(2 * dim, eps=1e-5)
        self.o_proj = nn.Linear(width, width, bias=False)

    def forward(self, rows):
        x = torch.cat((rows, rows.flip(1)))

        def project(linear, conv, width):
            z = F.silu(conv(F.pad(linear(x).transpose(1, 2), (3, 0))))
            return z.transpose(1, 2).unflatten(-1, (-1, width))

        q = project(self.q_proj, self.q_conv1d, self.dim)
        k = project(self.k_proj, self.k_conv1d, self.dim)
        v = project(self.v_proj, self.v_conv1d, 2 * self.dim)
        beta = self.b_proj(x).float().sigmoid()
        decay = -self.A_log.float().exp() * F.softplus(self.a_proj(x).float() + self.dt_bias)
        out = gated_delta_rule(q, k, v, decay, beta, backend=self.gated_delta_backend)
        gate = F.silu(self.g_proj(x).float())
        out = self.o_norm(out).flatten(-2)
        return _merge(self.o_proj(out * gate))


class SupportBlock(nn.Module):
    def __init__(self, config, kind):
        super().__init__()
        self.norm = nn.LayerNorm(config.width)
        mixer = {"attn": LinearAttention, "ssm": Hydra, "deltanet": GatedDeltaNet}[kind]
        self.mixer = mixer(config.width, config.head_dim)

    def forward(self, x):
        return x + self.mixer(self.norm(x))

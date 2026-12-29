"""Causal row scans in [batch, rows, heads, channels] layout."""

import math

import torch
from torch import Tensor
from torch.nn import functional as F

from ..kernels.recurrence import try_gated_delta, try_mamba3_siso
from ._backends import observe


def _states(gain, update, initial, *, matrix):
    """Exclusive prefix of affine state updates, with one update per scan block."""
    def apply(a, b):
        return a @ b if matrix else a * b

    n = update.size(-3)
    if n == 1:
        return initial
    left = slice(0, n - 1, 2)
    right = slice(1, n, 2)
    paired = _states(
        apply(gain[..., right, :, :], gain[..., left, :, :]),
        apply(gain[..., right, :, :], update[..., left, :, :]) + update[..., right, :, :],
        initial, matrix=matrix,
    )
    odd = apply(gain[..., left, :, :], paired) + update[..., left, :, :]
    prefix = torch.stack((paired, odd), dim=-3).flatten(-4, -3)
    if n % 2:
        last = apply(gain[..., -2:-1, :, :], odd[..., -1:, :, :]) + update[..., -2:-1, :, :]
        prefix = torch.cat((prefix, last), dim=-3)
    return prefix


def _scan(q, k, v, decay, *, step=None, beta=None):
    """Chunked Mamba-3 or gated delta recurrence, with O(rows) storage.

    Inputs use [batch, heads, rows, channels]. Each block computes the
    effect of its rows on an incoming state and on its own outputs.
    """
    n = v.size(-2)
    size = min(64, n)
    padding = (-n) % size

    def blocks(t):
        return F.pad(t.float(), (0, 0, 0, padding)).unflatten(-2, (-1, size))

    delta = beta is not None
    if not delta:
        # The trapezoid rule also feeds each value to the next time step.
        gamma, carry = step
        diagonal = (q * k).sum(-1, keepdim=True) * gamma
        k = k * (gamma + F.pad(carry[..., 1:, :], (0, 0, 0, 1)))
    q, k, v, decay = map(blocks, (q, k, v, decay))
    cumulative = decay.cumsum(-2)
    end = cumulative[..., -1:, :]
    weight = (cumulative - cumulative.transpose(-1, -2)).clamp_max(0).exp()
    carry_k = (k * (end - cumulative).exp()).transpose(-1, -2)
    score = (q @ k.transpose(-1, -2)) * weight
    gain = end.exp()
    if delta:
        # Solve for delta-rule innovations without materializing a full row-by-row matrix.
        b = blocks(beta)
        lower = ((k @ k.transpose(-1, -2)) * weight * b).tril(-1)
        rhs = torch.cat((v, k * cumulative.exp()), -1) * b
        solution = torch.linalg.solve_triangular(lower, rhs, upper=False, unitriangular=True)
        v, correction = solution.split((v.size(-1), k.size(-1)), dim=-1)
        gain = gain * torch.eye(k.size(-1), device=k.device) - carry_k @ correction
        score = score.tril()
    else:
        score = score.tril(-1) + torch.diag_embed(blocks(diagonal).squeeze(-1))
    update = carry_k @ v
    state = _states(gain, update, torch.zeros_like(update[..., :1, :, :]), matrix=delta)
    if delta:
        v = v - correction @ state
    result = (q @ state) * cumulative.exp() + score @ v
    return result.flatten(-3, -2)[..., :n, :]


def _check_inputs(q, k, v, decay, *scalars):
    if (
        q.ndim != 4 or v.ndim != 4 or q.shape != k.shape or q.shape[:2] != v.shape[:2]
        or not q.numel() or not v.numel() or decay.shape != v.shape[:-1]
        or any(t.shape != decay.shape for t in scalars)
        or any(t.device != v.device for t in (q, k, decay, *scalars))
    ):
        raise ValueError(
            "Expected matching nonempty [batch, rows, heads, channels] projections "
            "and [batch, rows, value heads] parameters on one device"
        )


def _scalar(t):
    return t.float().transpose(1, 2).unsqueeze(-1)


def gated_delta_rule(
    q: Tensor, k: Tensor, v: Tensor, decay: Tensor, beta: Tensor, *, backend="torch",
) -> Tensor:
    """Run a normalized, zero-initialized gated delta scan and return FP32 rows.

    Q/K/V have matching head counts. Decay is the log retention and beta is
    the update probability, both shaped [batch, rows, heads].
    """
    _check_inputs(q, k, v, decay, beta)
    if q.size(2) != v.size(2):
        raise ValueError("Gated delta requires equal Q/K/V head counts")
    out = try_gated_delta(q, k, v, decay, beta, backend)
    if out is not None:
        observe("gated_delta", "fla")
        return out

    def unit(t):
        t = t.float().transpose(1, 2)
        return t * (t.square().sum(-1, keepdim=True) + 1e-6).rsqrt()

    observe("gated_delta", "torch")
    with torch.autocast(v.device.type, enabled=False):
        out = _scan(
            unit(q) / math.sqrt(q.size(-1)), unit(k), v.transpose(1, 2),
            _scalar(decay), beta=_scalar(beta),
        )
        return out.transpose(1, 2)


def mamba3_siso(
    q: Tensor, k: Tensor, v: Tensor, decay: Tensor, dt: Tensor, trap: Tensor,
    *, q_bias: Tensor, k_bias: Tensor, backend="torch",
) -> Tensor:
    """Run a zero-initialized Mamba-3 SISO scan without rotation, returning V's dtype.

    Q/K have one shared head or one per V head, with biases [Q/K heads, channels].
    Decay (A * dt), step sizes and trapezoid logits have shape [batch, rows, V heads].
    """
    _check_inputs(q, k, v, decay, dt, trap)
    heads = v.size(2)
    if q.size(2) not in (1, heads) or any(
        bias.shape != q.shape[2:] or bias.device != v.device for bias in (q_bias, k_bias)
    ):
        raise ValueError("Expected shared or per-head Mamba-3 Q/K with matching biases")
    out = try_mamba3_siso(q, k, v, decay, dt, trap, q_bias, k_bias, backend)
    if out is not None:
        observe("mamba3", "mamba_ssm")
        return out

    observe("mamba3", "torch")
    with torch.autocast(v.device.type, enabled=False):
        q = (q.float() + q_bias.float()).transpose(1, 2)
        k = (k.float() + k_bias.float()).transpose(1, 2)
        dt, trap = _scalar(dt), _scalar(trap).sigmoid()
        out = _scan(q, k, v.transpose(1, 2), _scalar(decay), step=(dt * trap, dt * (1 - trap)))
        return out.transpose(1, 2).to(v.dtype)

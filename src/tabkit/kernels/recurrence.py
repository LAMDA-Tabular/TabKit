"""Lazy adapters for optional CUDA scans. Only import a provider on eligible inputs."""

from contextvars import copy_context
from functools import cache
from typing import NamedTuple

import torch

from .triton import can_fuse


class ScanProvider(NamedTuple):
    backend: str
    package: str
    sm: int
    value_dims: tuple[int, ...]


SCAN_PROVIDERS = {
    "gated_delta": ScanProvider("fla", "fla-core", 8, (64, 128)),
    # SISO uses TMA tensor descriptors.
    "mamba3": ScanProvider("mamba_ssm", "mamba-ssm", 9, (64,)),
}


@cache
def _load(operator):
    try:
        if operator == "gated_delta":
            from fla.ops.gated_delta_rule import chunk_gated_delta_rule

            return chunk_gated_delta_rule, None
        from mamba_ssm.ops.triton.mamba3.mamba3_siso_combined import mamba3_siso_combined

        return mamba3_siso_combined, None
    except (ImportError, OSError) as exc:
        return None, str(exc)


def _scan_kernel(operator, backend, q, k, v):
    """Resolve an inference kernel. Never turn a failed launch or OOM into a retry here."""
    if backend == "torch":
        return None
    provider = SCAN_PROVIDERS[operator]
    if backend not in ("auto", provider.backend):
        raise ValueError(f"Unknown {operator} backend {backend!r}")
    eligible = (
        can_fuse(v) and q.dtype == k.dtype == v.dtype == torch.bfloat16
        and q.size(-1) == 64 and v.size(-1) in provider.value_dims
        and max(q.numel(), v.numel()) < 2**31
        and torch.cuda.get_device_capability(v.device)[0] >= provider.sm
    )
    if not eligible:
        if backend == "auto":
            return None
        raise RuntimeError(
            f"{provider.backend} requires eager CUDA inference on SM{provider.sm}0+ with BF16 projections, "
            f"64 Q/K channels, V channels in {provider.value_dims} and 32-bit indexing"
        )
    # mamba-ssm sets Triton's context-local TMA allocator at import and on calls.
    with torch.cuda.device(v.device):
        kernel, reason = copy_context().run(_load, operator)
    if kernel is None and backend != "auto":
        raise RuntimeError(f"Install a compatible {provider.package} for {operator}: {reason}")
    return kernel


def try_gated_delta(q, k, v, decay, beta, backend):
    kernel = _scan_kernel("gated_delta", backend, q, k, v)
    if kernel is None:
        return None
    with torch.cuda.device(v.device):
        out, _ = kernel(
            q=q.contiguous(), k=k.contiguous(), v=v.contiguous(),
            g=decay.float().contiguous(), beta=beta.float().contiguous(),
            use_qk_l2norm_in_kernel=True,
        )
    return out.float()


def try_mamba3_siso(q, k, v, decay, dt, trap, q_bias, k_bias, backend):
    kernel = _scan_kernel("mamba3", backend, q, k, v)
    if kernel is None:
        return None
    heads = v.size(2)
    with torch.cuda.device(v.device):
        # The SISO API expects an even, nonempty angle vector. Zero rates disable rotation.
        return copy_context().run(
            kernel, Q=q, K=k, V=v, ADT=decay.float().transpose(1, 2),
            DT=dt.float().transpose(1, 2), Trap=trap.transpose(1, 2),
            Q_bias=q_bias.detach().float().expand(heads, -1),
            K_bias=k_bias.detach().float().expand(heads, -1),
            Angles=v.new_zeros((*v.shape[:3], 2)), chunk_size=64,
        )

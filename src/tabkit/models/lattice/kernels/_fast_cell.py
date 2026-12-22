"""Connect the shared RMSNorm kernels to Lattice head layouts and RoPE tables."""

import torch

from ....nn.rmsnorm import rmsnorm_output_dtype, try_head_rms_norm
from ....nn.rotary import RotaryEmbedding
from ..layers.norms import QKRMSNorm


def _normalize(norm, x, tables=None, interleaved=False):
    # Lattice explicitly normalizes FP16 in float and casts back. Its BF16
    # reference instead uses native autocast with a BF16 gain.
    weight, dtype = norm.weight, x.dtype
    if dtype == torch.bfloat16:
        weight = weight.to(dtype)
        dtype = rmsnorm_output_dtype(x, weight)
    return try_head_rms_norm(
        x, weight, norm.eps, rope=tables, interleaved=interleaved, output_dtype=dtype,
    )


def fused_norm(self, x):
    if x.ndim and x.size(-1) == self.head_dim:
        out = _normalize(self, x)
        if out is not None:
            return out
    return QKRMSNorm.forward(self, x)


def can_fuse_rope(rope):
    return (
        isinstance(rope, RotaryEmbedding)
        and not rope.sdm_numerics
        and not rope.freqs.requires_grad
        and rope.freqs.numel() in (8, 16, 32, 64)
    )


def make_rope_norm(rope, tables):
    def eager(self, x):
        return QKRMSNorm.forward(self, rope.rotate_queries_or_keys(x))

    if not can_fuse_rope(rope):
        return eager

    def forward(self, x):
        if (not x.is_cuda or torch.is_grad_enabled() or torch.compiler.is_compiling()
                or x.ndim < 2 or x.size(-1) != self.head_dim or self.head_dim != 2 * rope.freqs.numel()):
            return eager(self, x)
        amp = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else None
        key = (x.device, x.dtype, x.size(-2), amp)
        if key not in tables:
            cos, sin = rope.tables(x)
            tables[key] = cos.contiguous(), sin.contiguous()
        out = _normalize(self, x, tables[key], rope.interleaved)
        return out if out is not None else eager(self, x)

    return forward

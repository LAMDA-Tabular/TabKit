# SPDX-FileCopyrightText: Copyright 2026 NVIDIA Corporation & Affiliates, Google LLC
# SPDX-License-Identifier: Apache-2.0
"""Rotary tables for table transformers. Families own the checkpoint frequencies."""

from contextvars import ContextVar
from functools import cache, wraps

import torch
from torch import nn

from ..kernels.triton import can_fuse
from ._backends import FUSION_BACKENDS, observe


_active_tables = ContextVar("tabkit_rotary_tables", default=None)


def reuse_rotary_tables(method):
    """Share Q/K rotations across layers and row tiles of one eager encoder pass."""

    @wraps(method)
    def run(self, *args, **kwargs):
        if torch.compiler.is_compiling() or self.training or torch.is_grad_enabled():
            return method(self, *args, **kwargs)
        token = _active_tables.set({})
        try:
            return method(self, *args, **kwargs)
        finally:
            _active_tables.reset(token)

    return run


def _shared_tables(x, freq, length, policy, build):
    # Use the actual frequency tensor. Checkpoints can have distinct values even
    # for equal widths and bases. A final readout only needs the first positions.
    if torch.compiler.is_compiling() or torch.is_grad_enabled() or (tables := _active_tables.get()) is None:
        return build()
    version = None if freq.is_inference() else freq._version
    key = (freq, version, x.device, x.dtype, policy)
    pair = tables.get(key)
    if pair is None or pair[0].size(0) < length:
        pair = tables[key] = build()
    if pair[0].size(0) == length:
        return pair
    return pair[0][:length], pair[1][:length]


def rotary_tables(
    x, inv_freq, *, sequence_dim=-3, position_dtype=None, table_dtype=None
):
    """Return [positions, head_dim / 2] tables with explicit arithmetic precision."""
    length = x.size(sequence_dim)
    dtype = x.dtype if table_dtype is None else table_dtype

    def build():
        positions = torch.arange(length, device=x.device, dtype=position_dtype)
        phase = positions[:, None] * inv_freq
        return phase.cos().to(dtype), phase.sin().to(dtype)

    return _shared_tables(x, inv_freq, length, (position_dtype, dtype), build)


@cache
def _kernel():
    try:
        from ..kernels.triton.rotary import rotary
    except ImportError:
        return None
    return rotary


def _dispatch_rotary(x, tables, interleaved, sequence_dim, backend, *, preserve_layout=False):
    if backend not in FUSION_BACKENDS:
        raise ValueError(f"Unknown rotary backend {backend!r}")
    if backend != "torch" and can_fuse(x) and x.numel() and x.ndim >= -sequence_dim:
        width = x.size(-1)
        transposed = not x.is_contiguous()
        # The keys may share a projection with V or skip a prefix of
        # unrotated tokens. Read [B, H, S, D] directly from that view.
        strided = transposed and not (x.ndim >= 3 and x.transpose(-3, -2).is_contiguous())
        if (
            x.dtype in (torch.float32, torch.float16, torch.bfloat16)
            and width in (4, 8, 16, 32, 64, 128, 256)
            and (
                not strided
                or (
                    not preserve_layout
                    and x.ndim == 4
                    and sequence_dim == -2
                    and x.stride(-1) == 1
                    and x.stride(-3) == width
                )
            )
            and tables[0].dtype == tables[1].dtype
            and all(
                t.device == x.device and t.is_contiguous()
                and t.dtype in (x.dtype, torch.float32)
                and t.shape == (x.size(sequence_dim), width // 2) for t in tables
            )
            and (kernel := _kernel()) is not None
        ):
            observe("rotary", "triton")
            return kernel(
                x, *tables, interleaved=interleaved, sequence_dim=sequence_dim,
                transposed=transposed, preserve_layout=preserve_layout, strided=strided,
            )
    if backend == "triton":
        raise RuntimeError("Triton RoPE requires supported CUDA inference heads and half-width tables")
    observe("rotary", "torch")
    return None


def apply_rotary(x, tables, *, interleaved=False, sequence_dim=-3, backend="torch"):
    """Apply half-width tables in either [..., S, H, D] or [..., H, S, D] layout."""
    if sequence_dim not in (-2, -3):
        raise ValueError("sequence_dim must be -2 or -3")
    cos, sin = tables
    result = _dispatch_rotary(x, (cos, sin), interleaved, sequence_dim, backend)
    if result is not None:
        return result
    if sequence_dim == -3:
        cos, sin = cos.unsqueeze(-2), sin.unsqueeze(-2)
    if interleaved:
        a, b = x[..., 0::2], x[..., 1::2]
    else:
        a, b = x.chunk(2, dim=-1)
    rotated = (a * cos - b * sin, b * cos + a * sin)
    result = (
        torch.stack(rotated, -1).flatten(-2) if interleaved else torch.cat(rotated, -1)
    )
    return result.to(x.dtype)


# Row embeddings derived from TabICL (BSD-3-Clause) and rotary-embedding-torch,
# copyright (c) 2021 Phil Wang (MIT). See models/tababax/NOTICE and LICENSES.
class RotaryEmbedding(nn.Module):
    """Row encoder RoPE in [..., heads, columns, channels] layout.

    Preserve the checkpoint parameter and release-specific position precision.
    The half-width tables also feed fused QK kernels.
    """

    sdm_numerics = False
    rotary_backend = "torch"

    def __init__(self, dim, theta=10000, interleaved=True, *, contiguous_output=False):
        super().__init__()
        self.interleaved = interleaved
        self.contiguous_output = contiguous_output
        freqs = 1.0 / (theta ** (torch.arange(0, dim - 1, 2).float() / dim))
        self.freqs = nn.Parameter(freqs, requires_grad=False)

    def tables(self, x):
        if self.sdm_numerics:
            return rotary_tables(
                x, self.freqs, sequence_dim=-2, position_dtype=torch.float32
            )
        amp = None
        if not self.interleaved and x.device.type in ("cuda", "cpu") and torch.is_autocast_enabled(x.device.type):
            amp = torch.get_autocast_dtype(x.device.type)
        return _shared_tables(x, self.freqs, x.size(-2), (self.interleaved, amp), lambda: self._tables(x))

    def _tables(self, x):
        positions = torch.arange(x.size(-2), device=x.device, dtype=x.dtype).to(
            self.freqs.dtype
        )
        # Only split-half RoPE lets CUDA autocast round the outer product.
        angles = (
            positions[:, None] * self.freqs
            if self.interleaved
            else torch.einsum("i,j->ij", positions, self.freqs)
        )
        return angles.cos(), angles.sin()

    def rotate_queries_or_keys(self, x):
        width = 2 * self.freqs.numel()
        cos, sin = self.tables(x)
        values = x[..., :width]
        # Lattice and TabAbax pack rotated heads. TabICL preserves the
        # projection strides, which affect subsequent attention numerics.
        if self.contiguous_output:
            result = apply_rotary(
                values, (cos, sin), interleaved=self.interleaved,
                sequence_dim=-2, backend=self.rotary_backend,
            )
        else:
            result = _dispatch_rotary(
                values, (cos, sin), self.interleaved, -2, self.rotary_backend, preserve_layout=True
            )
        if result is None:
            if self.interleaved:
                cos, sin = cos.repeat_interleave(2, -1), sin.repeat_interleave(2, -1)
                even, odd = values[..., ::2], values[..., 1::2]
                rotated = torch.stack((-odd, even), dim=-1).flatten(-2)
            else:
                cos, sin = torch.cat((cos, cos), -1), torch.cat((sin, sin), -1)
                left, right = values.chunk(2, -1)
                rotated = torch.cat((-right, left), dim=-1)
            result = (values * cos + rotated * sin).to(x.dtype)
        if width == x.size(-1):
            return result
        return torch.cat((result, x[..., width:]), dim=-1)

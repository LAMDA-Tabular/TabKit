"""Eligibility, calibration and the compiled operator for the E4M3 attention backend."""

from functools import lru_cache

import torch

from ._backends import observe
from .kv_cache import FP8PerHeadTensor, fp8_head_scale


FP8_CUDA_CAPABILITIES = ((8, 9), (9, 0), (12, 0), (12, 1))
FP8_HEAD_DIMS = (32, 48, 64, 96, 128, 256)


@lru_cache(maxsize=None)
def _fp8_kernel(device):
    if torch.version.cuda is None or torch.cuda.get_device_capability(device) not in FP8_CUDA_CAPABILITIES:
        return None
    try:
        from ..kernels.triton.attention import attn_fwd__qk_e4m3__pv_e4m3__scale_head
    except ImportError:
        return None
    return attn_fwd__qk_e4m3__pv_e4m3__scale_head


@torch.compiler.assume_constant_result
def _has_fp8_kernel(device):
    # Capability and the optional Triton installation are fixed for this device.
    return _fp8_kernel(device) is not None


def fp8_eligible(
    tensor, context_rows, min_context, mask=None, dropout=0.0, *, head_dim=None
):
    return (
        _fp8_ineligible_reason(
            tensor, context_rows, min_context, mask, dropout, head_dim=head_dim
        )
        is None
    )


def fp8_rejection(device, rows, threshold, head_dim, *, dtype=None, masked=False, dropout=0.0, grad=False):
    """Share device and shape checks between planning and actual projected tensors."""
    if device.type != "cuda":
        return "requires_cuda"
    if dtype is not None and dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return "unsupported_dtype"
    if rows is not None and rows < threshold:
        return "context_below_threshold"
    if head_dim is not None and head_dim not in FP8_HEAD_DIMS:
        return "unsupported_head_dim"
    if masked or dropout:
        return "mask_or_dropout"
    if grad:
        return "requires_inference"
    if not _has_fp8_kernel(device):
        return "kernel_unavailable"
    return None


def _fp8_ineligible_reason(tensor, rows, threshold, mask, dropout, *, head_dim=None):
    return fp8_rejection(
        tensor.device, rows, threshold, tensor.size(-1) if head_dim is None else head_dim,
        dtype=tensor.dtype, masked=mask is not None, dropout=dropout, grad=torch.is_grad_enabled(),
    )


@torch.library.custom_op("tabkit::fp8_support_scale", mutates_args=())
def _fp8_support_scale(q: torch.Tensor, row_dim: int) -> torch.Tensor:
    return fp8_head_scale(q, row_dim=row_dim)


@_fp8_support_scale.register_fake
def _fp8_support_scale_fake(q, row_dim):
    shape = list(q.shape)
    shape[row_dim] = shape[-1] = 1
    return q.new_empty(shape, dtype=torch.float32)


def support_query_scale(q, rows, *, row_dim):
    support = q.narrow(row_dim, 0, rows)
    if torch.compiler.is_compiling() and not torch.is_grad_enabled():
        return _fp8_support_scale(support, row_dim)
    return fp8_head_scale(support, row_dim=row_dim)


def _supports_fp8(q, k, v, *, query_scale, mask, dropout, dynamic_q=False, **kwargs):
    reason = _fp8_ineligible_reason(q, k.shape[-2], 1, mask, dropout)
    if reason:
        return reason
    if query_scale is None and not dynamic_q:
        return "missing_support_scale"
    return (
        q.ndim == 4
        and q.numel() > 0
        and (query_scale is None or query_scale.shape == (*q.shape[:2], 1, 1))
        and k.shape == v.shape
        and len(k.shape) == 4
        and q.shape[0] == k.shape[0]
        and q.shape[-1] == k.shape[-1]
        and k.shape[1] > 0
        and q.shape[1] % k.shape[1] == 0
        and k.shape[-2] > 0
    ) or "unsupported_shape"


def _fp8_attention(
    q: torch.Tensor,
    query_scale: torch.Tensor | None,
    key: torch.Tensor,
    value: torch.Tensor,
    key_scale: torch.Tensor | None,
    value_scale: torch.Tensor | None,
    scale: float | None,
    dtype: torch.dtype,
) -> torch.Tensor:
    # Keep FP8 casts/rounding and the strided Triton launch identical under Inductor.
    if key_scale is None:
        key, key_scale = FP8PerHeadTensor.pack(key, row_dim=-2)
        value, value_scale = FP8PerHeadTensor.pack(value, row_dim=-2)
    packed_q = FP8PerHeadTensor.pack(q, row_dim=-2, scale=query_scale)
    width, length = q.size(-1), key.shape[-2]
    sm12_d64 = width == 64 and torch.cuda.get_device_capability(q.device)[0] == 12
    wide = width == 256 or (width in (96, 128) and length >= 32768)
    output = _fp8_kernel(q.device)(
        packed_q.data.contiguous(),
        key,
        value,
        packed_q.scale.contiguous(),
        key_scale.contiguous(),
        value_scale.contiguous(),
        dtype=dtype,
        query_tile=64 if width == 256 else 128,
        scale=scale,
        context_tile=64 if wide or sm12_d64 or length < 32768 else 128,
        warps=8 if wide else 4,
        stages=4 if sm12_d64 else 2,
        accumulation_chunk=0 if sm12_d64 else 16,
        scale_weights_in_exp=sm12_d64,
        fuse_score_scale=sm12_d64,
    )
    observe("attention.fp8", "triton")
    return output


_fp8_attention_op = torch.library.custom_op(
    "tabkit::fp8_attention",
    _fp8_attention,
    mutates_args=(),
    device_types="cuda",
)


@_fp8_attention_op.register_fake
def _fp8_attention_fake(
    q, query_scale, key, value, key_scale, value_scale, scale, dtype
):
    return q.new_empty(q.shape, dtype=dtype)


def _attend_fp8(q, k, v, *, query_scale, scale, **kwargs):
    key_scale = value_scale = None
    if isinstance(k, FP8PerHeadTensor):
        k, key_scale = k
        v, value_scale = v
    dtype = (
        torch.get_autocast_dtype("cuda")
        if torch.is_autocast_enabled("cuda")
        else q.dtype
    )
    kernel = _fp8_attention_op if torch.compiler.is_compiling() else _fp8_attention
    return kernel(q, query_scale, k, v, key_scale, value_scale, scale, dtype)

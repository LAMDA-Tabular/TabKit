"""Instance-selected attention for native TFMs, with [..., heads, sequence, dim] tensors."""

import math
from collections.abc import Callable
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import lru_cache, partial
from operator import itemgetter

import torch
from torch.nn import functional as F

from ..compilation import compile_region
from ..modeling_outputs import record_attention_heads
from ..models.registry import AttentionSite as AttentionSite
from ._attention_trace import (
    AttentionCalls as AttentionCalls,
    _calls,
    record_attention_backends as record_attention_backends,
    record_attention_call,
    record_attention_rejection,
    record_kv_read,
)
from ._fp8_attention import (
    FP8_CUDA_CAPABILITIES,
    FP8_HEAD_DIMS,
    _attend_fp8,
    _fp8_ineligible_reason,
    _supports_fp8,
    fp8_eligible,
    fp8_rejection,
    support_query_scale,
)
from .kv_cache import (
    KVCacheEntry,
    QuantizedProjection,
    RegisteredKVFormats,
    cache_projections,
    kv_cache_formats,
    map_projection,
    unpack_kv,
)


DEFAULT_FP8_MIN_CONTEXT = 8193


@dataclass(frozen=True, kw_only=True)
class ICLRowConfigMixin:
    """For families exposing only context-row attention and the registered KV codecs."""

    attention_groups = {"icl": ("icl.rows",)}
    kv_cache_dtypes = RegisteredKVFormats()
    kv_cache_dtype: str | dict[str, str] = "native"


@dataclass(frozen=True, kw_only=True)
class FP8AttentionConfigMixin:
    """Opt in only when the ICL stack can persist and replay support Q scales."""

    fp8_attention_groups = ("icl",)
    fp8_min_context: int = DEFAULT_FP8_MIN_CONTEXT
    fp8_query_scaling: str = "support"


@dataclass(frozen=True, kw_only=True)
class FP8ICLConfigMixin(FP8AttentionConfigMixin, ICLRowConfigMixin):
    """Support calibrated ICL attention and configurable KV storage independently."""


# Site suffixes shared by the Kumo and TabICL column/row encoders.
ROW_ICL_ATTENTION_GROUPS = {
    "row_embedding": ("columns.rows", "columns.inducing_points", "rows.features"),
    "icl": ("icl.rows",),
}


def validate_attention_backend(selection, groups, fp8_groups=()):
    if isinstance(selection, dict):
        if not groups:
            raise ValueError("This family does not support attention layer groups")
        unknown = selection.keys() - groups.keys()
        if unknown:
            raise ValueError(
                f"Unknown attention layer groups {sorted(map(str, unknown))}. Expected {list(groups)}"
            )
        requested = selection
    else:
        requested = {"icl": selection}
    for group, name in requested.items():
        if name == "native":
            continue
        if not isinstance(name, str) or name not in _BACKENDS:
            raise ValueError(f"Unknown attention backend {name!r}")
        backend = _BACKENDS[name]
        if group not in fp8_groups:
            if backend.quantized_compute:
                raise ValueError(
                    f"{backend.compute_precision} attention is unsupported for layer group {group!r} in this family"
                )
            if backend.query_scale_source == "support":
                raise ValueError(
                    f"Support Q calibration is unsupported for layer group {group!r} in this family"
                )


def group_setting(selection, group):
    """A bare string selects ICL only; omitted groups retain their native setting."""
    if isinstance(selection, dict):
        return selection.get(group, "native")
    return selection if group == "icl" else "native"


def group_backend(selection, group, *, native):
    name = group_setting(selection, group)
    return native if name == "native" else name


FP8_QUERY_SCALING = ("support", "support_or_dynamic", "dynamic")


@dataclass(frozen=True)
class FP8Execution:
    """Q calibration policy and actual minimum key length at one attention site."""

    query_scaling: str
    min_context: int

    def uncalibrated_rejection(self, q, rows, mask=None, dropout=0.0):
        if q.numel() == 0:
            return "unsupported_shape"
        reason = _fp8_ineligible_reason(q, rows, self.min_context, mask, dropout)
        if reason is None and self.query_scaling == "support":
            return "missing_support_scale"
        return reason


def configured_group_backend(config, group, *, native):
    name = group_backend(config.attention_backend, group, native=native)
    if name == "fp8":
        return FP8Execution(config.fp8_query_scaling, config.fp8_min_context)
    return name


def configure_attention_layer(layer, config, group="icl", site="icl.rows"):
    """Bind a layer's dispatch and cache policy without changing its projections."""
    layer.site = f"{config.model_type}.{site}"
    layer.backend = configured_group_backend(config, group, native="native")
    layer.fp8_min_context = getattr(config, "fp8_min_context", DEFAULT_FP8_MIN_CONTEXT)
    layer.query_chunk_size = config.query_chunk_size
    layer.kv_cache_dtype = group_setting(getattr(config, "kv_cache_dtype", "native"), group)


@dataclass(frozen=True)
class ICLRowAttention:
    """Bind a row-attention kernel and its [batch, heads, rows, dim] cache codec.

    A missing dispatch keeps the family's native kernel. A compressed context
    always needs a dispatch that can consume or unpack it. Layers that skip
    support attention can call `calibrate` separately on the support projection.
    """

    site: str
    storage: str = "native"
    dispatch: Callable | None = None
    calibrate: Callable | None = None
    backend: str | FP8Execution | None = None

    @classmethod
    def from_config(cls, config, *, native=None):
        site = f"{config.model_type}.icl.rows"
        storage = group_setting(getattr(config, "kv_cache_dtype", "native"), "icl")
        backend = configured_group_backend(
            config, "icl", native="sdpa" if storage != "native" else native
        )
        dispatch = None
        calibrate = None
        if backend is not None:
            threshold = getattr(config, "fp8_min_context", DEFAULT_FP8_MIN_CONTEXT)
            dispatch = partial(
                attend_context_heads, backend, site=site, chunk_size=config.query_chunk_size,
                fp8_min_context=threshold,
            )
            if isinstance(backend, FP8Execution) or uses_support_query_scale(backend):
                calibrate = partial(
                    calibrated_queries, backend, threshold=threshold, row_dim=-2, site=site
                )
        return cls(site, storage, dispatch, calibrate, backend)

    def calibrated_kv(self, kv, reference, *, project=None):
        """Append a reusable Q scale to a tensor pair only when support calibration runs."""
        if self.calibrate is None:
            return kv
        _, scale = self.calibrate(
            reference, kv[0].shape[-2], project=project, head_dim=kv[0].shape[-1]
        )
        return kv if scale is None else (*kv, scale)

    def replay(self, q, state, **kwargs):
        """Read a cached pair with an optional Q scale, including MQA/GQA projections."""
        return self.dispatch(q, *state[:2], scale_cache=KVCacheEntry(*state), **kwargs)

    def pack(self, kv):
        """Pack once for both context encoding and subsequent queries."""
        return cache_projections(kv, self.storage, row_dim=-2, site=self.site)


# Adapted from TabICL, Copyright (c) 2025 Soda team @ Inria (BSD-3-Clause).
def flash_attention_3_varlen(q, k, v, *, kernel):
    """Pack equal-length tables for the optional FA3 variable-length kernel.

    Families decide when FA3 is eligible. Preserve their FP16 fallback for
    FP32 inputs and keep query and support lengths independent.
    """
    batch, heads, rows, dim = q.shape
    context = k.size(-2)
    dtype = q.dtype if q.dtype in (torch.float16, torch.bfloat16) else torch.float16

    def pack(x):
        return x.transpose(1, 2).flatten(0, 1).contiguous().to(dtype)

    def offsets(length):
        return torch.arange(
            0, (batch + 1) * length, length, dtype=torch.int32, device=q.device
        )

    out = kernel(
        pack(q), pack(k), pack(v), offsets(rows), offsets(context), rows, context
    )
    return out.view(batch, rows, heads, dim).transpose(1, 2).to(q.dtype)


# Flattened table batches can exceed the CUDA grid even for short sequences.
SDPA_MAX_BATCH = 32_768
CUDA_GRID_LIMIT = 65_535  # Flash SDPA uses one grid-y slot per independent sequence.


def batched_sdpa(
    q, k, v, mask=None, *, dropout=0.0, max_batch=SDPA_MAX_BATCH, scale=None, enable_gqa=False
):
    """Split independent tables along axis 0, preserving the full attention context.

    A mask with fewer axes than the query, or a singleton batch of K/V or masks,
    broadcasts across all chunks. This is independent of query sequence tiling.
    """
    batch = q.size(0)
    if max_batch is None or batch <= max_batch:
        return F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, dropout_p=dropout, scale=scale, enable_gqa=enable_gqa
        )

    def select(tensor, section):
        if tensor is None or tensor.ndim < q.ndim or tensor.size(0) == 1:
            return tensor
        return tensor[section]

    outputs = []
    for start in range(0, batch, max_batch):
        section = slice(start, start + max_batch)
        outputs.append(
            F.scaled_dot_product_attention(
                q[section], select(k, section), select(v, section),
                attn_mask=select(mask, section), dropout_p=dropout, scale=scale, enable_gqa=enable_gqa,
            )
        )
    return torch.cat(outputs)


@compile_region
def sdpa(q, k, v, *, mask, scale, dropout, site, chunk_size):
    return batched_sdpa(
        q, k, v, mask, scale=scale, dropout=dropout,
        max_batch=CUDA_GRID_LIMIT if q.is_cuda and q.ndim == 4 else None,
        # SDPA needs a Python bool even when Dynamo traces symbolic head counts.
        enable_gqa=True if q.size(-3) != k.size(-3) else False,
    )


def chunked_sdpa(q, k, v, *, mask, scale, dropout, site, chunk_size):
    pieces = []
    for start in range(0, q.size(-2), chunk_size):
        end = start + chunk_size
        local = mask if mask is None or mask.size(-2) == 1 else mask[..., start:end, :]
        pieces.append(
            sdpa(
                q[..., start:end, :],
                k,
                v,
                mask=local,
                scale=scale,
                dropout=dropout,
                site=site,
                chunk_size=chunk_size,
            )
        )
    return torch.cat(pieces, dim=-2) if pieces else q


@dataclass(frozen=True)
class _Backend:
    function: Callable
    supports: Callable | None = None
    kv_formats: tuple[str, ...] = ()
    calibration_eligible: Callable | None = None
    fallback: str | None = None
    compute_precision: str = "input"
    query_scale_source: str = "none"
    preferred_kv_format: str = "native"

    @property
    def quantized_compute(self):
        return self.compute_precision not in ("input", "fp16", "bf16", "fp32", "fp64")


_BACKENDS = {}


def register_attention_backend(
    name,
    function,
    *,
    supports=None,
    accepts_fp8_kv=False,
    kv_formats=(),
    preferred_kv_format="native",
    fp8_query_scale=None,
    fallback=None,
    compute_precision=None,
    query_scale_source=None,
    calibration_eligible=None,
):
    """Register an attention implementation.

    kv_formats selects which quantized projections the kernel reads directly.
    preferred_kv_format selects the storage for an explicit auto policy.
    accepts_fp8_kv is the per-head E4M3 shorthand. Calibrated kernels also
    receive query_scale from the support rows. calibration_eligible accepts
    the same arguments as fp8_eligible. Its legacy spelling fp8_query_scale
    implies fp8/support unless specified. Dynamic scales are computed by the
    backend itself. supports may return False or a rejection reason string.
    A fallback must already exist.
    """
    if calibration_eligible is not None and fp8_query_scale is not None:
        raise ValueError("Specify only one calibration eligibility predicate")
    if compute_precision is None:
        compute_precision = "fp8" if fp8_query_scale is not None else "input"
    if query_scale_source is None:
        query_scale_source = "support" if fp8_query_scale is not None else "none"
    if fp8_query_scale is not None:
        calibration_eligible = fp8_query_scale
    formats = (kv_formats,) if isinstance(kv_formats, str) else tuple(kv_formats)
    if accepts_fp8_kv and "fp8_per_head" not in formats:
        formats += ("fp8_per_head",)
    if (
        not isinstance(name, str)
        or not name.strip()
        or name == "native"
        or name in _BACKENDS
        or not callable(function)
        or (supports is not None and not callable(supports))
        or (calibration_eligible is not None and not callable(calibration_eligible))
        or not isinstance(compute_precision, str)
        or not compute_precision.strip()
        or query_scale_source not in ("none", "support", "dynamic")
        or (calibration_eligible is not None and query_scale_source != "support")
        or (preferred_kv_format != "native" and preferred_kv_format not in formats)
        or any(fmt not in kv_cache_formats() or fmt == "native" for fmt in formats)
        or (fallback is not None and fallback not in _BACKENDS)
    ):
        raise ValueError(f"Invalid or already registered attention backend: {name!r}")
    _BACKENDS[name] = _Backend(
        function,
        supports,
        formats,
        calibration_eligible,
        fallback,
        compute_precision,
        query_scale_source,
        preferred_kv_format,
    )


def attention_backend_info(name):
    """Describe a registered kernel; native selection is resolved by the family."""
    if name == "native":
        return dict(
            compute_precision="family",
            query_scale_source="family",
            kv_formats=None,
            preferred_kv_format="native",
            fallback=None,
        )
    backend = _BACKENDS[name]
    info = dict(
        compute_precision=backend.compute_precision,
        query_scale_source=backend.query_scale_source,
        kv_formats=backend.kv_formats,
        preferred_kv_format=backend.preferred_kv_format,
        fallback=backend.fallback,
    )
    if name == "fp8":
        info.update(
            fp8_query_scaling=FP8_QUERY_SCALING,
            min_context=DEFAULT_FP8_MIN_CONTEXT,
            head_dims=FP8_HEAD_DIMS,
            cuda_capabilities=FP8_CUDA_CAPABILITIES,
            supports_mask=False,
            supports_dropout=False,
            supports_grad=False,
            requires_triton=True,
        )
    return info


def check_attention(selection, device, *, context_rows=None, head_dim=None, fp8_min_context=None, strict=False):
    """Check known constraints without allocating projections or claiming runtime coverage."""
    for key, value in (("context_rows", context_rows), ("head_dim", head_dim)):
        if value is not None and (type(value) is not int or value <= 0):
            raise ValueError(f"{key} must be a positive integer")
    groups = selection if isinstance(selection, dict) else {"icl": selection}
    device = torch.device(device)
    results = {}
    for group, name in groups.items():
        info = attention_backend_info(name)
        reason = None
        if name == "fp8":
            threshold = fp8_min_context or DEFAULT_FP8_MIN_CONTEXT
            if device.type == "cuda" and (
                not torch.cuda.is_available()
                or device.index is not None and device.index >= torch.cuda.device_count()
            ):
                reason = "cuda_unavailable"
            else:
                reason = fp8_rejection(device, context_rows, threshold, head_dim)
        if reason and strict:
            raise RuntimeError(f"Attention backend {name!r} rejected for {group} on {device}: {reason}")
        results[group] = dict(
            requested=name, device=str(device), fallback=info["fallback"],
            status="ineligible" if reason else "runtime_check", reason=reason,
        )
    return results


def attention_backends(*, include_fp8=True, include_support_scale=True):
    names = (
        name
        for name, backend in _BACKENDS.items()
        if (include_fp8 or not backend.quantized_compute)
        and (include_support_scale or backend.query_scale_source != "support")
    )
    return ("native", *sorted(names))


def resolve_kv_policy(selection, attention_backend):
    """Resolve explicit auto per group, leaving physical formats and release aliases alone."""
    def resolve(group, fmt):
        if fmt != "auto":
            return fmt
        name = group_setting(attention_backend, group)
        return attention_backend_info(name)["preferred_kv_format"]

    if isinstance(selection, dict):
        return {group: resolve(group, fmt) for group, fmt in selection.items()}
    return resolve("icl", selection)


def accepts_kv_format(name, storage_format):
    return name != "native" and storage_format in _BACKENDS[name].kv_formats


def uses_support_query_scale(name):
    return name != "native" and _BACKENDS[name].query_scale_source == "support"


def needs_query_calibration(
    name, tensor, rows, threshold, mask=None, dropout=0.0, *, head_dim=None
):
    """Gate support Q projection even when the last layer normally projects queries only."""
    if not uses_support_query_scale(name):
        return False
    eligible = _BACKENDS[name].calibration_eligible
    return eligible is None or eligible(
        tensor, rows, threshold, mask, dropout, head_dim=head_dim
    )


def calibrated_queries(
    backend,
    reference,
    context_rows,
    threshold,
    *,
    row_dim,
    project=None,
    calibration_rows=None,
    site=None,
    cached_scale=None,
    mask=None,
    dropout=0.0,
    head_dim=None,
):
    """Get transformed Q and its support scale. Zero calibration rows means replay.

    Defer the family's projection/scaling until the backend can use it. A replay
    without a saved scale follows the normal uncalibrated path.
    """
    if isinstance(backend, FP8Execution):
        if backend.query_scaling == "dynamic":
            return None, None
        backend = "fp8"
    rows = context_rows if calibration_rows is None else calibration_rows
    if not rows and cached_scale is None:
        return None, None
    if not needs_query_calibration(
        backend,
        reference,
        context_rows,
        threshold,
        mask,
        dropout,
        head_dim=head_dim,
    ):
        if (
            site
            and not torch.compiler.is_compiling()
            and (calls := _calls.get()) is not None
            and uses_support_query_scale(backend)
        ):
            reason = (
                _fp8_ineligible_reason(
                    reference, context_rows, threshold, mask, dropout, head_dim=head_dim
                )
                if backend == "fp8"
                else "calibration_predicate"
            )
            calls.calibration_skips.add((site, backend, reason))
        return None, None
    q = reference if project is None else project()
    return q, support_query_scale(q, rows, row_dim=row_dim) if rows else cached_scale


def attend_context_heads(
    backend, q, k, v, *, site, chunk_size, fp8_min_context, calibration_rows=0,
    scale_cache=None, mask=None, dropout=0.0, batch_shape=None, scale=None, readout=None,
):
    """Dispatch transformed [batch, heads, rows, dim] queries against support K/V.

    Calibrate only on the support prefix. A replay has zero calibration rows,
    even when K/V are freshly projected from cached layer inputs.
    """
    if readout is not None:
        record_attention_heads(readout, q, k, backend=backend, mask=mask, scale=scale)
    query_scale = None
    if backend not in ("sdpa", "chunked_sdpa"):
        saved = scale_cache.query_scale if scale_cache is not None else None
        _, query_scale = calibrated_queries(
            backend, q, k.shape[-2], fp8_min_context, site=site, row_dim=-2,
            calibration_rows=calibration_rows, mask=mask, dropout=dropout,
            cached_scale=None if saved is None else saved.reshape(-1, *saved.shape[-3:]),
        )
        if calibration_rows and scale_cache is not None and query_scale is not None:
            shape = q.shape[:-3] if batch_shape is None else batch_shape
            scale_cache.query_scale = query_scale.reshape(*shape, *query_scale.shape[-3:])
    return attend_heads(
        backend, q, k, v, site=site, chunk_size=chunk_size,
        mask=mask, dropout=dropout, query_scale=query_scale, scale=scale,
    )


_use_fa3 = ContextVar("tabkit_use_fa3", default=True)


@contextmanager
def flash_attn3_toggle(enabled):
    """Keep an inference stage's optional FA3 choice local to the current call."""
    token = _use_fa3.set(enabled)
    try:
        yield
    finally:
        _use_fa3.reset(token)


@lru_cache(maxsize=1)
def _fa3_kernel():
    try:
        from flash_attn_interface import flash_attn_varlen_func
    except ImportError:
        return None
    return flash_attn_varlen_func


# Adapted from TabICL v2 (Soda team @ Inria, BSD-3-Clause) and Lattice.
def sdpa_with_flattened_batch(
    q, k, v, attn_mask=None, dropout_p=0.0, ssmax_layer=None, *,
    backend="native", site=None, query_chunk_size=256,
    scale_cache=None, calibration_rows=0, fp8_min_context=DEFAULT_FP8_MIN_CONTEXT,
    need_weights=False, readout=None,
):
    """Share table flattening, query scaling and dispatch across TabICL-style layers."""
    shape = q.shape

    def flatten(t):
        return t.reshape(-1, *t.shape[-3:])

    q = flatten(q)
    if len(k.shape) != 4:
        k, v = map_projection(flatten, k), map_projection(flatten, v)
    if attn_mask is not None:
        attn_mask = flatten(attn_mask)
    if ssmax_layer is not None:
        q = ssmax_layer(q, k.shape[-2])

    if readout is not None:
        record_attention_heads(readout, q, k, backend=backend, mask=attn_mask)
    # Returning pre-softmax scores requires explicit attention.
    if need_weights:
        if dropout_p:
            raise ValueError("need_weights does not support dropout.")
        if isinstance(k, QuantizedProjection):
            k, v = unpack_kv(k, v, dtype=q.dtype, row_dim=-2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(q.size(-1))
        if attn_mask is not None:
            if attn_mask.dtype == torch.bool:
                scores = scores.masked_fill(attn_mask, float("-inf"))
            else:
                scores = scores + attn_mask
        out = torch.matmul(scores.softmax(dim=-1), v)
        return out.view(shape), scores.view(*shape[:-1], k.size(-2))

    if backend == "native":
        fmt = k.storage_format if isinstance(k, QuantizedProjection) else None
        if fmt is not None:
            k, v = unpack_kv(k, v, dtype=q.dtype, row_dim=-2)
        if (
            q.is_cuda and attn_mask is None and not dropout_p and _use_fa3.get()
            and (kernel := _fa3_kernel()) is not None
        ):
            out = flash_attention_3_varlen(q, k, v, kernel=kernel)
            executed = "flash_attention_3"
        else:
            out = batched_sdpa(
                q, k, v, attn_mask, dropout=dropout_p,
                max_batch=CUDA_GRID_LIMIT if q.is_cuda else None,
            )
            executed = "sdpa"
        if site is not None:
            record_attention_call(site, executed, q=q, k=k, v=v)
            if fmt is not None:
                record_kv_read(site, executed, fmt, "dequantized")
    else:
        out = attend_context_heads(
            backend, q, k, v, site=site, chunk_size=query_chunk_size,
            mask=attn_mask, dropout=dropout_p, fp8_min_context=fp8_min_context,
            calibration_rows=calibration_rows, scale_cache=scale_cache, batch_shape=shape[:-3],
        )
    return out.reshape(shape)


register_attention_backend("sdpa", sdpa)
register_attention_backend("chunked_sdpa", chunked_sdpa)
register_attention_backend(
    "fp8",
    _attend_fp8,
    supports=_supports_fp8,
    kv_formats=("fp8_per_head", "fp8_per_head_centered"),
    preferred_kv_format="fp8_per_head_centered",
    compute_precision="fp8",
    query_scale_source="support",
    calibration_eligible=fp8_eligible,
    fallback="sdpa",
)


def attend_heads(
    name,
    q,
    k,
    v,
    *,
    site,
    chunk_size,
    mask=None,
    scale=None,
    dropout=0.0,
    query_scale=None,
):
    """Dispatch projected tensors in the backend layout [..., heads, rows, dim]."""
    options = dict(
        mask=mask, scale=scale, dropout=dropout, site=site, chunk_size=chunk_size
    )
    dynamic_q = False
    rejection = None
    if isinstance(name, FP8Execution):
        if name.query_scaling == "dynamic":
            query_scale = None
        if query_scale is None:
            rejection = name.uncalibrated_rejection(q, k.shape[-2], mask, dropout)
            dynamic_q = rejection is None
        name = "fp8"
    requested = name
    source = k, v
    fmt = k.storage_format if isinstance(k, QuantizedProjection) else None
    dense = None
    while True:
        backend = _BACKENDS[name]
        direct = fmt is not None and fmt in backend.kv_formats
        args = (
            dict(options, query_scale=query_scale)
            if backend.query_scale_source == "support"
            else options
        )
        if dynamic_q and name == "fp8":
            args = dict(args, dynamic_q=True)
        while True:
            if fmt is not None and not direct:
                if dense is None:
                    dense = unpack_kv(*source, dtype=q.dtype, row_dim=-2)
                k, v = dense
            else:
                k, v = source
            if name == "fp8" and rejection is not None:
                supported = rejection
            else:
                supported = (
                    True
                    if backend.supports is None
                    else backend.supports(q, k, v, **args)
                )
            if not isinstance(supported, str) and supported:
                result = backend.function(q, k, v, **args)
                record_attention_call(site, name, requested=requested, q=q, k=k, v=v)
                if (
                    name == "fp8"
                    and not torch.compiler.is_compiling()
                    and (calls := _calls.get()) is not None
                ):
                    calls.query_scales.add(
                        (site, "dynamic" if dynamic_q else "support")
                    )
                if fmt is not None:
                    if not direct and name == "fp8":
                        record_kv_read(site, name, fmt, "requantized")
                    record_kv_read(
                        site, name, fmt, "packed" if direct else "dequantized"
                    )
                return result
            reason = supported if isinstance(supported, str) else "unsupported_inputs"
            if fmt is not None and not direct:
                record_kv_read(site, name, fmt, "dequantized_for_probe")
            if backend.fallback is not None:
                record_attention_rejection(site, name, backend.fallback, reason)
                name = backend.fallback
                break
            if direct:
                record_attention_rejection(site, name, name, reason)
                direct = False
                continue
            raise ValueError(
                f"Attention backend {name!r} does not support {site!r} on {q.device} ({q.dtype}): {reason}"
            )


def attend(
    name,
    q,
    k,
    v,
    *,
    site,
    chunk_size,
    mask=None,
    scale=None,
    dropout=0.0,
    query_scale=None,
):
    """Row-major projections [..., rows, heads, dim] for Kumo and TabPFN."""
    out = attend_heads(
        name,
        q.transpose(-3, -2),
        map_projection(lambda t: t.transpose(-3, -2), k),
        map_projection(lambda t: t.transpose(-3, -2), v),
        mask=mask,
        scale=scale,
        dropout=dropout,
        site=site,
        chunk_size=chunk_size,
        query_scale=None if query_scale is None else query_scale.transpose(-3, -2),
    )
    return out.transpose(-3, -2)


def attend_table(
    name,
    q,
    k,
    v,
    *,
    site,
    chunk_size,
    scale=None,
    mask=None,
    query_scale=None,
    batch_limit=None,
):
    """Flatten broadcast table axes while preserving packed heads and their scales."""
    batch = torch.broadcast_shapes(q.shape[:-3], k.shape[:-3])

    def flatten(t):
        return t.expand(*batch, *t.shape[-3:]).reshape(-1, *t.shape[-3:])

    q, k, v = flatten(q), map_projection(flatten, k), map_projection(flatten, v)
    if query_scale is not None:
        query_scale = flatten(query_scale)
    options = dict(site=site, chunk_size=chunk_size, scale=scale, mask=mask)
    if batch_limit is None and q.is_cuda:
        batch_limit = 65_535
    if mask is None and batch_limit is not None and q.size(0) > batch_limit:
        outputs = []
        for start in range(0, q.size(0), batch_limit):
            batch_slice = slice(start, start + batch_limit)
            take = itemgetter(batch_slice)

            outputs.append(
                attend(
                    name,
                    q[batch_slice],
                    map_projection(take, k),
                    map_projection(take, v),
                    query_scale=None
                    if query_scale is None
                    else query_scale[batch_slice],
                    **options,
                )
            )
        out = torch.cat(outputs)
    else:
        out = attend(name, q, k, v, query_scale=query_scale, **options)
    return out.reshape(*batch, *out.shape[-3:])

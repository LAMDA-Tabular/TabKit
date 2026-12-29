"""Optional, scoped observations of real table inference calls."""

from collections import defaultdict
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field, is_dataclass

import torch

from .member_cache import MemberTransfers, member_transfer_snapshot, record_member_transfers
from .nn._attention_trace import attention_phase
from .nn._backends import record_operator_backends, suspend_operator_recording
from .nn.attention import AttentionCalls, record_attention_backends
from .nn.kv_cache import record_kv_cache_formats
from .tab_tensor import record_table_conversions

_batch_records = ContextVar("inference_batch_records", default=None)
_active_batch = ContextVar("active_inference_batch", default=None)


@contextmanager
def inference_phase(phase, *, compiled=False):
    """Track warmup attention separately and exclude it from operator summaries."""
    operators = suspend_operator_recording() if phase == "warmup" else nullcontext()
    with attention_phase(phase, compiled=compiled), operators:
        yield


@contextmanager
def record_batch_sizes():
    records = []
    token = _batch_records.set(records)
    try:
        yield records
    finally:
        _batch_records.reset(token)


def _prediction_counts(batches, transfers):
    return {
        "member_h2d_groups": transfers.groups,
        "member_h2d_bytes": transfers.nbytes,
        "member_h2d_pinned_bytes": transfers.pinned_bytes,
        "member_cache_reads": transfers.reads,
        "member_staging_reuses": transfers.staging_reuses,
        "query_batches": len(batches),
        "query_rows": sum(batch["query_rows"] for batch in batches),
        "query_oom_retries": sum(batch.get("query_oom_retries", 0) for batch in batches),
    }


def prediction_counters():
    """Cumulative staging and outer prediction calls within an active inference trace."""
    transfers = member_transfer_snapshot()
    batches = _batch_records.get()
    if transfers is None or batches is None:
        return None
    return _prediction_counts(batches, transfers)


def _inference_settings(head, context, cache_device, plan):
    config = getattr(head, "config", None)
    if plan is None:
        # Ordinary model-defined batching may only be known inside the family.
        group = getattr(config, "member_batch_size", None)
        group = group if isinstance(group, int) else None
        transfer = None
        if context is not None and cache_device == "cpu_members":
            parameter = next(head.parameters(), None)
            if parameter is not None and parameter.device.type == "cuda":
                transfer = context.max_transfer_group_size
        batch = dict(
            member_batch_size=group,
            transfer_group_size=transfer,
            query_group_size=getattr(context, "max_query_group_size", None),
            query_batch_size=getattr(config, "query_batch_size", None),
            budget_bytes=None,
        )
    else:
        batch = asdict(plan)
    return dict(
        context_kind=context.kind if context is not None else "raw",
        cache_device=cache_device,
        num_estimators=getattr(config, "num_estimators", None),
        cache_traversal=getattr(context, "cache_traversal", None),
        kv_cache_format=getattr(config, "kv_cache_format", "native"),
        attention_backend=getattr(config, "attention_backend", None),
        fp8_min_context=getattr(config, "fp8_min_context", None),
        fp8_query_scaling=getattr(config, "fp8_query_scaling", None),
        **batch,
    )


def fitted_inference_settings(head, context, cache_device, plan=None):
    """Describe the fitted head and its batch plan without running inference."""
    settings = _inference_settings(head, context, cache_device, plan)
    parameter = next(head.parameters(), None)
    settings["device"] = str(parameter.device) if parameter is not None else None
    settings["weight_dtype"] = (
        str(parameter.dtype).removeprefix("torch.") if parameter is not None else None
    )
    config = getattr(head, "config", None)
    settings["seed"] = getattr(config, "seed", None)
    for key in ("preprocessing", "postprocessing"):
        value = getattr(config, key, None)
        settings[key] = asdict(value) if is_dataclass(value) else value
    return settings


def record_staged_group(width):
    """Record a query-dependent slice when it reaches the forward pass."""
    batch = _active_batch.get()
    if batch is not None:
        batch.setdefault("staged_group_sizes", []).append(width)


@contextmanager
def record_prediction_batch(
    head,
    plan,
    context,
    *,
    phase,
    seed,
    summary,
    query_rows,
    cache_device,
    query_input=None,
    internal_query_batch_size=None,
):
    records = _batch_records.get()
    if records is None:
        yield None
        return
    records.append(
        dict(
            phase=phase,
            seed=seed,
            torch_num_threads=torch.get_num_threads(),
            **summary,
            query_input=query_input,
            query_rows=query_rows,
            internal_query_batch_size=internal_query_batch_size,
            **_inference_settings(head, context, cache_device, plan),
        )
    )
    batch = records[-1]
    token = _active_batch.set(batch)
    try:
        yield batch
    finally:
        _active_batch.reset(token)


@dataclass
class InferenceTrace:
    batches: list
    attention: AttentionCalls
    kv_formats: set
    rmsnorm: set
    transfers: MemberTransfers
    table_conversions: dict
    operator_backends: dict = field(default_factory=dict)
    triton_ops_by_phase: dict[str, set[str]] = field(default_factory=dict)

    @property
    def triton_ops(self) -> tuple[str, ...]:
        """Distinct TabKit operations observed using Triton, including unscoped calls."""
        return tuple(sorted(set().union(*self.triton_ops_by_phase.values())))

    def metrics(self):
        """Flat observations with the same column names as the Lite runner."""
        # Validation predictions and the final refit both contribute to Fit.
        ops = self.triton_ops_by_phase
        fit_ops = set().union(*(ops.get(phase, ()) for phase in ("fit", "validation", "refit")))
        return {
            **_prediction_counts(self.batches, self.transfers),
            "table_conversions": ",".join(
                f"{route}={count}" for route, count in sorted(self.table_conversions.items())
            ),
            **self.attention.summary(),
            **{
                f"{phase}_{key}": value
                for phase in ("fit", "validation", "refit", "predict", "warmup")
                for key, value in self.attention.summary(phase).items()
            },
            "attention_dispatch": ",".join(
                f"{s}={b}" for s, b in sorted(self.attention)
            ),
            "attention_fallbacks": ",".join(
                f"{s}:{r}->{b}" for s, r, b in sorted(self.attention.fallbacks)
            ),
            "attention_fallback_reasons": ",".join(
                f"{s}:{r}->{b}={reason}" for s, r, b, reason in sorted(self.attention.fallback_reasons)
            ),
            "attention_calibration_skips": ",".join(
                f"{s}:{b}={reason}" for s, b, reason in sorted(self.attention.calibration_skips)
            ),
            "fp8_query_scales_used": ",".join(
                f"{s}={source}" for s, source in sorted(self.attention.query_scales)
            ),
            "attention_kv_reads": ",".join(
                f"{s}:{b}:{fmt}={mode}" for s, b, fmt, mode in sorted(self.attention.kv_reads)
            ),
            "kv_storage_formats_used": ",".join(
                sorted({fmt for _, fmt in self.kv_formats})
            ),
            "kv_storage_by_site": ",".join(
                sorted(f"{s}={fmt}" for s, fmt in self.kv_formats if s is not None)
            ),
            "rmsnorm_backends_used": ",".join(sorted(self.rmsnorm)),
            "triton_ops": ",".join(self.triton_ops),
            "fit_triton_ops": ",".join(sorted(fit_ops)),
            "infer_triton_ops": ",".join(sorted(ops.get("predict", ()))),
            # Keep model-specific names in the summary instead of widening each row.
            **{
                f"{op}_backends_used": ",".join(sorted(backends))
                for op, backends in self.operator_backends.items()
                if op != "rmsnorm" and "." not in op
            },
        }


@contextmanager
def record_inference(*, strict=False):
    """Observe fit and/or predict in this scope, including dispatch and stored KV."""
    triton_by_phase = defaultdict(set)
    with (
        record_batch_sizes() as batches,
        record_attention_backends(strict=strict) as attention,
        record_kv_cache_formats() as kv_formats,
        record_operator_backends(triton_by_phase=triton_by_phase) as operators,
        record_member_transfers() as transfers,
        record_table_conversions() as conversions,
    ):
        yield InferenceTrace(
            batches, attention, kv_formats, operators["rmsnorm"], transfers, conversions,
            operator_backends=operators, triton_ops_by_phase=triton_by_phase,
        )

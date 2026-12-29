"""Attention dispatch observations, scoped to the current request."""

from collections import Counter, defaultdict
from contextlib import contextmanager
from contextvars import ContextVar

import torch


_calls = ContextVar("table_attention_calls", default=None)
current_phase = ContextVar("table_inference_phase", default="unscoped")


class AttentionCalls(set):
    """Distinct kernels plus counts of logical calls before internal SDPA tiling."""

    def __init__(self, *, strict=False):
        super().__init__()
        self.strict = strict
        self._rejections = defaultdict(set)
        self.kv_reads = set()
        self.calibration_skips = set()
        self.query_scales = set()
        self.counts = Counter()
        self.flops = Counter()
        self.read_counts = Counter()
        self.compiled_phases = set()

    @property
    def fallbacks(self):
        return {
            (site, requested, actual)
            for _, site, requested, actual in self.counts if requested != actual
        }

    @property
    def fallback_reasons(self):
        return {
            (site, name, fallback, reason)
            for (_, site, name), entries in self._rejections.items()
            for fallback, reason in entries
        }

    def decisions(self, phase=None):
        """Observed routes per site and phase. Compiled internals can be invisible."""
        return [
            dict(
                phase=stage, site=site, requested=requested, effective=actual, calls=count,
                reasons=sorted({
                    reason
                    for fallback, reason in self._rejections.get((stage, site, requested), ())
                    if requested != actual or fallback == actual
                }),
            )
            for (stage, site, requested, actual), count in self.counts.items()
            if phase is None or phase == stage
        ]

    def summary(self, phase=None):
        """Count by actual backend. Weight FP8 coverage by requested QK and PV work."""
        counts = Counter()
        reads = Counter()
        requested = used = fallbacks = 0
        for key, count in self.counts.items():
            stage, _, target, actual = key
            if phase is not None and phase != stage:
                continue
            counts[actual] += count
            if target != actual:
                fallbacks += count
            if target == "fp8":
                requested += self.flops[key]
                if actual == "fp8":
                    used += self.flops[key]
        for (stage, _, _, _, mode), count in self.read_counts.items():
            if phase is None or stage == phase:
                reads[mode] += count
        partial = bool(self.compiled_phases) if phase is None else phase in self.compiled_phases
        return dict(
            attention_calls=counts.total(),
            attention_backend_calls=",".join(f"{k}={v}" for k, v in sorted(counts.items())),
            attention_fallback_calls=fallbacks,
            attention_compiled=partial,
            fp8_requested_flops=requested,
            fp8_executed_flops=used,
            fp8_coverage=used / requested if requested and not partial else None,
            kv_packed_reads=reads["packed"],
            kv_dequantized_reads=reads["dequantized"],
            kv_folded_scale_reads=reads["folded_scales"],
            kv_requantizations=reads["requantized"],
        )


@contextmanager
def record_attention_backends(*, strict=False):
    """Collect visible calls. Strict mode rejects registered backend fallbacks."""
    calls = AttentionCalls(strict=strict)
    token = _calls.set(calls)
    try:
        yield calls
    finally:
        _calls.reset(token)


def strict_attention_enabled():
    calls = _calls.get()
    return calls is not None and calls.strict


@contextmanager
def attention_phase(phase, *, compiled=False):
    calls = _calls.get()
    if calls is None:
        yield
        return
    if compiled:
        # TabKit selects the registered backend outside compiled tensor kernels.
        # Counts may still omit native attention inside a compiled region.
        calls.compiled_phases.add(phase)
    token = current_phase.set(phase)
    try:
        yield
    finally:
        current_phase.reset(token)


def record_attention_rejection(site, name, fallback, reason):
    if not torch.compiler.is_compiling() and (calls := _calls.get()) is not None:
        calls._rejections[current_phase.get(), site, name].add((fallback, reason))
        if calls.strict:
            raise RuntimeError(f"Attention fallback at {site}: {name} -> {fallback} ({reason})")


def record_kv_read(site, name, fmt, mode):
    if not torch.compiler.is_compiling() and (calls := _calls.get()) is not None:
        calls.kv_reads.add((site, name, fmt, mode))
        calls.read_counts[current_phase.get(), site, name, fmt, mode] += 1


def record_attention_call(site, name, *, q, k, v, requested=None):
    if not torch.compiler.is_compiling() and (calls := _calls.get()) is not None:
        calls.add((site, name))
        key = (current_phase.get(), site, requested or name, name)
        calls.counts[key] += 1
        calls.flops[key] += 2 * q.shape[:-1].numel() * k.shape[-2] * (q.shape[-1] + v.shape[-1])

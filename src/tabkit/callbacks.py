"""Request-local observers. No hooks or user objects are attached to model weights."""

from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass, replace
from functools import wraps

import numpy as np
import torch

from .modeling_outputs import OutputMetadata, TabModelOutput, align_fitted_classes, score_metadata
from .prepared_query import PreparedQuery
from .tab_tensor import TabTensor


@dataclass(frozen=True)
class MemberOutput:
    """Aligned inputs to a family's reduction, shaped [members, rows, ...].

    Values precede the outer inverse target and final output transforms. The
    meaning of the last dimension is given by kind. Classes are attached by
    predict_members when the fitted labels are available. Only this completed
    request has a final prediction. Partial callback windows leave it unset.
    """

    values: np.ndarray
    kind: str
    classes: np.ndarray | None = None
    metadata: OutputMetadata | None = None
    prediction: np.ndarray | None = None


@dataclass(frozen=True)
class InferenceEvent:
    stage: str
    value: object
    phase: str


_STAGES = ("context", "query", "members", "forward", "output")
_observers = ContextVar("table_inference_callbacks", default={})
_phase = ContextVar("table_inference_phase", default="predict")
_member_source = ContextVar("table_member_source", default=None)


@contextmanager
def inference_callback(callback, *, stages=_STAGES):
    """Observe selected stages within this scope, including nested calls.

    Each callback receives a snapshot. No snapshots are made for unobserved stages.
    A member event covers one reduction window, which can be smaller than a query batch.
    """
    if not callable(callback):
        raise TypeError("callback must accept an InferenceEvent")
    hooks = _observers.get().copy()
    for stage in (stages,) if isinstance(stages, str) else stages:
        if stage not in _STAGES:
            raise ValueError(
                f"Unknown callback stage {stage!r}. Expected one of {_STAGES}"
            )
        hooks[stage] = (*hooks.get(stage, ()), callback)
    token = _observers.set(hooks)
    try:
        yield
    finally:
        _observers.reset(token)


@contextmanager
def forward_phase(phase, *, head=None, target=None):
    token = _phase.set(phase)
    source = _member_source.set((head, target)) if observing_members() else None
    try:
        yield
    finally:
        if source is not None:
            _member_source.reset(source)
        _phase.reset(token)


def emit(stage, value, *, phase=None):
    for hook in _observers.get().get(stage, ()):
        # Deepcopy cannot copy non-leaf tensors. Never retain a query graph in an observer.
        if isinstance(value, TabTensor):
            with torch.no_grad():
                snapshot = value.copy()
        elif isinstance(value, PreparedQuery):
            snapshot = value._snapshot()
        elif isinstance(value, TabModelOutput):
            snapshot = deepcopy(replace(value, scores=value.scores.detach()))
        else:
            snapshot = deepcopy(value)
        hook(InferenceEvent(stage, snapshot, phase or _phase.get()))


@contextmanager
def inner_member():
    """Hide reductions inside a single outer member, including auxiliary class heads."""
    if not observing_members():
        yield
        return
    hooks = _observers.get().copy()
    hooks.pop("members", None)
    request = _tensor_request.set(None)
    token = _observers.set(hooks)
    try:
        yield
    finally:
        _observers.reset(token)
        _tensor_request.reset(request)


def observing_members():
    return "members" in _observers.get() or _tensor_request.get() is not None


def _member_metadata(values, kind, quantile_levels):
    source = _member_source.get()
    if source is None:
        return None
    head, target = source
    steps = () if target is None or target.transformer is None else target.name
    return score_metadata(
        head, kind, values, members=True, quantile_levels=quantile_levels,
        target_transforms=(steps,) if isinstance(steps, str) else steps,
    )


def observe_members(values, kind, *, align=None, quantile_levels=None):
    """Publish one complete aligned reduction window, only when requested."""
    if not observing_members():
        return
    if align is not None:
        values = align(values)
    if not isinstance(values, torch.Tensor):
        values = np.asarray(values)
    if kind in ("mean", "standardized_mean") and values.ndim == 3 and values.shape[-1] == 1:
        values = values[..., 0]
    if (request := _tensor_request.get()) is not None and (request.host or isinstance(values, torch.Tensor)):
        if kind == "logits":
            retain_logits(values)
        if request.members:
            request.parts.append((values, kind, _member_metadata(values, kind, quantile_levels)))
    if "members" not in _observers.get():
        return
    if isinstance(values, torch.Tensor):
        values = values.detach().cpu()
        if values.dtype == torch.bfloat16:
            values = values.float()
        values = values.numpy()
    metadata = _member_metadata(values, kind, quantile_levels)
    emit("members", MemberOutput(values, kind, metadata=metadata))


def _same_grid(a, b):
    if torch.is_tensor(a) or torch.is_tensor(b):
        return torch.is_tensor(a) and torch.is_tensor(b) and torch.equal(a, b)
    return np.array_equal(a, b)


def _same_coordinates(a, b):
    if a is None or b is None:
        return a is b
    return (
        a.target_space == b.target_space
        and a.target_transforms == b.target_transforms
        and _same_grid(a.levels, b.levels)
        and _same_grid(a.borders, b.borders)
    )


def collect_members(run, rows, classes):
    parts = []
    with inference_callback(lambda event: parts.append(event.value), stages="members"):
        prediction = run()
    if not parts:
        raise NotImplementedError(
            "This prediction path does not expose individual ensemble members"
        )
    first = parts[0]
    if (
        any(
            p.kind != first.kind
            or not _same_coordinates(p.metadata, first.metadata)
            or p.values.ndim < 2
            or p.values.shape[:1] + p.values.shape[2:]
            != first.values.shape[:1] + first.values.shape[2:]
            for p in parts
        )
        or sum(p.values.shape[1] for p in parts) != rows
    ):
        raise NotImplementedError(
            "This path does not expose a single aligned member axis across query windows"
        )
    values = (
        first.values
        if len(parts) == 1
        else np.concatenate([p.values for p in parts], axis=1)
    )
    if classes is not None:
        if first.kind not in (
            "logits",
            "log_probabilities",
            "probabilities",
        ) or values.shape[2:] != (len(prediction.classes),):
            raise NotImplementedError(
                "Member class scores do not cover the fitted labels"
            )
        values = align_fitted_classes(
            values, prediction.classes, len(classes),
            fill=0.0 if first.kind == "probabilities" else -np.inf,
        )
        prediction = align_fitted_classes(prediction.probabilities, prediction.classes, len(classes))
        classes = classes.copy()
    elif prediction is not None:
        prediction = np.asarray(prediction).reshape(rows)
    return MemberOutput(values, first.kind, classes, first.metadata, prediction)


_tensor_request = ContextVar("tab_tensor_members", default=None)


class TensorMembers:
    """Observe a differentiable query or copy aligned pre-temperature logits to the host."""

    def __init__(self, *, logits, members, host=False):
        self.host = host
        self.logits = logits
        self.members = members
        self.raw = []
        self.parts = []

    @contextmanager
    def capture(self):
        token = _tensor_request.set(self)
        try:
            yield
        finally:
            _tensor_request.reset(token)

    def attach(self, result, rows, expected):
        def assemble(parts):
            if not parts or any(
                v.ndim < 2 or v.shape[0] != parts[0].shape[0] or v.shape[2:] != parts[0].shape[2:]
                or (expected is not None and v.shape[0] != expected)
                for v in parts
            ) or sum(v.shape[1] for v in parts) != rows:
                raise NotImplementedError("No aligned member axis for this tensor prediction")
            return torch.cat(parts, dim=1) if len(parts) > 1 else parts[0]

        if self.logits:
            if not self.raw:
                raise NotImplementedError("This fitted path does not expose differentiable logits")
            raw = assemble(self.raw)
            result = replace(
                result, mean_logits=raw.float().mean(0), member_logits=raw if self.members else None
            )
        if self.members:
            if not self.parts or any(
                kind != self.parts[0][1] or not _same_coordinates(metadata, self.parts[0][2])
                for _, kind, metadata in self.parts
            ):
                raise NotImplementedError("This path does not expose consistent tensor members")
            values = assemble([p[0] for p in self.parts])
            result = replace(
                result, member_scores=values, member_kind=self.parts[0][1],
                member_metadata=self.parts[0][2],
            )
        return result

    def collect_logits(self, run, rows, classes):
        """Use the ordinary table recipe, including non-differentiable preprocessing."""
        with self.capture():
            prediction = run()
        parts = self.raw
        if (
            not parts or any(
                v.ndim != 3 or v.shape[0] != len(parts[0]) or v.shape[2] != len(prediction.classes)
                for v in parts
            ) or sum(v.shape[1] for v in parts) != rows
        ):
            raise NotImplementedError("No aligned raw member logits for this prediction path")
        values = np.concatenate(parts, axis=1) if len(parts) > 1 else parts[0]
        return align_fitted_classes(values, prediction.classes, len(classes), fill=-np.inf)


def requesting_logits():
    request = _tensor_request.get()
    return request is not None and request.logits


def retain_logits(values, align=None):
    """Capture pre-softmax values when the reduction receives probabilities."""
    request = _tensor_request.get()
    if request is None or not request.logits:
        return
    if align is not None:
        values = align(values)
    if request.host:
        if isinstance(values, torch.Tensor):
            values = values.detach().to("cpu", torch.float32, copy=True).numpy()
        else:
            values = np.array(values, dtype=np.float32, copy=True)
    request.raw.append(values)


_blocks = ContextVar("table_member_blocks", default=None)


def grouped_members(fn):
    """Reassemble reductions that stream groups in either query or member order."""

    @wraps(fn)
    def run(*args, **kwargs):
        if not observing_members():
            return fn(*args, **kwargs)
        blocks = {}
        token = _blocks.set(blocks)
        try:
            output = fn(*args, **kwargs)
        finally:
            _blocks.reset(token)
        for (kind, axis), pieces in blocks.items():
            cat = torch.cat if isinstance(next(iter(pieces.values()))[0], torch.Tensor) else np.concatenate
            groups = [cat(pieces[key], 1 - axis) for key in sorted(pieces)]
            observe_members(cat(groups, axis), kind)
        return output

    return run


def member_block(values, kind, *, rows=None, members=None):
    """Index a partial reduction by its row or member slice. Other axis is streamed."""
    if (blocks := _blocks.get()) is None:
        return
    if isinstance(values, torch.Tensor) and _tensor_request.get() is None:
        values = values.detach().cpu()
        values = (values.float() if values.dtype == torch.bfloat16 else values).numpy()
    axis, span = (0, members) if members is not None else (1, rows)
    start = 0 if span is None else span.start or 0
    blocks.setdefault((kind, axis), {}).setdefault(start, []).append(
        values.clone() if isinstance(values, torch.Tensor) else np.asarray(values).copy()
    )

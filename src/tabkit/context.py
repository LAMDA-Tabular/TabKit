"""Prepared inference contexts and management of their family-owned tensor caches."""

from collections.abc import Mapping
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, fields, is_dataclass, replace
from threading import RLock

import numpy as np
import torch

from ._projection import next_projection_group, projection_window
from .batching import (
    QueryWindow, query_batch_limit, query_parts, query_windows, request_batch_rows, request_member_limit,
)
from .callbacks import observing_members
from .fit_offload import fit_memory_budget
from .member_cache import MemberBatchCache, iter_member_batches, prefetch_first_group, reuse_staging_slots
from .modeling_outputs import collecting_fitted_rows, collecting_readout
from .tab_tensor import is_cuda_table
from .task import ClassificationPrediction, TabTask, concatenate_predictions, predict_point


def icl_cache_content(requested, query_heads, kv_heads=None, *, kv_format="native"):
    """Compare equivalent per-layer caches, ignoring state common to both.

    A native layer input and its projections share head width and element size,
    so bytes per row are proportional to head counts. Prefer KV on a tie to
    skip reprojection. Explicit ICL quantization requires projected keys/values.
    """
    if requested not in ("auto", "kv", "repr"):
        raise ValueError("cache_content must be auto, kv or repr")
    if requested == "auto":
        kv_heads = query_heads if kv_heads is None else kv_heads
        return "kv" if kv_format != "native" or 2 * kv_heads <= query_heads else "repr"
    if requested == "repr" and kv_format != "native":
        raise ValueError("ICL KV quantization requires cache_content='kv'")
    return requested


@dataclass(frozen=True)
class CacheBlock:
    """An SDK cache subtree. Member indices are in the family's prediction order."""

    component: str
    value: object
    members: tuple[int, ...] = ()
    layer: int | None = None
    name: str = ""


class ManagedCache:
    """Family adapter for the cache attached to one prepared context."""

    # Optional upper bound on members evaluated together by the fitted query path.
    # A transfer group can contain several sequential forwards.
    max_query_group_size = None
    # Opt in only when cached tensor scores reproduce the ordinary point/probability recipe.
    device_queries = False

    @property
    def supports_query_windows(self):
        """True for request-scoped tiling, False for outer slicing, None for head-level batching."""
        # External adapters may already advertise an active window loop.
        return getattr(self, "uses_query_windows", None)

    @property
    def max_transfer_group_size(self):
        """Upper bound on the number of members in a staged group.

        Adapters that split staged groups into narrower forwards or slice the
        cache dynamically can report a transfer limit independent of compute.
        """
        return self.max_query_group_size

    def staging_caches(self):
        """Return the fitted MemberBatchCache collections used in sequence, if known."""
        return None

    @contextmanager
    def replay_windows(
        self, rows, batch_rows, *, bytes_per_row, device=None, max_bytes=None, member_first
    ):
        """Scope staged groups to one request, even if its scores need several windows."""
        windows = query_windows(
            rows,
            batch_rows,
            bytes_per_row=bytes_per_row,
            device=device,
            max_bytes=max_bytes,
            member_first=member_first,
        )
        caches = self.staging_caches() if member_first and rows > batch_rows else None
        with reuse_staging_slots(caches):
            yield windows

    def query_window_options(self, frame):
        """Estimate scratch for families that encode and decode a whole window."""
        raise NotImplementedError

    def map_query_windows(self, frame, predict, *, bytes_per_row=None, device=None, **options):
        """Apply one family forward per window, estimating scratch only for split requests."""
        size = request_batch_rows()
        if size is None or len(frame) <= size:
            return predict(frame, **options)

        def evaluate(window):
            rows = frame
            if window.stop - window.start < len(frame):
                rows = getattr(frame, "iloc", frame)[window.span]
            yield predict(rows, **options)

        budget = (
            self.query_window_options(frame) if bytes_per_row is None
            else dict(bytes_per_row=bytes_per_row, device=device)
        )
        return self.predict_windows(len(frame), size, evaluate, member_first=True, **budget)

    def predict_windows(
        self, rows, batch_rows, predict, *, bytes_per_row, device=None, max_bytes=None, member_first
    ):
        """Consume predictions in row order and release all staging slots on exit.

        Each family supplies its memory cost and yields one or more decoded
        batches per window. Only the current window owns intermediate scores.
        """
        with self.replay_windows(
            rows,
            batch_rows,
            bytes_per_row=bytes_per_row,
            device=device,
            max_bytes=max_bytes,
            member_first=member_first,
        ) as windows:
            parts = [part for window in windows for part in predict(window)]
        return concatenate_predictions(parts)

    @property
    def largest_staging_bytes(self):
        caches = self.staging_caches()
        if caches is not None:
            return max((cache.largest_staging_bytes for cache in caches), default=0)

    @property
    def staging_buffer_bytes(self):
        caches = self.staging_caches()
        if caches is None:
            return None
        caches = tuple(caches)
        if len(caches) == 1:
            return caches[0].staging_buffer_bytes
        # Successive cache iterators each own their two staging slots.
        return 2 * max((cache.largest_staging_bytes for cache in caches), default=0)

    def prepare_network_for_inference(self):
        """Optionally restore the serving network. Context data must stay in place."""

    def move_with_owner(self, device):
        """Update cache storage when the serving model changes device."""
        self.move_cache(device)

    def move_offloaded_with_owner(self, device):
        """Move any context-owned serving network while cache tensors stay on CPU."""

    def cache_blocks(self):
        """Yield CacheBlocks for KV projections and their auxiliary state."""
        raise NotImplementedError

    def move_cache(self, device):
        """Move the cache without fitting. Commit after all allocations succeed."""
        raise NotImplementedError


class MemberBatchContext(ManagedCache):
    """One optional, ordered cache shared by a recipe's fit and prediction loops.

    The family owns the group plan and the tensors in each entry. A joint
    support/query forward uses the same iterator with an empty state per group.
    """

    cache: MemberBatchCache | None = None

    def plan_member_batches(self, sizing, config, device, *, retained_bytes=0):
        """Tighten the initial member cap once the encoded table shape is known."""
        members = config.num_estimators
        self.batch_sizing = sizing
        self.fitted_plan = sizing.fit_plan(
            members, requested=None, family_default=min(members, config.member_batch_size),
            query_limit=None, device=device, cap=fit_memory_budget(), retained_bytes=retained_bytes,
        )
        return self.fitted_plan.member_batch_size

    def fit_groups(self, groups, encode, *, stream_from_cpu, layer_key=None):
        """Prefill atomically. Return False if any group needs its raw support."""
        cache = MemberBatchCache(stream_from_cpu=stream_from_cpu)
        if not cache.build(groups, encode, layer_key=layer_key):
            return False
        self.cache = cache
        return True

    def replay_groups(self, groups, *, device, cpu_dtype=None, cached=True):
        """Consume the current entry before advancing to the next staged group."""
        batches = iter_member_batches(
            groups,
            cache=self.cache if cached else None,
            device=device,
            cpu_dtype=cpu_dtype,
        )
        limit = request_member_limit()
        split = getattr(self, "split_query_group", None)
        if limit is None or split is None or not cached:
            return batches

        def subgroups():
            for group, state in batches:
                for part in split(group, state, limit):
                    next_projection_group()
                    yield part
                    del part

        return subgroups()

    def predict_groups(
        self, groups, prepare, *, rows, batch_rows, device, cpu_dtype=None, row_axis=0
    ):
        """Yield one score block per group for a nonempty query window.

        prepare(group, state) returns a function taking a row slice. It may
        encode the query once or reconstruct missing support. All slices finish
        before the next transfer reuses the current group's storage.
        """
        if rows < 1 or batch_rows < 1:
            raise ValueError("Expected a nonempty window and a positive query batch size")
        window = QueryWindow(0, rows, batch_rows)
        for group, state in self.replay_groups(groups, device=device, cpu_dtype=cpu_dtype):
            decode = prepare(group, state)
            parts = [decode(batch) for batch in window]
            del decode, state
            if len(parts) == 1:
                yield parts[0]
            elif isinstance(parts[0], torch.Tensor):
                yield torch.cat(parts, dim=row_axis)
            else:
                yield np.concatenate(parts, axis=row_axis)
            del parts

    def resident_groups(self, groups):
        """Inspect entries in place, without staging them on the serving device."""
        if self.cache is not None:
            yield from zip(groups, self.cache.resident_batches(), strict=True)

    def staging_caches(self):
        return () if self.cache is None else (self.cache,)

    def move_cache(self, device):
        if self.cache is not None:
            self.cache = self.cache.moved(device)


@dataclass(frozen=True)
class CacheTensorInfo:
    component: str
    members: tuple[int, ...]
    layer: int | None
    name: str
    shape: tuple[int, ...]
    dtype: str
    device: str
    storage_id: int
    storage_bytes: int


@dataclass(frozen=True)
class CacheInfo:
    """A metadata-only snapshot. Storage IDs are local to a single snapshot."""

    kind: str
    rows: int
    status: str
    managed: bool
    total_bytes: int | None
    bytes_by_device: dict[str, int]
    tensors: tuple[CacheTensorInfo, ...]
    # One full pass over preplanned CPU groups. None means the layout is
    # query-dependent or the family does not expose a staging plan.
    transfer_groups: int | None = None
    transfer_bytes: int | None = None
    staging_buffer_bytes: int | None = None

    @property
    def largest_member_group_bytes(self):
        """Resident bytes in the largest staged member group, excluding shared recipe state."""
        groups = {}
        for tensor in self.tensors:
            if tensor.members:
                groups.setdefault(tensor.members, {})[tensor.storage_id] = (
                    tensor.storage_bytes
                )
        return max((sum(storages.values()) for storages in groups.values()), default=0)


def _tensors(value, path):
    if isinstance(value, torch.Tensor):
        # Wrapper subclasses such as SDM StringTensor own several physical tensors.
        flatten = getattr(value, "__tensor_flatten__", None)
        if flatten is None:
            yield ".".join(path), value
            return
        names, _ = flatten()
        items = ((name, getattr(value, name)) for name in names)
    elif isinstance(value, Mapping):
        items = value.items()
    elif is_dataclass(value) and not isinstance(value, type):
        items = ((f.name, getattr(value, f.name)) for f in fields(value))
    elif isinstance(value, (tuple, list)):
        items = zip(getattr(value, "_fields", range(len(value))), value, strict=True)
    else:
        return
    for key, child in items:
        yield from _tensors(child, (*path, str(key)))


def _inventory(blocks):
    storages = {}
    sizes = {}
    tensors = []
    for block in blocks:
        path = (block.name,) if block.name else ()
        for name, tensor in _tensors(block.value, path):
            device = str(tensor.device)
            storage = tensor.untyped_storage()
            nbytes = storage.nbytes()
            if storage not in storages:
                storages[storage] = len(storages)
                sizes[device] = sizes.get(device, 0) + nbytes
            tensors.append(
                CacheTensorInfo(
                    block.component,
                    block.members,
                    block.layer,
                    name,
                    tuple(tensor.shape),
                    str(tensor.dtype),
                    device,
                    storages[storage],
                    nbytes,
                )
            )
    return sizes, tuple(tensors)


def cache_tensor_bytes(value):
    """Count unique physical storage of tensors in a cache subtree."""
    sizes, _ = _inventory((CacheBlock("cache", value),))
    return sum(sizes.values())


@contextmanager
def offload_after_prediction(context, cache_device):
    """Restore a whole CPU cache to its resting location, also after failed queries."""
    try:
        yield
    finally:
        if cache_device == "cpu" and context is not None:
            context.offload()


CONTEXT_METHODS = {"raw": "predict", "support": "prepare_support", "cache": "prepare_context"}


def prepare_table_context(
    head,
    frame,
    y,
    categorical,
    *,
    mode,
    options,
    cache_device,
    execution,
    borrowed_fold=False,
):
    """Bind one table to raw rows, fitted support or a reusable network cache."""
    if cache_device == "cpu_members":
        if not getattr(head, "supports_member_cache", False):
            raise ValueError(
                f"{type(head).__name__} does not implement member-batched KV transfer"
            )
        if mode == "cache":
            options = {**options, "stream_from_cpu": True}
    if mode == "raw":
        return None
    if mode not in CONTEXT_METHODS:
        raise ValueError(f"Unknown context mode {mode!r}")
    prepare = getattr(head, CONTEXT_METHODS[mode], None)
    if mode == "support":
        if prepare is None:
            # An uncached episode predictor takes the original support at query time.
            return None
        # A fitted table can reuse its network across all queries. Direct
        # prepare_support calls may keep several contexts alive at once.
        configure = getattr(head, "fitted_support_options", None)
        if configure is not None:
            options = configure(options, borrowed=borrowed_fold)
    if not callable(prepare):
        raise ValueError(f"{type(head).__name__} does not support {mode!r} contexts")
    with execution:
        context = prepare(frame, y, categorical_columns=categorical, **options)
        if cache_device == "cpu":
            context.offload()
    return context


def predict_with_context(
    head,
    context,
    support,
    columns,
    query,
    cache_device,
    *,
    point=False,
    query_batch_size=None,
    levels=None,
    **options,
):
    """Predict from fitted state or a raw support set under the selected cache policy."""
    predictor = context
    if context is None:
        predictor = head
        query = TabTask(*support, query, categorical_columns=columns)
    with offload_after_prediction(context, cache_device):
        if levels is not None:
            options["levels"] = levels
        if query_batch_size is not None:
            options["query_batch_size"] = query_batch_size
        if point:
            return predict_point(predictor, query, **options)
        return predictor.predict(query, **options)


class PreparedContext:
    """An independently owned inference context. Operations on one handle are serialized."""

    _request_revision = None

    def __init__(self, state, *, kind, rows, owner=None):
        self._state = state
        self._managed = isinstance(state, ManagedCache)
        if self._managed and owner is None:
            raise ValueError("A managed cache needs its owning model")
        self._owner = owner
        self._version = owner._context_version() if owner is not None else None
        self._offloaded = False
        self._lock = RLock()
        self.kind = kind
        self.rows = rows

    def __getstate__(self):
        with self._lock:
            if not self.closed:
                self._check()
            return {
                k: v for k, v in vars(self).items() if k not in ("_lock", "_version", "_request_revision")
            }

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._lock = RLock()
        self._version = (
            self._owner._context_version() if self._owner is not None else None
        )

    def prepare_network_for_inference(self):
        """Prepare device-specific network state without staging the fitted context."""
        with self._lock:
            self._check()
            if self._managed and not self._offloaded:
                self._state.prepare_network_for_inference()

    @property
    def supports_member_inputs(self):
        return self._fixed_groups and callable(getattr(self._state, "prepare_members", None))

    def prepare_members(self, query):
        """Materialize member inputs only on an explicit research request."""
        with self._lock:
            self._check()
            if not self.supports_member_inputs:
                raise NotImplementedError("This fitted context only supports stage='table'")
            return tuple(self._state.prepare_members(query))

    @contextmanager
    def _embedding_networks(self):
        """Keep any execution copies stable for the duration of a query."""
        with self._lock:
            resolve = getattr(self._ready_state(), "embedding_networks", None)
            yield resolve() if resolve is not None else ()

    def checkpoint_execution_reductions(self):
        """Let a family's private execution network refer to the saved owner weights."""
        with self._lock:
            reduce = getattr(self._state, "checkpoint_execution_reductions", None)
            return {} if reduce is None else reduce(self._owner)

    def move_with_owner(self, device):
        """Move an exclusively owned inference model and its context for save/load."""
        with self._lock:
            self._check()
            target = torch.device(device)
            if self._managed:
                self._owner.to(target)
                if self._offloaded:
                    self._state.move_offloaded_with_owner(target)
                else:
                    self._state.move_with_owner(target)
            else:
                move = getattr(self._state, "move_with_owner", None)
                if self._owner is None or move is None:
                    raise NotImplementedError(
                        "This context does not support moving with its owner"
                    )
                current = next(self._owner.parameters()).device
                if target.type == "cuda" and target.index is None:
                    target = torch.device("cuda", torch.cuda.current_device())
                if target == current:
                    return
                self._owner.to(target)
                move(target)
            self._version = self._owner._context_version()

    @property
    def closed(self):
        return self._state is None

    @property
    def cache_bytes(self):
        return self.cache_info().total_bytes

    def staging_caches(self):
        with self._lock:
            if self._managed and not self.closed:
                return self._state.staging_caches()
            return None

    @property
    def _has_reusable_groups(self):
        return not self.closed and self.kind in (
            "kv",
            "repr",
            "row_representation",
            "context_states",
        )

    @property
    def _fixed_groups(self):
        return self._has_reusable_groups and not getattr(self._state, "keep_support_for_query_mask", False)

    @property
    def cache_traversal(self):
        """Resolve the requested order against the cache built for this table."""
        config = getattr(self._owner, "config", None)
        requested = getattr(config, "cache_traversal", None)
        windows = getattr(self._state, "supports_query_windows", None)
        if requested is None and windows is None:
            return None
        if not self._fixed_groups or windows is False:
            return "query_first"
        return requested or "member_first"

    @property
    def window_traversal(self):
        """Only window-aware adapters consume a request-scoped row limit."""
        if getattr(self._state, "supports_query_windows", None) is None:
            return None
        return self.cache_traversal

    @property
    def uses_query_windows(self):
        return self.window_traversal == "member_first"

    def internal_query_limit(self, limit, *, traversal=None, member_limit=None):
        """Use the same query loop for a planned split and an OOM retry."""
        if not self._fixed_groups:
            return None
        window_order = self.window_traversal
        if window_order is not None:
            return limit if window_order == "member_first" else None
        if member_limit is None and getattr(self._owner, "batches_queries_within_member", False):
            member_limit = self._owner.config.max_query_rows
        if member_limit is not None:
            return min(limit, member_limit)
        return limit if (traversal or self.cache_traversal) == "member_first" else None

    def _revision(self):
        return getattr(self._owner, "_context_generation", None), getattr(self._owner, "training", None)

    @contextmanager
    def _checked_request(self):
        # The lock spans preprocessing, staging and all row batches, including
        # retries. Inspect every weight once per request, even on re-entry.
        with self._lock:
            self._check()
            previous = self._request_revision
            self._request_revision = self._revision()
            try:
                yield
            finally:
                self._request_revision = previous

    def _check_query(self):
        if self._request_revision is None or self.closed or self._request_revision != self._revision():
            self._check()

    @contextmanager
    def query_batches(self, limit, rows, *, traversal=None, member_limit=None):
        """Select one owner of the query loop and scope staging to this request.

        An integer delegates slicing to the family. None lets the caller slice
        rows while sharing at most the two existing transfer slots.
        """
        with self._checked_request():
            if not limit or rows <= limit:
                yield None
                return
            internal = self.internal_query_limit(limit, traversal=traversal, member_limit=member_limit)
            if internal is not None:
                yield internal
                return
            caches = self.staging_caches() if (traversal or self.cache_traversal) != "query_first" else None
            with reuse_staging_slots(caches):
                yield None

    @property
    def max_transfer_group_size(self):
        with self._lock:
            if not self._has_reusable_groups:
                return None
            return getattr(self._state, "max_transfer_group_size", None)

    @property
    def can_split_query_groups(self):
        return self.uses_query_windows and hasattr(self._state, "split_query_group")

    @property
    def member_features(self):
        """Widths of the fitted member inputs, when known before receiving queries."""
        widths = getattr(self._state, "member_features", None)
        return None if widths is None else tuple(map(int, widths))

    def fitted_batching(self, plan, sizing, *, stream_from_cpu):
        """Use the encoded fit plan while preserving the caller's query row limit."""
        fitted = getattr(self._state, "fitted_plan", None)
        if fitted is not None:
            plan = replace(fitted, query_batch_size=plan.query_batch_size)
            sizing = self._state.batch_sizing
        return plan.with_fitted_groups(self, stream_from_cpu=stream_from_cpu), sizing

    @property
    def max_query_group_size(self):
        """Known maximum concurrent members for cached queries; support paths use the fit plan."""
        with self._lock:
            if not self._has_reusable_groups:
                return None
            return getattr(self._state, "max_query_group_size", None)

    @property
    def largest_staging_bytes(self):
        with self._lock:
            size = getattr(self._state, "largest_staging_bytes", None)
            if size is not None:
                return size
            return self.cache_info().largest_member_group_bytes

    @property
    def staging_buffer_bytes(self):
        """Device budget for staging one active cached iterator, including prefetch."""
        with self._lock:
            size = getattr(self._state, "staging_buffer_bytes", None)
            return 2 * self.largest_staging_bytes if size is None else size

    def cache_info(self):
        """Inspect tensor metadata without retaining storage or transferring data."""
        with self._lock:
            if self.closed:
                return CacheInfo(
                    self.kind, self.rows, "closed", self._managed, 0, {}, ()
                )
            if not self._managed:
                return CacheInfo(
                    self.kind,
                    self.rows,
                    "ready",
                    False,
                    self._state.cache_bytes,
                    {},
                    (),
                )
            sizes, tensors = _inventory(self._state.cache_blocks())
            status = "offloaded" if self._offloaded else "ready"
            if self._is_stale():
                status = "stale"
            caches = self.staging_caches()
            groups = payload = staging = None
            if caches is not None:
                streamed = tuple(c for c in caches if c.stream_from_cpu)
                groups = sum(len(c.batches) for c in streamed)
                payload = sum(c.transfer_bytes for c in streamed)
                staging = self._state.staging_buffer_bytes
            return CacheInfo(
                self.kind,
                self.rows,
                status,
                True,
                sum(sizes.values()),
                sizes,
                tensors,
                transfer_groups=groups,
                transfer_bytes=payload,
                staging_buffer_bytes=staging,
            )

    def _is_stale(self):
        return (
            self._owner is not None and self._version != self._owner._context_version()
        )

    def _check(self):
        if self.closed:
            raise RuntimeError("Context is closed")
        if self._is_stale():
            raise RuntimeError("Model changed; prepare a new context")

    def _move(self, *, offload):
        self._check_query()
        if not self._managed:
            raise NotImplementedError(
                f"{self.kind} does not expose movable cache tensors"
            )
        if offload and self._offloaded:
            return
        device = (
            torch.device("cpu") if offload else next(self._owner.parameters()).device
        )
        self._state.move_cache(device)
        self._offloaded = offload

    def offload(self):
        """Park managed cache tensors on CPU, keeping weights on the inference device."""
        with self._lock:
            self._move(offload=True)

    def prefetch(self):
        """Synchronously place managed tensors on the owning model's inference device."""
        with self._lock:
            self._move(offload=False)

    @contextmanager
    def prefetch_query(self):
        """Overlap a known first group with preprocessing inside the prediction request."""
        with self._lock:
            self._check_query()
            if not self._managed or not self._fixed_groups:
                yield
                return
            device = next(self._owner.parameters()).device
            with prefetch_first_group(self.staging_caches(), device):
                yield

    def _ready_state(self):
        if self._offloaded:
            self._move(offload=False)
        else:
            self._check_query()
        return self._state

    @contextmanager
    def _query_window(self, size):
        # If all fitted groups fit the existing transfer slots, even separate
        # scratch windows within this request can reuse them.
        with query_batch_limit(size), reuse_staging_slots(self.staging_caches()):
            yield

    def _predict(self, x_query, *, point, **options):
        with self._lock:
            state = self._ready_state()
            size = options.get("query_batch_size")
            scope = nullcontext()
            if size is not None:
                if type(size) is not int or size < 1:
                    raise ValueError("query_batch_size must be a positive integer")
                order = self.window_traversal
                if order is not None:
                    options.pop("query_batch_size")
                    if order == "query_first":
                        # Direct context calls bypass the estimator's outer query loop.
                        return concatenate_predictions([
                            self._predict_part(state, part, point, options) for part in query_parts(x_query, size)
                        ])
                    scope = self._query_window(size)
            projections = projection_window() if size and len(x_query) > size else nullcontext()
            with scope, projections:
                return self._predict_part(state, x_query, point, options)

    def _predict_part(self, state, x_query, point, options):
        if (
            not options and is_cuda_table(x_query) and len(x_query)
            and self._managed and state.device_queries
            and (point or self._owner.task == "classification")
            and not observing_members() and not collecting_fitted_rows() and not collecting_readout()
        ):
            return self._device_prediction(state, x_query, point)
        if point:
            return predict_point(state, x_query, **options)
        return state.predict(x_query, **options)

    @staticmethod
    @torch.no_grad()
    def _device_prediction(state, query, point):
        """Keep CUDA table inputs on device until the estimator needs the final scores."""
        result = state.predict_tensor(query)
        scores = result.scores.cpu().numpy()
        if result.classes is None:
            return scores
        prediction = ClassificationPrediction(scores, result.classes)
        return prediction.labels if point else prediction

    def predict(self, x_query, **options):
        return self._predict(x_query, point=False, **options)

    def predict_members(self, x_query):
        """Collect aligned members from an estimator-prepared context."""
        with self._lock:
            self._check()
            method = getattr(self._state, "predict_members", None)
            if method is None:
                raise NotImplementedError("Use a fitted estimator to collect ensemble members")
            return method(x_query)

    def get_attention_readout(self, x_query, *, layer=None, average_over_estimators=True):
        """Read attention from a context prepared by a fitted table estimator."""
        with self._lock:
            self._check()
            method = getattr(self._state, "get_attention_readout", None)
            if method is None:
                raise NotImplementedError("Use an estimator context to read fitted attention")
            return method(x_query, layer=layer, average_over_estimators=average_over_estimators)

    def get_embeddings(self, x_query, *, layer=None, return_members=False):
        """Use the same representation interface on an estimator-prepared context."""
        with self._lock:
            self._check()
            method = getattr(self._state, "get_embeddings", None)
            if method is None:
                raise NotImplementedError("Use a fitted estimator to extract table embeddings")
            return method(x_query, layer=layer, return_members=return_members)

    def predict_tensor(self, x_query, **options):
        """Replay a fitted context, retaining gradients through numerical query values."""
        from .modeling_utils import _track_input_grad

        with self._lock:
            if not hasattr(self._state, "predict_tensor"):
                self._check()
                options = getattr(self._owner, "tensor_query_requires", None)
                hint = f". Fit with {options} to enable them" if options else ""
                raise NotImplementedError(
                    f"{type(self._state).__name__} does not support cached tensor queries{hint}"
                )
            track = torch.is_grad_enabled() and getattr(x_query, "requires_grad", False)
            with torch.set_grad_enabled(track), _track_input_grad():
                return self._ready_state().predict_tensor(x_query, **options)

    def predict_point(self, x_query):
        """Return the regression point estimate with the same cache lifecycle."""
        return self._predict(x_query, point=True)

    def predict_point_batched(self, x_query, *, query_batch_size):
        return self._predict(x_query, point=True, query_batch_size=query_batch_size)

    def close(self):
        with self._lock:
            self._state = self._owner = None
            self._version = None

    def __enter__(self):
        if self.closed:
            raise RuntimeError("Context is closed")
        return self

    def __exit__(self, *exc):
        self.close()

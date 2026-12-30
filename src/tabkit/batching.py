"""Workspace estimates and batch plans shared by table inference and benchmarks."""

import gc
import os
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from typing import Literal

import torch
from torch.utils._pytree import tree_map

from ._cgroup_memory import host_memory_budget as host_query_budget


def _budget_device(device):
    """The CUDA allocator requires an explicit index for its per-process limit."""
    if isinstance(device, str):
        device = torch.device(device)
    if isinstance(device, torch.device) and device.type == "cuda" and device.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return device


@dataclass(frozen=True)
class CudaMemoryBudget:
    """One snapshot for planners that price persistent and temporary allocations separately."""

    limit: int
    allocated: int
    reserved: int
    free: int

    @property
    def available(self):
        return max(0, self.limit - self.allocated)


def cuda_memory_budget(device, *, ceiling=None):
    """Count free and reusable allocator blocks within both allocation limits."""
    device = _budget_device(device)
    free, total = torch.cuda.mem_get_info(device)
    allocated = torch.cuda.memory_allocated(device)
    reserved = torch.cuda.memory_reserved(device)
    allowed = int(total * torch.cuda.get_per_process_memory_fraction(device))
    if ceiling is not None:
        allowed = min(allowed, ceiling)
    limit = min(allowed, free + max(allocated, reserved))
    return CudaMemoryBudget(limit, allocated, reserved, free)


def cuda_available_bytes(device, *, ceiling=None):
    """Reclaimable bytes remaining after the process's live allocations."""
    return cuda_memory_budget(device, ceiling=ceiling).available


def transformer_workspace_per_token(width, element_bytes):
    """Approximate a row or column block's live activations, including FP32 temporaries."""
    return (15 if element_bytes <= 2 else 8) * width * element_bytes


def batch_capacity(items, bytes_per_item, budget, *, balanced=False):
    """Fit independent items in a byte or cell budget. A single item is indivisible."""
    capacity = max(1, min(items, budget // max(1, bytes_per_item)))
    if balanced and capacity < items:
        groups = -(-items // capacity)
        return -(-items // groups)
    return capacity


def chunk_memory_limit(device):
    """CUDA workspace ceiling for a single operation or score window."""
    device = _budget_device(device)
    return int(
        torch.cuda.get_device_properties(device).total_memory
        * torch.cuda.get_per_process_memory_fraction(device)
        * float(os.environ.get("SDM_CHUNK_MEMORY_FRACTION", "0.05"))
    )


def transformer_chunk_cells(device, width, limit, *, element_bytes=4):
    """Cap an encoder tile by the CUDA operation budget, before splitting its axes."""
    if device.type != "cuda" or torch.is_grad_enabled() or torch.compiler.is_compiling():
        return limit
    per_cell = transformer_workspace_per_token(width, element_bytes)
    return batch_capacity(limit, per_cell, chunk_memory_limit(device))


BatchSize = int | Literal["auto"]


# A family that owns the inner query loop reads this only during one prediction.
_request_batch_rows = ContextVar("request_batch_rows", default=None)
_request_members = ContextVar("request_members", default=None)


@contextmanager
def query_member_limit(members):
    """Limit compute width without changing the fitted transfer layout."""
    token = _request_members.set(members)
    try:
        yield
    finally:
        _request_members.reset(token)


def request_member_limit():
    return _request_members.get()


@contextmanager
def query_batch_limit(rows):
    if type(rows) is not int or rows < 1:
        raise ValueError("query_batch_size must be a positive integer")
    token = _request_batch_rows.set(rows)
    try:
        yield
    finally:
        _request_batch_rows.reset(token)


def request_batch_rows(limit=None):
    """Combine a family forward limit with the active request or OOM retry."""
    requested = _request_batch_rows.get()
    if requested is None:
        return limit
    return requested if limit is None else min(requested, limit)


def run_with_oom_backoff(run, size, *, device, retry_if=None, on_retry=None, max_attempts=None):
    """Retry the same work at half width, returning its result and successful width.

    The caller owns the row offset. Only explicit allocation failures are recoverable.
    Families with host-side work can opt in to their own allocation error check.
    """
    if size < 1:
        raise ValueError("Batch size must be positive")
    if max_attempts is not None and max_attempts < 1:
        raise ValueError("max_attempts must be positive")
    attempts = 0
    while True:
        attempts += 1
        try:
            return run(size), size
        except (RuntimeError, MemoryError) as error:
            if retry_if is None:
                retry = device.type == "cuda" and isinstance(error, torch.cuda.OutOfMemoryError)
            else:
                retry = retry_if(error)
            if not retry or size <= 1 or (max_attempts is not None and attempts >= max_attempts):
                raise
        # Leave the exception scope first so the traceback releases its tensors.
        gc.collect()
        if device.type == "cuda":
            with torch.cuda.device(device):
                torch.cuda.empty_cache()
        elif device.type == "mps":
            torch.mps.empty_cache()
        size //= 2
        if on_retry is not None:
            on_retry(size)


def predict_chunks(predict_chunk, *, rows, batch_size, device, retry_if=None, on_retry=None):
    """Keep completed slices and use the reduced width for the remaining rows."""
    start = 0
    while start < rows:
        result, batch_size = run_with_oom_backoff(
            lambda size: predict_chunk(slice(start, start + size)),
            min(batch_size, rows - start),
            device=device,
            retry_if=retry_if,
            on_retry=on_retry,
        )
        yield result
        del result
        start += batch_size


def forward_in_chunks(forward, *, rows, batch_size, device, dim=0, retry_if=None):
    """Concatenate matching tensor outputs without copying an unsplit result."""
    if rows == 0:
        return forward(slice(0, 0))
    parts = list(predict_chunks(
        forward, rows=rows, batch_size=batch_size, device=device, retry_if=retry_if,
    ))
    if len(parts) == 1:
        return parts[0]
    return tree_map(lambda *values: torch.cat(values, dim=dim), *parts)


@dataclass
class QueryRequest:
    """Share a smaller forward limit across outer batches of one prediction only."""

    internal_batch_size: int | None = None
    retry_limit: int | None = None

    def predict(self, forward, query, *, internal, device, record):
        from .task import concatenate_predictions

        def record_retry(size):
            self.retry_limit = size
            if record is not None:
                record["query_oom_retries"] = record.get("query_oom_retries", 0) + 1
                record["retry_query_batch_size"] = size

        rows = len(query)
        limit = self.retry_limit or internal or rows
        if self.retry_limit is not None and record is not None:
            record["retry_query_batch_size"] = self.retry_limit
        if internal is not None:
            # A member-first forward owns the loop. Reduce its actual batch
            # width while keeping all rows available for one cache traversal.
            def predict_window(size):
                return forward(query, size if self.retry_limit else self.internal_batch_size)

            result, _ = run_with_oom_backoff(
                predict_window, min(limit, rows),
                device=device, on_retry=record_retry,
            )
            return result

        def predict_part(section):
            part = query
            if section.stop - section.start < rows:
                part = getattr(query, "iloc", query)[section]
            return forward(part, None)

        parts = predict_chunks(
            predict_part, rows=rows, batch_size=limit, device=device, on_retry=record_retry,
        )
        return concatenate_predictions(list(parts))


def query_window_budget(device=None):
    """Bound intermediate inputs and scores, leaving room for the next forward.

    Host windows respect container headroom. Windows that also retain device
    tensors share the per-operation CUDA limit and at most a quarter of usable
    device memory. The forward and staging slots have a separate batch plan.
    """
    budget = host_query_budget()
    if device is not None and torch.device(device).type == "cuda":
        device = torch.device(device)
        budget = min(budget, workspace_budget(device, None) // 2, chunk_memory_limit(device))
    return budget


def query_window_size(batch_rows, bytes_per_row, *, device=None, max_bytes=None):
    """Round the budget down to whole batches, keeping at least one forward."""
    if max_bytes is None:
        max_bytes = query_window_budget(device)
    return batch_rows * max(1, max_bytes // (batch_rows * bytes_per_row))


@dataclass(frozen=True, slots=True)
class QueryWindow:
    """A bounded set of query batches served by one pass over the member groups."""

    start: int
    stop: int
    batch_rows: int

    @property
    def span(self):
        return slice(self.start, self.stop)

    def __len__(self):
        return len(range(self.start, self.stop, self.batch_rows))

    def __iter__(self):
        """Absolute slices keep the last partial batch in its original position."""
        for start in range(self.start, self.stop, self.batch_rows):
            yield slice(start, min(start + self.batch_rows, self.stop))


def query_parts(frame, limit):
    """Slice by position, preserving the original object for a single or empty batch."""
    if not limit or len(frame) <= limit:
        yield frame
        return
    rows = getattr(frame, "iloc", frame)
    for part in QueryWindow(0, len(frame), limit):
        yield rows[part]


def forward_query_batches(query, forward):
    """Run a staged group on [members, rows, features], preserving its output tree."""
    size = request_batch_rows()
    rows = query.shape[1]
    if size is None or rows <= size:
        return forward(query)
    outputs = [forward(query[:, section]) for section in QueryWindow(0, rows, size)]
    return tree_map(lambda *parts: torch.cat(parts, dim=1), *outputs)


def query_windows(rows, batch_rows, *, bytes_per_row, device=None, max_bytes=None, member_first=True):
    """Group whole batches without changing network batch shapes or query order.

    Pass the device holding window-sized buffers. Host memory is the default.
    A zero spill estimate means a single group consumes its inputs immediately.
    Query-first execution always finishes a batch before encoding the next one.
    """
    if type(batch_rows) is not int or batch_rows < 1:
        raise ValueError("query_batch_size must be a positive integer")
    width = batch_rows
    if member_first and rows > batch_rows:
        width = (
            query_window_size(batch_rows, bytes_per_row, device=device, max_bytes=max_bytes)
            if bytes_per_row
            else rows
        )
    for start in range(0, rows, width):
        yield QueryWindow(start, min(start + width, rows), batch_rows)


@dataclass(frozen=True)
class BatchMemory:
    """Estimated compute-device bytes after loading weights.

    Context work is temporary storage for a whole training table. KV is the
    reusable storage for that table. Both are per member. Query work is per
    member per row, while query output includes all members per row.
    """

    context_work_per_member: int
    kv_per_member: int
    query_work_per_member: int
    query_output: int
    query_fixed_per_member: int = 0  # E.g. a single layer of decoded KV.


@dataclass(frozen=True)
class MemberBatchBudget:
    """Limit the combined rows and cells in one forward across ensemble members.

    Each unset limit is unbounded. A single support table stays intact even
    when its encoded shape exceeds a limit.
    """

    rows: int | None = None
    cells: int | None = None

    def row_limit(self, columns: int) -> int | None:
        if self.cells is None:
            return self.rows
        by_width = self.cells // max(1, columns)
        return by_width if self.rows is None else min(self.rows, by_width)

    def member_limit(self, rows: int, columns: int) -> int | None:
        limit = self.row_limit(columns)
        return None if limit is None else max(1, limit // max(1, rows))


@dataclass(frozen=True)
class ServingBatchSizing:
    """Per-member fit bytes and per-query-row costs for the SDM serving budget."""

    fit_per_member: int
    query_per_member_row: int
    query_output_per_row: int
    query_fixed_per_member: int = 0

    # Some heads decode several target transforms in one indivisible forward.
    minimum_group_size: int = 1
    max_query_rows: int | None = None
    # Optional architecture limits in addition to the workspace estimate.
    max_group_size: int | None = None
    max_batched_rows: int | None = None

    @classmethod
    def transformer(
        cls, rows, members, *, elements_per_row, outputs, max_query_rows=None
    ):
        """Estimate one live block, independently of how many layers share the workspace.

        Reserve a residual and Q/K/V at FP32 width, plus logits and a reduction
        buffer for the entire ensemble. Cache staging is accounted for after fit.
        This is a planning heuristic, not an upper bound on allocated memory.
        """
        workspace = 4 * 4 * elements_per_row
        return cls(
            fit_per_member=max(1, rows * workspace),
            query_per_member_row=workspace,
            query_output_per_row=2 * 4 * members * max(1, outputs),
            max_query_rows=max_query_rows,
        )

    @classmethod
    def row_encoder(
        cls,
        shape,
        members,
        outputs,
        device,
        *,
        cell_width,
        row_width,
        readouts,
        inducing_points,
        column_layers,
        icl_layers,
        max_query_rows=None,
    ):
        """Budget column attention, row readout and ICL using the checkpoint dimensions.

        Count full-width K/V at fit even if the cache later keeps just the
        representations or a subset of heads. Charge measured staging at predict.
        """
        rows, columns = shape
        size = 2 if device.type == "cuda" else 4
        # Reserve the live cell block and FFN scratch for the row-level ICL block.
        workspace = size * (
            4 * (columns + readouts) * cell_width + (15 if size == 2 else 8) * row_width
        )
        kv = (
            2
            * size
            * (
                columns * inducing_points * column_layers * cell_width
                + rows * icl_layers * row_width
            )
        )
        return cls(
            fit_per_member=rows * workspace + kv,
            query_per_member_row=workspace,
            query_output_per_row=8 * members * (columns + max(1, outputs)),
            max_query_rows=max_query_rows,
        )

    def fit_plan(self, total, requested, family_default, query_limit, device, cap, *, retained_bytes=0):
        """Bound member groups at fit time. Automatic query sizing uses the fitted cache."""
        budget = (
            workspace_budget(device, cap, retained_bytes=retained_bytes)
            if device.type == "cuda" or cap is not None
            else None
        )
        if requested == "auto":
            group = self.members(total, budget)
        elif requested is None and budget is not None:
            group = min(family_default, self.members(total, budget))
        else:
            group = family_default
        if self.max_group_size is not None:
            group = min(group, self.max_group_size)
        if requested == "auto" and query_limit == "auto" and self.minimum_group_size == 1:
            # Preserve the number of transfers but avoid one large group and a tiny tail.
            cohort = min(total, self.max_group_size or total)
            if total % cohort == 0 and 0 < 2 * (cohort % group) < group:
                group = batch_capacity(cohort, 1, group, balanced=True)
        if group < self.minimum_group_size:
            if isinstance(requested, int):
                raise ValueError(
                    f"This task requires at least {self.minimum_group_size} members per group"
                )
            if (
                budget is not None
                and self.minimum_group_size * self.fit_per_member > budget
            ):
                raise MemoryError(
                    "The minimum member group exceeds the estimated workspace budget"
                )
            group = self.minimum_group_size
        if cap is not None and group * self.fit_per_member > budget:
            raise MemoryError(
                "Requested member group exceeds the estimated workspace budget"
            )
        return BatchPlan(group, None if query_limit == "auto" else query_limit, budget)

    @staticmethod
    def query_budget(device, cap, staging_group_bytes=0, *, staging_buffer_bytes=None):
        if device.type != "cuda":
            return cap
        if staging_buffer_bytes is None:
            staging_buffer_bytes = 2 * staging_group_bytes
        # workspace_budget has already halved available device memory.
        available = max(
            0, workspace_budget(device, None) - (staging_buffer_bytes + 1) // 2
        )
        budget = min(available, chunk_memory_limit(device))
        if cap is not None:
            # The explicit budget covers both prefetch slots as well as the query workspace.
            remaining = cap - staging_buffer_bytes
            if remaining <= 0:
                raise MemoryError(
                    "CPU cache staging buffers exhaust the query workspace budget"
                )
            budget = min(budget, remaining)
        return budget

    def members(self, total, budget):
        if self.max_group_size is not None:
            total = min(total, self.max_group_size)
        return 1 if budget is None else batch_capacity(total, self.fit_per_member, budget)

    def joint_query_plan(self, members, rows, row_limit):
        """Trade members for rows inside the already admitted workspace.

        Minimize forwards per staged group. Prefer the original width on a
        tie so successive row batches can reuse one support projection.
        """
        if not row_limit or rows <= row_limit or members <= self.minimum_group_size:
            return members, row_limit
        budget = members * self.query_fixed_per_member + row_limit * (
            members * self.query_per_member_row + self.query_output_per_row
        )
        best = members, row_limit
        calls = -(-rows // row_limit)
        for width in range(members - 1, self.minimum_group_size - 1, -1):
            groups = -(-members // width)
            if groups >= calls:
                break
            limit = self.queries(width, budget)
            forwards = groups * -(-rows // limit)
            if forwards < calls:
                best, calls = (width, limit), forwards
        return best

    def queries(self, members, budget):
        limit = self.max_query_rows
        if members > 1 and self.max_batched_rows is not None:
            shared = max(1, self.max_batched_rows // members)
            limit = shared if limit is None else min(limit, shared)
        if budget is None:
            return limit
        available = budget - members * self.query_fixed_per_member
        per_row = members * self.query_per_member_row + self.query_output_per_row
        rows = max(1, available // max(1, per_row))
        return rows if limit is None else min(rows, limit)


@dataclass(frozen=True)
class BatchPlan:
    """Fit member cap, forward row cap and the two widths resolved from fitted state."""

    member_batch_size: int
    query_batch_size: int | None
    budget_bytes: int | None
    # Members budgeted together in a query forward, resolved after fitting.
    query_group_size: int | None = None
    # Upper bound on members staged together from CPU, including adaptive layouts.
    transfer_group_size: int | None = None

    def with_fitted_groups(self, context, *, stream_from_cpu):
        """Resolve group limits from metadata without planning a prediction."""
        transfer = context.max_transfer_group_size if context is not None and stream_from_cpu else None
        forward = context.max_query_group_size if context is not None else None
        forward = forward or self.member_batch_size
        if (transfer, forward) == (self.transfer_group_size, self.query_group_size):
            return self
        return replace(self, transfer_group_size=transfer, query_group_size=forward)


def query_batch_plan(
    plan,
    cost,
    device,
    cap,
    cache_device,
    context,
    staging_bytes,
    *,
    auto_query_rows=True,
):
    """Resolve fitted transfer width, forward width and query rows independently."""
    streaming = (
        context is not None and device.type == "cuda" and cache_device == "cpu_members"
    )
    plan = plan.with_fitted_groups(context, stream_from_cpu=streaming)
    if cost is not None and auto_query_rows:
        if staging_bytes is None and streaming:
            staging_bytes = context.staging_buffer_bytes
        budget = cost.query_budget(device, cap, staging_buffer_bytes=staging_bytes or 0)
        plan = replace(plan, query_batch_size=cost.queries(plan.query_group_size, budget))
    return plan, staging_bytes


def plan_batches(
    *, total_members, members, queries, cache_device, cached, memory=None, budget=None
):
    """Prefer the largest allowed member group, then the largest affordable query batch."""
    if type(total_members) is not int or total_members < 1:
        raise ValueError("num_estimators must be a positive integer")
    for size in (members, queries):
        if size not in (None, "auto") and (type(size) is not int or size < 1):
            raise ValueError("batch size must be a positive integer or 'auto'")
    if members is None:
        members = 1
    if members != "auto":
        members = min(members, total_members)
    if memory is None:
        if "auto" in (members, queries) or budget is not None:
            raise ValueError(
                "Automatic or budget-constrained batching needs a family memory estimate"
            )
        return BatchPlan(members, queries, None)
    if budget is None or budget < 1:
        raise ValueError("Memory planning requires a positive workspace budget")
    groups = range(total_members, 0, -1) if members == "auto" else [members]
    for group in groups:
        # A resident or whole-offloaded fit accumulates all prior groups' KV.
        retained = total_members if cached and cache_device != "cpu_members" else group
        fit = group * memory.context_work_per_member + retained * memory.kv_per_member
        if cached:
            staged = (
                min(total_members, 2 * group)
                if cache_device == "cpu_members"
                else total_members
            )
            base = staged * memory.kv_per_member + group * memory.query_fixed_per_member
        else:
            base = fit  # stateless forward also encodes the support rows
        row = group * memory.query_work_per_member + memory.query_output
        limit = (budget - base) // max(1, row)
        minimum = queries if isinstance(queries, int) else 1
        if fit <= budget and limit >= minimum:
            return BatchPlan(group, limit if queries == "auto" else queries, budget)
    raise MemoryError("No allowed batch fits the estimated workspace budget")


def workspace_budget(device, cap, *, retained_bytes=0):
    """Leave half the available CUDA memory free, or more for a resident cache."""
    if cap is not None and (type(cap) is not int or cap <= 0):
        raise ValueError("memory_budget_bytes must be a positive integer")
    device = _budget_device(device)
    if device.type != "cuda":
        if cap is None:
            raise ValueError("Set memory_budget_bytes for automatic batching on CPU")
        return cap
    available = cuda_available_bytes(device)
    budget = min(available // 2, max(0, available - retained_bytes))
    return budget if cap is None else min(cap, budget)

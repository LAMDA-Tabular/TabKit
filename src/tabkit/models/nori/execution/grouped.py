# Adapted from Nori (Apache-2.0). See ../NOTICE.
"""Batch compatible pipelines and fall back to single members when the group cannot run."""

from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING, Literal

import numpy as np
import torch


if TYPE_CHECKING:
    from .predictor import NoriPredictor


# The default eight-member ensemble naturally forms two shape groups of four.
# Cap custom configs at that measured sweet spot so batching cannot multiply
# activation/context-cache memory without bound.
PIPELINE_BATCH_MAX = 4
# Batched GEMMs are launch-bound and much faster on narrow/medium tables, but
# the gain disappears on very wide transformed tables while memory rises. The
# H200 crossover was between 146 and 352 processed features, so keep the first
# rollout on the conservative side and leave wide members at B=1.
PIPELINE_BATCH_MAX_FEATURES = 256
# Bound the extra host copies retained while pipelines wait for same-shape
# partners. The legacy path streams one transformed table at a time; falling
# back above this cap preserves that behavior for very large query sets.
PIPELINE_BATCH_HOST_BUDGET_BYTES = 512 * 1024**2


def _group_ordinary_pipes(prepared: list[tuple]) -> list[list[tuple]]:
    """Stable groups whose context/query tensors have identical shapes.

    The group containing the final pipeline executes last. Each model call
    reseeds first, so this preserves the legacy loop's post-call RNG state
    when different transformed widths consume different amounts of RNG.
    """
    grouped = {}
    for item in prepared:
        _, x_train, y_train, x_test = item
        key = (
            x_train.shape,
            y_train.shape,
            x_test.shape,
            x_train.dtype,
            y_train.dtype,
            x_test.dtype,
            x_train.device,
            y_train.device,
            x_test.device,
        )
        grouped.setdefault(key, []).append(item)
    result = []
    for group in grouped.values():
        width = group[0][1].shape[-1]
        batch_size = PIPELINE_BATCH_MAX if width <= PIPELINE_BATCH_MAX_FEATURES else 1
        result.extend(group[start : start + batch_size] for start in range(0, len(group), batch_size))
    if result:
        final_pipe_id = max(item[0] for item in prepared)
        final_group_index = next(
            index for index, group in enumerate(result) if any(item[0] == final_pipe_id for item in group)
        )
        result.append(result.pop(final_group_index))
    return result


def _model_supports_pipeline_batching(bare_model) -> bool:
    """Whether one RNG seed is equivalent to reseeding every B=1 member."""
    if bool(getattr(bare_model, "training", False)):
        return False
    modules = bare_model.modules() if hasattr(bare_model, "modules") else (bare_model,)
    for module in modules:
        dropout = getattr(module, "dropout", 0.0)
        if isinstance(dropout, (int, float)) and float(dropout) != 0.0:
            # MultiheadAttention passes its numeric dropout directly to SDPA,
            # which applies it even when the enclosing module is in eval mode.
            return False
    return True


def try_grouped(
    predictor: NoriPredictor,
    bare_model,
    *,
    x_train_base,
    x_test_base,
    y_train,
    categorical_idx,
    n_samples_train,
    n_samples_test,
    budget_n_features,
    max_elements_budget,
    dropped_context_rows,
) -> list[torch.Tensor] | None:
    """Execute prepared ordinary members in bounded same-shape groups.

    This deliberately covers only the two full-precision, on-device execution
    modes: an ordinary model forward (``no_cache``) and a resident bf16 context
    cache.
    Retrieval, DDP, imputation, int8, host offload, pinned prefill chunking, and
    every OOM/unsupported case use the established loop below. The environment
    kill switch gives operators a no-code rollback while this optimization gains
    production mileage. Batching preserves the model math, although mixed-
    precision GEMMs may reassociate at the last few bits versus B=1 execution.
    """
    requested = predictor.budget.policy()
    if requested.stream_context:
        # Each preprocessing pipeline owns a separate CPU-resident context and
        # bounded K/V stream. Stacking them would multiply the host retention
        # and defeat the deliberately one-pipeline-at-a-time schedule.
        predictor.cache.clear_groups()
        return None
    try:
        device = predictor.device if isinstance(predictor.device, torch.device) else torch.device(predictor.device)
    except (TypeError, RuntimeError):
        predictor.cache.clear_groups()
        return None
    if (
        device.type != "cuda"
        or os.environ.get("SYNTHEFY_DISABLE_PIPELINE_BATCHING", "0") == "1"
        or predictor._exact_cached_cudagraphs_requested()
        or len(predictor.features.pipelines) < 2
        or predictor.inference_with_DDP
        or predictor.mask_prediction
        or bool(getattr(bare_model, "mask_prediction", False))
        or not _model_supports_pipeline_batching(bare_model)
    ):
        predictor.cache.clear_groups()
        return None

    chunk_size = predictor.budget.query_chunk_size(max_elements_budget, budget_n_features, n_samples_train)
    cache_eligible = (
        hasattr(bare_model, "forward_cached_regression")
        and getattr(bare_model, "supports_context_cache", True)
        and n_samples_test > chunk_size
        and requested.cache
    )
    widths = [(budget_n_features, 1)] if cache_eligible else []
    policy = predictor.budget.resolve(requested, n_samples_train, widths)
    if (
        policy.rung not in ("no_cache", "resident_bf16")
        or policy.cache_dtype != "bf16"
        or policy.offload_to_host
        or policy.context_row_chunk is not None
    ):
        predictor.cache.clear_groups()
        return None

    prepared = []
    retained_host_bytes = 0
    for id_pipe in range(len(predictor.features.pipelines)):
        y_ = y_train.copy()
        x_train_, x_test_ = predictor.features.transform_member(
            id_pipe, x_train_base, x_test_base, categorical_idx, y_
        )
        prospective_host_bytes = (x_train_.size + x_test_.size + y_.size) * np.dtype(np.float32).itemsize
        if retained_host_bytes + prospective_host_bytes > PIPELINE_BATCH_HOST_BUDGET_BYTES:
            predictor.cache.clear_groups()
            return None
        x_all = torch.from_numpy(np.concatenate([x_train_, x_test_], axis=0)).float()
        y_tensor = torch.from_numpy(y_).float()
        prepared.append(
            (
                id_pipe,
                x_all[: len(y_)],
                y_tensor,
                x_all[len(y_) :],
            )
        )
        retained_host_bytes += x_all.numel() * x_all.element_size() + y_tensor.numel() * y_tensor.element_size()

    groups = _group_ordinary_pipes(prepared)
    if policy.rung == "resident_bf16":
        # Resolve again from the actual post-transform widths and the total
        # retained ensemble cache. The earlier lower-bound resolution uses the
        # raw/effective input width only to avoid preprocessing modes that could
        # never stay resident; it must not under-report a wider prepared group.
        widths = [(group[0][1].shape[-1], len(group)) for group in groups]
        policy = predictor.budget.resolve(requested, n_samples_train, widths)
        if policy.rung != "resident_bf16":
            predictor.cache.clear_groups()
            return None

    active_batch_slots = (
        {("pipeline_batch", tuple(item[0] for item in group)) for group in groups if len(group) > 1}
        if policy.rung == "resident_bf16" and policy.reuse_context_cache
        else set()
    )
    predictor.cache.clear_groups(keep=active_batch_slots)
    predictor.cache.clear_members(active_batch_slots)

    predictor.budget.publish(policy)
    outputs: list[torch.Tensor | None] = [None] * len(prepared)
    ids: tuple[int, ...] = ()
    query_events: list[tuple[int, Literal["success", "oom"]]] | None = None
    try:
        for group in groups:
            ids = tuple(item[0] for item in group)
            query_events = [] if policy.rung == "resident_bf16" else None

            def observe_query_attempt(query_chunk: int, outcome: Literal["success", "oom"]) -> None:
                assert query_events is not None
                query_events.append((query_chunk, outcome))

            x_train_t = torch.stack([item[1] for item in group]).to(predictor.device)
            y_train_t = torch.stack([item[2] for item in group]).to(predictor.device)
            x_test_t = torch.stack([item[3] for item in group]).to(predictor.device)
            torch.manual_seed(predictor.seed)
            torch.cuda.manual_seed_all(predictor.seed)
            predictor.model.to(predictor.device)
            with torch.autocast(device_type=device.type, enabled=predictor.mix_precision), torch.inference_mode():
                if policy.rung == "resident_bf16":
                    slot = ids[0] if len(ids) == 1 else ("pipeline_batch", ids)
                    context = predictor.cache.get_or_build(
                        bare_model,
                        slot,
                        x_train_t=x_train_t,
                        y_train_t=y_train_t,
                        cache_dtype="bf16",
                        offload_kv_cache=False,
                        fit_row_chunk=None,
                        reuse_context_cache=policy.reuse_context_cache,
                    )
                    try:
                        group_output = predictor.decoder.unwrap(
                            bare_model.apply_context_cache(
                                x_test_t,
                                context,
                                row_chunk_size=chunk_size,
                                adaptive_query_chunk=policy.adaptive_query_chunk,
                                query_chunk_attempt_callback=observe_query_attempt,
                            ),
                            task_type="reg",
                        )
                    finally:
                        if not policy.reuse_context_cache:
                            # Without reuse only one group's full K/V bundle is
                            # budgeted. Drop it before the next group is built.
                            del context
                else:
                    chunks = []
                    for start in range(0, n_samples_test, chunk_size):
                        end = min(start + chunk_size, n_samples_test)
                        x_in = torch.cat([x_train_t, x_test_t[:, start:end]], dim=1)
                        y_in = torch.cat(
                            [
                                y_train_t,
                                y_train_t.new_zeros(len(group), end - start),
                            ],
                            dim=1,
                        )
                        chunks.append(
                            predictor.decoder.unwrap(
                                predictor.model(x=x_in, y=y_in, eval_pos=n_samples_train, task_type="reg"),
                                task_type="reg",
                            )
                        )
                    group_output = torch.cat(chunks, dim=1)
            if (
                not isinstance(group_output, torch.Tensor)
                or group_output.ndim < 2
                or group_output.shape[0] != len(group)
                or group_output.shape[1] != n_samples_test
            ):
                raise NotImplementedError("pipeline-batched model output must be [B, n_test, ...]")
            group_output = predictor.decoder.check_finite(
                group_output,
                path=f"pipeline-batched ({policy.rung})",
                n_train=n_samples_train,
                n_test=n_samples_test,
            )
            for (id_pipe, *_), member_output in zip(group, group_output.unbind(0)):
                outputs[id_pipe] = member_output
            if query_events is not None:
                if not query_events:
                    query_events.append((chunk_size, "success"))
                predictor.budget.record_cached_query(
                    policy,
                    query_events,
                    pipeline_ids=list(ids),
                    path="pipeline_batch",
                    context_row_chunk=None,
                    reason="resolved",
                    dropped_context_rows=dropped_context_rows,
                )
            else:
                predictor.budget.record_attempt(
                    policy,
                    pipeline_ids=list(ids),
                    path="pipeline_batch",
                    rung=policy.rung,
                    context_row_chunk=None,
                    outcome="success",
                    reason="resolved",
                    dropped_context_rows=dropped_context_rows,
                )
    except (NotImplementedError, torch.cuda.OutOfMemoryError) as exc:
        is_oom = isinstance(exc, torch.cuda.OutOfMemoryError)
        if is_oom and query_events:
            failed_events = list(query_events)
            if failed_events[-1][1] == "success":
                failed_events[-1] = (failed_events[-1][0], "oom")
            predictor.budget.record_cached_query(
                policy,
                failed_events,
                pipeline_ids=list(ids),
                path="pipeline_batch",
                context_row_chunk=None,
                reason="resolved",
                dropped_context_rows=dropped_context_rows,
            )
        else:
            if query_events:
                oom_events = [event for event in query_events if event[1] == "oom"]
                if oom_events:
                    predictor.budget.record_cached_query(
                        policy,
                        oom_events,
                        pipeline_ids=list(ids),
                        path="pipeline_batch",
                        context_row_chunk=None,
                        reason="resolved",
                        dropped_context_rows=dropped_context_rows,
                    )
            predictor.budget.record_attempt(
                policy,
                pipeline_ids=list(ids),
                path="pipeline_batch",
                rung=policy.rung,
                context_row_chunk=None,
                outcome=("oom" if is_oom else "unsupported"),
                reason="resolved",
                dropped_context_rows=dropped_context_rows,
            )
        # A failed group may already have populated individual support caches.
        predictor.cache.clear()
        torch.cuda.empty_cache()
        return None

    used = policy.escalated(
        policy.rung,
        dropped_context_rows=dropped_context_rows,
        **({"query_chunk": chunk_size} if policy.rung == "resident_bf16" else {}),
    )
    predictor.budget.publish(used)
    predictor._log_once_per_call(
        "rung",
        logging.INFO,
        f"Nori serving-memory rung: {used.describe()}",
    )
    if any(output is None for output in outputs):
        raise AssertionError("pipeline batching lost an ensemble member")
    return [output for output in outputs if output is not None]

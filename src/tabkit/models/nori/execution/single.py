# Adapted from Nori (Apache-2.0). See ../NOTICE.
"""Nori execution for individual members and constrained-memory fallbacks."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Literal

import numpy as np
import torch

from .degradation import (
    CacheQuantizedWarning,
)

if TYPE_CHECKING:
    from .predictor import NoriPredictor

logger = logging.getLogger(__name__)


def run_members(
    predictor: NoriPredictor, *, x_train_base, x_test_base, y_train, categorical_idx,
    n_samples_train, n_samples_test, budget_n_features, max_elements_budget,
    dropped_context_rows, requested_policy, distributed_inference,
):
    """Run one member at a time with bounded prefill and memory-policy retries."""
    outputs = []
    mask_predictions = []
    for id_pipe, pipe in enumerate(predictor.features.pipelines):
        y_ = y_train.copy()
        x_train_, x_test_ = predictor.features.transform_member(
            id_pipe, x_train_base, x_test_base, categorical_idx, y_
        )

        bounded_cpu_prefill = not predictor.inference_with_DDP and (
            requested_policy.stream_context or requested_policy.context_row_chunk is not None
        )
        if bounded_cpu_prefill:
            # Both explicit streaming and the private resident-INT8 hybrid
            # start from host tensors. The latter is selected only after policy
            # resolution below; retain these originals across fallback attempts.
            x_ = None
            x_train_t = torch.from_numpy(x_train_).float()
            x_test_t = torch.from_numpy(x_test_).float()
            y_ = torch.from_numpy(y_).float()
        else:
            x_ = torch.from_numpy(np.concatenate([x_train_, x_test_], axis=0)).float().to(predictor.device)
            x_train_t = x_[: len(y_train)]
            x_test_t = x_[len(y_train) :]
            y_ = torch.from_numpy(y_).float().to(predictor.device)

        device_pipeline_inputs = None

        def _device_pipeline_inputs():
            nonlocal device_pipeline_inputs
            if device_pipeline_inputs is None:
                if x_ is not None:
                    device_pipeline_inputs = (x_, x_train_t, x_test_t, y_)
                else:
                    x_device = torch.cat([x_train_t, x_test_t], dim=0).to(predictor.device)
                    y_device = y_.to(predictor.device)
                    device_pipeline_inputs = (
                        x_device,
                        x_device[: len(y_train)],
                        x_device[len(y_train) :],
                        y_device,
                    )
            return device_pipeline_inputs

        torch.manual_seed(predictor.seed)
        torch.cuda.manual_seed_all(predictor.seed)
        if predictor.inference_with_DDP:
            assert distributed_inference is not None
            output = distributed_inference.inference(
                x_train_t,
                y_,
                x_test_t,
            )
            outputs.append(output)
            continue

        chunk_size = predictor.budget.query_chunk_size(max_elements_budget, budget_n_features, n_samples_train)
        bare_model = predictor._bare_model()
        model_mask_pred = bool(getattr(bare_model, "mask_prediction", predictor.mask_prediction))
        policy = requested_policy
        if policy.stream_context and (
            model_mask_pred
            or not hasattr(bare_model, "build_context_cache")
            or not hasattr(bare_model, "apply_context_cache")
        ):
            raise NotImplementedError(
                "stream_context requires a regression checkpoint with the "
                "split context-cache interface and mask_prediction=False"
            )
        use_cached = (
            hasattr(bare_model, "forward_cached_regression")
            and getattr(bare_model, "supports_context_cache", True)
            and not model_mask_pred
            and (policy.stream_context or n_samples_test > chunk_size)
            and policy.cache
        )
        widths = [(int(x_train_t.shape[-1]), 1)] if use_cached else []
        policy = predictor.budget.resolve(policy, n_samples_train, widths)
        if use_cached and policy.stream_context:
            if policy.context_row_chunk is None:
                raise AssertionError("stream_context resolver did not concretize context_row_chunk")
            chunk_size = min(n_samples_test, policy.context_row_chunk)
        predictor.budget.publish(policy)
        predictor._log_once_per_call(
            "rung",
            logging.WARNING if policy.is_degraded else logging.INFO,
            f"Nori serving-memory rung: {policy.describe()}",
        )

        fallback_reason = "resolved"
        if use_cached and policy.cache:
            output, policy, fallback_reason = _try_cached(
                predictor, bare_model, requested_policy, policy, id_pipe, x_train_t, x_test_t, y_,
                _device_pipeline_inputs, chunk_size, dropped_context_rows,
            )
            if output is not None:
                outputs.append(output)
                continue
        if policy.stream_context:
            raise RuntimeError("A streamed context cannot fall back to a full-table forward")
        if policy.rung != "no_cache":
            policy = policy.escalated("plain_loop", dropped_context_rows=dropped_context_rows)
            msg = (
                f"Nori fell back to the plain chunked loop: "
                f"{policy.describe()}. Every query chunk now recomputes "
                f"the context K/V, several times slower"
                + (
                    f"; {dropped_context_rows} context rows were DROPPED to fit"
                    if dropped_context_rows
                    else ""
                )
                + ". Raise memory_policy={'gpu_budget_frac': ...} / "
                "'host_budget_frac' / 'elements_budget', or read "
                "predictor.budget.memory_report_ for what was chosen."
            )
            predictor._log_once_per_call("plain_loop", logging.WARNING, msg)
            predictor._warn_once_per_call("plain_loop", msg, RuntimeWarning)
        else:
            policy = policy.escalated(policy.rung, dropped_context_rows=dropped_context_rows)
        predictor.budget.publish(policy)

        attempt = dict(
            pipeline_ids=[id_pipe], path="plain_loop", rung=policy.rung, context_row_chunk=None,
            reason=fallback_reason, dropped_context_rows=dropped_context_rows,
        )
        try:
            plain_x, _, _, plain_y = _device_pipeline_inputs()
            output, masks = _run_plain(predictor, pipe, plain_x, plain_y, chunk_size)
            outputs.append(output)
            if masks is not None:
                mask_predictions.append(masks)
            predictor.budget.record_attempt(policy, outcome="success", **attempt)
        except torch.cuda.OutOfMemoryError:
            predictor.budget.record_attempt(policy, outcome="oom", **attempt)
            predictor.cache.evict_member(id_pipe)
            torch.cuda.empty_cache()
            raise
    return outputs, mask_predictions


def _try_cached(
    predictor, bare_model, requested_policy, policy, id_pipe, x_train_t, x_test_t, y_,
    _device_pipeline_inputs, chunk_size, dropped_context_rows,
):
    """Return a completed prediction or the policy and reason for a plain retry."""
    n_samples_train, n_samples_test = len(x_train_t), len(x_test_t)
    predictor.model.to(predictor.device)
    pinned = requested_policy.context_row_chunk
    cache_attempts = predictor.budget.cache_attempts(requested_policy, policy)
    initial_fit_chunk = cache_attempts[0][1]
    fallback_reason = "fallback_after_oom"
    for attempt_index, (attempt_policy, attempt_fit_chunk) in enumerate(cache_attempts):
        policy = attempt_policy
        attempt_reason = "resolved" if attempt_index == 0 else "oom_retry"
        ctx_bundle = None
        output = None
        execution_policy = attempt_policy
        if attempt_fit_chunk is not None and attempt_fit_chunk != initial_fit_chunk:
            recovered_rung = (
                attempt_policy.rung if attempt_policy.stream_context else "context_row_chunk"
            )
            execution_policy = attempt_policy.escalated(
                recovered_rung,
                context_row_chunk=attempt_fit_chunk,
            )
        query_events: list[tuple[int, Literal["success", "oom"]]] = []

        def observe_query_attempt(
            query_chunk: int,
            outcome: Literal["success", "oom"],
        ) -> None:
            query_events.append((query_chunk, outcome))

        hybrid_resident_int8_prefill = (
            attempt_policy.rung == "resident_int8"
            and attempt_policy.cache_dtype == "int8"
            and not attempt_policy.offload_to_host
            and not attempt_policy.stream_context
            and attempt_fit_chunk is not None
        )
        if policy.stream_context or hybrid_resident_int8_prefill:
            attempt_x_train = x_train_t
            attempt_x_test = x_test_t
            attempt_y_train = y_
        else:
            (
                _attempt_x_all,
                attempt_x_train,
                attempt_x_test,
                attempt_y_train,
            ) = _device_pipeline_inputs()

        try:
            with (
                torch.autocast(
                    device_type=predictor.device.type
                    if isinstance(predictor.device, torch.device)
                    else predictor.device,
                    enabled=predictor.mix_precision,
                ),
                torch.inference_mode(),
            ):
                # Cross-call context amortization: build the O(N_train)
                # per-layer K/V cache once and reuse it across predict()
                # calls whose context (x_train/y_train) is unchanged --
                # the fit-once / serve-many pattern -- instead of
                # rebuilding it per query batch. This splits the former
                # forward_cached_regression(full) into its build+apply
                # build/apply halves and memoizes the build. Streamed BF16
                # keeps every row but may differ at the last bits from
                # chunked GEMM and online-softmax reassociation. See
                # get_or_build.
                ctx_bundle = predictor.cache.get_or_build(
                    bare_model,
                    id_pipe,
                    x_train_t=attempt_x_train.unsqueeze(0),
                    y_train_t=attempt_y_train.unsqueeze(0),
                    cache_dtype=policy.cache_dtype,
                    offload_kv_cache=policy.offload_to_host,
                    fit_row_chunk=attempt_fit_chunk,
                    reuse_context_cache=(policy.reuse_context_cache and not policy.stream_context),
                    stream_context=policy.stream_context,
                    _hybrid_resident_int8_prefill=hybrid_resident_int8_prefill,
                )
                apply_kwargs = {
                    "row_chunk_size": chunk_size,
                    "adaptive_query_chunk": policy.adaptive_query_chunk,
                    "query_chunk_attempt_callback": observe_query_attempt,
                }
                if (
                    policy.rung == "resident_bf16"
                    and policy.cache_dtype == "bf16"
                    and not policy.offload_to_host
                    and attempt_fit_chunk is None
                ):
                    output = predictor._apply_context_cache_exact_safe(
                        bare_model,
                        attempt_x_test.unsqueeze(0),
                        ctx_bundle,
                        **apply_kwargs,
                    )
                else:
                    if getattr(bare_model, "_exact_cudagraphs_enabled", False):
                        predictor._disable_exact_cached_cudagraphs(bare_model)
                    output = bare_model.apply_context_cache(
                        attempt_x_test.unsqueeze(0),
                        ctx_bundle,
                        **apply_kwargs,
                    )
            output = predictor.decoder.unwrap(
                output,
                task_type="reg",
            ).squeeze(0)
            output = predictor.decoder.check_finite(
                output, path=f"cached ({policy.rung})", n_train=n_samples_train, n_test=n_samples_test
            )
            if not query_events:
                query_events.append((chunk_size, "success"))
            policy = predictor.budget.record_cached_query(
                execution_policy,
                query_events,
                pipeline_ids=[id_pipe],
                path="cached",
                context_row_chunk=attempt_fit_chunk,
                reason=attempt_reason,
                dropped_context_rows=dropped_context_rows,
            )
            if attempt_policy.cache_dtype == "int8":
                # Unlike offload (moves bytes unchanged), quantizing adds
                # an approximation to stored K/V. Chunking can
                # separately change floating-point rounding. This is a
                # real fidelity loss -- the DegradedPipelineWarning
                # family exists so a scored caller (strict_pipeline())
                # can catch exactly this, not just see it in the logs.
                predictor._warn_once_per_call(
                    "cache_quantized",
                    "Nori quantized the context cache to int8: "
                    f"{attempt_policy.describe()}. Predictions carry "
                    "a small numerical difference from bf16 (|dR2| ~ "
                    "6e-6 measured). Raise memory_policy={'gpu_budget_frac': "
                    "...} / 'host_budget_frac' / 'elements_budget' for more "
                    "headroom, or set memory_policy={'allow_quantization': "
                    "False} to prevent cache quantization (offloads sooner "
                    "instead; chunking and uncached fallback can still "
                    "change predictions).",
                    CacheQuantizedWarning,
                )
            # `policy` already carries recovered_rung/context_row_chunk
            # (via execution_policy) and the true achieved query_chunk
            # (via record_cached_query's last event) -- both were
            # already offered to publish internally, so
            # there is nothing left to re-escalate or re-publish here.
            if attempt_index > 0:
                # Recovered after at least one earlier attempt failed --
                # whether via a smaller chunk (above) or precision/
                # placement alone. Log it either way, or a lossy/slow
                # recovery that never touched context_row_chunk is
                # invisible in the logs.
                logger.warning("Nori recovered on rung %s", policy.describe())
            effective_query_chunk = query_events[-1][0]
            if effective_query_chunk != chunk_size:
                logger.warning(
                    "Nori recovered with query_chunk=%s after decode OOM",
                    effective_query_chunk,
                )
            return output, policy, None
        except NotImplementedError as exc:
            predictor.budget.record_attempt(
                attempt_policy,
                pipeline_ids=[id_pipe],
                path="cached",
                rung=attempt_policy.rung,
                context_row_chunk=attempt_fit_chunk,
                outcome="unsupported",
                reason=attempt_reason,
                dropped_context_rows=dropped_context_rows,
            )
            fallback_reason = "fallback_after_unsupported"
            # This checkpoint cannot do context-row chunking (serial
            # sequence attention). If the CALLER pinned it, that is
            # their error and it propagates. If we chose it ourselves
            # as an OOM escalation, degrade quietly to the next rung.
            predictor.cache.evict_member(id_pipe)
            ctx_bundle = output = None
            if policy.stream_context or pinned is not None:
                raise
            logger.warning(
                "Nori cannot escalate to context_row_chunk on this "
                "checkpoint (%s); falling back to the plain loop",
                exc,
            )
            break
        except torch.cuda.OutOfMemoryError:
            if query_events or ctx_bundle is not None:
                failed_events = list(query_events)
                if not failed_events:
                    failed_events.append((chunk_size, "oom"))
                elif failed_events[-1][1] == "success":
                    # Decode itself returned, but validation or
                    # post-processing OOMed before the attempt
                    # could be considered successful.
                    failed_events[-1] = (failed_events[-1][0], "oom")
                predictor.budget.record_cached_query(
                    execution_policy,
                    failed_events,
                    pipeline_ids=[id_pipe],
                    path="cached",
                    context_row_chunk=attempt_fit_chunk,
                    reason=attempt_reason,
                    dropped_context_rows=dropped_context_rows,
                )
            else:
                predictor.budget.record_attempt(
                    attempt_policy,
                    pipeline_ids=[id_pipe],
                    path="cached",
                    rung=attempt_policy.rung,
                    context_row_chunk=attempt_fit_chunk,
                    outcome="oom",
                    reason=attempt_reason,
                    dropped_context_rows=dropped_context_rows,
                )
            predictor.cache.evict_member(id_pipe)
            ctx_bundle = output = None
            torch.cuda.empty_cache()
            # Name the OOM and what happens next, or the escalation is
            # invisible in the logs and a slow run looks inexplicable.
            if attempt_index + 1 < len(cache_attempts):
                next_policy, next_chunk = cache_attempts[attempt_index + 1]
                next_step = f"retrying rung {next_policy.rung} with context_row_chunk={next_chunk}"
            elif policy.stream_context:
                logger.error(
                    "Nori streamed context exhausted bounded cache attempts; refusing plain_loop"
                )
                raise
            else:
                next_step = "falling back to the plain chunked loop"
            logger.warning(
                "Nori OOM on rung %s (context_row_chunk=%s); %s",
                policy.rung,
                attempt_fit_chunk,
                next_step,
            )
    return None, policy, fallback_reason


def _run_plain(predictor, pipe, plain_x, plain_y, chunk_size):
    """Score each query chunk jointly with the full support."""
    n_samples_train = len(plain_y)
    n_samples_test = len(plain_x) - n_samples_train
    all_outputs = []
    pipeline_mask_chunks = []
    for i in range(0, n_samples_test, chunk_size):
        end_idx = min(i + chunk_size, n_samples_test)
        x_chunk_test = plain_x[n_samples_train + i : n_samples_train + end_idx]

        # Recombine train + test chunk
        x_chunk_combined = torch.cat([plain_x[: n_samples_train], x_chunk_test], dim=0)

        # Create dummy y for test chunk
        y_chunk_test = torch.zeros(end_idx - i, dtype=plain_y.dtype, device=plain_y.device)
        y_chunk_combined = torch.cat([plain_y[: n_samples_train], y_chunk_test], dim=0)

        predictor.model.to(predictor.device)
        with (
            torch.autocast(
                device_type=predictor.device.type if isinstance(predictor.device, torch.device) else predictor.device,
                enabled=predictor.mix_precision,
            ),
            torch.inference_mode(),
        ):
            x_in = x_chunk_combined.unsqueeze(0)
            y_in = y_chunk_combined.unsqueeze(0)

            chunk_output = predictor.model(x=x_in, y=y_in, eval_pos=n_samples_train, task_type="reg")

        if predictor.mask_prediction:
            process_config = chunk_output["process_config"]
            chunk_output_feature_pred = predictor.decoder.postprocess_in_model(
                chunk_output["feature_pred"], process_config
            )
            source_row_indices = np.concatenate(
                (
                    np.arange(n_samples_train, dtype=np.int64),
                    np.arange(
                        n_samples_train + i,
                        n_samples_train + end_idx,
                        dtype=np.int64,
                    ),
                )
            )
            chunk_output_feature_pred = predictor.decoder.postprocess(
                chunk_output_feature_pred,
                pipe,
                process_config,
                source_row_indices=source_row_indices,
            )
            pipeline_mask_chunks.append(chunk_output_feature_pred)
            chunk_output = chunk_output["reg_output"]

        chunk_output = predictor.decoder.unwrap(chunk_output, task_type="reg").squeeze(0)
        chunk_output = predictor.decoder.check_finite(
            chunk_output, path="plain chunked loop", n_train=n_samples_train, n_test=end_idx - i
        )
        all_outputs.append(chunk_output)
    masks = (
        predictor.decoder.aggregate_reconstruction(pipeline_mask_chunks, n_samples_train)
        if pipeline_mask_chunks else None
    )
    return torch.cat(all_outputs, dim=0), masks

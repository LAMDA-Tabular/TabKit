"""Execution shared by named inference profiles and TabArena fold/refit jobs."""

from collections.abc import Callable
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd
import torch

from .._projection import projection_window
from ..auto import native_family
from ..batching import (
    BatchPlan,
    QueryRequest,
    ServingBatchSizing,
    query_batch_plan,
    query_member_limit,
    query_parts,
    request_member_limit,
)
from ..callbacks import emit, forward_phase, observing_members
from ..compilation import compile_execution, compile_request, is_warmup
from ..context import PreparedContext, offload_after_prediction, predict_with_context, prepare_table_context
from ..diagnostics import fitted_inference_settings, inference_phase, record_prediction_batch
from ..fit_offload import fit_offload
from ..modeling_outputs import capture_fitted_rows, capture_support_rows
from ..postprocessing import transform_prediction
from ..prepared_query import PreparedQuery
from ..preprocessing.columns import encode_category_codes, fit_categories
from ..preprocessing.features import FittedFeatures, fit_features
from ..preprocessing.targets import FittedTarget, fit_target
from ..selection import _take_rows, resolve_selector, select_context, select_shared_context
from ..task import TabSchema, concatenate_predictions
from ..tab_tensor import TabTensor, record_table_fallback
from .loading import LoadedHead
from .presets import resolve_preset
from .threads import prediction_threads


@dataclass
class ProfileInputs:
    frame: pd.DataFrame | TabTensor
    targets: object
    categorical: tuple | None
    vocabularies: dict
    target: FittedTarget | None
    features: FittedFeatures | None
    positions: np.ndarray | None
    summary: dict


def _family_frame(frame):
    """Apply the host fallback only to columns left after table-level processing."""
    if isinstance(frame, TabTensor) and not frame.supports_numeric_encoding:
        record_table_fallback("unsupported_columns_after_processing")
        return frame.to_pandas()
    return frame


def prepare_profile_inputs(name, task, frame, y, params, seed, *, stream=None, context_index=0):
    """Fit explicit steps on selected support rows and preserve default release ordering."""
    name, preset = resolve_preset(name) if name else (None, None)
    rows, input_features = frame.shape
    selection = params.get("context_selector")
    positions = None
    source = "all"
    if stream is not None:
        # The compact table contains equal-sized samples in context order.
        # Select by local offset, but report positions in the original stream.
        positions = stream.indices[context_index]
        rows = stream.input_rows
        start = context_index * len(positions)
        local = np.arange(start, start + len(positions))
        frame = _take_rows(frame, local)
        y = y.iloc[local] if hasattr(y, "iloc") else np.asarray(y)[local]
        source = selection["kind"]
    elif selection is not None:
        selector = resolve_selector(selection)
        frame, y, positions = select_context(selector, frame, y, task=task, seed=seed)
        source = (
            selection["kind"] if isinstance(selection, dict)
            else getattr(selector, "__name__", type(selector).__name__)
        )
    if (params.get("member_config") or {}).get("context_sampling") == "shared":
        key = preset.member_context_option
        limit = (params.get("config_overrides") or {}).get(
            key, getattr(native_family(name).config, key)
        )
        frame, y, subset = select_shared_context(frame, y, size=limit, task=task, seed=seed)
        if subset is not None:
            positions = subset if positions is None else positions[subset]
            source = "shared"
    policy = params["column_types"]
    steps = params.get("feature_transform")
    # Unmodified releases can define levels before subsampling. Explicit table
    # steps must see the actual labels before the family's category coding.
    vocabularies = fit_categories(frame) if policy == "category_codes" and not steps else {}
    frame = encode_category_codes(frame, vocabularies)
    if (
        selection is None
        and preset
        and preset.context_selector
        and params.get("family_context_sampling", True)
    ):
        frame, y, positions = select_context(
            preset.context_selector, frame, y, task=task, seed=seed, family=True
        )
        if positions is not None:
            source = "family"
    frame, features = fit_features(frame, steps)
    if features is not None:
        frame = _family_frame(frame)
        if policy == "category_codes":
            vocabularies = fit_categories(frame)
            frame = encode_category_codes(frame, vocabularies)
    if policy == "model" and preset and preset.categorical_columns:
        categorical = preset.categorical_columns(frame)
    elif policy in ("model", "dtype"):
        categorical = TabSchema.fit(frame, preserve_tensor=True)[0].categorical
    elif policy == "category_codes":
        categorical = tuple(col for col in vocabularies if col in frame.columns)
    elif policy == "category":
        # An absent declaration lets the family infer low-cardinality columns.
        columns = (
            frame.category_columns if isinstance(frame, TabTensor)
            else tuple(frame.select_dtypes(include=["category"]))
        )
        categorical = columns or None
    else:
        raise ValueError(
            "column_types must be model, dtype, category or category_codes"
        )
    # A mixed TabArena run shares one profile across tasks. Only regression
    # folds fit the target transform, after the family selects its support rows.
    target = None
    if task == "regression":
        y, target = fit_target(y, len(frame), params.get("target_transform"))
    emit("context", (frame, y), phase="fit")
    summary = dict(
        model_name=name,
        task=task,
        context_input=type(frame).__name__,
        input_rows=rows,
        input_features=input_features,
        context_selection=source,
        **({"streamed": True} if stream is not None else {}),
        context_rows=len(frame),
        context_features=frame.shape[1],
        independent_queries=preset.independent_queries if preset else None,
    )
    return ProfileInputs(frame, y, categorical, vocabularies, target, features, positions, summary)


@dataclass
class TabInferenceState:
    """One fitted table owns its context, query plan and prediction diagnostics.

    Both estimators and benchmarks submit complete requests. The fitted table
    owns the row loop, cache traversal, decoding and output transforms.
    """

    head: torch.nn.Module
    context: PreparedContext | None
    support: tuple | None
    categorical: tuple | None
    vocabularies: dict
    target: FittedTarget | None
    cache_device: str
    threads: int | None
    seed: int
    positions: np.ndarray | None
    summary: dict
    plan: BatchPlan | None
    sizing: ServingBatchSizing | None
    auto_query_rows: bool
    memory_budget_bytes: int | None
    fit_phase: str = "fit"
    auto_members: bool = False
    staging_buffer_bytes: int | None = None
    last_compilation: dict | None = None
    features: FittedFeatures | None = None
    member_positions: tuple[np.ndarray, ...] | None = None
    support_states: np.ndarray | None = field(default=None, repr=False)
    query_binding: object = field(default_factory=object, repr=False, compare=False)

    @classmethod
    def fit(
        cls,
        name,
        task,
        frame,
        y,
        params,
        *,
        load_head: Callable[[tuple[int, int]], LoadedHead | torch.nn.Module],
        cache_device,
        threads,
        seed,
        fit_phase="fit",
        selection_seed=None,
        stream=None,
        context_index=0,
        member_rows=None,
        support_layer=None,
    ):
        """Fit one table. Size the head only after support selection and preprocessing."""
        inputs = prepare_profile_inputs(
            name, task, frame, y, params, seed if selection_seed is None else selection_seed,
            stream=stream, context_index=context_index,
        )
        requested_rows = None
        if member_rows is not None and member_rows.requested is not None:
            # Size execution groups for one member, even if the union is larger.
            requested_rows = len(member_rows.requested[0])
            inputs.summary["context_selection"] = "members"
        rows, columns = inputs.frame.shape
        loaded = load_head((requested_rows or rows, columns))
        # A custom benchmark loader can supply a bare head and own the batch limit.
        if isinstance(loaded, torch.nn.Module):
            loaded = LoadedHead(loaded)
        head = loaded.head
        frame, y, categorical = inputs.frame, inputs.targets, inputs.categorical
        mode = "raw" if params.get("defer_preprocessing") else "support"
        offload = params.get("offload")
        trace = nullcontext()
        sampled_rows = requested_rows or loaded.member_context_rows
        if support_layer is not None:
            if not getattr(head, "can_capture_support", False):
                raise NotImplementedError(f"{name} does not expose support embeddings")
            trace = capture_support_rows(head, support_layer, sampled_rows or len(frame))
        with (
            member_rows.activate() if member_rows is not None else nullcontext(),
            trace as states,
            inference_phase(fit_phase),
            fit_offload(
                offload, next(head.parameters()).device if offload else None, params.get("memory_budget_bytes")
            ) as workspace,
        ):
            context = prepare_table_context(
                head.eval(),
                frame,
                y,
                categorical,
                mode="cache" if params["cache_context"] else mode,
                options=params.get("context_options", {}),
                cache_device=cache_device,
                execution=inference_mode(head, params, threads),
                borrowed_fold=loaded.borrowed and fit_phase != "refit",
            )
        support = (frame, y) if context is None else None
        widths = context.member_features if context is not None else None
        support_states = None
        if states is not None:
            support_states = states.result(len(widths) if widths is not None else head.config.num_estimators)
            inputs.summary["support_layer"] = support_layer
        # Benchmarks may collect refit metadata before the first query. Leave
        # the free-memory check and staging allocations to the serving path.
        plan = loaded.plan
        sizing = loaded.sizing
        if plan is not None and context is not None:
            plan, sizing = context.fitted_batching(
                plan, sizing,
                stream_from_cpu=cache_device == "cpu_members" and next(head.parameters()).is_cuda,
            )
        return cls(
            head=head,
            context=context,
            support=support,
            categorical=categorical,
            vocabularies=inputs.vocabularies,
            target=inputs.target,
            features=inputs.features,
            cache_device=cache_device,
            threads=threads,
            seed=seed,
            positions=inputs.positions,
            member_positions=tuple(member_rows.sampled) if member_rows is not None else None,
            support_states=support_states,
            summary={
                **inputs.summary,
                **({"member_context_rows": sampled_rows} if sampled_rows is not None else {}),
                **workspace,
                "member_features": widths,
                "effective_members": len(widths) if widths is not None else None,
            },
            plan=plan,
            sizing=sizing,
            auto_query_rows=loaded.auto_query_rows,
            fit_phase=fit_phase,
            auto_members=params.get("member_batch_size") == "auto",
            memory_budget_bytes=params.get("memory_budget_bytes"),
        )

    def context_indices(self):
        if self.positions is None:
            return np.arange(self.summary["input_rows"])
        return self.positions.copy()

    def member_context_indices(self):
        if self.context is None or (self.member_positions is None and self.support_states is None):
            raise NotImplementedError("This model does not report member context positions")
        if self.member_positions:
            return tuple(
                part.copy() if self.positions is None else self.positions[part]
                for part in self.member_positions
            )
        count = self.summary["effective_members"] or getattr(self.head.config, "num_estimators", None)
        if self.support_states is not None:
            count = len(self.support_states)
        rows = self.summary["context_rows"]
        if not count or self.summary.get("member_context_rows", rows) < rows:
            raise NotImplementedError("This recipe did not expose the sampled rows")
        return tuple(self.context_indices() for _ in range(count))

    def training_embeddings(self, layer, return_members):
        if self.support_states is None:
            raise ValueError("Fit with support_layer to record labeled training embeddings")
        if layer is not None:
            layers = range(len(self.head.get_submodule(self.head.icl_layer_path)))
            if layers[layer] != layers[self.summary["support_layer"]]:
                raise ValueError("Only the support_layer requested at fit was recorded")
        if return_members:
            return self.support_states.copy()
        if self.member_positions and any(
            not np.array_equal(p, self.member_positions[0]) for p in self.member_positions[1:]
        ):
            raise ValueError("Member support rows differ. Use return_members=True and member_context_indices_")
        return self.support_states.mean(axis=0)

    def query_limit(self):
        """Recheck available memory after refit, reload or a change of device."""
        if self.plan is None:
            return None
        self.plan, self.staging_buffer_bytes = query_batch_plan(
            self.plan,
            self.sizing,
            next(self.head.parameters()).device,
            self.memory_budget_bytes,
            self.cache_device,
            self.context,
            self.staging_buffer_bytes,
            auto_query_rows=self.auto_query_rows,
        )
        return self.plan.query_batch_size

    def info(self):
        settings = fitted_inference_settings(
            self.head, self.context, self.cache_device, self.plan
        )
        settings.update(self.summary)
        settings["query_stages"] = (
            ("table", "members") if self.context is not None and self.context.supports_member_inputs
            else ("table",)
        )
        settings["target_transform"] = (
            self.target.name if self.target is not None else None
        )
        if self.last_compilation is not None:
            settings["compilation"] = self.last_compilation
        if self.features:
            settings["feature_transform"] = tuple(
                name for name, _ in self.features.steps
            )
        return settings

    def _record_batch(self, frame, phase, query_batch_size=None):
        plan = self.plan
        width = request_member_limit()
        if plan is not None and width is not None:
            plan = replace(plan, query_group_size=width, query_batch_size=query_batch_size)
        return record_prediction_batch(
            self.head,
            plan,
            self.context,
            phase=phase,
            seed=self.seed,
            summary=self.summary,
            query_input=type(frame).__name__,
            query_rows=len(frame),
            cache_device=self.cache_device,
            internal_query_batch_size=query_batch_size,
        )

    def prepare_query(self, frame):
        if isinstance(frame, PreparedQuery):
            return frame if frame.stage == "members" else frame.values
        if self.features is not None:
            frame = _family_frame(self.features.transform(frame))
        return encode_category_codes(frame, self.vocabularies)

    def prepare_inputs(self, frame, params, stage):
        if not len(frame):
            raise ValueError("Provide at least one query row")
        if stage == "table":
            return PreparedQuery(self.prepare_query(frame), self.query_binding)
        if stage != "members":
            raise ValueError("stage must be 'table' or 'members'")
        if self.context is None or not params["cache_context"]:
            raise ValueError("Member inputs require a cached fit")
        query = self.prepare_query(frame)
        with inference_mode(self.head, params, self.threads, tensor=True):
            members = self.context.prepare_members(query)
        return PreparedQuery._from_members(members, self.query_binding)

    def embedding_batch(self, frame, params, *, layer, return_members):
        """Observe one eager query on the fitted network, without final calibration."""
        networks = self.context._embedding_networks() if self.context is not None else nullcontext(())
        with (
            networks as copies,
            capture_fitted_rows(
                self.head, copies or (self.head,), layer, len(frame), return_members=return_members
            ) as trace,
        ):
            self.predict_batch(
                frame,
                {**params, "compile_config": None, "output_transform": None},
                phase="embeddings",
                point=self.head.task == "regression",
            )
        return trace.result(self.summary.get("effective_members"))

    @contextmanager
    def _query_input(self, frame, phase):
        prefetch = (
            self.context.prefetch_query()
            if self.cache_device == "cpu_members" and self.context is not None and len(frame)
            else nullcontext()
        )
        with prefetch:
            query = self.prepare_query(frame)
            emit("query", query, phase=phase)
            yield query

    def predict(self, frame, params, *, limit, point, levels=None, preprocess=None):
        """Run one request. Only the outer row loop applies an adapter's input transform."""
        phase = self.fit_phase
        if phase == "fit":
            # Ordinary fits reuse the corresponding cached or uncached execution policy.
            phase = "refit" if params["cache_context"] else "validation"
        with self.query_batches(limit, len(frame)) as request:
            # A member-first context owns the row loop while its group is resident.
            outer_limit = limit if request.internal_batch_size is None else None
            parts = [
                self.predict_batch(
                    preprocess(part) if preprocess is not None else part,
                    params,
                    phase=phase,
                    point=point,
                    levels=levels,
                    request=request,
                )
                for part in query_parts(frame, outer_limit)
            ]
        return concatenate_predictions(parts)

    def predict_batch(
        self,
        frame,
        params,
        *,
        phase,
        point,
        request=None,
        levels=None,
    ):
        """Apply one fitted recipe to ordinary, benchmark and differentiable queries."""
        tensor = phase == "tensor"
        if tensor:
            if self.context is None or not params["cache_context"]:
                raise ValueError("predict_tensor requires a cached fit")
            if not isinstance(frame, (TabTensor, PreparedQuery)):
                raise NotImplementedError("This processing recipe requires a DataFrame")
        elif is_warmup():
            phase = "warmup"
        compile_config = None if tensor else params.get("compile_config")
        request = request or QueryRequest()
        # An uncached estimator call still counts as a prediction in a user trace.
        trace_phase = "predict"
        if phase == "warmup" or (phase == "validation" and self.fit_phase == "validation"):
            trace_phase = phase
        with (
            inference_phase(trace_phase, compiled=compile_config is not None),
            self._query_input(frame, phase) as query,
            forward_phase(phase, head=self.head, target=self.target),
            inference_mode(self.head, params, self.threads, tensor=tensor) as device,
            compile_execution(compile_config, phase=phase, family=type(self.head).__module__) as report,
            projection_window(budget=0) if compile_config is not None else nullcontext(),
            self._record_batch(query, phase, request.internal_batch_size) as record,
        ):
            if tensor:
                with offload_after_prediction(self.context, self.cache_device):
                    result = self.context.predict_tensor(query)
            else:
                result = self._predict_rows(
                    query, request, device=device, phase=phase, point=point, levels=levels, record=record
                )

        if not tensor:
            self.last_compilation = report
        if record is not None and report is not None:
            record["compilation"] = report
        emit("forward", result, phase=phase)
        if self.target is not None:
            result = self.target.decode(result)
        transform = params.get("output_transform")
        if transform is not None:
            result = transform_prediction(result, transform)
        emit("output", result, phase=phase)
        return result

    def _predict_rows(self, query, request, *, device, phase, point, levels, record):
        def forward(part, limit):
            # Leave the remaining workspace to the forward on a retry or under a user cap.
            disable = request.retry_limit is not None or self.memory_budget_bytes is not None
            with projection_window(budget=0) if disable else nullcontext():
                return predict_with_context(
                    self.head, self.context, self.support, self.categorical, part,
                    self.cache_device, point=point, query_batch_size=limit, levels=levels,
                )

        # A failed forward may have already published some members or captured
        # intermediate activations. Replaying it would duplicate those observations.
        if (
            device.type != "cuda" or not self.summary.get("independent_queries")
            or phase not in ("validation", "refit", "warmup") or observing_members()
            or len(query) <= 1
        ):
            return forward(query, request.internal_batch_size)
        # An initially unsplit request may need member-first execution only
        # after an OOM. Leave the successful single-pass call unchanged.
        internal = request.internal_batch_size
        if internal is None and self.context is not None:
            internal = self.context.internal_query_limit(len(query))
        return request.predict(forward, query, internal=internal, device=device, record=record)

    @contextmanager
    def query_batches(self, limit, rows):
        """Share the same request policy with the estimator and the benchmark."""
        batches = nullcontext(None)
        width = None
        if self.context is not None:
            if (
                self.auto_members and self.auto_query_rows and self.sizing is not None
                and self.plan is not None and limit and limit == self.plan.query_batch_size
                and rows > limit and self.context.can_split_query_groups
            ):
                group = self.context.max_query_group_size
                if group:
                    width, limit = self.sizing.joint_query_plan(group, rows, limit)
                    if width == group:
                        width = None
            batches = self.context.query_batches(limit, rows)
        with query_member_limit(width), batches as size, compile_request() as summary:
            # Keep the old outer limit from cutting up a newly single-pass request.
            yield QueryRequest(limit if width is not None else size)
            self.last_compilation = summary or None


def profile_threads(params, allocated):
    policy = params.get("torch_threads", "allocated")
    if policy not in ("allocated", "inherit"):
        raise ValueError("torch_threads must be 'allocated' or 'inherit'")
    return allocated if policy == "allocated" else None


@contextmanager
def inference_mode(head, params, threads, *, tensor=False):
    parameter = next(head.parameters())
    device = parameter.device
    use_amp = params.get("cuda_autocast", True)
    default_amp = "bfloat16" if parameter.dtype == torch.bfloat16 else "float16"
    precision = params.get("cuda_autocast_dtype", default_amp)
    if isinstance(precision, dict):
        precision = precision[head.task]
    amp_dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16}[precision]
    # FP32 TabFM checkpoints can overflow FP16 in the ICL MLP.
    if (
        device.type == "cuda"
        and amp_dtype == torch.bfloat16
        and parameter.dtype == torch.float32
    ):
        with torch.cuda.device(device):
            use_amp = use_amp and torch.cuda.is_bf16_supported()
    if not use_amp and parameter.dtype != torch.float32:
        raise ValueError("FP32 inference requires FP32 checkpoint parameters")
    with (
        prediction_threads(threads),
        nullcontext() if tensor else torch.no_grad(),
        torch.autocast(
            device.type,
            dtype=amp_dtype,
            enabled=device.type == "cuda"
            and use_amp
            and not getattr(head, "manages_autocast", False),
        ),
    ):
        yield device

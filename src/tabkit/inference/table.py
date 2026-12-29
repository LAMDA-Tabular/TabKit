"""Use the refit settings of a named profile on an ordinary input table."""

from contextlib import ExitStack
from copy import copy
from dataclasses import replace
from functools import partial

import numpy as np
import pandas as pd
import torch

from ..batching import query_parts
from ..callbacks import TensorMembers, collect_members
from ..modeling_outputs import align_fitted_classes, capture_fitted_rows, capture_readout
from ..preprocessing.context import MemberRows
from ..preprocessing.features import tensor_feature_steps
from ..preprocessing.targets import preserve_target_metadata
from ..tab_tensor import TabTensor, record_table_fallback
from .loading import load_profile_head, network_reuse, resolve_device
from .presets import inference_preset
from .profiles import profile_context, profile_defaults, profile_parameters, resolve_from_defaults
from .runtime import TabInferenceState, profile_threads


def table_inference(task, *, num_contexts=1, **options):
    if type(num_contexts) is not int or num_contexts < 1:
        raise ValueError("num_contexts must be a positive integer")
    if num_contexts == 1:
        return TabInference(task, **options)
    from .contexts import ContextEnsemble

    return ContextEnsemble(task, num_contexts, **options)


class TabInference:
    """Fit and serve a named refit recipe, preserving its input columns and targets."""

    def __init__(
        self,
        task,
        *,
        model_name,
        profile,
        declared_categories=None,
        weights=None,
        pretrained_dir=None,
        device="auto",
        n_jobs=None,
        memory_budget_bytes=None,
        cache_context=True,
        config_overrides=None,
        frozen_profile=None,
        **options,
    ):
        self.name, self.task, self.profile = model_name, task, profile
        source_options = {
            key: options.pop(key)
            for key in inference_preset(model_name).weight_resolver_options
            if key in options
        }
        if not isinstance(cache_context, bool):
            raise ValueError("cache_context must be a boolean")
        if not cache_context:
            if options.get("cache_device") not in (None, "device"):
                raise ValueError("A CPU cache policy requires a cached context")
            options["cache_device"] = "device"
        self.defaults = (
            frozen_profile if frozen_profile is not None else profile_defaults(model_name)
        )
        recipe = resolve_from_defaults(model_name, profile, self.defaults, options)
        if recipe.get("offload") and (not cache_context or recipe["refit_context"] != "cache"):
            raise ValueError("Fit activation offload requires a cached context")
        for key, value in recipe.get("member_config", {}).items():
            if key in (config_overrides or {}):
                old = config_overrides[key]
                if (
                    not isinstance(value, dict)
                    or not isinstance(old, dict)
                    or value.keys() & old.keys()
                ):
                    raise ValueError(f"Conflicting member controls for {key}")
        self.recipe = recipe
        self.params = {
            "weight_options": source_options,
            **profile_parameters(recipe),
            **profile_context(recipe, "refit" if cache_context else "validation"),
            "config_overrides": config_overrides,
            "weights": weights,
            "pretrained_dir": pretrained_dir,
            "memory_budget_bytes": memory_budget_bytes,
        }
        self.device = resolve_device(device or "auto")
        self.seed = recipe.get("random_state", 0)
        self.selection_seed = self.seed
        self.threads = profile_threads(self.params, n_jobs)
        self.policy = recipe["cache_device"]
        self.query_limit = recipe["query_batch_size"]
        self.declared_categories = declared_categories
        self._steps_accept_tensor = tensor_feature_steps(self.params.get("feature_transform"))

    def prepare_table_features(self, frame, schema, *, tensor_query=False):
        # Some release encoders interpret booleans as numbers and date strings as dates.
        # Only promote untyped text for recipes that explicitly consume pandas categories.
        declared = self.declared_categories
        if isinstance(frame, TabTensor):
            preset = inference_preset(self.name)
            policy = self.params["column_types"]
            typed = tensor_query or preset.tensor_input is True or (
                preset.tensor_input == "common"
                and self.params.get("context_options", {}).get("recipe") == "common"
            )
            numeric = (
                preset.tensor_input == "numeric"
                and policy in ("model", "dtype", "category", "category_codes")
                and not declared
                and not schema.categorical
                and frame.is_numerical
            )
            steps = self.params.get("feature_transform")
            # An explicit processor can turn dates into numbers or select them
            # out. Check its result before decoding the entire input table.
            if (
                (typed or numeric)
                and self._steps_accept_tensor
                and (frame.supports_numeric_encoding or (steps and not tensor_query))
            ):
                return frame.with_categorical_columns(declared) if declared else frame
            if tensor_query:
                raise NotImplementedError("Tensor queries require tensor-compatible feature steps")
            # Materialize once before query slicing for a frame-dependent recipe.
            record_table_fallback(
                "feature_transform" if not self._steps_accept_tensor
                else "column_types" if not frame.supports_numeric_encoding
                else "family_input"
            )
            frame = frame.to_pandas()
        if declared is None:
            if self.params["column_types"] not in ("category", "category_codes"):
                return frame
            declared = frame.select_dtypes(include=["object", "string"]).columns
        frame = frame.copy(deep=False)
        for col in declared:
            if not (
                pd.api.types.is_datetime64_any_dtype(frame[col])
                or isinstance(frame[col].dtype, (pd.PeriodDtype, pd.CategoricalDtype))
            ):
                frame[col] = frame[col].astype("category")
        return frame

    prepare_table_targets = staticmethod(preserve_target_metadata)

    def fit_temporary(self, frame, y, **options):
        """A prepared context never hands out its mutable network."""
        modules, reuse = network_reuse(
            inference_preset(self.name), self.params, self.policy, sequential=True
        )
        return self.fit(frame, y, readonly_modules=modules, reuse=reuse, **options)

    def fit(
        self, frame, y, *, readonly_modules=(), reuse=False, source_head=None, stream=None,
        member_contexts=None, support_layer=None,
    ):
        preset = inference_preset(self.name)
        if member_contexts is not None or support_layer is not None:
            if len(self.tables) > 1 or not self.params["cache_context"]:
                raise ValueError("Member contexts and support layers require one cached context")
        if member_contexts is not None:
            if not preset.member_context_option:
                raise NotImplementedError(f"{self.name} does not support per-member row selection")
            if self.params.get("context_selector") is not None:
                raise ValueError("Use member_contexts or context_selector, not both")
            if (self.params.get("member_config") or {}).get("context_sampling") == "shared":
                raise ValueError("member_contexts conflicts with shared row sampling")
            if self.params["num_estimators"] != len(member_contexts):
                raise ValueError("Expected one member context per estimator (num_estimators)")
            union, selection = MemberRows.from_positions(
                member_contexts, len(frame), np.asarray(y) if self.task == "classification" else None
            )
        if stream is not None and stream.classes is not None:
            num_classes = len(stream.classes)
        else:
            num_classes = len(np.unique(y)) if self.task == "classification" else 0
        if len(self.tables) > 1:
            readonly_modules, reuse = network_reuse(
                inference_preset(self.name), self.params, self.policy, sequential=False
            )
        self.num_classes = num_classes
        for i, table in enumerate(self.tables):
            table.num_classes = num_classes
            params = table.params
            rows = MemberRows() if preset.member_context_option and params["cache_context"] else None
            if member_contexts is not None:
                from ..selection import IndexContext

                params = {**params, "context_selector": IndexContext(union)}
                rows = selection
            table.fitted = TabInferenceState.fit(
                table.name, table.task, frame, y, params,
                load_head=partial(
                    table._load_head, readonly_modules=readonly_modules, reuse=reuse,
                    source_head=source_head,
                ),
                cache_device=table.policy, threads=table.threads, seed=table.seed,
                selection_seed=table.selection_seed, stream=stream, context_index=i,
                member_rows=rows, support_layer=support_layer,
            )
            table.fitted.query_limit()
        return self

    def _load_head(self, shape, **options):
        return load_profile_head(
            self.name, self.task, shape, self.num_classes, self.params,
            device=self.device, seed=self.seed, cache_device=self.policy,
            query_limit=self.query_limit, **options,
        )

    @property
    def head(self):
        return self.fitted.head

    @property
    def context(self):
        return self.fitted.context

    @property
    def tables(self):
        return (self,)

    def context_indices(self):
        return self.fitted.context_indices()

    def with_output_transform(self, name):
        # The schedule belongs to the view. Do not copy the head or the table cache.
        view = copy(self)
        view.params = {**self.params, "output_transform": name}
        view.recipe = {**self.recipe, "output_transform": name}
        view.fitted = replace(self.fitted)
        return view

    def info(self):
        return {
            **self.fitted.info(),
            "profile": self.profile,
            "output_transform": self.params.get("output_transform"),
            "context_options": dict(self.params.get("context_options", {})),
        }

    def _predict(self, frame, *, levels=None, point=False):
        return self.fitted.predict(
            frame, self.params, limit=self.fitted.query_limit(),
            point=point, levels=levels,
        )

    @property
    def default_attention_layer(self):
        layers = getattr(self.head, "attention_readouts", {})
        return "decoder" if "decoder" in layers else "last_icl"

    def attention_readout(self, frame, *, layer, average):
        if layer is None:
            layer = self.default_attention_layer
        if layer == "decoder" and self.task != "classification":
            raise ValueError("A classifier is required for decoder readout")
        if self.context is None:
            raise ValueError("Readout requires a cached fit")
        indices = self.fitted.context_indices()
        samples = self.fitted.member_positions
        support = len(samples[0]) if samples else len(indices)
        expected = self.fitted.summary.get("effective_members")
        windows = []
        for query in query_parts(frame, self.fitted.query_limit()):
            with (
                self.context._embedding_networks() as copies,
                capture_readout(
                    self.head, copies or (self.head,), layer, len(query), support
                ) as parts,
            ):
                self.fitted.predict_batch(
                    query, {**self.params, "compile_config": None, "output_transform": None},
                    phase="readout", point=self.task == "regression",
                )
            if not parts or (expected is not None and sum(map(len, parts)) != expected):
                raise NotImplementedError("Expected one attention readout per member")
            values = np.concatenate(parts, axis=0)
            if samples:
                # Place weights back on the common support axis, adding repeated draws.
                aligned = np.zeros((*values.shape[:-1], len(indices)), dtype=values.dtype)
                for dest, weights, positions in zip(aligned, values, samples, strict=True):
                    np.add.at(dest.T, positions, weights.T)
                values = aligned
            windows.append(values.mean(0) if average else values)
        return np.concatenate(windows, axis=0 if average else 1), indices

    def get_embeddings(self, frame, *, layer, return_members):
        # Collect all members of each query slice before moving to the next rows.
        parts = [
            self.fitted.embedding_batch(query, self.params, layer=layer, return_members=return_members)
            for query in query_parts(frame, self.fitted.query_limit())
        ]
        if len(parts) == 1:
            return parts[0]
        return np.concatenate(parts, axis=1 if return_members else 0)

    def predict_tensor(self, frame, *, logits=False, members=False, embeddings=False):
        """Optional observations share the forward and the query's autograd graph."""
        chunks = []
        expected = self.fitted.summary.get("effective_members")
        for query in query_parts(frame, self.fitted.query_limit()):
            with ExitStack() as stack:
                if logits or members:
                    request = TensorMembers(logits=logits, members=members)
                    stack.enter_context(request.capture())
                if embeddings:
                    if self.context is None:
                        raise ValueError("Tensor embeddings require a cached fit")
                    copies = stack.enter_context(self.context._embedding_networks())
                    trace = stack.enter_context(capture_fitted_rows(
                        self.head, copies or (self.head,), None, len(query),
                        return_members=False, tensor=True,
                    ))
                out = self.fitted.predict_batch(
                    query, self.params, phase="tensor", point=True
                )
                if logits or members:
                    out = request.attach(out, len(query), expected)
                if embeddings:
                    out = replace(out, row_embeddings=trace.result(expected))
                chunks.append(out)
        first = chunks[0]
        if len(chunks) == 1:
            return first
        fields = {}
        for key in ("scores", "row_embeddings", "mean_logits", "member_scores", "member_logits"):
            if getattr(first, key) is not None:
                fields[key] = torch.cat(
                    [getattr(part, key) for part in chunks], dim=int(key.startswith("member_"))
                )
        return replace(first, **fields)

    def predict_proba(self, frame):
        output = self._predict(frame)
        self.classes_ = np.arange(self.num_classes)
        return align_fitted_classes(output.probabilities, output.classes, self.num_classes)

    def predict_members(self, frame, classes):
        return collect_members(
            lambda: self._predict(frame, point=classes is None), len(frame), classes
        )

    def predict_raw_logits(self, frame, classes):
        if len(self.tables) > 1:
            raise NotImplementedError("Read raw logits via context_estimators_")
        request = TensorMembers(logits=True, members=False, host=True)
        # As with embeddings, avoid both final user transforms and compiled
        # regions that would bypass the observations inside the reduction.
        params = {**self.params, "compile_config": None, "output_transform": None}
        return request.collect_logits(
            lambda: self.fitted.predict(frame, params, limit=self.fitted.query_limit(), point=False),
            len(frame), classes,
        )

    def predict(self, frame):
        return self._predict(frame, point=True)

    def predict_distribution(self, frame, levels):
        return self._predict(frame, levels=levels)

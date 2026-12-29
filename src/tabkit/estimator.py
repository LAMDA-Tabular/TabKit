"""A fitted table model with named-column alignment and original class labels."""

import warnings
from collections.abc import Mapping
from copy import copy, deepcopy
from dataclasses import asdict, replace
from functools import wraps
from typing import Literal, Self

import numpy as np
import pandas as pd
import torch
from sklearn.base import BaseEstimator
from sklearn.exceptions import DataConversionWarning, NotFittedError
from sklearn.utils import check_random_state
from sklearn.utils.metaestimators import available_if

from .callbacks import MemberOutput
from .modeling_outputs import align_fitted_classes
from .tab_tensor import TabTensor, record_table_conversions
from .compilation import CompileConfig, warmup_mode
from .configuration import normalize_inference_options
from .context import PreparedContext
from .hub import HubMixin
from .postprocessing import repool_logits, validate_output_transform
from .prepared_query import PreparedQuery
from .processing_config import ProcessingRecipe, expand_processing
from .selection import _check_support, selector_config
from .task import (
    DEFAULT_QUANTILES,
    ClassificationPrediction,
    RegressionPrediction,
    TabSchema,
    TabTask,
    classification_targets,
    quantile_levels,
    regression_targets,
)


def _record_table_io(method):
    """Retain only the last successful request's conversion counts, never the input."""
    @wraps(method)
    def run(self, X, *args, **kwargs):
        if not self._preserve_tensor or isinstance(X, TabTask):
            return method(self, X, *args, **kwargs)
        with record_table_conversions(propagate=True) as counts:
            result = method(self, X, *args, **kwargs)
        report = {
            "input": type(X).__name__,
            "conversions": dict(counts),
            "pandas_fallback": counts.fallback,
        }
        if method.__name__ == "_fit_table":
            self._table_io = {"fit": report}
        else:
            self._table_io = {**getattr(self, "_table_io", {}), "query": report}
        return result

    return run


class TabEstimator(BaseEstimator):
    """Shared fit/predict interface. Backend-specific constructor options are passed through."""

    tasks = ("classification", "regression")
    extra = None
    supports_distribution = False

    backend_ = None
    _preserve_tensor = False

    def __init__(self, *, task=None, **options):
        self._task = task
        self._options = options

    @property
    def task(self):
        # get_params retains the constructor value even for regression-only models.
        return self.tasks[0] if self._task is None else self._task

    @property
    def options(self):
        return self._options

    def _validate_task(self):
        if not isinstance(self.task, str) or self.task not in self.tasks:
            raise ValueError(
                f"{type(self).__name__} supports {self.tasks}, got {self.task!r}"
            )

    @property
    def _estimator_type(self):
        return "classifier" if self.task == "classification" else "regressor"

    def __sklearn_tags__(self):
        from sklearn.utils import ClassifierTags, RegressorTags

        tags = super().__sklearn_tags__()
        tags.estimator_type = self._estimator_type
        tags.target_tags.required = True
        tags.input_tags.allow_nan = True
        tags.input_tags.categorical = True
        tags.input_tags.string = True
        if self.task == "classification":
            tags.classifier_tags = ClassifierTags()
        else:
            tags.regressor_tags = RegressorTags()
        return tags

    def __sklearn_is_fitted__(self):
        return self.backend_ is not None

    def get_params(self, deep=True):
        """Constructor options only. Never expose fitted tables or weights as parameters."""
        return {"task": self._task, **self.options}

    def __sklearn_clone__(self):
        return type(self)(**deepcopy(self.get_params(deep=False)))

    def set_params(self, **params) -> Self:
        """Recreate the unfitted estimator so no old schema or cache survives a change."""
        if not params:
            return self
        options = self.get_params(deep=False)
        if "model_name" in params and params["model_name"] != options.get("model_name"):
            raise ValueError("Use AutoModel.from_name to change the model")
        if "processing" in params and isinstance(self, NativeTabEstimator):
            recipe = params.pop("processing")
            if isinstance(recipe, dict):
                recipe = ProcessingRecipe(**recipe)
            options = self.with_processing(recipe).get_params(deep=False)
        if isinstance(self, NativeTabEstimator):
            params = self._normalize_options(params)
        fresh = type(self)(**(options | params))
        self.__dict__.clear()
        self.__dict__.update(vars(fresh))
        return self

    def score(self, X, y, sample_weight=None):
        """Accuracy for classification, coefficient of determination for regression."""
        from sklearn.metrics import accuracy_score, r2_score

        metric = accuracy_score if self.task == "classification" else r2_score
        return metric(y, self.predict(X), sample_weight=sample_weight)

    def _make_backend(self, schema):
        raise NotImplementedError

    def _prepare_features(self, frame, schema):
        return _features(frame, schema)

    def _prepare_targets(self, targets, original):
        """Adapt validated targets when a backend needs the original metadata."""
        return targets

    def _table_backend(self, schema, declared_categories, *, offload=None, stream=None, **fit_options):
        if fit_options:
            raise NotImplementedError("Member contexts and support layers require a native estimator")
        if offload is not None:
            raise ValueError(f"{type(self).__name__} does not support fit activation offload")
        # The internal release adapters expect stable, positional column names.
        internal_names = tuple(f"f{i}" for i in range(len(schema.columns)))
        internal = TabSchema(
            internal_names,
            True,
            tuple(
                name
                for col, name in zip(schema.columns, internal_names, strict=True)
                if col in schema.categorical
            ),
        )
        return self._make_backend(internal), internal

    def _table_features(self, backend, frame, schema):
        # A named profile owns its input representation at both fit and predict.
        prepare = getattr(backend, "prepare_table_features", self._prepare_features)
        return prepare(frame, schema)

    def fit(
        self, X, y, *, categorical_columns=None, offload=None,
        member_contexts=None, support_layer: int | None = None,
    ) -> Self:
        """Fit a support table, optionally selecting rows per member or recording an ICL layer.

        member_contexts uses positional row IDs in X. support_layer retains just
        that block's labeled row states on CPU. offload="cpu" stages fit activations.
        """
        return self._fit_table(
            X, y, categorical_columns, temporary=False, offload=offload,
            member_contexts=member_contexts, support_layer=support_layer,
        )

    @_record_table_io
    def _fit_table(
        self, X, y, categorical_columns, *, temporary, offload=None, source_head=None, stream=None,
        member_contexts=None, support_layer=None,
    ):
        self._validate_task()
        if y is None:
            raise ValueError(
                f"{type(self).__name__} requires y to be passed, but the target y is None"
            )
        if stream is None and (self.options.get("context_selector") is not None or member_contexts is not None):
            _check_support(X, y)
        schema, frame = TabSchema.fit(
            X, categorical_columns, preserve_tensor=self._preserve_tensor
        )
        if getattr(y, "shape", None) == (len(frame), 1):
            warnings.warn(
                "A column-vector y was passed when a 1d array was expected.",
                DataConversionWarning,
                stacklevel=2,
            )
        if self.task == "classification":
            targets = classification_targets(y, len(frame))
            if stream is None:
                classes, targets = np.unique(targets, return_inverse=True)
            else:
                classes = stream.classes
                targets = np.searchsorted(classes, targets)
        else:
            targets = regression_targets(y, len(frame))
            classes = None
        try:
            declared = schema.categorical if categorical_columns is not None else None
            fit_options = {}
            if member_contexts is not None:
                fit_options["member_contexts"] = tuple(member_contexts)
            if support_layer is not None:
                fit_options["support_layer"] = support_layer
            backend, internal = self._table_backend(
                schema, declared, offload=offload, stream=stream, **fit_options
            )
            prepare_targets = getattr(
                backend, "prepare_table_targets", self._prepare_targets
            )
            fit = getattr(backend, "fit_temporary", backend.fit) if temporary else backend.fit
            fit(
                self._table_features(backend, frame, internal),
                prepare_targets(targets, y),
                **({"source_head": source_head} if source_head is not None else {}),
                **({"stream": stream} if stream is not None else {}),
                **fit_options,
            )
        except ImportError as exc:
            if self.extra:
                exc.add_note(f"Install the model dependencies with python -m pip install 'tfmkit[{self.extra}]'")
            raise
        self.backend_, self.schema_, self.classes_ = backend, schema, classes
        self._internal = internal
        self.n_features_in_ = len(schema.columns)
        if schema.named and all(isinstance(c, str) for c in schema.columns):
            self.feature_names_in_ = np.asarray(schema.columns, dtype=object)
        else:
            self.__dict__.pop("feature_names_in_", None)
        return self

    def _query(self, X):
        if self.backend_ is None:
            raise NotFittedError("Call fit(X, y) before predicting")
        query = self.schema_.align(
            X, preserve_tensor=self._preserve_tensor, estimator=type(self).__name__
        )
        return self._table_features(self.backend_, query, self._internal)

    @available_if(lambda self: self.task == "classification")
    @_record_table_io
    def predict_proba(self, X):
        frame = self._query(X)
        probs = np.asarray(self.backend_.predict_proba(frame))
        if probs.shape != (len(frame), len(self.classes_)):
            raise ValueError(f"Unexpected probability matrix {probs.shape}")
        encoded_classes = getattr(self.backend_, "classes_", None)
        if encoded_classes is not None:
            indexes = pd.Index(encoded_classes).get_indexer(range(len(self.classes_)))
            if (indexes < 0).any():
                raise ValueError("Backend class order does not match the fitted labels")
            probs = probs[:, indexes]
        return probs

    def save_fitted(self, path):
        """Save this table, its cache and weights for trusted local use only."""
        from .persistence import save_fitted

        save_fitted(self, path)

    def clear(self):
        """Drop the current fit without invalidating other views of the same table."""
        self.backend_ = None
        for key in (
            "classes_",
            "schema_",
            "_table_io",
            "_internal",
            "n_features_in_",
            "feature_names_in_",
        ):
            self.__dict__.pop(key, None)
        return self

    def cache_info(self):
        if self.backend_ is None:
            raise RuntimeError("Call fit before inspecting the cache")
        context = getattr(self.backend_, "context", None)
        return context.cache_info() if isinstance(context, PreparedContext) else None

    def inference_info(self):
        """Describe available fitted settings, including the batch plan for named profiles."""
        if self.backend_ is None:
            raise RuntimeError("Call fit before inspecting inference settings")
        if callable(getattr(self.backend_, "info", None)):
            info = self.backend_.info()
            if hasattr(self, "_table_io"):
                info["table_io"] = deepcopy(self._table_io)
            return info
        # Release estimators can resolve their own ensemble size during fit.
        backend = self.backend_
        config = getattr(getattr(backend, "head", None), "config", None)
        options = getattr(backend, "options", None)
        options = options if isinstance(options, Mapping) else {}
        count = options.get("n_estimators", getattr(config, "num_estimators", None))
        seed = options.get("random_state", getattr(config, "seed", None))
        context = getattr(backend, "context", None)
        return {
            "profile": None,
            "context_kind": context.kind
            if isinstance(context, PreparedContext)
            else None,
            "num_estimators": getattr(
                backend, "n_estimators_", getattr(backend, "n_estimators", count)
            ),
            "seed": getattr(backend, "seed", getattr(backend, "random_state", seed)),
        }

    def prepare_context(self, X, y, *, categorical_columns=None, member_contexts=None):
        """Fit an independent context that may borrow an eligible frozen network."""
        return self._prepare_context(X, y, categorical_columns, self.options, member_contexts=member_contexts)

    def _prepare_context(self, X, y, categorical_columns, options, *, member_contexts=None):
        fitted = type(self)(task=self.task, **options)
        fitted._fit_table(X, y, categorical_columns, temporary=True, member_contexts=member_contexts)
        return PreparedContext(
            _FittedContext(fitted), kind="fitted_estimator", rows=len(X)
        )

    @_record_table_io
    def predict_distribution(self, X, *, levels=None, grid_size=99):
        """Return a categorical law or a regression distribution in original units.

        A pooled bucket head can supply the complete distribution. Otherwise
        construct a quantile interpolant after target and output transforms.
        The extra levels share the same prediction request as the requested ones.
        """
        if self.task == "classification":
            if levels is not None or grid_size != 99:
                raise ValueError("levels and grid_size apply only to regression")
            return ClassificationPrediction(self.predict_proba(X), self.classes_.copy())
        if not self.supports_distribution:
            raise ValueError(
                f"{type(self).__name__} has no regression distribution for this task"
            )
        if type(grid_size) is not int or grid_size < 2:
            raise ValueError("grid_size must be an integer of at least 2")
        levels = DEFAULT_QUANTILES if levels is None else quantile_levels(levels)
        return self._regression_distribution(self._query(X), levels, grid_size)

    def _regression_distribution(self, frame, levels, grid_size):
        head = getattr(self.backend_, "head", None)
        grid_size = min(grid_size, getattr(head, "distribution_grid_limit", grid_size))
        grid = np.arange(1, grid_size + 1) / (grid_size + 1)
        full = tuple(sorted(set(levels).union(grid.tolist())))
        result = self.backend_.predict_distribution(frame, full)
        return replace(
            result,
            levels=levels,
            quantiles=result.quantile(levels),
            distribution=result.as_distribution(),
        )

    def predict_task(
        self, task: TabTask, *, levels=None, grid_size: int = 99, member_contexts=None
    ) -> ClassificationPrediction | RegressionPrediction:
        """Predict one independent task without replacing the estimator's fitted table.

        Both results expose .point. A point-only regressor has no distribution.
        Query labels are reserved for evaluation and never enter prediction.
        """
        if not isinstance(task, TabTask):
            raise TypeError("predict_task expects a TabTask")
        point_only = self.task == "regression" and not self.supports_distribution
        if point_only and (levels is not None or grid_size != 99):
            raise ValueError("This regressor has no predictive distribution")
        with self.prepare_context(
            task.x_context, task.y_context, categorical_columns=task.categorical_columns,
            member_contexts=member_contexts,
        ) as context:
            if point_only:
                values = context.predict_point(task.x_query)
                return RegressionPrediction(values, np.empty((len(values), 0)), ())
            return context.predict(task.x_query, levels=levels, grid_size=grid_size)

    @_record_table_io
    def predict(self, X):
        if isinstance(X, TabTask):
            with self.prepare_context(
                X.x_context, X.y_context, categorical_columns=X.categorical_columns
            ) as context:
                if self.task == "classification":
                    return context.predict(X.x_query)
                return context.predict_point(X.x_query)
        if self.task == "classification":
            probabilities = self.predict_proba(X)
            return self.classes_[probabilities.argmax(axis=1)]
        frame = self._query(X)
        return np.asarray(self.backend_.predict(frame)).reshape(len(frame))


class NativeTabEstimator(TabEstimator, HubMixin):
    """All registered families use the same fitted-table recipe as benchmark refits.

    Subclasses declare the settings unique to their task head. Weight loading,
    preprocessing and batching stay in the runtime.
    """

    _preserve_tensor = True
    model_name: str | None = None
    context_keys = ()
    config_keys = ()
    _normalize_options = staticmethod(normalize_inference_options)

    def __init__(self, *, task=None, profile="default", **options):
        options = self._normalize_options(options)
        options.setdefault("random_state", 0)
        options = expand_processing(
            options, task=self.tasks[0] if task is None else task
        )
        if options.get("context_selector") is not None:
            options["context_selector"] = selector_config(options["context_selector"])
        super().__init__(task=task, profile=profile, **options)

    def _fit_seed(self):
        """Draw once per fit, before selecting rows or constructing ensemble members."""
        state = self.options["random_state"]
        if isinstance(state, int):
            return state
        return int(check_random_state(state).randint(np.iinfo(np.int32).max))

    def fit_stream(self, chunks, *, categorical_columns=None, offload=None):
        """Fit random or stratified contexts from a single pass over (X, y) chunks."""
        from .streaming import fit_stream

        return fit_stream(self, chunks, categorical_columns=categorical_columns, offload=offload)

    @property
    def class_capacity(self):
        """Declared single-head class count for the release, before label coding."""
        if self.task != "classification":
            return None
        from .auto import native_family

        family = native_family(self.options.get("model_name") or self.model_name)
        return getattr(family.classification, "class_capacity", None) if family else None

    @property
    def context_indices_(self):
        """Positional rows in context order, one array per fit in a context ensemble."""
        if self.backend_ is None:
            raise NotFittedError("Call fit before reading context indices")
        return self.backend_.context_indices()

    @property
    def member_context_indices_(self) -> tuple[np.ndarray, ...]:
        """Original fit positions, in each member's support order."""
        if self.backend_ is None:
            raise NotFittedError("Call fit before reading member context indices")
        return self.backend_.fitted.member_context_indices()

    @property
    def context_estimators_(self):
        """Inspect each fitted context separately, with its own transforms and cache."""
        if self.backend_ is None:
            raise NotFittedError("Call fit before accessing context estimators")
        result = []
        for table in self.backend_.tables:
            view = copy(self)
            view._options = {**self.options, "num_contexts": 1}
            if len(self.backend_.tables) > 1:
                view._options["context_selector"] = deepcopy(table.params["context_selector"])
            view.backend_ = table.with_output_transform(table.params.get("output_transform"))
            if self.classes_ is not None:
                view.classes_ = self.classes_.copy()
            result.append(view)
        return tuple(result)

    def _query(self, X):
        if isinstance(X, PreparedQuery) and self.backend_ is not None:
            if X._binding is not self.backend_.fitted.query_binding:
                raise ValueError("Prepared query belongs to a different fit")
            return X
        return super()._query(X)

    def _tensor_query(self, X):
        if isinstance(X, PreparedQuery):
            if X.stage == "table" and not isinstance(X.values, TabTensor):
                raise TypeError("Prepare a tensor or member inputs for predict_tensor")
            return self._query(X)
        frame = self.schema_.tensor_query(X)
        return self.backend_.prepare_table_features(frame, self._internal, tensor_query=True)

    @_record_table_io
    def prepare_query(self, X, *, stage="table") -> PreparedQuery:
        """Apply fitted table transforms or materialize the ordered inputs of each member."""
        if self.backend_ is None:
            raise NotFittedError("Call fit before preparing queries")
        if isinstance(X, PreparedQuery):
            raise TypeError("Pass the original query table to prepare_query")
        # Preserve autograd. Dense floating queries can also address a named
        # table in fitted column order, as in predict_tensor.
        differentiable = isinstance(X, (torch.Tensor, TabTensor)) and X.requires_grad
        positional = self.schema_.named and isinstance(X, torch.Tensor) and X.is_floating_point()
        frame = self._tensor_query(X) if differentiable or positional else self._query(X)
        return self.backend_.fitted.prepare_inputs(frame, self.backend_.params, stage)

    def predict_prepared(self, query: PreparedQuery, *, output="prediction"):
        """Replay edited inputs through the fitted network and its usual output transforms."""
        if not isinstance(query, PreparedQuery):
            raise TypeError("Expected the result of prepare_query")
        if output == "prediction":
            return self.predict(query)
        if output == "proba" and self.task == "classification":
            return self.predict_proba(query)
        if output == "tensor":
            return self.predict_tensor(query)
        raise ValueError("Choose 'prediction', 'tensor' or 'proba' for classification")

    def predict_with_context(self, task, *, selector, return_indices=False):
        """Select support per query. Equal ordered supports reuse a temporary fit.

        Pass a TabTask, or just the query table with a FittedQueryContext.
        Return ClassificationPrediction or a regression point vector. Set
        return_indices to also get each query's positional support IDs.
        """
        from .selection import predict_with_context

        return predict_with_context(self, task, selector, return_indices=return_indices)

    def save_pretrained(self, directory):
        """Save a portable task head and inference options without the fitted table."""
        from .persistence import save_estimator

        save_estimator(self, directory)

    def compile(self, **options) -> Self:
        """Opt into lazy, request-scoped torch.compile on this estimator's query path."""
        config = CompileConfig(**options)
        self.options["compile_config"] = config
        if self.backend_ is not None:
            for table in self.backend_.tables:
                table.params["compile_config"] = config
                table.recipe["compile_config"] = asdict(config)
                table.fitted.last_compilation = None
            self.backend_.recipe["compile_config"] = asdict(config)
        return self

    def disable_compile(self) -> Self:
        """Return this estimator to eager queries, reusing the same fitted context."""
        self.options.pop("compile_config", None)
        if self.backend_ is not None:
            for table in self.backend_.tables:
                table.params.pop("compile_config", None)
                table.recipe.pop("compile_config", None)
                table.fitted.last_compilation = None
            self.backend_.recipe.pop("compile_config", None)
        return self

    def warmup(self, X) -> Self:
        """Run an example request without the recompile guard. Use representative non-test rows."""
        with warmup_mode():
            self.predict(X)
        return self

    @_record_table_io
    def predict_tensor(self, X, *, return_logits=False, return_members=False, return_embeddings=False):
        """Return differentiable fitted scores with optional same-pass observations.

        Logits are aligned arithmetic means before temperature scaling. Member
        scores retain their reduction coordinates. Embeddings average members.
        """
        if self.backend_ is None:
            raise NotFittedError("Call fit before predicting")
        if return_logits and self.task != "classification":
            raise ValueError("Raw class logits require a classifier")
        frame = self._tensor_query(X)
        result = self.backend_.predict_tensor(
            frame, logits=return_logits, members=return_members, embeddings=return_embeddings
        )
        if self.task != "classification":
            return result
        fields = {}
        for key in ("scores", "member_scores", "mean_logits", "member_logits"):
            value = getattr(result, key)
            if value is not None:
                probability = key == "scores" or (
                    key == "member_scores" and result.member_kind == "probabilities"
                )
                fields[key] = align_fitted_classes(
                    value, result.classes, len(self.classes_), fill=0.0 if probability else -np.inf
                )
        return replace(result, **fields, classes=self.classes_.copy())

    @available_if(lambda self: self.task == "classification")
    def predict_logits_tensor(self, X):
        """Return aligned pre-temperature logits, averaged over members."""
        return self.predict_tensor(X, return_logits=True).logits

    @available_if(lambda self: self.task == "classification")
    @_record_table_io
    def predict_raw_logits(self, X) -> np.ndarray:
        """Aligned pre-temperature class scores [members, queries, classes]."""
        frame = self._query(X)
        if not len(frame):
            raise ValueError("predict_raw_logits requires at least one query row")
        return self.backend_.predict_raw_logits(frame, self.classes_)

    @available_if(lambda self: self.task == "classification")
    def predict_logits(self, X) -> np.ndarray:
        """Mean pre-temperature logits, matching predict_logits_tensor."""
        return self.predict_raw_logits(X).mean(axis=0)

    @available_if(lambda self: self.task == "classification")
    def logits_to_probabilities(
        self, logits, *, temperature: float | None = None, average_logits: bool | None = None,
        member_reducer: str | None = None,
    ) -> np.ndarray:
        """Re-pool aligned logits without running the network.

        Accept [members, queries, classes] or a single [queries, classes] array.
        Defaults use the recipe's pooling and temperature. Task-specific
        auxiliary classifiers cannot be reconstructed from primary logits.
        """
        if self.backend_ is None:
            raise NotFittedError("Fit the classifier before decoding logits")
        config = self.backend_.head.config
        return repool_logits(
            logits, self.classes_, self.recipe.processing,
            temperature=temperature, average_logits=average_logits, member_reducer=member_reducer,
            group_size=getattr(config, "ensemble_group_size", None),
        )

    @_record_table_io
    def get_attention_readout(self, X, *, layer=None, average_over_estimators=True):
        """Return query-to-support weights and positional row IDs in the fit table.

        Select "decoder", "last_icl" or a zero-based ICL block index. Negative
        indices count from the end. Learned prefixes are excluded before softmax.
        """
        if not isinstance(average_over_estimators, bool):
            raise TypeError("average_over_estimators must be Boolean")
        if not len(X):
            raise ValueError("Provide at least one query")
        frame = self._query(X)
        return self.backend_.attention_readout(
            frame, layer=layer, average=average_over_estimators
        )

    def get_embeddings(
        self, X=None, *, layer: int | None = None, return_members: bool = False,
        data_source: Literal["test", "train"] = "test",
    ) -> np.ndarray:
        """Row representations [rows, width] or [members, rows, width].

        By default take the representation used by the prediction head.
        An integer selects an ICL block, with negative indices from the end.
        Use data_source="train" without X for the support layer recorded at fit.
        """
        if data_source == "train":
            if X is not None:
                raise ValueError("Omit X when reading the fitted training rows")
            if self.backend_ is None:
                raise NotFittedError("Fit with support_layer before reading training embeddings")
            return self.backend_.fitted.training_embeddings(layer, return_members)
        if data_source != "test" or X is None:
            raise ValueError("Pass X for data_source='test' or omit X for 'train'")
        return self._query_embeddings(X, layer=layer, return_members=return_members)

    @_record_table_io
    def _query_embeddings(self, X, *, layer, return_members):
        frame = self._query(X)
        if not len(frame):
            raise ValueError("get_embeddings requires at least one query row")
        return self.backend_.get_embeddings(frame, layer=layer, return_members=return_members)

    @_record_table_io
    def predict_members(self, X) -> MemberOutput:
        """Return aligned member scores and final probabilities or means from one request."""
        frame = self._query(X)
        if not len(frame):
            raise ValueError("predict_members requires at least one query row")
        return self.backend_.predict_members(frame, self.classes_)

    @property
    def recipe(self):
        """Inspect effective defaults and edit them with recipe.replace(...).build()."""
        from .inference.recipe import InferenceRecipe

        return InferenceRecipe.from_estimator(self)

    def check_capabilities(self, *requires, strict=False):
        """Explain recipe constraints on named capabilities without loading weights."""
        return self.recipe.check_capabilities(*requires, strict=strict)

    def check_attention(self, *, context_rows=None, head_dim=None, strict=False):
        """Check known attention constraints before fit. Rows refer to actual key positions."""
        from .inference.loading import resolve_device
        from .nn.attention import check_attention

        execution = self.recipe.execution
        config = execution.get("fitted", execution)
        device = config.get("device") or resolve_device(self.options.get("device") or "auto")
        return check_attention(
            config.get("attention_backend") or "native", device, context_rows=context_rows,
            head_dim=head_dim, fp8_min_context=config.get("fp8_min_context"), strict=strict,
        )

    @property
    def processing_recipe(self):
        """Editable copy of the processing overrides. Omitted choices follow the checkpoint."""
        return ProcessingRecipe.from_options(self.options)

    def with_processing(self, recipe: ProcessingRecipe) -> Self:
        """Create an unfitted estimator with the same weights and execution settings."""
        keys = {
            "member_options",
            "preprocessing",
            "feature_transform",
            "target_transform",
            "postprocessing",
            "output_transform",
        }
        options = {k: v for k, v in self.options.items() if k not in keys}
        return type(self)(task=self.task, processing=recipe, **options)

    def with_output_transform(self, name: str | tuple[str, ...] | None) -> Self:
        """Return a view with a different final output transform, or None to disable it.

        A fitted view shares the network and prepared context. Each view keeps
        its own execution settings. Calling fit again replaces only that view's
        fitted state. Predictions still run the network on the supplied query.
        """
        validate_output_transform(name)
        view = copy(self)
        view._options = deepcopy(self.options)
        view.options["output_transform"] = name
        if self.backend_ is not None:
            view.backend_ = self.backend_.with_output_transform(name)
            if self.classes_ is not None:
                view.classes_ = self.classes_.copy()
        return view

    def _table_backend(
        self, schema, declared_categories, *, offload=None, stream=None, member_contexts=None, support_layer=None,
    ):
        from .inference.table import table_inference

        options = self._inference_options(fit_seed=self._fit_seed() if stream is None else stream.seed)
        if member_contexts is not None and options.get("num_estimators") is None:
            options["num_estimators"] = len(member_contexts)
        if offload is not None:
            options["offload"] = offload
        indices = options.pop("categorical_indices", None)
        if indices is not None:
            if declared_categories is not None:
                raise ValueError(
                    "Pass only one of categorical_indices and categorical_columns"
                )
            declared_categories = _categorical_names(schema.columns, indices)
        return table_inference(
            self.task, declared_categories=declared_categories, **options
        ), schema

    def _inference_options(self, *, fit_seed=None):
        options = self.options.copy()
        if fit_seed is not None:
            options["random_state"] = fit_seed
        options.setdefault("model_name", self.model_name)
        if "max_query_rows" in options and "max_query_rows" not in self.context_keys:
            from .auto import native_family

            if not hasattr(native_family(options["model_name"]).config, "max_query_rows"):
                raise ValueError(f"{options['model_name']} does not support max_query_rows")
        config = {
            key: options.pop(key)
            for key in ("attention_chunk_size", "max_query_rows", *self.config_keys)
            if key in options and key not in self.context_keys
        }
        context = options.get("context_options", {})
        for key in ("recipe", *self.context_keys):
            if key in options:
                if key in context:
                    raise ValueError(
                        f"Pass {key} only once, directly or in context_options"
                    )
                context = {**context, key: options.pop(key)}
                options["context_options"] = context
        return dict(config_overrides=config, **options)


class _Classifier(NativeTabEstimator):
    tasks = ("classification",)


class _Regressor(NativeTabEstimator):
    tasks = ("regression",)


class _DistributionRegressor(_Regressor):
    supports_distribution = True


class _DistributionModel(NativeTabEstimator):
    supports_distribution = True


def estimator_for_heads(classification, regression):
    """Use importable classes so a registered family also works with clone and pickle."""
    if classification is None and regression is None:
        raise ValueError("A table estimator needs at least one task head")
    if regression is None:
        return _Classifier
    distribution = getattr(regression, "supports_distribution", False)
    if classification is None:
        return _DistributionRegressor if distribution else _Regressor
    return _DistributionModel if distribution else NativeTabEstimator


def _categorical_names(columns, indices):
    indices = tuple(indices)
    if any(
        not isinstance(i, (int, np.integer)) or i < 0 or i >= len(columns)
        for i in indices
    ):
        raise ValueError("Invalid categorical column index")
    return tuple(columns[i] for i in indices)


class _FittedContext:
    cache_bytes = None  # A table backend may own opaque fitted state.

    def __init__(self, model):
        self.model = model

    def predict_point(self, x_query):
        return self.model.predict(x_query)

    def predict_tensor(self, x_query, **options):
        return self.model.predict_tensor(x_query, **options)

    def predict_members(self, x_query):
        if not hasattr(self.model, "predict_members"):
            raise NotImplementedError("This context does not expose individual members")
        return self.model.predict_members(x_query)

    def get_attention_readout(self, x_query, **options):
        return self.model.get_attention_readout(x_query, **options)

    def get_embeddings(self, x_query, **options):
        if not hasattr(self.model, "get_embeddings"):
            raise NotImplementedError("Use a fitted estimator to extract table embeddings")
        return self.model.get_embeddings(x_query, **options)

    def predict(self, x_query, **options):
        if self.model.task == "classification" or self.model.supports_distribution:
            return self.model.predict_distribution(x_query, **options)
        return self.model.predict(x_query, **options)


def _features(frame, schema):
    if isinstance(frame, TabTensor):
        return frame.rename_columns(schema.columns).with_categorical_columns(schema.categorical)
    frame = frame.set_axis(schema.columns, axis=1)
    for col in schema.categorical:
        frame[col] = frame[col].astype("category")
    return frame

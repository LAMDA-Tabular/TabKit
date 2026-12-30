"""Versioned, JSON-serializable family configurations."""

import json
import os
from dataclasses import asdict, dataclass, field, replace
from numbers import Integral
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import ClassVar

from .compilation import CompileConfig
from .preprocessing.context import MEMBER_SAMPLING
from .processing_config import (
    PostprocessingConfig,
    PreprocessingConfig,
    expand_processing,
    processing_options,
)


def validate_context_options(options):
    """Family options cannot override the ensemble planned by the runtime."""
    if not isinstance(options, dict):
        raise ValueError("context_options must be a dictionary")
    reserved = {"num_estimators", "n_estimators", "random_state", "seed"} & options.keys()
    if reserved:
        raise ValueError(f"Pass {sorted(reserved)} at the top level, outside context_options")


def normalize_inference_options(options):
    """Store one spelling per option across estimators, recipes and profiles."""
    options = dict(options)
    for key, target in (("n_estimators", "num_estimators"), ("seed", "random_state")):
        if key in options:
            if target in options:
                raise ValueError(f"Pass only one of {key} and {target}")
            options[target] = options.pop(key)
    count = options.get("num_estimators")
    if isinstance(count, Integral) and not isinstance(count, bool):
        options["num_estimators"] = int(count)
    if "context_options" in options:
        validate_context_options(options["context_options"])
    if "random_state" in options:
        import numpy as np

        state = options["random_state"]
        if isinstance(state, Integral) and not isinstance(state, bool):
            if not 0 <= state < 2**32:
                raise ValueError("random_state must be between 0 and 2**32 - 1")
            options["random_state"] = int(state)
        elif state is not None and not isinstance(state, np.random.RandomState):
            raise ValueError("random_state must be an integer, a NumPy RandomState or None")
    return options


def _save_config(directory, model_type, config):
    """Write a complete config in place for both estimators and native heads."""
    payload = {"model_type": model_type, **asdict(config)}
    content = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    path = Path(directory)
    path.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path, delete=False) as file:
        file.write(content)
    os.replace(file.name, path / "config.json")


@dataclass(frozen=True, kw_only=True)
class TabConfig:
    architecture_fields: ClassVar[tuple[str, ...] | None] = None
    model_type: ClassVar[str]
    format_version: int = 1
    task: str = "classification"
    num_estimators: int = 1
    seed: int = 0
    fp8_attention_groups: ClassVar[tuple[str, ...]] = ()
    kv_cache_formats: ClassVar[tuple[str, ...]] = ()
    kv_cache_requires: ClassVar[dict[str, str]] = {}
    cache_traversals: ClassVar[tuple[str, ...]] = ()
    attention_groups: ClassVar[dict[str, tuple[str, ...]]] = {}
    # Names accepted by ProcessingRecipe.members and their native destinations.
    member_fields: ClassVar[dict[str, str]] = {}
    member_choices: ClassVar[dict[str, dict]] = {}
    attention_backend: str | dict[str, str] = "native"
    attention_chunk_size: int = 256

    @classmethod
    def members_with_preprocessing(cls):
        """Member choices that remain meaningful with explicit numerical views."""
        shared = ("feature_shuffle", "class_shuffle", "context_sampling")
        return tuple(k for k in cls.member_fields if k in shared)

    def _member_defaults(self, key):
        return getattr(self, key)

    def with_member_settings(self, settings):
        """Overlay resolved member controls without dropping checkpoint defaults."""
        if not settings:
            return self
        return replace(
            self,
            **{
                key: {**(self._member_defaults(key) or {}), **value}
                if isinstance(value, dict)
                else value
                for key, value in settings.items()
            },
        )

    @classmethod
    def validate_cache_traversal(cls, value):
        if not cls.cache_traversals:
            raise ValueError(f"{cls.__name__} does not support cache_traversal")
        if value not in cls.cache_traversals:
            raise ValueError(f"cache_traversal must be one of {cls.cache_traversals}, got {value!r}")

    @classmethod
    def validate_kv_cache_format(cls, selection):
        if isinstance(selection, dict):
            unknown = selection.keys() - cls.attention_groups.keys()
            if unknown:
                raise ValueError(
                    f"Unknown KV cache layer groups {sorted(map(str, unknown))}"
                )
            names = selection.values()
        else:
            names = (selection,)
        for name in names:
            if name not in cls.kv_cache_formats:
                raise ValueError(
                    f"Unknown KV cache format {name!r}. Expected {cls.kv_cache_formats}"
                )

    @classmethod
    def check_kv_recipe(cls, selection, recipe):
        """Check requirements shared by profile resolution and checkpoint loading."""
        formats = selection.values() if isinstance(selection, dict) else (selection,)
        if not any(fmt != "native" for fmt in formats):
            return
        for key, required in cls.kv_cache_requires.items():
            if recipe.get(key) != required:
                raise ValueError(
                    f"{cls.model_type} quantized KV requires {key}={required!r}. "
                    "Select the common recipe for quantized KV."
                )

    def __post_init__(self):
        from .nn._backends import FUSION_OPTIONS, operator_backends
        from .nn.attention import FP8_QUERY_SCALING, resolve_kv_policy, validate_attention_backend

        for key, name in FUSION_OPTIONS.items():
            if hasattr(self, key) and getattr(self, key) not in operator_backends(key):
                raise ValueError(f"Unknown {name} backend: {getattr(self, key)!r}")

        if self.fp8_attention_groups and (
            type(self.fp8_min_context) is not int or self.fp8_min_context < 1
        ):
            raise ValueError("fp8_min_context must be a positive integer")
        if (
            self.fp8_attention_groups
            and self.fp8_query_scaling not in FP8_QUERY_SCALING
        ):
            raise ValueError(f"fp8_query_scaling must be one of {FP8_QUERY_SCALING}")
        validate_attention_backend(
            self.attention_backend, self.attention_groups, self.fp8_attention_groups
        )
        if isinstance(self.attention_backend, dict):
            object.__setattr__(self, "attention_backend", self.attention_backend.copy())
        if self.kv_cache_formats:
            self.validate_kv_cache_format(self.kv_cache_format)
            storage = resolve_kv_policy(self.kv_cache_format, self.attention_backend)
            self.check_kv_recipe(storage, vars(self))
            object.__setattr__(self, "kv_cache_format", storage)
        if type(self.attention_chunk_size) is not int or self.attention_chunk_size < 1:
            raise ValueError("attention_chunk_size must be a positive integer")
        if self.task not in ("classification", "regression"):
            raise ValueError("Expected classification or regression")
        if self.format_version != 1:
            raise ValueError(f"Unsupported checkpoint format {self.format_version}")
        if self.num_estimators < 1:
            raise ValueError("num_estimators must be positive")

    def to_architecture_config(self):
        """Extract only the network definition for a fresh model."""
        from .architecture import TabArchitectureConfig

        return TabArchitectureConfig.from_config(self)

    def save_pretrained(self, directory):
        _save_config(directory, self.model_type, self)


@dataclass(frozen=True, kw_only=True)
class TabProcessingConfig(TabConfig):
    """Families implementing configurable table processing opt into this contract."""

    estimator_processing_options = staticmethod(processing_options)
    # Families with a non-standard reduction can specialize these defaults.
    # A dictionary changes only its specified fields. A dataclass is a full policy.
    postprocessing_defaults: ClassVar[dict] = {}
    # Some release estimators return already-pooled scores. They cannot expose
    # individual members unless the caller explicitly selects input views.
    fixed_native_outputs: ClassVar[dict[str, dict]] = {}
    # For these tasks, member predictions are available only with explicit input views.
    reducer_requires_views: ClassVar[tuple[str, ...]] = ()

    @classmethod
    def check_member_reducer(cls, task, policy, preprocessing):
        if policy is not None and policy.member_reducer is not None:
            if task in cls.reducer_requires_views and preprocessing is None:
                raise ValueError(
                    f"{cls.model_type} {task} requires explicit preprocessing for a member_reducer. "
                    "Use output_transform to modify the pooled prediction."
                )

    def output_defaults(self):
        return self.postprocessing_defaults

    @property
    def output_policy(self):
        """Resolve the native pooling defaults even without an explicit override."""
        return self.postprocessing or PostprocessingConfig(**self.output_defaults())

    preprocessing: PreprocessingConfig | None = None
    postprocessing: PostprocessingConfig | None = None

    def __post_init__(self):
        super().__post_init__()
        options = vars(self)
        if isinstance(self.postprocessing, dict):
            defaults = dict(self.output_defaults())
            if self.postprocessing.get("member_reducer") is not None:
                defaults.pop("trim_fraction", None)
            options = {**options, "postprocessing": {**defaults, **self.postprocessing}}
        for key, value in processing_options(options).items():
            object.__setattr__(self, key, value)
        self.check_member_reducer(self.task, self.postprocessing, self.preprocessing)
        if self.preprocessing is None and self.postprocessing is not None:
            for field, fixed in self.fixed_native_outputs.get(self.task, {}).items():
                if getattr(self.postprocessing, field) != fixed:
                    raise ValueError(
                        f"{self.model_type} native {self.task} fixes {field}={fixed!r}. "
                        "Set preprocessing explicitly to use configurable member pooling."
                    )


@dataclass(frozen=True, kw_only=True)
class QueryRowLimitMixin:
    """Cap rows per native model call independently of attention tiling."""

    max_query_rows: int = 256

    def __post_init__(self):
        super().__post_init__()
        if type(self.max_query_rows) is not int or self.max_query_rows < 1:
            raise ValueError("max_query_rows must be a positive integer")


@dataclass(frozen=True, kw_only=True)
class NumericalICLConfig(QueryRowLimitMixin, TabProcessingConfig):
    """Configuration for a numerical network using the shared table recipe."""

    member_fields = {"transforms": "preprocessing.transforms"}
    max_classes: int = 10
    member_batch_size: int = 1
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)

    def __post_init__(self):
        super().__post_init__()
        if self.max_classes < 2 or self.member_batch_size < 1:
            raise ValueError("Expected max_classes >= 2 and a positive member_batch_size")

    def processing_defaults(self, context):
        return {
            "input_recipe": "common",
            "features": {"input_encoding": "ordinal", "feature_shuffle": "random"},
            "member_target": "none" if self.task == "classification" else "standardize",
        }


def resolve_view_recipe(recipe, native_edits, *, default="common"):
    """A native schedule must reach the release encoder on both support and cache paths."""
    if native_edits:
        if recipe not in (None, "official"):
            raise ValueError("Native view settings require the official input recipe")
        return "official"
    return default if recipe is None else recipe


@dataclass(frozen=True, kw_only=True)
class NativeViewConfig(TabProcessingConfig):
    """Replace only the numeric rule assigned to each native ensemble member."""

    member_fields = {"transforms": "config.member_transforms"}
    transform_names: ClassVar[tuple[str, ...]] = ()
    member_transforms: tuple[str, ...] | None = None

    def __post_init__(self):
        super().__post_init__()
        if self.member_transforms is None:
            return
        if self.preprocessing is not None:
            raise ValueError("Native member transforms cannot be combined with preprocessing")
        names = self.member_transforms
        if not isinstance(names, (list, tuple)) or not names or any(
            name not in self.transform_names for name in names
        ):
            raise ValueError(f"{self.model_type} expects transforms from {self.transform_names}")
        object.__setattr__(self, "member_transforms", tuple(names))

    @property
    def member_view_indices(self):
        """Translate an explicit cycle to indices in a family's native feature bank."""
        return tuple(self.transform_names.index(name) for name in self.member_transforms or ())


@dataclass(frozen=True, kw_only=True)
class ReleasedNetworkConfig(TabProcessingConfig):
    """A release supplies its network dimensions as a nested checkpoint dictionary."""

    network: dict = field(default_factory=dict)
    seed: int = 42


class ShiftedMemberConfig(TabProcessingConfig):
    """Native feature permutations paired with optional cyclic label shifts."""

    member_fields = {
        "outlier_threshold": "context.outlier_threshold",
        "transforms": "context.norm_methods",
        "feature_shuffle": "context.feat_shuffle_method",
        "class_shuffle": "context.class_shift",
    }
    member_choices = {"class_shuffle": {"shift": True, "none": False}}
    default_transforms = ("none", "power")

    def processing_defaults(self, context):
        features = asdict(self.preprocessing) if self.preprocessing is not None else {}
        features.update(
            transforms=context.get("norm_methods")
            or features.get("transforms", self.default_transforms),
            feature_shuffle=context.get("feat_shuffle_method", "latin"),
            outlier_threshold=context.get(
                "outlier_threshold", features.get("outlier_threshold", 4.0)
            ),
        )
        return {
            "features": features,
            "transform_option": "preprocessing.transforms"
            if self.preprocessing
            else "norm_methods",
            "member_target": (
                {"class_shift": context.get("class_shift", True)}
                if self.task == "classification"
                else "standard"
            ),
        }


@dataclass(frozen=True, kw_only=True)
class MemberSamplingMixin:
    """Choose support rows independently of the feature and output recipes."""

    sampling_strategies: ClassVar[tuple[str, ...]] = MEMBER_SAMPLING
    context_sampling: str = "independent"

    def __post_init__(self):
        super().__post_init__()
        if self.context_sampling not in self.sampling_strategies:
            raise ValueError(f"Expected context_sampling from {self.sampling_strategies}")


@dataclass(frozen=True, kw_only=True)
class CacheTraversalMixin:
    """Allow a fitted ensemble to schedule fixed groups across query batches."""

    cache_traversals = ("query_first", "member_first")
    cache_traversal: str = "member_first"

    def __post_init__(self):
        super().__post_init__()
        self.validate_cache_traversal(self.cache_traversal)


@dataclass(frozen=True, kw_only=True)
class MemberwiseConfig(CacheTraversalMixin, TabProcessingConfig):
    """Cached ensembles whose query rows can be evaluated independently."""

    cache_traversal: str = "query_first"
    query_batch_size: int | None = None

    def __post_init__(self):
        super().__post_init__()
        if self.query_batch_size is not None and (
            type(self.query_batch_size) is not int or self.query_batch_size < 1
        ):
            raise ValueError("query_batch_size must be a positive integer")


@dataclass(frozen=True, kw_only=True)
class TabEstimatorConfig:
    """Constructor settings for a fitted-table model; weights live in its backend."""

    model_type: ClassVar[str] = "table_estimator"
    name: str
    task: str
    options: dict = field(default_factory=dict)

    def __post_init__(self):
        from .auto import native_family
        from .catalog import canonical_name, model_class
        from .estimator import NativeTabEstimator
        from .weights import HubWeights

        object.__setattr__(self, "name", canonical_name(self.name))
        estimator = model_class(self.name)
        if self.task not in estimator.tasks:
            raise ValueError(f"{self.name} does not support {self.task}")
        options = self.options.copy()
        if issubclass(estimator, NativeTabEstimator):
            options = estimator._normalize_options(options)
            if isinstance(options.get("weights"), dict):
                options["weights"] = HubWeights(**options["weights"])
        options = expand_processing(options, task=self.task)
        if options.get("context_selector") is not None:
            from .selection import selector_config

            selection = selector_config(options["context_selector"])
            if callable(selection):
                raise TypeError("Only built-in context selectors can be saved in a JSON recipe")
            options["context_selector"] = selection
        for key, value in options.items():
            if isinstance(value, Path) or (key == "device" and value is not None):
                options[key] = str(value)
        if options.get("compile_config") is not None:
            options["compile_config"] = CompileConfig.from_options(options["compile_config"])
        family = native_family(self.name)
        if family is not None and issubclass(family.config, TabProcessingConfig):
            normalized = family.config.estimator_processing_options(options)
            family.config.check_member_reducer(
                self.task,
                normalized.get("postprocessing"),
                normalized.get("preprocessing"),
            )
            # A partial override must stay sparse until the profile and checkpoint
            # are known. Full policies round-trip as their typed config objects.
            for key, policy in normalized.items():
                supplied = options[key]
                if (
                    isinstance(supplied, dict)
                    and supplied.keys() != vars(policy).keys()
                ):
                    options[key] = {k: getattr(policy, k) for k in supplied}
                else:
                    options[key] = policy
        object.__setattr__(self, "options", options)

    def save_pretrained(self, directory):
        _save_config(directory, self.model_type, self)

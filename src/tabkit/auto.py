"""Auto factories and local checkpoints. Family modules import their backends lazily."""

import json
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import cached_property, lru_cache
from importlib import import_module
from pathlib import Path
from typing import Any, Literal, overload

import numpy as np
import torch
from safetensors import safe_open

import tabkit as tk

from .architecture import TabArchitectureConfig
from .batching import BatchSize
from .catalog import canonical_name, model_class, register_catalog_aliases
from .configuration import TabConfig, TabEstimatorConfig
from .hub import resolve_pretrained
from .inference import InferencePreset, resolve_device
from .models import registry
from .models.registry import BY_MODEL_TYPE, BY_NAME, AttentionSite
from .nn.attention import validate_attention_backend
from .persistence import MANIFEST_NAME, verify_bundle
from .processing_config import PostprocessingConfig, PreprocessingConfig, ProcessingRecipe
from .processing_io import INFERENCE_FILE, load_policies
from .weights import Checkpoint, HubWeights

_Task = Literal["classification", "regression"]


@dataclass(frozen=True)
class Family:
    """A selected variant. Resolve network types only when the caller needs them."""

    config: type[TabConfig]
    _backbone: type | str | None
    _classification: type | str | None
    _regression: type | str | None
    catalog_name: str | None
    attention_site: AttentionSite | None
    context_kind: str | None
    aliases: tuple[str, ...]
    managed_cache: bool
    config_defaults: dict
    inference: InferencePreset | None = None

    def _resolve(self, target):
        if isinstance(target, str):
            package = import_module(f".models.{self.config.model_type}", __package__)
            return getattr(package, target)
        return target

    @cached_property
    def backbone(self):
        if self._backbone is None:
            # The catalog uses the first head for shared architecture metadata.
            return getattr(self, self.tasks[0])
        cls = self._resolve(self._backbone)
        if isinstance(self._backbone, str) and cls.config_class is not self.config:
            raise ValueError(
                f"{cls.__name__}.config_class must be {self.config.__name__}"
            )
        return cls

    def role_for(self, role, task):
        """A family made of task heads has no separate backbone to instantiate."""
        if role != "backbone" or self._backbone is not None:
            return role
        if task is None:
            return self.tasks[0]
        if task not in self.tasks:
            raise ValueError(f"{self.config.model_type} has no {task} head")
        return task

    @cached_property
    def classification(self):
        return self._resolve(self._classification)

    @cached_property
    def regression(self):
        return self._resolve(self._regression)

    @cached_property
    def tasks(self):
        """Inspect declared roles without importing network implementations."""
        return tuple(
            task for task in ("classification", "regression")
            if getattr(self, "_" + task) is not None
        )

    def check_estimator(self, estimator):
        if not self.tasks or set(estimator.tasks) != set(self.tasks):
            raise ValueError(
                f"{estimator.__name__}.tasks must match the registered task heads {self.tasks}"
            )

    def check_attention_backend(self, backend):
        if backend == "native":
            return
        if self.attention_site is None:
            raise ValueError(
                f"{self.config.model_type} has no replaceable attention site"
            )
        validate_attention_backend(
            backend, self.config.attention_groups, self.config.fp8_attention_groups
        )

    def bind_config(self, name, options):
        if name == self.config.model_type:
            return options
        for key, value in self.config_defaults.items():
            if key in options and options[key] != value:
                raise ValueError(f"{name!r} requires {key}={value!r}")
        return {**self.config_defaults, **options}


_families: dict[str, Family] = {}


@lru_cache(maxsize=None)
def _builtin_family(name):
    spec, variant = BY_NAME[name]
    package = import_module(f".models.{spec.module}", __package__)
    config = getattr(package, spec.config)
    if config.model_type != spec.module:
        raise ValueError(f"{spec.config}.model_type must match {spec.module!r}")
    if variant.defaults:
        config(**variant.defaults)
    module = spec.inference_module or spec.module
    inference = import_module(f".models.{module}.inference", __package__)
    options = (
        variant.defaults if variant.preset_kwargs is None else variant.preset_kwargs
    )
    family = Family(
        config=config,
        _backbone=spec.backbone,
        _classification=spec.classification,
        _regression=spec.regression,
        catalog_name=name,
        attention_site=spec.attention_site,
        context_kind=spec.context_kind,
        aliases=spec.aliases_for(variant),
        managed_cache=spec.managed_cache,
        config_defaults=dict(variant.defaults),
        inference=inference.preset(**options),
    )
    family.check_estimator(model_class(name))
    return family


def _architecture(model_type):
    if model_type in BY_MODEL_TYPE:
        return _builtin_family(BY_MODEL_TYPE[model_type].variants[0].name)
    return _families.get(model_type)


def _saved_architecture(model_type):
    """Serialized network IDs must match a registered architecture exactly."""
    family = _architecture(model_type) if isinstance(model_type, str) else None
    if family is None:
        raise ValueError(f"Unknown architecture {model_type!r}")
    return family


def _publish_external(family):
    """Link a new architecture or variant to its catalog entry and aliases."""
    name = family.catalog_name
    if name is not None:
        if name in BY_NAME or name in registry.EXTRA_NATIVE:
            raise ValueError(f"Catalog name already associated with a family: {name}")
        family.check_estimator(model_class(name))
        register_catalog_aliases(name, family.aliases)
    elif len(family.aliases) > 1:
        raise ValueError("Catalog aliases require an associated catalog_name")
    registry.EXTRA_NATIVE[name or family.config.model_type] = family


def _resolve_heads(config, backbone, classification, regression, inference):
    """Infer the shared contract from the backbone or the first task head."""
    primary = backbone or classification or regression
    if primary is None:
        raise ValueError("Provide a backbone, classification head or regression head")
    config = config or getattr(primary, "config_class", None)
    if config is None:
        raise ValueError("Specify config or declare config_class on the network")
    if classification is None and regression is None:
        task = getattr(primary, "task", None)
        if task == "classification":
            classification = primary
        elif task == "regression":
            regression = primary
    for role, head in (("classification", classification), ("regression", regression)):
        if head is not None and getattr(head, "task", role) != role:
            raise ValueError(f"Registered task heads must match their role, expected {role}")
    for network in (backbone, classification, regression):
        declared = getattr(network, "config_class", None)
        if declared is not None and declared is not config:
            raise ValueError(f"{network.__name__}.config_class must be {config.__name__}")
    if backbone is None and classification and regression and classification is not regression:
        shared = ("context_kind", "managed_cache", "supports_dense_tables", "uses_categorical_mask")
        if inference is None:
            shared += ("inference_preset",)
        for attr in shared:
            if getattr(classification, attr, None) != getattr(regression, attr, None):
                raise ValueError(f"Task heads must share {attr} or use a separate backbone")
    return primary, config, classification, regression


def _parent_family(base, config, classification, regression):
    parent = native_family(base)
    if parent is None or not parent.catalog_name or parent.inference is None:
        raise ValueError(f"Base {base!r} needs a registered table estimator")
    if not issubclass(config, parent.config) or config.model_type == parent.config.model_type:
        raise TypeError(f"Subclass {parent.config.__name__} with a distinct model_type")
    if classification is None and regression is None:
        raise ValueError("Specify at least one derived task head")
    for task, head in (("classification", classification), ("regression", regression)):
        if head is not None and (task not in parent.tasks or not issubclass(head, getattr(parent, task))):
            raise TypeError(f"Expected a {task} head derived from {base!r}")
    return parent


def register_family(
    model_type=None,
    *,
    base: str | None = None,
    config=None,
    backbone=None,
    classification=None,
    regression=None,
    estimator=None,
    profile=None,
    catalog_name=None,
    attention_site=None,
    context_kind=None,
    aliases=(),
    managed_cache=None,
    inference=None,
    checkpoint=None,
    config_defaults=None,
):
    """Register native classes and optionally their fitted-table interface in one step.

    Pass classification and/or regression to register a table model directly.
    The heads share a config, checkpoint policy and context contract. A family
    with a separate backbone can omit catalog_name and estimator for tensor use.
    Set base to a catalog variant when subclassing its config and task heads.
    This inherits its table behavior, but never downloads the parent weights.
    """
    from .plugins import _registration

    primary, config, classification, regression = _resolve_heads(
        config, backbone, classification, regression, inference
    )
    if model_type is None:
        model_type = getattr(config, "model_type", None)
    if not isinstance(model_type, str) or not model_type or getattr(config, "model_type", None) != model_type:
        raise ValueError("Family name must match config.model_type")
    if model_type == TabEstimatorConfig.model_type:
        raise ValueError(f"{model_type!r} is reserved for table estimator configurations")
    default_preset = getattr(primary, "inference_preset", None)
    if base is not None:
        parent = _parent_family(base, config, classification, regression)
        catalog_name = catalog_name or model_type
        complete = all(head is not None for head in (classification, regression))
        if estimator is None and (complete or len(parent.tasks) == 1):
            estimator = model_class(parent.catalog_name)
        config_defaults = {**parent.config_defaults, **(config_defaults or {})}
        attention_site = attention_site or parent.attention_site
        context_kind = context_kind or parent.context_kind
        if managed_cache is None:
            managed_cache = parent.managed_cache
        # Replace the release source but keep how the model reads the ensemble
        # size from its own trained config or an explicitly supplied checkpoint.
        default_preset = replace(
            parent.inference, checkpoint=Checkpoint(), checkpoint_sidecars=(),
            weight_resolver_options=(), checkpoint_depends_on_shape=False,
        )
    if backbone is None and catalog_name is None and estimator is None:
        catalog_name = model_type
    if attention_site is not None and not isinstance(attention_site, AttentionSite):
        raise TypeError(
            "attention_site must describe the axis and row visibility with AttentionSite"
        )
    if config_defaults:
        config(**config_defaults)
    if catalog_name is not None and estimator is None:
        from .catalog import list_models
        from .estimator import estimator_for_heads

        # A caller may already have registered an explicit estimator separately.
        if catalog_name not in list_models():
            estimator = estimator_for_heads(classification, regression)
    if estimator is not None or checkpoint is not None or inference is not None:
        inference = InferencePreset.for_registration(
            default_preset,
            inference=inference,
            checkpoint=checkpoint,
        )
    if context_kind is None:
        context_kind = getattr(primary, "context_kind", None)
    if managed_cache is None:
        managed_cache = getattr(primary, "managed_cache", False)
    if profile is not None and estimator is None:
        raise ValueError("A default profile requires an estimator")
    aliases = tuple(dict.fromkeys((model_type, *aliases)))
    with _registration():
        if model_type in BY_MODEL_TYPE or model_type in _families:
            raise ValueError(f"Family {model_type!r} already registered")
        if estimator is not None:
            from .catalog import register_model
            from .estimator import NativeTabEstimator

            if not isinstance(estimator, type) or not issubclass(estimator, NativeTabEstimator):
                raise TypeError("estimator must be a NativeTabEstimator subclass")
            catalog_name = catalog_name or estimator.model_name or model_type
            register_model(catalog_name, estimator)
        family = Family(
            config=config,
            _backbone=backbone,
            _classification=classification,
            _regression=regression,
            catalog_name=canonical_name(catalog_name) if catalog_name is not None else None,
            attention_site=attention_site,
            context_kind=context_kind,
            aliases=aliases,
            managed_cache=managed_cache,
            config_defaults=dict(config_defaults or {}),
            inference=inference,
        )
        _publish_external(family)
        _families[model_type] = family
        if estimator is not None:
            from .inference.profiles import register_inference_profile

            fields = dict(profile or {})
            if base is not None:
                if "base" in fields:
                    raise ValueError("Specify base once on register_family")
                fields["base"] = base
            register_inference_profile(family.catalog_name, **fields)


def register_family_variant(
    model_type, catalog_name, *, aliases=(), inference=None, **config_defaults
):
    """Associate another catalog entry with a preset of an existing architecture."""
    base = _architecture(model_type)
    if base is None:
        raise KeyError(model_type)
    base.config(**config_defaults)
    variant = replace(
        base,
        catalog_name=canonical_name(catalog_name),
        aliases=tuple(aliases),
        config_defaults=dict(config_defaults),
        inference=inference,
    )
    _publish_external(variant)


def native_family(name):
    family = _architecture(name)
    if family is not None:
        return family
    canonical = canonical_name(name)
    return (
        _builtin_family(canonical)
        if canonical in BY_NAME
        else registry.EXTRA_NATIVE.get(canonical)
    )


def native_variants(family):
    """Return names bound to the same native architecture, in registration order."""
    spec = BY_MODEL_TYPE.get(family.config.model_type)
    builtin = tuple(v.name for v in spec.variants) if spec is not None else ()
    return builtin + tuple(
        name
        for name, entry in registry.EXTRA_NATIVE.items()
        if entry.config is family.config
    )


class AutoConfig:
    @classmethod
    def for_model(
        cls,
        model_type: str,
        *,
        task: _Task | None = None,
        interface: Literal["estimator", "native"] = "estimator",
        **fields,
    ) -> TabEstimatorConfig | TabConfig:
        """Configure a table estimator by default, or a PyTorch network with interface="native"."""
        if interface == "estimator":
            if task is None:
                task = model_class(model_type).tasks[0]
            return TabEstimatorConfig(name=model_type, task=task, options=fields)
        if interface != "native":
            raise ValueError(f"Unknown interface {interface!r}")
        family = native_family(model_type)
        if family is None:
            raise ValueError(f"No native architecture registered for {model_type!r}")
        if task is not None:
            fields["task"] = task
        elif family.tasks == ("regression",):
            fields["task"] = "regression"
        return family.config(**family.bind_config(model_type, fields))

    @staticmethod
    def _from_payload(payload):
        fields = json.loads(payload)
        if not isinstance(fields, dict):
            raise ValueError("Expected a configuration object with a model_type")
        model_type = fields.pop("model_type", None)
        if model_type == TabEstimatorConfig.model_type:
            return TabEstimatorConfig(**fields)
        return _saved_architecture(model_type).config(**fields)

    @classmethod
    def from_pretrained(
        cls, directory, *, revision=None, cache_dir=None, local_files_only=False, token=None
    ):
        path = resolve_pretrained(
            directory,
            revision=revision,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
            token=token,
        )
        verify_bundle(path)
        if (path / "model.safetensors").exists():
            with safe_open(path / "model.safetensors", framework="pt") as snapshot:
                return cls._from_snapshot(snapshot)
        config = cls._from_payload((path / "config.json").read_text(encoding="utf8"))
        if isinstance(config, TabEstimatorConfig) and (path / "head/model.safetensors").is_file():
            config = replace(config, options={**config.options, "pretrained_dir": str((path / "head").absolute())})
        return config

    @classmethod
    def _from_snapshot(cls, snapshot):
        payload = (snapshot.metadata() or {}).get("config")
        if payload is None:
            raise ValueError(
                "Expected a TabKit checkpoint; import native weights first"
            )
        return cls._from_payload(payload)


class _ModelDefault:
    def __repr__(self):
        return "<model default>"


# None is an explicit choice for options such as random_state and query_batch_size.
_DEFAULT: Any = _ModelDefault()


class AutoModel:
    role: Literal["backbone"] | _Task = "backbone"

    @classmethod
    @overload
    def from_name(
        cls,
        name: str,
        *,
        task: _Task | None = None,
        interface: Literal["estimator"] = "estimator",
        device: str | torch.device | None = "auto",
        weights: str | Path | HubWeights | None = None,
        num_estimators: int | Literal["auto", "checkpoint"] | dict[str, int] = ...,
        random_state: int | np.integer | np.random.RandomState | None = 0,
        processing: ProcessingRecipe | dict = ...,
        preprocessing: PreprocessingConfig | dict | None = ...,
        postprocessing: PostprocessingConfig | dict | None = ...,
        context_selector: Callable | dict | None = ...,
        num_contexts: int = 1,
        member_batch_size: BatchSize | None = ...,
        query_batch_size: BatchSize | None = ...,
        cache_context: bool = True,
        cache_content: Literal["auto", "kv", "repr"] = ...,
        cache_device: Literal["device", "cpu", "cpu_members"] = ...,
        cache_traversal: Literal["member_first", "query_first"] = ...,
        attention_backend: str | dict[str, str] = ...,
        attention_chunk_size: int = ...,
        kv_cache_format: str | dict[str, str] = ...,
        **model_kwargs: Any,
    ) -> "tk.TabEstimator": ...

    @classmethod
    @overload
    def from_name(
        cls,
        name: str,
        *,
        task: _Task | None = None,
        interface: Literal["native"],
        device: str | torch.device | None = None,
        **model_kwargs: Any,
    ) -> "tk.TabModel": ...

    @classmethod
    def from_name(
        cls,
        name: str,
        *,
        task: _Task | None = None,
        interface: Literal["estimator", "native"] = "estimator",
        device: str | torch.device | None = _DEFAULT,
        weights: str | Path | HubWeights | None = _DEFAULT,
        num_estimators: int | Literal["auto", "checkpoint"] | dict[str, int] = _DEFAULT,
        random_state: int | np.integer | np.random.RandomState | None = _DEFAULT,
        processing: ProcessingRecipe | dict = _DEFAULT,
        preprocessing: PreprocessingConfig | dict | None = _DEFAULT,
        postprocessing: PostprocessingConfig | dict | None = _DEFAULT,
        context_selector: Callable | dict | None = _DEFAULT,
        num_contexts: int = _DEFAULT,
        member_batch_size: BatchSize | None = _DEFAULT,
        query_batch_size: BatchSize | None = _DEFAULT,
        cache_context: bool = _DEFAULT,
        cache_content: Literal["auto", "kv", "repr"] = _DEFAULT,
        cache_device: Literal["device", "cpu", "cpu_members"] = _DEFAULT,
        cache_traversal: Literal["member_first", "query_first"] = _DEFAULT,
        attention_backend: str | dict[str, str] = _DEFAULT,
        attention_chunk_size: int = _DEFAULT,
        kv_cache_format: str | dict[str, str] = _DEFAULT,
        **model_kwargs: Any,
    ) -> "tk.TabEstimator | tk.TabModel":
        """Build a table estimator or an untrained PyTorch model by catalog name.

        Omitted settings follow the selected model. Inspect `model.recipe` for
        resolved estimator defaults. Built-in estimators use random_state=0
        unless overridden. Pass None to draw from NumPy's global RNG on each fit.

        With interface="native", pass architecture fields to the model config.
        """
        overrides = {
            "device": device,
            "weights": weights,
            "num_estimators": num_estimators,
            "random_state": random_state,
            "processing": processing,
            "preprocessing": preprocessing,
            "postprocessing": postprocessing,
            "context_selector": context_selector,
            "num_contexts": num_contexts,
            "member_batch_size": member_batch_size,
            "query_batch_size": query_batch_size,
            "cache_context": cache_context,
            "cache_content": cache_content,
            "cache_device": cache_device,
            "cache_traversal": cache_traversal,
            "attention_backend": attention_backend,
            "attention_chunk_size": attention_chunk_size,
            "kv_cache_format": kv_cache_format,
        }
        options = {key: value for key, value in overrides.items() if value is not _DEFAULT}
        options.update(model_kwargs)
        if cls.role != "backbone":
            if task is not None and task != cls.role:
                raise ValueError(f"{cls.__name__} requires task={cls.role!r}")
            task = cls.role
        if interface == "native":
            device = options.pop("device", None)
            if task is not None:
                options["task"] = task
            cfg = AutoConfig.for_model(name, interface="native", **options)
            model = cls.from_config(cfg)
            return model if device is None else model.to(resolve_device(device))
        if interface != "estimator":
            raise ValueError(f"Unknown interface {interface!r}")
        name = canonical_name(name)
        if name in BY_NAME or name in registry.EXTRA_NATIVE:
            # A registered estimator class may serve more than one catalog name.
            options["model_name"] = name
        estimator = model_class(name)(task=task, **options)
        if isinstance(estimator, tk.TabEstimator):
            estimator._validate_task()
        return estimator

    @classmethod
    def from_config(cls, config):
        if isinstance(config, TabArchitectureConfig):
            config = config.to_config()
        if isinstance(config, TabEstimatorConfig):
            return cls.from_name(config.name, task=config.task, **config.options)
        family = _architecture(config.model_type)
        if family is None or not isinstance(config, family.config):
            raise ValueError(f"Unregistered config: {type(config).__name__}")
        family.check_attention_backend(config.attention_backend)
        implementation = getattr(family, family.role_for(cls.role, config.task))
        if implementation is None or (
            cls.role != "backbone" and cls.role != config.task
        ):
            raise ValueError(
                f"{config.model_type!r} has no {cls.role} model for {config.task!r}"
            )
        return implementation(config)

    @classmethod
    def from_native_checkpoint(
        cls, name, path=None, *, device="cpu", weights=None, **options
    ):
        """Import an upstream checkpoint using its registered task-specific loader."""
        family = native_family(name)
        role = family.role_for(cls.role, options.get("task")) if family else cls.role
        implementation = getattr(family, role, None)
        loader = getattr(implementation, "from_native_checkpoint", None)
        if loader is None:
            raise ValueError(
                f"No upstream checkpoint loader for {name!r} with {cls.__name__}"
            )
        if family._backbone is None and not hasattr(implementation, "task"):
            # A single network can serve both roles using config.task.
            if options.get("task", role) != role:
                raise ValueError(f"{cls.__name__} requires task={role!r}")
            options["task"] = role
        if "attention_backend" in options:
            family.check_attention_backend(options["attention_backend"])
        if weights is not None and path is not None:
            raise ValueError("Pass only one of weights and path")
        resolver = (
            {
                k: options.pop(k)
                for k in family.inference.weight_resolver_options
                if k in options
            }
            if family.inference is not None
            else {}
        )
        if weights is not None or path is None:
            if family.inference is None or role == "backbone":
                raise ValueError(
                    "Resolving published weights requires a registered task-head preset"
                )
            path = family.inference.resolve_weights(role, weights, **resolver)
        options = family.bind_config(name, options)
        device = resolve_device(device)
        device_loader = getattr(implementation, "from_native_checkpoint_on_device", None)
        if device_loader is not None:
            return device_loader(path, device=device, **options).eval()
        return loader(path, **options).to(device).eval()

    @classmethod
    def load_fitted(cls, path, *, trusted=False):
        """Load an explicitly trusted private table snapshot, including its cache."""
        from .persistence import load_fitted

        model = load_fitted(path, trusted=trusted)
        if cls.role not in ("backbone", model.task):
            raise ValueError(f"Fitted estimator is for {model.task}")
        return model

    @classmethod
    def from_pretrained(
        cls,
        directory,
        *,
        interface=None,
        revision=None,
        cache_dir=None,
        local_files_only=False,
        token=None,
        device="cpu",
        attention_backend=None,
        fp8_min_context=None,
        fp8_query_scaling=None,
        layernorm_backend=None,
        rotary_backend=None,
        rmsnorm_backend=None,
        swiglu_backend=None,
        gated_delta_backend=None,
        mamba3_backend=None,
        attention_chunk_size=None,
        kv_cache_format=None,
        cache_traversal=None,
        query_batch_size=None,
    ):
        """Load a bundle or a trained head. AutoModel uses a saved table recipe by default.

        Task-specific factories load native heads from training exports. Pass
        interface="native" or "estimator" to choose the API explicitly.
        """
        directory = resolve_pretrained(
            directory,
            revision=revision,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
            token=token,
        )
        overrides = {
            k: v
            for k, v in (
                ("attention_backend", attention_backend),
                ("fp8_min_context", fp8_min_context),
                ("fp8_query_scaling", fp8_query_scaling),
                ("layernorm_backend", layernorm_backend),
                ("rotary_backend", rotary_backend),
                ("rmsnorm_backend", rmsnorm_backend),
                ("swiglu_backend", swiglu_backend),
                ("gated_delta_backend", gated_delta_backend),
                ("mamba3_backend", mamba3_backend),
                ("attention_chunk_size", attention_chunk_size),
                ("kv_cache_format", kv_cache_format),
                ("cache_traversal", cache_traversal),
                ("query_batch_size", query_batch_size),
            )
            if v is not None
        }
        if interface not in (None, "native", "estimator"):
            raise ValueError(f"Unknown interface {interface!r}")
        bundle = (
            (directory / "head/model.safetensors").is_file() or (directory / MANIFEST_NAME).is_file()
        )
        settings = None
        if bundle:
            settings = AutoConfig.from_pretrained(directory)
        elif interface == "estimator" or (interface is None and cls.role == "backbone"):
            from .processing_io import load_head_estimator

            settings = load_head_estimator(directory, optional=interface is None)
        if settings is not None:
            if not isinstance(settings, TabEstimatorConfig):
                raise ValueError("Expected an estimator configuration alongside the head")
            if cls.role not in ("backbone", settings.task):
                raise ValueError(f"Expected a {cls.role} model, got {settings.task}")
            if interface != "native":
                options = {**settings.options, **overrides, "device": device}
                return cls.from_name(settings.name, task=settings.task, **options)
            directory = directory / "head"
        # Read configuration and tensors from the same atomic snapshot.
        with safe_open(
            Path(directory) / "model.safetensors", framework="pt"
        ) as snapshot:
            config = AutoConfig._from_snapshot(snapshot)
            if overrides:
                config = replace(config, **overrides)
            factory = cls
            if cls.role == "backbone" and (bundle or INFERENCE_FILE in (snapshot.metadata() or {})):
                factory = task_head_factory(config.task)
            model = factory.from_config(config)
            names = snapshot.keys()
            model.load_state_dict(
                {k: snapshot.get_tensor(k) for k in names}, strict=True, assign=True
            )
            load_policies(model, Path(directory), snapshot.metadata())
        if bundle:
            from .inference.recipe import head_recipe

            model.inference_recipe = head_recipe(AutoModel.from_config(settings).recipe, config)
        return model.to(resolve_device(device)).eval()


class AutoModelForTabClassification(AutoModel):
    role = "classification"


class AutoModelForTabRegression(AutoModel):
    role = "regression"


def task_head_factory(task):
    """Auto factory used by both single-table and benchmark checkpoint loaders."""
    if task == "classification":
        return AutoModelForTabClassification
    if task == "regression":
        return AutoModelForTabRegression
    raise ValueError(f"Unknown prediction task {task!r}")

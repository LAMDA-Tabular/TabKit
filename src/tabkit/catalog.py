"""Lazy table model discovery. Names refer to models, independently of benchmark recipes."""

from copy import deepcopy
from dataclasses import asdict
from difflib import get_close_matches
from importlib import import_module

from .models import registry
from .models.registry import BY_NAME, ESTIMATORS


# Use the same family and size order for the table and network interfaces.
_BUILTIN_NAMES = sorted(
    ESTIMATORS,
    key=lambda name: (name.partition("-")[0].casefold(), name.count("-"), name.casefold()),
)
_MODELS = {name: ESTIMATORS[name] for name in _BUILTIN_NAMES}


def _key(name):
    return "".join(char for char in name.casefold() if char.isalnum())


_NAMES = {_key(name): name for name in _MODELS}


def register_catalog_aliases(name, aliases):
    keys = [_key(alias) for alias in aliases]
    if any(not key or _NAMES.get(key, name) != name for key in keys):
        raise ValueError(f"Empty or conflicting catalog alias for {name!r}")
    _NAMES.update(dict.fromkeys(keys, name))


for _name, (_family, _variant) in BY_NAME.items():
    register_catalog_aliases(_name, _family.aliases_for(_variant))


def register_model(name, implementation):
    """Register a table estimator class with the discovery and AutoModel APIs."""
    from .estimator import TabEstimator

    key = _key(name)
    if not key or key in _NAMES:
        raise ValueError(f"Empty or already registered model name: {name!r}")
    if not isinstance(implementation, type) or not issubclass(
        implementation, TabEstimator
    ):
        raise TypeError("implementation must be a TabEstimator subclass")
    _MODELS[name] = implementation
    _NAMES[key] = name


def canonical_name(name):
    key = _key(name)
    try:
        return _NAMES[key]
    except KeyError:
        matches = get_close_matches(key, _NAMES, n=len(_NAMES), cutoff=0.75)
        # Rank aliases too, then keep only the closest spelling for each model.
        candidates = list(dict.fromkeys(_NAMES[match] for match in matches))[:3]
        message = f"Unknown model {name!r}."
        if candidates:
            message += " Did you mean " + ", ".join(map(repr, candidates)) + "?"
        raise ValueError(
            f"{message} Use list_models() for available names. For an installed extension, "
            "call tabkit.load_plugin(name) before loading its models."
        ) from None


def model_class(name):
    """Return the importable modeling class, without importing its optional backend."""
    target = _MODELS[canonical_name(name)]
    if isinstance(target, type):
        return target
    module, cls = target.split(":")
    return getattr(import_module(f".models.{module}", package=__package__), cls)


_FLAGS = (
    "dense_tables", "tensor_input", "categorical_mask", "input_gradients", "trainable",
    "independent_queries", "member_batching", "fit_offload",
)
_BY_TASK = (
    "encoded_support", "tensor_query", "row_embeddings", "row_hidden_states", "feature_embeddings",
    "member_scores", "logits", "support_embeddings", "member_contexts",
)
_CAPABILITIES = frozenset({
    *_FLAGS, *_BY_TASK, "distribution", "attention_readout", "decoder_readout",
    "last_icl_readout", "fp8_attention", "sdpa", "kv_quantization", "cpu_members",
})


def _capabilities(native, estimator, task):
    available = set()
    if native and task in native["tasks"]:
        available.update(key for key in _FLAGS if native[key])
        available.update(key for key in _BY_TASK if task in native[key])
        if sites := native["attention_readouts"].get(task):
            available.add("attention_readout")
            available.update(f"{site}_readout" for site in sites if site in ("decoder", "last_icl"))
        if "fp8" in native["attention_backends"]:
            available.add("fp8_attention")
        if "sdpa" in native["attention_backends"]:
            available.add("sdpa")
        if set(native["kv_cache_formats"]) - {"auto", "native"}:
            available.add("kv_quantization")
        if "cpu_members" in native["cache_devices"]:
            available.add("cpu_members")
    if (estimator and task in estimator["distribution_tasks"]) or (
        not estimator and native and (task == "classification" or native["distribution"])
    ):
        available.add("distribution")
    return tuple(sorted(available))


def _requirements(requires):
    if isinstance(requires, str):
        requires = (requires,)
    required = frozenset(requires)
    if unknown := required - _CAPABILITIES:
        raise ValueError(
            f"Unknown capabilities {sorted(unknown)}. Choose from {sorted(_CAPABILITIES)}"
        )
    return required


def list_models(task=None, *, interface="estimator", requires=(), options=None):
    """Filter by declared capabilities, optionally resolving table options without weights."""
    required = _requirements(requires)
    names = _model_names(task, interface)
    if options is not None:
        from .inference.capabilities import matches_options

        if interface != "estimator" or not isinstance(options, dict):
            raise ValueError("options must be a dictionary for the estimator interface")
        if reserved := options.keys() & {"task", "interface", "model_name", "name"}:
            raise ValueError(f"Pass model selection separately from options: {sorted(reserved)}")
    elif not required:
        return names

    def matches(name):
        info = model_info(name)
        for kind, available in info["capabilities_by_task"].items():
            if task not in (None, kind) or not required.issubset(available):
                continue
            if options is None or matches_options(info, kind, required, options):
                return True
        return False

    return [name for name in names if matches(name)]


def _model_names(task, interface):
    if task not in (None, "classification", "regression"):
        raise ValueError(f"Unknown task {task!r}")
    if interface == "native":
        names = (*_BUILTIN_NAMES, *registry.EXTRA_NATIVE)
    elif interface == "estimator":
        names = _MODELS
    else:
        raise ValueError(f"Unknown interface {interface!r}")
    if task is None:
        return list(names)

    def supports_task(name):
        if name in BY_NAME:
            return task in BY_NAME[name][0].tasks
        if interface == "native":
            return task in registry.EXTRA_NATIVE[name].tasks
        return task in model_class(name).tasks

    return [name for name in names if supports_task(name)]


def _attention_info(family):
    """Report which registered kernels can be selected for each layer group."""
    from .nn.attention import attention_backend_info, attention_backends

    config = family.config
    site = family.attention_site
    groups = {
        group: tuple(f"{config.model_type}.{path}" for path in sites)
        for group, sites in config.attention_groups.items()
    }

    def backends(fp8):
        if site is None:
            return ("native",)
        return attention_backends(include_fp8=fp8, include_support_scale=fp8)

    names = backends(bool(config.fp8_attention_groups))
    return {
        "attention_site": site.name if site else None,
        "attention": asdict(site) if site else None,
        "attention_groups": groups,
        "fp8_attention_groups": config.fp8_attention_groups,
        "attention_backends": names,
        "attention_backends_by_group": {
            key: backends(key in config.fp8_attention_groups) for key in groups
        },
        "attention_backend_capabilities": {
            name: attention_backend_info(name) for name in names
        },
        "kv_cache_formats": config.kv_cache_formats,
        "kv_cache_requires": dict(config.kv_cache_requires),
        "kv_cache_groups": tuple(groups) if config.kv_cache_formats else (),
    }


def _native_info(family):
    from .inference.profiles import profile_info
    from .nn._backends import FUSION_OPTIONS, operator_backends
    from .processing_config import member_fields_for_task

    config, preset = family.config, family.inference
    heads = {task: getattr(family, task) for task in family.tasks}
    member_scores = tuple(t for t, head in heads.items() if getattr(head, "supports_member_scores", False))
    classifier = heads.get("classification")
    axes = {
        task: site.axis
        for task, head in heads.items()
        if (site := getattr(head, "feature_embedding_site", None)) is not None
    }
    return {
        "model_type": config.model_type,
        "config_defaults": deepcopy(family.config_defaults),
        "tasks": tuple(heads),
        "member_scores": member_scores,
        "logits": tuple(
            t for t in member_scores
            if t == "classification" and getattr(heads[t], "classification_output", None) == "logits"
        ),
        "normalized_views": getattr(classifier, "normalized_views", False) or any(
            getattr(getattr(classifier, method, None), "normalized_views", False)
            for method in ("prepare_context", "prepare_support")
        ),
        "member_contexts": tuple(heads) if preset and preset.member_context_option else (),
        "support_embeddings": tuple(t for t, head in heads.items() if getattr(head, "can_capture_support", False)),
        "dense_tables": getattr(family.backbone, "supports_dense_tables", False),
        "input_gradients": bool(heads) and all(
            getattr(head, "supports_input_grad", False) for head in heads.values()
        ),
        "class_capacity": getattr(classifier, "class_capacity", None),
        "quantized_key_readout": getattr(family.backbone, "quantized_key_readout", False),
        "attention_readouts": {
            task: tuple(head.attention_readouts)
            for task, head in heads.items() if getattr(head, "attention_readouts", None)
        },
        "encoded_support": tuple(
            t for t, head in heads.items()
            if callable(getattr(head, "encode_support", None)) and callable(getattr(head, "decode_query", None))
        ),
        "tensor_query": tuple(
            t for t, head in heads.items() if getattr(head, "tensor_query_requires", None) is not None
        ),
        "tensor_query_requires": {
            t: deepcopy(head.tensor_query_requires)
            for t, head in heads.items() if getattr(head, "tensor_query_requires", None)
        },
        "output_kinds": {
            task: getattr(head, task + "_output", None) for task, head in heads.items()
        } if getattr(family.backbone, "supports_dense_tables", False) else {},
        "categorical_mask": getattr(family.backbone, "uses_categorical_mask", False),
        "trainable": bool(heads) and all(
            getattr(head, "supports_training", False) for head in heads.values()
        ),
        "row_embeddings": tuple(
            t for t, head in heads.items() if getattr(head, "row_embedding_site", None)
        ),
        "row_hidden_states": tuple(
            t for t, head in heads.items() if getattr(head, "icl_layer_path", None)
        ),
        "feature_embeddings": tuple(axes),
        "feature_axis_by_task": axes,
        "context": family.context_kind,
        "managed_cache": family.managed_cache,
        "cache_devices": preset.cache_devices if preset else (),
        "fit_offload": bool(preset and preset.fit_offload),
        "cache_traversals": config.cache_traversals,
        "inference_profile": profile_info(family),
        "inference_preset": preset is not None,
        "tensor_input": preset.tensor_input if preset else False,
        "independent_queries": bool(preset and preset.independent_queries),
        "max_context_rows": preset.max_context_rows if preset else None,
        "member_batching": bool(preset and preset.member_batch_size is not None),
        "member_options": tuple(config.member_fields),
        "context_sampling_strategies": getattr(config, "sampling_strategies", ()),
        "native_transform_names": getattr(config, "transform_names", ()),
        "members_with_preprocessing": config.members_with_preprocessing(),
        "member_options_by_task": {
            task: member_fields_for_task(config.member_fields, task) for task in heads
        },
        "member_reducer_requires_preprocessing": getattr(config, "reducer_requires_views", ()),
        "fixed_native_outputs": deepcopy(getattr(config, "fixed_native_outputs", {})),
        **{
            f"{key}s": operator_backends(key) if hasattr(config, key) else ()
            for key in FUSION_OPTIONS
        },
        "distribution": bool(getattr(family.regression, "supports_distribution", False)),
        **_attention_info(family),
    }


def model_info(name):
    """Describe one model's table interface, task heads and runtime capabilities."""
    info = _model_info(name)
    info["capabilities_by_task"] = {
        task: _capabilities(info["native"], info["estimator"], task)
        for task in info["tasks"]
    }
    return info


def _model_info(name):
    from .auto import native_family, native_variants

    family = native_family(name)
    if family is None:
        name = canonical_name(name)
    elif family.catalog_name:
        name = family.catalog_name
    native = _native_info(family) if family else None
    info = {
        "name": name,
        "native": native,
        "variants": native_variants(family) if family else (name,),
        "aliases": family.aliases if family else (),
    }
    if family and not family.catalog_name:
        return {**info, "tasks": native["tasks"], "estimator": None}
    cls = model_class(name)
    package = f"tfmkit[{cls.extra}]" if cls.extra else "tfmkit"
    return {
        **info,
        "module": cls.__module__,
        "class": cls.__name__,
        "tasks": cls.tasks,
        "extra": cls.extra,
        "install": f"python -m pip install '{package}'",
        "requirements": getattr(cls, "requirements", ()),
        "estimator": {
            "context": "fitted_estimator",
            "managed_cache": False,
            "distribution": cls.supports_distribution,
            "distribution_tasks": tuple(
                task for task in cls.tasks if task == "classification" or cls.supports_distribution
            ),
        },
    }

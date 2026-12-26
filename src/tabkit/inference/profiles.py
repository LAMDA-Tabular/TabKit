"""Named inference recipes shared by table estimators and the TabArena adapter."""

import json
from copy import deepcopy
from dataclasses import asdict
from importlib.resources import files

from ..auto import native_family
from ..compilation import CompileConfig
from ..configuration import normalize_inference_options, resolve_view_recipe, validate_context_options
from ..context import CONTEXT_METHODS
from ..nn._backends import FUSION_OPTIONS, operator_defaults
from ..nn.attention import FP8_QUERY_SCALING, group_setting, resolve_kv_policy, uses_support_query_scale
from ..processing_config import context_output_defaults, expand_processing
from ..selection import selector_config
from .presets import inference_preset

_PROFILE_OPTIONS = {
    "offload",
    "cache_device",
    "cache_content",
    "column_types",
    "query_batch_size",
    "validation_query_batch_size",
    "num_estimators",
    "member_batch_size",
    "attention_backend",
    "kv_cache_format",
    "cache_traversal",
    "fp8_min_context",
    "fp8_query_scaling",
    *FUSION_OPTIONS,
    "preprocessing",
    "compile_config",
    "feature_transform",
    "target_transform",
    "postprocessing",
    "output_transform",
    "context_options",
    "context_selector",
    "forward_numerics",
    "cuda_autocast",
    "cuda_autocast_dtype",
    "random_state",
}
_RECIPE_FIELDS = _PROFILE_OPTIONS | {
    "benchmark_random_state",
    "custom_processing",
    "member_options",
    "alternate_forward",
    "family_context_sampling",
    "warmup_hyperparameters",
    "refit_context_options",
    "refit_member_batch_size",
    "validation_context",
    "refit_context",
    "torch_threads",
}


def _supports_context(head, mode):
    return callable(getattr(head, CONTEXT_METHODS[mode], None))


def _context_mode(recipe, phase):
    key = f"{phase}_context"
    mode = recipe.get(key)
    if not isinstance(mode, str) or mode not in CONTEXT_METHODS:
        raise ValueError(
            f"{key} must be one of {tuple(CONTEXT_METHODS)}, got {mode!r}"
        )
    return mode


DEFAULT_PROFILE = "default"
PROFILE_NAMES = (DEFAULT_PROFILE,)


def _validated_profile(name, recipe):
    unknown = recipe.keys() - _RECIPE_FIELDS
    for key in ("custom_processing", "alternate_forward"):
        alternate = recipe.get(key, {})
        unknown |= alternate.keys() - {"context_options", "forward_numerics"}
        if "context_options" in alternate:
            validate_context_options(alternate["context_options"])
    if unknown:
        raise ValueError(f"{name}: unknown recipe fields {sorted(unknown)}")
    for field in ("context_options", "refit_context_options"):
        if field in recipe:
            validate_context_options(recipe[field])
    for phase in ("validation", "refit"):
        try:
            _context_mode(recipe, phase)
        except ValueError as exc:
            raise ValueError(f"{name}: {exc}") from exc
    return recipe


def _read_profiles():
    data = json.loads(files(__package__).joinpath("profiles.json").read_text())
    return data["execution"], {
        name: _validated_profile(name, data["execution"] | fields)
        for name, fields in data["models"].items()
    }


_EXECUTION, _RECIPES = _read_profiles()


def register_inference_profile(name, *, base=None, **fields):
    """Register a default recipe for an external family or variant, once per process.

    Inherit a named profile or start from the common execution defaults.
    Validate before publishing, including the same constraints used by fit.
    """
    family = native_family(name)
    if not family or not family.catalog_name or not family.inference:
        raise ValueError(f"{name!r} requires a registered estimator, family and inference preset")
    key = family.catalog_name
    if key in _RECIPES:
        raise ValueError(f"Already registered inference profile for {key!r}")
    preset = family.inference
    count = preset.num_estimators
    if preset.checkpoint_num_estimators:
        count = "checkpoint"
    elif preset.num_estimators_for_features:
        count = "auto"
    elif preset.regression_num_estimators is not None:
        count = {"classification": count, "regression": preset.regression_num_estimators}
    defaults = {
        **_EXECUTION,
        "num_estimators": count,
        "member_batch_size": preset.member_batch_size,
        "query_batch_size": preset.query_batch_size,
    }
    if base is not None:
        source = native_family(base)
        if not source or source.catalog_name not in _RECIPES:
            raise ValueError(f"No inference profile for base {base!r}")
        defaults = _RECIPES[source.catalog_name]
    else:
        heads = tuple(getattr(family, task) for task in family.tasks)
        for phase, modes in (
            ("validation_context", ("raw", "support", "cache")),
            ("refit_context", ("cache", "support", "raw")),
        ):
            if phase not in fields:
                for mode in modes:
                    if all(_supports_context(head, mode) for head in heads):
                        defaults[phase] = mode
                        break
    recipe = deepcopy(defaults)
    for field, value in fields.items():
        if field in ("context_options", "refit_context_options", "preprocessing", "postprocessing") and isinstance(value, dict):
            value = {**(recipe.get(field) or {}), **value}
        recipe[field] = deepcopy(value)
    _validated_profile(key, recipe)
    _resolve(key, family, {"cache_device": preset.default_cache_device, **deepcopy(recipe)}, {})
    _RECIPES[key] = recipe


def _profile_fields(family, *, benchmark):
    """Explicit profile settings take precedence over runtime defaults."""
    preset = family.inference
    defaults = operator_defaults(family.config, benchmark=benchmark)
    defaults["cache_device"] = (
        preset.benchmark_cache_device if benchmark else preset.default_cache_device
    )
    if benchmark and preset.benchmark_context_sampling:
        defaults["member_options"] = {"context_sampling": preset.benchmark_context_sampling}
    fields = defaults | _RECIPES[family.catalog_name]
    benchmark_seed = fields.pop("benchmark_random_state", None)
    if not benchmark:
        fields.setdefault("random_state", 0)
    elif benchmark_seed is not None:
        fields["random_state"] = benchmark_seed
    return fields


def _resolve_traversal(family, recipe):
    """Choose the replay order after cache placement and explicit overrides."""
    choices = family.config.cache_traversals
    if choices and family.inference.independent_queries:
        preferred = "member_first" if recipe["cache_device"] == "cpu_members" else "query_first"
        recipe.setdefault("cache_traversal", preferred if preferred in choices else choices[0])
    if "cache_traversal" in recipe:
        family.config.validate_cache_traversal(recipe["cache_traversal"])


def profile_info(family):
    """Expose execution defaults without loading a model or resolving table sizes."""
    if family.catalog_name not in _RECIPES:
        return None
    recipe = _profile_fields(family, benchmark=False)
    _resolve_traversal(family, recipe)
    keys = (
        "num_estimators",
        "validation_context",
        "refit_context",
        "cache_device",
        "cache_content",
        "cache_traversal",
        "member_batch_size",
        "refit_member_batch_size",
        "query_batch_size",
        "validation_query_batch_size",
        *FUSION_OPTIONS,
        "forward_numerics",
        "alternate_forward",
        "context_options",
        "refit_context_options",
    )
    info = {key: deepcopy(recipe[key]) for key in keys if key in recipe}
    benchmark = _profile_fields(family, benchmark=True)
    _resolve_traversal(family, benchmark)
    info["benchmark_cache_device"] = benchmark["cache_device"]
    if "cache_traversal" in benchmark:
        info["benchmark_cache_traversal"] = benchmark["cache_traversal"]
    if "member_options" in benchmark:
        info["benchmark_member_options"] = deepcopy(benchmark["member_options"])
    if FUSION_OPTIONS.keys() & recipe.keys():
        info["benchmark_operators"] = {k: benchmark[k] for k in FUSION_OPTIONS if k in benchmark}
    info["custom_preprocessing"] = deepcopy(recipe.get("custom_processing", {}))
    return info


def _check_context_modes(name, family, recipe):
    cache_device = recipe["cache_device"]
    if family.inference is not None and cache_device is not None:
        family.inference.check_cache_device(name, cache_device)
    for phase in ("validation", "refit"):
        mode = _context_mode(recipe, phase)
        for head in (family.classification, family.regression):
            if head is None:
                continue
            if not _supports_context(head, mode):
                raise ValueError(
                    f"{name} {head.__name__} does not support {phase}_context={mode!r}"
                )
            if (
                mode == "cache"
                and cache_device == "cpu_members"
                and not getattr(head, "supports_member_cache", False)
            ):
                raise ValueError(
                    f"{name} {head.__name__} does not support member-batched KV transfer"
                )


def profile_defaults(name, *, benchmark=False):
    family = native_family(name) if name else None
    if not family or family.catalog_name not in _RECIPES:
        raise ValueError(f"No registered inference recipe for {name!r}")
    return deepcopy(_profile_fields(family, benchmark=benchmark))


def resolve_inference_profile(name, profile=DEFAULT_PROFILE, *, benchmark=False, **overrides):
    """Resolve everyday or benchmark defaults before explicit user overrides."""
    return resolve_from_defaults(name, profile, profile_defaults(name, benchmark=benchmark), overrides)


def resolve_from_defaults(name, profile, defaults, overrides):
    """Resolve a fresh recipe. Shape/checkpoint-dependent sizes are resolved at fit."""
    if profile != DEFAULT_PROFILE:
        raise ValueError(
            f"Unknown inference profile {profile!r}. Use {DEFAULT_PROFILE!r}"
        )
    return _resolve(
        name,
        native_family(name),
        deepcopy(_validated_profile(name, defaults)),
        overrides,
    )


def _route_members(family, overrides):
    """Resolve only explicitly requested controls. Keep all other family defaults."""
    members = overrides.pop("member_options", None) or {}
    if overrides.get("preprocessing") is not None:
        conflicts = members.keys() - set(family.config.members_with_preprocessing())
        if conflicts:
            raise ValueError(
                f"Cannot combine native member settings {sorted(conflicts)} with explicit preprocessing"
            )
    if "transforms" in members and getattr(family.config, "transform_names", ()):
        context = overrides.get("context_options") or {}
        if isinstance(context, dict):
            resolve_view_recipe(context.get("recipe"), members["transforms"])
    config = {}
    for key, value in members.items():
        path = family.config.member_fields.get(key)
        if not path:
            raise ValueError(f"{family.config.model_type} has no editable {key}")
        if key == "context_sampling" and value not in family.config.sampling_strategies:
            raise ValueError(f"Expected context_sampling from {family.config.sampling_strategies}")
        if choices := family.config.member_choices.get(key):
            if value not in choices:
                raise ValueError(f"Expected {key} from {tuple(choices)}")
            value = choices[value]
        scope, *parts, field = path.split(".")
        if scope == "config":
            dest = config
        else:
            block = "context_options" if scope == "context" else scope
            dest = overrides[block] = dict(overrides.get(block) or {})
        for part in parts:
            dest = dest.setdefault(part, {})
        if field in dest:
            raise ValueError(f"Pass {key} only once, directly or in processing")
        dest[field] = list(value) if isinstance(value, tuple) else value
    return config


def _resolve(name, family, recipe, overrides):
    overrides = normalize_inference_options(expand_processing(overrides))
    if overrides.get("context_selector") is not None:
        overrides["context_selector"] = selector_config(overrides["context_selector"])
    if defaults := recipe.pop("member_options", None):
        overrides["member_options"] = defaults | (overrides.get("member_options") or {})
    member_config = _route_members(family, overrides)
    if member_config:
        recipe["member_config"] = member_config
    if overrides.get("compile_config") is not None:
        overrides["compile_config"] = asdict(
            CompileConfig.from_options(overrides["compile_config"])
        )
    # Changing a numerical view must not implicitly choose different model math.
    # Only explicitly selected alternate forwards may change the numerical path.
    custom = recipe.pop("custom_processing", {})
    alternate = recipe.pop("alternate_forward", {})
    context = overrides.get("context_options") or {}
    if alternate and (
        overrides.get("forward_numerics") == alternate["forward_numerics"]
        or (
            isinstance(context, dict)
            and context.get("recipe") == alternate["context_options"]["recipe"]
        )
    ):
        custom = alternate
    required = custom.get("context_options", {}).get("recipe")
    selected = context.get("recipe") if isinstance(context, dict) else None
    numerics = custom.get("forward_numerics")
    if (
        overrides.get("preprocessing") is not None
        or (required and selected == required)
        or (numerics and overrides.get("forward_numerics") == numerics)
    ):
        if required and selected is not None and selected != required:
            raise ValueError(
                f"{name} requires the {required} recipe for custom processing"
            )
        if numerics and overrides.get("forward_numerics", numerics) != numerics:
            raise ValueError(
                f"{name} requires {numerics} numerics for custom processing"
            )
        recipe.update(custom)
    mode = overrides.get("cache_content", recipe.get("cache_content"))
    if mode is not None and (
        "cache_content" not in recipe or mode not in ("auto", "kv", "repr")
    ):
        raise ValueError(f"{name} does not support cache_content={mode!r}")
    unknown = overrides.keys() - _PROFILE_OPTIONS
    if unknown:
        raise ValueError(f"Unknown profile options: {sorted(unknown)}")
    for k, v in overrides.items():
        if k in ("preprocessing", "postprocessing", "context_options") and isinstance(
            v, dict
        ):
            v = {**(recipe.get(k) or {}), **v}
        if k == "context_options" and "refit_context_options" in recipe:
            recipe["refit_context_options"].update(deepcopy(overrides[k]))
        recipe[k] = deepcopy(v)
    if isinstance(recipe.get("postprocessing"), dict):
        recipe["postprocessing"] = {
            **context_output_defaults(recipe.get("context_options") or {}),
            **recipe["postprocessing"],
        }
    if "member_batch_size" in overrides:
        recipe.pop("refit_member_batch_size", None)
    if "member_batch_size" in overrides and "batch_size" in recipe.get(
        "context_options", {}
    ):
        recipe["context_options"]["batch_size"] = recipe["member_batch_size"]
    count = recipe.get("num_estimators")
    if count in ("checkpoint", "auto"):
        preset = inference_preset(name)
        if not (
            preset.checkpoint_num_estimators
            if count == "checkpoint"
            else preset.num_estimators_for_features
        ):
            raise ValueError(f"{name} cannot resolve {count!r} member count")
        recipe["num_estimators"] = None
    elif isinstance(count, dict):
        tasks = {task for task in ("classification", "regression") if getattr(family, task, None)}
        if not tasks.issubset(count) or ("min_rows" in count) != ("at_or_above" in count):
            raise ValueError("Incomplete num_estimators schedule")
        if any(type(value) is not int or value < 1 for value in count.values()):
            raise ValueError("num_estimators schedule values must be positive")
    elif type(count) is not int or count < 1:
        raise ValueError("num_estimators must be positive")
    if family:
        _check_context_modes(name, family, recipe)
        _resolve_traversal(family, recipe)
        if recipe.get("offload") is not None:
            if recipe["offload"] != "cpu":
                raise ValueError("offload must be None or 'cpu'")
            if not family.inference or not family.inference.fit_offload:
                raise ValueError(f"{name} does not support fit activation offload")
            if "cache" not in (recipe["validation_context"], recipe["refit_context"]):
                raise ValueError("Fit activation offload requires a cached context")
        if family.inference and not family.inference.independent_queries and any(
            recipe.get(key) is not None
            for key in ("query_batch_size", "validation_query_batch_size")
        ):
            raise ValueError(f"{name} does not declare independent query rows")
        attention = recipe.get("attention_backend", "native")
        family.check_attention_backend(attention)
        icl_backend = group_setting(attention, "icl")
        if icl_backend == "fp8":
            recipe.setdefault("fp8_query_scaling", family.config.fp8_query_scaling)
        if uses_support_query_scale(icl_backend):
            recipe.setdefault("fp8_min_context", family.config.fp8_min_context)
        if "fp8_query_scaling" in recipe and (
            icl_backend != "fp8" or recipe["fp8_query_scaling"] not in FP8_QUERY_SCALING
        ):
            raise ValueError(
                f"fp8_query_scaling requires attention_backend='fp8' and one of {FP8_QUERY_SCALING}"
            )
        if "kv_cache_format" in recipe and not hasattr(family.config, "kv_cache_format"):
            raise ValueError(f"{name} does not support kv_cache_format")
        if "fp8_min_context" in recipe and (
            not family.config.fp8_attention_groups or recipe["fp8_min_context"] < 1
        ):
            raise ValueError(
                "fp8_min_context requires a positive threshold and a family supporting FP8 attention"
            )
        if "kv_cache_format" in recipe:
            selection = resolve_kv_policy(recipe["kv_cache_format"], attention)
            recipe["kv_cache_format"] = selection
            if (
                recipe.get("cache_content") == "repr"
                and group_setting(selection, "icl") != "native"
            ):
                raise ValueError("ICL KV quantization requires cache_content='kv'")
            family.config.validate_kv_cache_format(selection)
            family.config.check_kv_recipe(selection, recipe)
            formats = (
                selection.values() if isinstance(selection, dict) else (selection,)
            )
            if any(fmt != "native" for fmt in formats) and "cache" not in (
                recipe["validation_context"],
                recipe["refit_context"],
            ):
                raise ValueError(
                    f"{name} profile {DEFAULT_PROFILE!r} does not build a KV cache"
                )
    return recipe


def profile_context(recipe, phase):
    mode = _context_mode(recipe, phase)
    result = {"cache_context": mode == "cache", "defer_preprocessing": mode == "raw"}
    if mode == "cache" and recipe.get("offload"):
        result["offload"] = recipe["offload"]
    if phase == "refit" and "refit_member_batch_size" in recipe:
        result["member_batch_size"] = recipe["refit_member_batch_size"]
    if phase == "refit" and "refit_context_options" in recipe:
        result["context_options"] = recipe["refit_context_options"]
    if phase == "refit" and "cache_content" in recipe:
        result["context_options"] = {
            **recipe.get("context_options", {}),
            **result.get("context_options", {}),
            "cache_content": recipe["cache_content"],
        }
    return result


def profile_parameters(recipe):
    """Family options shared by validation, refit, and ordinary table inference."""
    settings = {
        key: recipe[key]
        for key in (
            "attention_backend",
            "config_overrides",
            "member_config",
            "cache_traversal",
            "kv_cache_format",
            "fp8_min_context",
            "fp8_query_scaling",
            *FUSION_OPTIONS,
            "preprocessing",
            "compile_config",
            "feature_transform",
            "target_transform",
            "postprocessing",
            "output_transform",
            "context_selector",
            "cuda_autocast",
            "cuda_autocast_dtype",
            "context_options",
            "torch_threads",
            "warmup_hyperparameters",
            "forward_numerics",
            "random_state",
        )
        if recipe.get(key) is not None
    }
    return {
        **settings,
        "num_estimators": recipe["num_estimators"],
        "member_batch_size": recipe["member_batch_size"],
        "cache_device": recipe["cache_device"],
        "column_types": recipe.get("column_types", "model"),
        "family_context_sampling": recipe.get("family_context_sampling", True)
        and recipe.get("context_selector") is None,
    }

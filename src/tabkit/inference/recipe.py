"""Inspect a table recipe without turning inferred defaults into user overrides."""

from copy import deepcopy
from dataclasses import asdict, dataclass, field, is_dataclass
from pathlib import Path

from ..nn._backends import FUSION_OPTIONS
from ..configuration import TabEstimatorConfig
from ..processing_config import PostprocessingConfig, context_output_defaults
from .presets import task_setting


def portable_options(name, options):
    """Exclude source weights and machine settings from both forms of model export."""
    from ..auto import native_family

    excluded = {
        "model_name", "device", "weights", "pretrained_dir",
        *native_family(name).inference.weight_resolver_options,
    }
    return {key: value for key, value in options.items() if key not in excluded}


def head_recipe(recipe, config):
    """Bind an unfitted inference policy to the trained weights and their device."""
    from ..auto import AutoModel
    from .loading import check_head_config
    from .profiles import profile_defaults

    if recipe is None:
        return None
    if not isinstance(recipe, InferenceRecipe):
        raise TypeError("inference_recipe must be an InferenceRecipe, e.g. estimator.recipe")
    check_head_config(recipe.name, recipe.task, config)
    options = deepcopy(portable_options(recipe.name, recipe.options))
    if options.get("frozen_profile") is None:
        options["frozen_profile"] = profile_defaults(recipe.name)
    return AutoModel.from_name(recipe.name, task=recipe.task, **options).recipe


def _policy(value):
    return asdict(value) if is_dataclass(value) else dict(value or {})


def _processing(model, config, context):
    """Describe the family defaults without enabling a different input pipeline."""
    stages = model.processing_recipe
    defaults = (
        config.processing_defaults(context)
        if hasattr(config, "processing_defaults")
        else {}
    )
    output = asdict(PostprocessingConfig())
    if hasattr(config, "output_defaults"):
        output.update(config.output_defaults())
    output.update(defaults.pop("output", {}))
    output.update(context_output_defaults(context))
    output.update(_policy(getattr(config, "postprocessing", None)))
    if hasattr(config, "context_sampling"):
        defaults["context_sampling"] = config.context_sampling
    native_features = defaults.pop("features", None) or {}
    features = {**_policy(getattr(config, "preprocessing", None)), **native_features}
    if getattr(config, "preprocessing", None) is not None:
        if stages.members and "feature_shuffle" in stages.members:
            features["feature_shuffle"] = stages.members["feature_shuffle"]
    else:
        fixed = getattr(config, "fixed_native_outputs", {}).get(model.task, {})
        if fixed:
            defaults["fixed_output"] = dict(fixed)
            output.update(fixed)
    # Only advertise editable schedules when the family actually consumes them.
    if features.get("transforms") and "transform_option" not in defaults:
        if (
            getattr(config, "preprocessing", None) is not None
            and "transforms" not in native_features
        ):
            defaults["transform_option"] = "preprocessing.transforms"
        elif "norm_methods" in model.context_keys:
            defaults["transform_option"] = "norm_methods"
    if getattr(config, "inference_config", None):
        defaults["checkpoint"] = config.inference_config
    if getattr(config, "recipe", None):
        defaults.setdefault("family_recipe", config.recipe)
    # A family may keep its original forward while using shared numerical views.
    if isinstance(context.get("recipe"), str):
        defaults.setdefault("input_recipe", context["recipe"])
    return {
        "feature_steps": stages.feature_steps,
        "view_source": stages.view_source,
        "members": stages.members or {},
        "features": features or {"encoder": config.model_type},
        "target": stages.target or "identity",
        "output": output,
        "output_steps": stages.output_steps,
        **defaults,
    }


def _execution(model, backend):
    from .presets import inference_preset

    profile = deepcopy(backend.recipe)
    profile["independent_queries"] = inference_preset(backend.name).independent_queries
    for key in ("num_estimators", "member_batch_size", "refit_member_batch_size"):
        if key in profile:
            value = profile[key]
            if isinstance(value, dict) and "min_rows" in value:
                profile[key + "_schedule"] = value
            profile[key] = task_setting(value, model.task)
    profile.setdefault("random_state", backend.seed)
    profile.setdefault("column_types", backend.params["column_types"])
    profile["cache_context"] = backend.params["cache_context"]
    if model.backend_ is not None:
        profile["fitted"] = backend.info()
    return profile


def _preview_config(name, task, profile, overrides):
    from ..auto import native_family

    family = native_family(name)
    values = dict(family.config_defaults, task=task)
    if isinstance(profile["num_estimators"], int):
        values["num_estimators"] = profile["num_estimators"]
    for key in ("preprocessing", "postprocessing", "forward_numerics"):
        if profile.get(key) is not None:
            values[key] = profile[key]
    values.update(overrides or {})
    return family.config(**values).with_member_settings(profile.get("member_config"))


@dataclass(frozen=True)
class InferenceRecipe:
    """An editable, unfitted experiment. Only explicit settings are replayed.

    Execution and processing describe the effective recipe. Checkpoint- and
    shape-dependent choices are available after fitting via the estimator's recipe.
    """

    name: str
    task: str
    execution: dict
    processing: dict
    options: dict = field(repr=False)

    @classmethod
    def from_estimator(cls, model):
        from ..catalog import canonical_name
        from .table import table_inference

        options = deepcopy(model.options)
        name = canonical_name(options.pop("model_name", model.model_name))
        backend = model.backend_
        if backend is None:
            args = model._inference_options()
            args.pop("categorical_indices", None)
            # Preview selectors without advancing the random state of a future fit.
            state = args["random_state"]
            if not isinstance(state, int):
                args["random_state"] = 0
            backend = table_inference(model.task, **args)
            backend.recipe["random_state"] = state
        profile = _execution(model, backend)
        if profile.get("offload") is not None:
            options["offload"] = profile["offload"]
        context = backend.params.get("context_options") or {}
        config = (
            backend.head.config
            if model.backend_ is not None
            else _preview_config(
                name, model.task, profile, backend.params.get("config_overrides")
            )
        )
        for key in (
            "attention_backend",
            "kv_cache_format",
            "attention_chunk_size",
            *FUSION_OPTIONS,
            "cache_traversal",
            "forward_numerics",
        ):
            if hasattr(config, key):
                profile.setdefault(key, getattr(config, key))
        if hasattr(config, "max_query_rows"):
            profile["max_query_rows"] = context.get("max_query_rows", config.max_query_rows)
        profile["family_options"] = {
            key: getattr(config, key)
            for key in model.config_keys
            if hasattr(config, key)
        }
        processing = _processing(model, config, context)
        if model.backend_ is not None:
            profile["num_estimators"] = config.num_estimators
        elif profile["num_estimators"] == "checkpoint":
            profile["num_estimators"] = processing.get("checkpoint", {}).get("N_ESTIMATORS", "checkpoint")
        return cls(name, model.task, deepcopy(profile), deepcopy(processing), options)

    def check_capabilities(self, *requires, strict=False):
        """Check the resolved recipe. Shape and checkpoint limits still apply at runtime."""
        from .capabilities import check_capabilities

        return check_capabilities(self, requires, strict=strict)

    def for_tensor_query(self):
        """Select the fitted tensor path before fitting, retaining other recipe settings."""
        from ..catalog import model_info

        if self.check_capabilities("tensor_query")["compatible"]:
            return self
        native = model_info(self.name)["native"]
        settings = native["tensor_query_requires"].get(self.task, {})
        recipe = self.replace(allow_path_change=True, cache_context=True, **settings)
        recipe.check_capabilities("tensor_query", strict=True)
        return recipe

    @staticmethod
    def inspect_bundle(directory, **hub_options):
        """Verify a saved experiment and inspect its weights and resolved settings."""
        from ..hub import resolve_pretrained
        from ..persistence import verify_bundle

        record = verify_bundle(resolve_pretrained(directory, **hub_options))
        if record is None:
            raise ValueError("No inference manifest found")
        return record

    def build(self):
        """Create a fresh estimator with the same explicit choices, without fitted state."""
        from ..auto import AutoModel

        return AutoModel.from_name(self.name, task=self.task, **deepcopy(self.options))

    def _benchmark_settings(self):
        from .profiles import profile_defaults

        options = self.build()._inference_options()
        if options.get("num_contexts", 1) != 1:
            raise ValueError("The benchmark requires one context per estimator")
        fields = (
            "num_estimators", "column_types", "preprocessing", "postprocessing",
            "feature_transform", "target_transform", "output_transform", "member_options",
            "context_options", "context_selector", "forward_numerics",
        )
        # Keep schedules intact. Replaying resolved validation options as overrides
        # would also apply them to refit, which can have a different cache policy.
        defaults = profile_defaults(self.name, benchmark=True)
        frozen = options.get("frozen_profile") or {}
        for key in (*fields, "refit_context_options"):
            if key in frozen:
                defaults[key] = frozen[key]
        selected = {key: options[key] for key in fields if key in options}
        # Derived estimator values such as label seeds follow the benchmark seed.
        explicit = {k: v for k, v in options["config_overrides"].items() if k in self.options}
        return defaults, selected, explicit

    def benchmark_profile(self, **overrides):
        """Keep the prediction recipe while taking execution policy from the benchmark."""
        from .profiles import resolve_from_defaults

        defaults, selected, explicit = self._benchmark_settings()
        profile = resolve_from_defaults(self.name, defaults, selected | overrides)
        if explicit:
            profile["config_overrides"] = explicit
        return profile

    def benchmark_options(self, **overrides):
        """Estimator arguments retaining the weight source and unresolved schedules."""
        from ..auto import native_family

        defaults, selected, explicit = self._benchmark_settings()
        source_keys = ("pretrained_dir", "weights", *native_family(self.name).inference.weight_resolver_options)
        source = {key: self.options[key] for key in source_keys if key in self.options}
        return {"frozen_profile": defaults, **source, **selected, **explicit, **overrides}

    def diff(self, other):
        """Compare resolved settings, including fitted observations when available.

        Each dotted path maps to a (before, after) pair. An absent field is
        displayed as None. Processing describes the resolved stages, while
        execution also records explicitly configured overrides.
        """
        if not isinstance(other, InferenceRecipe):
            raise TypeError("Expected an InferenceRecipe")
        changes = {}
        missing = object()

        def visit(path, left, right):
            if isinstance(left, dict) and isinstance(right, dict):
                for key in sorted(left.keys() | right.keys()):
                    visit(f"{path}.{key}", left.get(key, missing), right.get(key, missing))
            elif left != right:
                changes[path] = tuple(
                    None if item is missing else deepcopy(item) for item in (left, right)
                )

        for field_name in ("name", "task", "processing", "execution"):
            visit(field_name, getattr(self, field_name), getattr(other, field_name))
        return changes

    def with_members(self, **changes):
        """Edit native member generation, retaining the rest of the pipeline."""
        return self.replace(
            member_options={**(self.options.get("member_options") or {}), **changes}
        )

    def with_transforms(self, *names, source=None):
        """Edit the current schedule. Switching view sources is always explicit."""
        from ..auto import native_family

        if not names or not all(isinstance(name, str) and name for name in names):
            raise ValueError("Expected one or more numerical transform names")
        if source is not None and source != self.processing["view_source"]:
            model = self.build()
            stages = model.processing_recipe.with_transforms(*names, source=source)
            return model.with_processing(stages).recipe
        option = self.processing.get("transform_option")
        if not option:
            raise ValueError(
                f"{self.name} has no editable transform schedule. Use source='shared'."
            )
        key, _, field = option.partition(".")
        if not field and key in self.options.get("context_options", {}):
            key, field = "context_options", key
        # Keep edits in the same sparse member recipe in either call order.
        # A directly specified schedule stays in its original settings block.
        member_fields = native_family(self.name).config.member_fields
        if (
            "transforms" in member_fields
            and self.options.get("preprocessing") is None
            and (
                key not in self.options
                or "transforms" in (self.options.get("member_options") or {})
            )
        ):
            return self.with_members(transforms=names)
        # Native options are JSON lists. PreprocessingConfig normalizes its own cycle.
        values = names if key == "preprocessing" else list(names)
        return self.replace(**{key: {field: values} if field else values})

    def replace(self, *, allow_path_change=False, **changes):
        """Edit named stages. Reject accidental changes to the family forward path."""
        model = self.build()
        for key in (
            "preprocessing",
            "postprocessing",
            "context_options",
            *model.config_keys,
        ):
            if isinstance(changes.get(key), dict):
                current = self.options.get(
                    key, self.execution["family_options"].get(key)
                )
                values = _policy(current)
                if key not in self.options:
                    # Native member controls are reapplied after config overrides.
                    member_values = self.execution.get("member_config", {}).get(key)
                    if isinstance(member_values, dict):
                        for field in member_values:
                            values.pop(field, None)
                changes[key] = {**values, **changes[key]}
        new = model.set_params(**changes).recipe
        for key in ("forward_numerics", "context_options"):
            before, after = self.execution.get(key), new.execution.get(key)
            if key == "context_options":
                before = (before or {}).get(
                    "recipe", self.processing.get("input_recipe")
                )
                after = (after or {}).get("recipe", new.processing.get("input_recipe"))
            if before != after and not allow_path_change:
                raise ValueError(
                    f"{key} changes from {before!r} to {after!r}. "
                    "Set allow_path_change=True to request this switch."
                )
        return new

    @classmethod
    def from_pretrained(cls, directory, **hub_options):
        """Rebuild the recipe in a saved settings directory or a portable bundle."""
        from ..auto import AutoConfig, AutoModel
        from ..hub import resolve_pretrained
        from ..processing_io import load_head_estimator

        path = resolve_pretrained(directory, **hub_options)
        config = (
            load_head_estimator(path)
            if (path / "model.safetensors").is_file()
            else AutoConfig.from_pretrained(path)
        )
        if not isinstance(config, TabEstimatorConfig):
            raise ValueError("Expected estimator settings or a table model bundle")
        return AutoModel.from_config(config).recipe

    def save_pretrained(self, directory):
        """Export just the reusable settings, keeping any explicit weight references."""
        path = Path(directory)
        if (path / "head").exists() or (path / "model.safetensors").exists():
            raise FileExistsError(
                "Save recipe settings separately from existing weights"
            )
        TabEstimatorConfig(
            name=self.name, task=self.task, options=self.options
        ).save_pretrained(path)

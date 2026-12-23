"""Serializable choices for the processing stages shared by native TFM families."""

from copy import deepcopy
from dataclasses import dataclass, replace
from math import isfinite

from .postprocessing import member_reducers, validate_output_transform
from .preprocessing.context import MEMBER_SAMPLING
from .preprocessing.features import feature_steps
from .preprocessing.numerical import DEFAULT_NUMERICAL_TRANSFORMS
from .preprocessing.targets import validate_target_transform
from .preprocessing.transforms import numerical_transforms
from .processors import Choice, Dispatch, Sequential


@dataclass(frozen=True, kw_only=True)
class PreprocessingConfig:
    """Context-fitted numerical views, applied after the family's column encoding."""

    transforms: tuple[str, ...] = DEFAULT_NUMERICAL_TRANSFORMS
    backend: str = "torch"
    input_encoding: str = "family"
    outlier_threshold: float = 4.0
    repeat_short_ensemble: bool = False

    def for_member(self, index):
        return self.transforms.for_member(index)

    def __post_init__(self):
        if type(self.repeat_short_ensemble) is not bool:
            raise ValueError("repeat_short_ensemble must be a boolean")
        if self.backend not in ("torch", "sklearn"):
            raise ValueError("backend must be torch or sklearn")
        if not isinstance(self.transforms, (list, tuple)) or not self.transforms:
            raise ValueError(
                "transforms must be a non-empty sequence of transform names"
            )
        if self.input_encoding not in ("family", "ordinal"):
            raise ValueError("input_encoding must be family or ordinal")
        names = tuple(self.transforms)
        allowed = numerical_transforms()
        if set(names) - set(allowed) or len(names) != len(set(names)):
            raise ValueError(f"Expected distinct transforms from {allowed}")
        object.__setattr__(self, "transforms", Choice(names))
        if not isfinite(self.outlier_threshold) or self.outlier_threshold <= 0:
            raise ValueError("outlier_threshold must be positive and finite")


@dataclass(frozen=True, kw_only=True)
class PostprocessingConfig:
    """Pool aligned class scores and decode a regression ensemble's quantile grid."""

    average_logits: bool = True
    temperature: float = 1.0
    trim_fraction: float = 0.0
    quantile_tails: str = "clip"
    member_reducer: str | None = None

    def __post_init__(self):
        if self.member_reducer is not None:
            if self.member_reducer not in member_reducers():
                raise ValueError(
                    f"Unknown member_reducer {self.member_reducer!r}. Register it before use."
                )
            if self.trim_fraction:
                raise ValueError(
                    "member_reducer replaces trim_fraction. Specify only one."
                )
        if type(self.average_logits) is not bool:
            raise ValueError("average_logits must be a boolean")
        if not isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError("temperature must be positive and finite")
        if not 0 <= self.trim_fraction < 0.5:
            raise ValueError("trim_fraction must be in [0, 0.5)")
        if self.quantile_tails not in ("clip", "exponential", "error"):
            raise ValueError("quantile_tails must be clip, exponential or error")


def _stage_options(key, value, kind):
    if isinstance(value, dict):
        return kind(**value)
    if value is not None and not isinstance(value, kind):
        raise TypeError(f"{key} must be a {kind.__name__} or a dictionary")
    return value


def context_output_defaults(context):
    """Resolve native pooling options before applying sparse output edits."""
    defaults = {}
    temperature = context.get("temperature", context.get("softmax_temperature"))
    if temperature is not None:
        defaults["temperature"] = temperature
    if context.get("average_logits") is not None:
        defaults["average_logits"] = context["average_logits"]
    return defaults


def processing_options(options):
    """Validate the feature and output policies consumed by native task heads."""
    return {
        key: _stage_options(key, options[key], kind)
        for key, kind in (
            ("preprocessing", PreprocessingConfig),
            ("postprocessing", PostprocessingConfig),
        )
        if key in options
    }


def _names(value):
    if isinstance(value, Sequential):
        value = value.steps
    if value is None:
        return ()
    if isinstance(value, str):
        return (value,)
    if not isinstance(value, (list, tuple)) or not all(
        isinstance(item, str) for item in value
    ):
        raise ValueError("Processing steps must be registered names")
    return tuple(value)


def _compact(names):
    if not names:
        return None
    return names[0] if len(names) == 1 else names


@dataclass(frozen=True, kw_only=True)
class ProcessingRecipe:
    """Independent table processing choices. Omitted stages keep family defaults.

    Sparse dictionaries preserve unspecified profile and checkpoint settings.
    Fitted state belongs to a table, so a recipe can be reused across models.
    """

    features: PreprocessingConfig | dict | None = None
    target: str | tuple[str, ...] | Sequential | None = None
    output: PostprocessingConfig | dict | None = None
    feature_steps: str | dict | tuple[str | Dispatch | dict, ...] | Sequential | Dispatch = ()
    output_steps: tuple[str, ...] | Sequential = ()
    members: dict | None = None

    @property
    def view_source(self):
        """Who selects the numerical views, independently of outer table steps."""
        return "shared" if self.features is not None else "family"

    def for_episode(self, *, seed=0):
        """Build a processor and decoder for the shared stages of this recipe."""
        from .decoding import TabOutputDecoder
        from .processing import TabProcessor

        if self.members:
            raise ValueError("Family member schedules require an estimator")
        config = _stage_options("output", self.output, PostprocessingConfig) or PostprocessingConfig()
        if config.quantile_tails != "clip":
            raise ValueError("Custom quantile tails require a distribution estimator")
        return (
            TabProcessor(
                feature_steps=self.feature_steps, preprocessing=self.features,
                target_transform=self.target, seed=seed,
            ),
            TabOutputDecoder(
                temperature=config.temperature, average_logits=config.average_logits,
                member_reducer=config.member_reducer, trim_fraction=config.trim_fraction,
                output_steps=self.output_steps,
            ),
        )

    def with_transforms(self, *names, source=None):
        """Edit the current numerical views or explicitly switch their source.

        Family names belong to the model's member schedule. Switching back to
        that schedule drops the shared feature policy, including its encoder.
        Outer processors, other member options and outputs are retained.
        """
        source = self.view_source if source is None else source
        if source == "family":
            return replace(self, features=None, members={**(self.members or {}), "transforms": names})
        if source != "shared":
            raise ValueError("Expected source='family' or 'shared'")
        members = dict(self.members or {})
        members.pop("transforms", None)
        return replace(self, members=members or None).with_features(transforms=names)

    def with_features(self, **changes):
        """Edit explicit input views, retaining the other preprocessing overrides."""
        if isinstance(self.features, PreprocessingConfig):
            return replace(self, features=replace(self.features, **changes))
        return replace(self, features={**(self.features or {}), **changes})

    def with_members(self, **changes):
        """Edit the native ensemble schedule without selecting a different encoder."""
        return replace(self, members={**(self.members or {}), **changes})

    def with_output(self, **changes):
        """Change individual pooling parameters, retaining other overrides."""
        current = self.output
        if isinstance(current, PostprocessingConfig):
            return replace(self, output=replace(current, **changes))
        return replace(self, output={**(current or {}), **changes})

    def steps(self, stage):
        """Ordered outer processors. The family owns member encoding and pooling."""
        if stage == "features":
            return self.feature_steps
        if stage == "target":
            return _names(self.target)
        if stage == "output":
            return self.output_steps
        raise ValueError("stage must be features, target or output")

    def _with_steps(self, stage, names):
        key = {
            "features": "feature_steps",
            "output": "output_steps",
            "target": "target",
        }[stage]
        return replace(self, **{key: _compact(names) if stage == "target" else names})

    def append(self, stage, *names):
        return self._with_steps(stage, self.steps(stage) + names)

    def prepend(self, stage, *names):
        return self._with_steps(stage, names + self.steps(stage))

    def replace_step(self, stage, index, name):
        """Replace one outer transform by position, including repeated steps."""
        names = list(self.steps(stage))
        names[index] = name
        return self._with_steps(stage, tuple(names))

    def remove(self, stage, name):
        """Remove the first matching occurrence without mutating the source recipe."""
        names = list(self.steps(stage))
        if stage == "features" and isinstance(name, (Dispatch, dict)):
            name, = feature_steps(name)
        names.remove(name)
        return self._with_steps(stage, tuple(names))

    @classmethod
    def from_options(cls, options):
        """Read sparse overrides without turning native defaults into explicit views."""
        return cls(
            members=options.get("member_options"),
            features=options.get("preprocessing"),
            target=options.get("target_transform"),
            output=options.get("postprocessing"),
            feature_steps=options.get("feature_transform"),
            output_steps=options.get("output_transform"),
        )

    def __post_init__(self):
        if self.members is not None:
            object.__setattr__(self, "members", member_options(self.members))
        object.__setattr__(self, "feature_steps", feature_steps(self.feature_steps))
        object.__setattr__(self, "output_steps", _names(self.output_steps))
        object.__setattr__(self, "target", _compact(_names(self.target)))
        validate_target_transform(self.target)
        validate_output_transform(self.output_steps)
        for key, kind in (
            ("features", PreprocessingConfig),
            ("output", PostprocessingConfig),
        ):
            value = getattr(self, key)
            _stage_options(key, value, kind)
            if isinstance(value, dict):
                object.__setattr__(self, key, deepcopy(value))


_MEMBER_TASK = {"class_shuffle": "classification", "target_transforms": "regression"}


def member_fields_for_task(fields, task):
    """Use the same task restrictions for catalog discovery and recipe validation."""
    return tuple(key for key in fields if _MEMBER_TASK.get(key, task) == task)


def member_options(values, task=None):
    if not isinstance(values, dict):
        raise TypeError("members must be a dictionary")
    unknown = values.keys() - {
        "transforms", "feature_shuffle", "outlier_threshold", "context_sampling", *_MEMBER_TASK
    }
    if unknown:
        raise ValueError(f"Unknown member settings: {sorted(unknown)}")
    values = values.copy()
    if "context_sampling" in values and values["context_sampling"] not in (*MEMBER_SAMPLING, "native", "shared"):
        raise ValueError(f"Unknown context_sampling: {values['context_sampling']!r}")
    if "outlier_threshold" in values:
        threshold = values["outlier_threshold"]
        if (
            isinstance(threshold, bool)
            or not isinstance(threshold, (int, float))
            or not isfinite(threshold)
            or threshold <= 0
        ):
            raise ValueError("outlier_threshold must be positive and finite")
        values["outlier_threshold"] = float(threshold)
    for key in ("transforms", "target_transforms"):
        if key in values:
            names = _names(values[key])
            if not names or not all(names):
                raise ValueError(f"Expected at least one member transform for {key}")
            values[key] = names
    for key in ("class_shuffle", "feature_shuffle"):
        if key in values and values[key] not in ("latin", "shift", "random", "none"):
            raise ValueError(f"Unsupported {key} method")
    if task is not None:
        for key, required in _MEMBER_TASK.items():
            if key in values and task != required:
                raise ValueError(f"{key} only applies to {required}")
    return values


def expand_processing(options, *, task=None):
    """Keep one flat representation for estimator configs and benchmark profiles."""
    options = options.copy()
    if "processing" in options:
        recipe = options.pop("processing")
        if isinstance(recipe, dict):
            recipe = ProcessingRecipe(**recipe)
        if not isinstance(recipe, ProcessingRecipe):
            raise TypeError("processing must be a ProcessingRecipe or a dictionary")
        for key, value in (
            ("feature_transform", _compact(recipe.feature_steps)),
            ("output_transform", _compact(recipe.output_steps)),
            ("member_options", recipe.members),
            ("preprocessing", recipe.features),
            ("target_transform", recipe.target),
            ("postprocessing", recipe.output),
        ):
            if value is not None:
                if key in options:
                    raise ValueError(f"Pass {key} only once, directly or in processing")
                options[key] = deepcopy(value)
    if options.get("member_options") is not None:
        options["member_options"] = member_options(options["member_options"], task)
    if "feature_transform" in options:
        options["feature_transform"] = _compact(feature_steps(options["feature_transform"]))
    for key in ("target_transform", "output_transform"):
        if key in options:
            options[key] = _compact(_names(options[key]))
    validate_target_transform(options.get("target_transform"), task)
    validate_output_transform(options.get("output_transform"))
    return options

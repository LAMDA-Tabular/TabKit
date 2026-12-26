"""Command-line overrides for the ordinary table inference recipe."""

import argparse
import json
from pathlib import Path

from tabkit import HubWeights, InferenceRecipe, attention_backends, load_plugin, resolve_inference_profile
from tabkit.catalog import canonical_name
from tabkit.inference.profiles import DEFAULT_PROFILE
from tabkit.nn._backends import FUSION_OPTIONS, operator_backends
from tabkit.nn.attention import FP8_QUERY_SCALING


def batch_size(value):
    if value == "auto":
        return value
    size = int(value)
    if size < 1:
        raise argparse.ArgumentTypeError("expected a positive batch size or auto")
    return size


def json_object(value):
    try:
        obj = json.loads(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    if not isinstance(obj, dict):
        raise argparse.ArgumentTypeError("expected a JSON object")
    return obj


def name_or_mapping(value):
    value = value.strip()
    return json_object(value) if value.startswith("{") else value


def attention_selection(value):
    choice = name_or_mapping(value)
    if isinstance(choice, dict) or choice in attention_backends():
        return choice
    raise argparse.ArgumentTypeError(f"expected one of {attention_backends()} or a layer-group mapping")


# Only forward explicit user choices. resolve_inference_profile owns defaults and model checks.
_OPTIONS = {
    "num_estimators": dict(type=int, help="Override the ensemble size"),
    "member_batch_size": dict(type=batch_size, help="Members per forward (integer or auto)"),
    "query_batch_size": dict(type=batch_size, help="Rows per prediction batch (integer or auto)"),
    "cache_device": dict(choices=("device", "cpu", "cpu_members")),
    "cache_content": dict(choices=("auto", "kv", "repr")),
    "cache_traversal": dict(choices=("query_first", "member_first")),
    "column_types": dict(choices=("model", "dtype", "category", "category_codes")),
    "attention_backend": dict(type=attention_selection, help="Name or JSON layer-group mapping"),
    "kv_cache_format": dict(type=name_or_mapping, help="Name or JSON layer-group mapping"),
    "fp8_min_context": dict(type=int),
    "fp8_query_scaling": dict(choices=FP8_QUERY_SCALING),
    "feature_transform": dict(action="append", type=name_or_mapping, help="Name or JSON step, repeatable"),
    "target_transform": dict(help="Regression target transform"),
    "output_transform": dict(help="Registered output transform"),
    **{key: dict(type=json_object, metavar="JSON") for key in (
        "preprocessing", "postprocessing", "context_selector", "member_options",
    )},
    **{key: dict(choices=operator_backends(key)) for key in FUSION_OPTIONS},
}


def add_model_options(parser):
    parser.add_argument("--model", "--model-name", help="Registered model name (default: Kumo-Small)")
    parser.add_argument("--plugin", action="append", default=[], help="Load a trusted installed TabKit plugin")
    sources = parser.add_mutually_exclusive_group()
    sources.add_argument("--pretrained-dir", type=Path, help="Local TabKit training export or estimator bundle")
    sources.add_argument("--weights-dir", type=Path, help="Local release weights")
    sources.add_argument("--hub-weights", type=json_object, help="HubWeights options as JSON")


def prepare_model(args):
    """Resolve explicitly requested plugins and the trained task before dataset selection."""
    if not args.plugin and args.pretrained_dir is None:
        return None
    if getattr(args, "backend", "native") != "native" or getattr(args, "model_class", None):
        raise ValueError("--plugin and --pretrained-dir require a registered native model")
    for name in args.plugin:
        load_plugin(name)
    if args.pretrained_dir is None:
        return None
    path = args.pretrained_dir.expanduser()
    if not any((path / file).is_file() for file in ("model.safetensors", "head/model.safetensors")):
        raise ValueError("--pretrained-dir requires a training export or bundle with weights")
    recipe = InferenceRecipe.from_pretrained(path)
    if args.model and canonical_name(args.model) != recipe.name:
        raise ValueError(f"Expected --model {recipe.name} for this export")
    args.model = recipe.name
    return recipe


def benchmark_profile(name, recipe, overrides, *, profile=None):
    if recipe is not None:
        return recipe.benchmark_profile(**overrides)
    return resolve_inference_profile(name, profile or DEFAULT_PROFILE, benchmark=True, **overrides)


def weight_options(args, recipe):
    if recipe is not None:
        return {"pretrained_dir": recipe.options["pretrained_dir"]}
    hub = getattr(args, "hub_weights", None)
    if hub is not None:
        if args.weights_dir:
            raise ValueError("Pass only one of --hub-weights and --weights-dir")
        try:
            HubWeights(**hub)
        except TypeError as exc:
            raise ValueError(f"Invalid --hub-weights: {exc}") from exc
        return {"weights": hub}
    if args.weights_dir:
        return {"weights": str(args.weights_dir.expanduser().absolute())}
    return {}


def add_inference_options(parser):
    group = parser.add_argument_group("Native inference overrides")
    for name, kwargs in _OPTIONS.items():
        group.add_argument("--" + name.replace("_", "-"), **kwargs)


def inference_overrides(args):
    return {key: value for key in _OPTIONS if (value := getattr(args, key, None)) is not None}

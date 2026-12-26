"""Command-line overrides for the ordinary table inference recipe."""

import argparse
import json

from tabkit import attention_backends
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


def add_inference_options(parser):
    group = parser.add_argument_group("Native inference overrides")
    for name, kwargs in _OPTIONS.items():
        group.add_argument("--" + name.replace("_", "-"), **kwargs)


def inference_overrides(args):
    return {key: value for key in _OPTIONS if (value := getattr(args, key, None)) is not None}

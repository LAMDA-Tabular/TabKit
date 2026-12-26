"""Member selection for the Nori 6M and 30M regressors."""

import json
from copy import deepcopy
from importlib.resources import files
from numbers import Integral
from pathlib import Path


def resolve_members(members, count):
    """Resolve a custom member list once, before ensemble planning or serialization."""
    if isinstance(members, (str, Path)):
        members = json.loads(Path(members).read_text(encoding="utf-8"))
    if not isinstance(members, list) or not members or not all(isinstance(m, dict) for m in members):
        raise ValueError("inference_members must contain a non-empty list of member configurations")
    if count is None:
        count = len(members)
    if not isinstance(count, Integral) or isinstance(count, bool) or not 1 <= count <= len(members):
        raise ValueError("num_estimators must be between 1 and the number of inference_members")
    return members, int(count)


def inference_members(config):
    """Give each fitted predictor its own mutable copy of the selected recipe."""
    members = config.inference_members
    if members is None and config.stored_inference is not None:
        members = config.stored_inference["members"]
    if members is None:
        members = json.loads(files(__package__).joinpath("default_inference.json").read_text(encoding="utf-8"))
    # A checkpoint may define a smaller ensemble than the bundled eight members.
    count = len(members) if config.inference_members is None and config.num_estimators == 8 else config.num_estimators
    if not members or count > len(members):
        raise ValueError("Nori requests more members than the inference recipe defines")
    selected = members[:count]
    if any((member.get("retrieval_config") or {}).get("use_retrieval") for member in selected):
        raise ValueError("Nori requires the full context. Remove retrieval_config.")
    return deepcopy(selected)

"""Member selection for the Nori 6M and 30M regressors."""

import json
from copy import deepcopy
from importlib.resources import files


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

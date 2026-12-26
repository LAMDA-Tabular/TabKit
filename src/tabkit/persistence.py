"""Portable inference bundles and explicit, private fitted-table snapshots."""

import hashlib
import json
import os
from dataclasses import asdict, is_dataclass
from importlib.metadata import version
from pathlib import Path
from platform import python_version
from tempfile import TemporaryDirectory

import torch

from .configuration import TabEstimatorConfig


_BUNDLE_FORMAT = "tabkit.bundle.v1"
HEAD_FILES = ("config.json", "model.safetensors")
MANIFEST_NAME = "inference.json"
_BUNDLE_CONTENTS = ("config.json", *(f"head/{name}" for name in HEAD_FILES))
ESTIMATOR_FILES = (*_BUNDLE_CONTENTS, MANIFEST_NAME)


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _json_default(value):
    if is_dataclass(value):
        return asdict(value)
    if isinstance(value, torch.dtype):
        return str(value).removeprefix("torch.")
    raise TypeError(f"Cannot save a recipe value of type {type(value).__name__}")


def _write_manifest(model, path):
    from . import __version__

    recipe = model.recipe
    # Record the observed plan for auditing. Replay the policy, not the old GPU budget.
    record = {
        "format": _BUNDLE_FORMAT,
        "model": recipe.name,
        "task": recipe.task,
        "versions": {
            "tabkit": __version__,
            "python": python_version(),
            **{
                pkg: version(pkg)
                for pkg in ("torch", "numpy", "pandas", "scikit-learn")
            },
        },
        "execution": recipe.execution,
        "processing": recipe.processing,
        "sha256": {name: _digest(path / name) for name in _BUNDLE_CONTENTS},
    }
    (path / MANIFEST_NAME).write_text(
        json.dumps(record, default=_json_default, indent=2, allow_nan=False) + "\n",
        encoding="utf8",
    )


def verify_bundle(directory):
    """Validate a local or downloaded package without loading tensors or custom code."""
    path = Path(directory)
    manifest = path / MANIFEST_NAME
    if not manifest.is_file():
        return None
    record = json.loads(manifest.read_text(encoding="utf8"))
    if record.get("format") != _BUNDLE_FORMAT:
        raise ValueError("Unsupported inference bundle format")
    for name in _BUNDLE_CONTENTS:
        file = path / name
        if not file.is_file() or _digest(file) != record.get("sha256", {}).get(name):
            raise ValueError(f"Missing or mismatched bundle file: {name}")
    return record


def save_estimator(model, directory):
    """Keep the original task and user options alongside the native tensor checkpoint."""
    from .catalog import canonical_name
    from .inference.recipe import portable_options

    if model.backend_ is None:
        raise RuntimeError("Fit the estimator to select and load its weights first")
    name = canonical_name(model.options.get("model_name", model.model_name))
    options = portable_options(name, model.options)
    # Capture the original base profile, before sparse edits and per-device planning.
    # The head contains the exact weights and its full, task-specific configuration.
    options["frozen_profile"] = model.backend_.defaults
    options["num_estimators"] = model.backend_.head.config.num_estimators
    options["random_state"] = model.backend_.seed
    # A single snapshot always represents one task head. Its upstream file and
    # optional sidecars need not be present on the machine that loads the bundle.
    config = TabEstimatorConfig(name=name, task=model.task, options=options)
    path = Path(directory)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise FileExistsError("Choose a new or empty directory for an estimator bundle")
    with TemporaryDirectory(dir=path.parent) as scratch:
        # Estimator bundles own a separate fitted-table recipe.
        model.backend_.head.save_pretrained(
            Path(scratch) / "head", processing_class=None, output_decoder=None, inference_recipe=None
        )
        config.save_pretrained(scratch)
        _write_manifest(model, Path(scratch))
        os.replace(scratch, path)


def save_fitted(model, path):
    """Write a self-contained trusted snapshot, including private support state."""
    if model.backend_ is None:
        raise RuntimeError("Fit the estimator before saving a fitted table")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as scratch:
        tmp = Path(scratch) / "table.pt"
        torch.save({"format": "tabkit.fitted.v1", "model": model}, tmp)
        os.replace(tmp, path)


def load_fitted(path, *, trusted=False):
    """Restore a trusted, same-environment snapshot. Never called by from_pretrained."""
    from .estimator import TabEstimator

    if trusted is not True:
        raise ValueError(
            "Fitted snapshots use pickle. Pass trusted=True only for a trusted file."
        )
    data = torch.load(path, weights_only=False)
    if not isinstance(data, dict) or data.get("format") != "tabkit.fitted.v1":
        raise ValueError("Expected a fitted TabKit snapshot")
    model = data["model"]
    if not isinstance(model, TabEstimator) or model.backend_ is None:
        raise ValueError("Missing fitted table")
    return model

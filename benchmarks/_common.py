"""Shared on-disk records. Each benchmark owns its metrics, splits and timing boundaries."""

import json
import math
import platform
from importlib.metadata import PackageNotFoundError, version


def optional_version(package):
    try:
        return version(package)
    except PackageNotFoundError:
        return None


def run_metadata(benchmark, model, datasets, *, subset, protocol, backend="native", num_splits=None):
    import torch

    from tabkit import __version__
    from tabkit.catalog import canonical_name
    from tabkit.inference.profiles import DEFAULT_PROFILE

    try:
        model = canonical_name(model)
    except ValueError:
        pass  # An upstream-only model or a custom adapter may be outside the catalog.
    return {
        "benchmark": benchmark,
        "model": model,
        "backend": backend,
        "profile": DEFAULT_PROFILE if backend == "native" else "official",
        "subset": subset,
        "evaluation_protocol": protocol,
        "datasets": list(datasets),
        "num_splits": len(datasets) if num_splits is None else num_splits,
        "tabkit": __version__,
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        "triton": optional_version("triton"),
    }


def timing(fit_seconds, predict_seconds, train_rows, test_rows):
    """Use the row denominators prescribed by the suite, independent of the validation set."""
    return {
        "time_train_s": fit_seconds,
        "time_infer_s": predict_seconds,
        "fit_s_1k": fit_seconds * 1000 / train_rows,
        "infer_s_1k": predict_seconds * 1000 / test_rows,
    }


def timing_totals(fit_seconds, infer_seconds):
    """Sum measured seconds over completed splits, before any row normalization."""
    return {"fit_total_s": math.fsum(fit_seconds), "infer_total_s": math.fsum(infer_seconds)}


def write_json(path, data):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def read_run(directory):
    return json.loads((directory / "run.json").read_text(encoding="utf-8"))


def write_scores(directory, run, rows):
    import pandas as pd

    # Diagnostic columns can differ across tasks. Keep full precision for paired scoring.
    keys = ("benchmark", "model", "backend", "evaluation_protocol")
    identity = {key: run[key] for key in keys}
    tmp = directory / "scores.csv.tmp"
    pd.DataFrame([{**identity, **row} for row in rows]).to_csv(tmp, index=False)
    tmp.replace(directory / "scores.csv")

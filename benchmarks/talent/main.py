"""Evaluate native table estimators on fixed TALENT splits."""

import argparse
import csv
import json
import math
import sys
import traceback
from contextlib import redirect_stdout
from datetime import datetime
from pathlib import Path

from benchmarks._common import run_metadata, timing, write_json, write_scores
from benchmarks._inference import add_inference_options, inference_overrides

EXAMPLES = ("bank", "mfeat-factors", "cpu_act")
SUBSETS = ("examples", "tiny-diversity", "tiny-consistency", "full")


def select_datasets(subset="examples", datasets=None):
    """Use the published IDs, independent of the directories present on this machine."""
    if datasets:
        if len(set(datasets)) != len(datasets) or any(
            not name or Path(name).name != name or name == ".." for name in datasets
        ):
            raise ValueError("Pass unique dataset names, without directory components")
        return list(datasets)
    if subset == "examples":
        return list(EXAMPLES)
    if subset not in SUBSETS:
        raise ValueError(f"Unknown subset {subset!r}")
    with Path(__file__).with_name("datasets.csv").open(encoding="utf-8") as stream:
        return [
            row["dataset"]
            for row in csv.DictReader(stream)
            if subset == "full" or row[subset] == "1"
        ]


def _evaluate(method, dataset, root, directory, *, config, device, seed_num, tune_threshold):
    import TALENT
    from TALENT.model.lib.data import get_dataset

    train_val, test, info = get_dataset(dataset, str(root))
    task = info["task_type"]
    n_train, n_val = (len(train_val[2][key]) for key in ("train", "val"))
    n_test = len(test[2]["test"])
    result = TALENT.run(
        method,
        train_val,
        test,
        info,
        dataset=dataset,
        dataset_path=str(root),
        config=config,
        device=device,
        seed_num=seed_num,
        tune=False,
        tune_threshold=tune_threshold,
        save_path=str(directory),
    )
    metric = "RMSE" if task == "regression" else "Accuracy"
    index = result.metric_names.index(metric)
    seeds = []
    for seed in result.per_seed:
        if task == "binclass" and tune_threshold and seed["threshold"] is None:
            raise RuntimeError("TALENT did not find a validation threshold")
        seeds.append(
            {
                "seed": seed["seed"],
                "threshold": seed["threshold"],
                "metrics": {
                    key: val if math.isfinite(val) else None
                    for key, val in zip(seed["metric_names"], seed["metrics"], strict=True)
                },
                "time_train_s": seed["fit_time"],
                "time_infer_s": seed["predict_time"],
            }
        )
    return {
        "dataset": dataset,
        "task": task,
        "n_train": n_train,
        "n_val": n_val,
        "n_test": n_test,
        "metric": metric,
        "score": result.metrics_mean[index],
        "std": result.metrics_std[index],
        **timing(result.fit_time, result.predict_time, n_train, n_test),
        "per_seed": seeds,
    }


def _run_dataset(method, dataset, root, directory, options):
    path = directory / "result.json"
    if path.is_file():
        return json.loads(path.read_text())
    directory.mkdir(parents=True, exist_ok=True)
    # TALENT prints both untuned test metrics and validation metrics as "Test".
    with (directory / "talent.log").open("w", encoding="utf-8") as log, redirect_stdout(log):
        try:
            record = _evaluate(method, dataset, root, directory, **options)
            write_json(path, record)
            return record
        except Exception:
            traceback.print_exc(file=log)
            raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Kumo-Small")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--subset", choices=SUBSETS, default="examples")
    source.add_argument("--datasets", nargs="+", metavar="NAME")
    parser.add_argument("--list-datasets", action="store_true")
    parser.add_argument(
        "--dataset-path", type=Path, help="Root containing one directory per dataset"
    )
    parser.add_argument(
        "--output", "--output-dir", type=Path, help="Reuse this directory to resume the same run"
    )
    parser.add_argument("--seed-num", type=int, default=1, help="Run seeds 0 through N-1")
    parser.add_argument("--device", help="Default: CUDA if available, otherwise CPU")
    parser.add_argument("--weights-dir", type=Path, help="Local checkpoints for the selected model")
    parser.add_argument("--n-jobs", type=int)
    add_inference_options(parser)
    parser.add_argument(
        "--tune-threshold",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Select a binary threshold by validation F1 (TALENT default)",
    )
    args = parser.parse_args(argv)
    try:
        names = select_datasets(args.subset, args.datasets)
    except ValueError as exc:
        parser.error(str(exc))
    if args.list_datasets:
        print(*names, sep="\n")
        return
    if any(n is not None and n < 1 for n in (args.seed_num, args.n_jobs, args.num_estimators)):
        parser.error("Seed count, thread count and ensemble size must be positive")
    root = (args.dataset_path or Path("../TALENT/example_datasets")).expanduser().resolve()
    missing = [d for d in names if not (root / d / "info.json").is_file()]
    if missing:
        parser.error(
            f"Missing {len(missing)} datasets under {root} ({', '.join(missing[:5])}). "
            "Pass --dataset-path pointing to the extracted TALENT data directory."
        )

    try:
        import TALENT
    except ModuleNotFoundError as error:
        if error.name != "TALENT":
            raise
        parser.error("Install the talent-benchmark dependency group or your local TALENT checkout")
    import torch

    from tabkit import resolve_inference_profile
    from tabkit.catalog import canonical_name
    from tabkit.integrations.talent import register_talent_method

    method = register_talent_method()
    try:
        name = canonical_name(args.model)
        overrides = inference_overrides(args)
        profile = resolve_inference_profile(name, benchmark=True, **overrides)
    except ValueError as exc:
        parser.error(str(exc))
    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    config = {"general": {"model_name": name}, "model": overrides}
    if args.n_jobs:
        config["model"]["n_jobs"] = args.n_jobs
    if args.weights_dir:
        config["model"]["weights"] = str(args.weights_dir.expanduser().resolve())
    output = args.output or Path("results/talent") / name / datetime.now().strftime(
        "%Y%m%d-%H%M%S"
    )
    output.mkdir(parents=True, exist_ok=True)
    options = dict(
        config=config, device=device, seed_num=args.seed_num, tune_threshold=args.tune_threshold
    )
    settings = run_metadata(
        "talent", name, names, subset="custom" if args.datasets else args.subset, protocol="fixed-split"
    )
    settings.update(options, dataset_path=str(root), resolved_profile=profile, talent=TALENT.__version__)
    manifest = output / "run.json"
    if not manifest.exists() and any(output.iterdir()):
        parser.error(f"{output} is not an empty directory or a previous TALENT run")
    if manifest.exists() and json.loads(manifest.read_text()) != json.loads(json.dumps(settings)):
        parser.error(f"{output} contains a different run. Choose another --output.")
    write_json(manifest, settings)
    print(f"Running {name} on {len(names)} datasets in {output}", flush=True)

    rows, failed = [], []
    for dataset in names:
        try:
            record = _run_dataset(method, dataset, root, output / dataset, options)
            rows.append({k: v for k, v in record.items() if k != "per_seed"})
            print(
                f"{dataset}  {record['metric']} {record['score']:.5f}  "
                f"Fit {record['fit_s_1k']:.3f}  Infer {record['infer_s_1k']:.3f} s/1k",
                flush=True,
            )
        except Exception as exc:
            failed.append(dataset)
            print(f"{dataset} failed ({type(exc).__name__}) {exc}", file=sys.stderr, flush=True)
    if rows:
        write_scores(output, settings, rows)
    if failed:
        raise SystemExit(f"Failed {len(failed)}/{len(names)} datasets: {', '.join(failed)}")


if __name__ == "__main__":
    main()

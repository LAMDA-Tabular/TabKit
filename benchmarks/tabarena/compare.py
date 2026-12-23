"""Pair current TabArena or BeyondArena runs by split, metric and row counts."""

import argparse
from pathlib import Path

import pandas as pd

from benchmarks._common import read_run


def compare(native_dir, reference_dir, *, exclude_datasets=()):
    directories = (native_dir, reference_dir)
    native, reference = map(read_run, directories)
    arena = native["benchmark"]
    if arena not in {"tabarena", "beyondarena"} or reference["benchmark"] != arena:
        raise ValueError("Paired runs must use the same arena")
    if arena == "tabarena" and native.get("subset", "lite") != reference.get("subset", "lite"):
        raise ValueError("Paired runs must use the same TabArena subset")
    protocol = native["evaluation_protocol"]
    if not protocol or reference["evaluation_protocol"] != protocol:
        raise ValueError("Paired runs must use the same evaluation protocol")

    splits = ["dataset", "repeat", "fold"]
    keys = splits.copy()
    if arena == "beyondarena" or native.get("subset") == "full":
        keys.append("split")
    keys.extend(["metric", "n_train", "n_test"])
    metrics = ["metric_error", "time_train_s", "time_infer_s", "fit_s_1k", "infer_s_1k"]
    if protocol != "no-cv":
        metrics.append("metric_error_val")
    tables = []
    for directory in directories:
        table = pd.read_csv(directory / "scores.csv", float_precision="round_trip")[keys + metrics]
        if table.duplicated(splits).any():
            raise ValueError(f"Duplicate scored split in {directory}")
        tables.append(table)
    if exclude_datasets:
        present = set(tables[0]["dataset"]) | set(tables[1]["dataset"])
        if unknown := set(exclude_datasets) - present:
            raise ValueError(f"Unknown excluded datasets: {sorted(unknown)}")
        tables = [table.loc[~table["dataset"].isin(exclude_datasets)] for table in tables]
    comparison = tables[0].merge(
        tables[1],
        on=keys,
        how="outer",
        validate="one_to_one",
        indicator=True,
        suffixes=("_native", "_reference"),
    )
    if comparison.empty or (comparison.pop("_merge") != "both").any():
        raise ValueError(
            "Both runs must contain the same nonempty set of scored splits"
        )
    comparison["error_delta"] = (
        comparison.metric_error_native - comparison.metric_error_reference
    )
    comparison["evaluation_protocol"] = protocol
    return comparison


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native_dir", type=Path)
    parser.add_argument("reference_dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--exclude-dataset", action="append", default=[], metavar="DATASET")
    args = parser.parse_args()
    compare(
        args.native_dir, args.reference_dir, exclude_datasets=args.exclude_dataset,
    ).to_csv(args.output, index=False)

"""Score a run with its official arena context, or replace paired Lite entries in a pinned snapshot."""

import argparse
import hashlib
import json
import lzma
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd
from tabarena.caching import CacheConfig
from tabarena.contexts import BeyondArenaContext, TabArenaContext

from benchmarks._common import read_run, timing_totals, write_json
from benchmarks.tabarena.suites import task_subset


# Keep a single opponent pool for fixed-snapshot Lite comparisons.
SNAPSHOT = "7b402dbd9e32a23e3f1cf463e7aef5a350469bf1"
PAGES_SHA256 = "fa1fa64835da87c45e0c2fed292590f13de13adb3180e2734aa26b0b41809e8d"
METHOD_COUNT = 117
PUBLISHED_NAMES = {
    "Kumo-Small": "Kumo-Tabular-Small",
    "Kumo-Medium": "Kumo-Tabular-Medium",
    "Kumo-Large": "Kumo-Tabular",
    "Causilo-1.5": "Causilo 1.5",
    "RefineICL-2": "RefineICLV2",
}
PAGE = "entrants_models/imputation_yes/splits_lite/tasks_all/datasets_all/per_dataset_explorer.html"
CALIBRATION = "RandomForest (default)"


def _snapshot_points(database, snapshot, method_count):
    with closing(sqlite3.connect(f"{database.resolve().as_uri()}?mode=ro", uri=True)) as conn:
        (chunk_ids,) = conn.execute("SELECT chunks FROM page WHERE path = ?", (PAGE,)).fetchone()
        streams = {}
        chunks = []
        for chunk_id in chunk_ids.split():
            stream, start, length = conn.execute(
                "SELECT stream, start, length FROM chunk WHERE id = ?", (int(chunk_id),)
            ).fetchone()
            if stream not in streams:
                (compressed,) = conn.execute("SELECT data FROM stream WHERE id = ?", (stream,)).fetchone()
                streams[stream] = lzma.decompress(compressed)
            chunks.append(streams[stream][start : start + length])
    page = b"".join(chunks).decode("utf-8")
    decoder = json.JSONDecoder()
    config = decoder.raw_decode(page.split("const CONFIG = ", 1)[1])[0]
    points = decoder.raw_decode(page.split("const POINTS = ", 1)[1])[0]
    if len(config["datasets"]) != 51 or any(dataset["splits"] != 1 for dataset in config["datasets"]):
        raise ValueError("Expected 51 single-split Lite datasets")

    rows = []
    for point in points:
        dataset = config["datasets"][point["d"]]
        method = config["methods"][point["m"]]["name"].replace(" + ensemble)", " + ensembled)")
        rows.append({
            "dataset": dataset["key"], "fold": 0, "method": method,
            "metric_error": point["e"], "source_rank": point["r"],
            "time_train_s": point["t"], "time_infer_s": point["it"],
            "metric": dataset["metric"], "problem_type": dataset["task"],
            "ta_name": method, "ta_suite": snapshot,
        })
    data = pd.DataFrame(rows)
    if data.duplicated(["dataset", "method"]).any() or data.method.nunique() != method_count:
        raise ValueError(f"Expected one record per observed dataset and method for {method_count} methods")
    return data


def _restore_ranks(data):
    # The explorer rounds errors for display but also retains the observed per-split rank.
    # Restore the order within a rounded tie without changing the published score precision.
    rounded_ties = data.duplicated(["dataset", "metric_error"], keep=False)
    for (_, error), tied in data.loc[rounded_ties].groupby(["dataset", "metric_error"]):
        for _, records in tied.groupby("source_rank"):
            data.loc[records.index, "metric_error"] = error
            error = np.nextafter(error, np.inf)
    ranks = data.groupby("dataset").metric_error.rank()
    if not ranks.eq(data.source_rank).all():
        raise ValueError("Could not recover the snapshot's observed per-dataset ranks")


def _leaderboard(context, data):
    result = context.leaderboard(
        ta_results=data, subset="lite", folds=[0], fillna=CALIBRATION,
        calibration_method=CALIBRATION, verbose=False,
        leaderboard_kwargs={"elo_kwargs": {
            "calibration_framework": CALIBRATION, "calibration_elo": 1000,
            "BOOTSTRAP_ROUNDS": 0, "include_quantiles": False, "round_decimals": 4,
        }},
    ).set_index("method")
    if len(result) != data.method.nunique() or result.loc[CALIBRATION, "elo"] != 1000:
        raise ValueError("Leaderboard entrant count or calibration differs from the snapshot")
    result["elo_rank"] = result.elo.rank(ascending=False, method="min").astype(int)
    return result


def _summarize_pair(context, data, directory, model):
    paired = pd.read_csv(directory / f"{model}-paired.csv", float_precision="round_trip")
    if paired.duplicated("dataset").any() or not paired[["repeat", "fold"]].eq(0).all().all():
        raise ValueError(f"{model}: the pinned snapshot accepts only TabArena-Lite r0f0 pairs")
    paired = paired.set_index("dataset")
    name = PUBLISHED_NAMES.get(model, model)
    method = f"{name} (default)"
    # These releases postdate the snapshot. Keep all original opponents.
    if name in {"EXAONE-Tabular-1.5", "RefineICLV2"} and method not in data.method.values:
        tasks = data.loc[data.method.eq(CALIBRATION)].assign(method=method, ta_name=method)
        data = pd.concat([data, tasks], ignore_index=True)
    target = data.method.eq(method)
    if (
        set(paired.index) != set(data.dataset)
        or set(paired.index) != set(data.loc[target, "dataset"])
    ):
        raise ValueError(f"{model}: paired output and snapshot must cover the same 51 r0f0 splits")

    protocol = paired["evaluation_protocol"].iloc[0]
    if protocol not in {"8-fold-bag-refit", "no-cv"} or not paired["evaluation_protocol"].eq(protocol).all():
        raise ValueError(f"{model}: inconsistent or unsupported evaluation protocol")

    results = {}
    for side in ("native", "reference"):
        replaced = data.copy()
        for field in ("metric_error", "time_train_s", "time_infer_s"):
            values = replaced.loc[target, "dataset"].map(paired[f"{field}_{side}"])
            if not np.isfinite(values).all():
                raise ValueError(f"{model}: missing or non-finite {side} {field}")
            replaced.loc[target, field] = values
        result = _leaderboard(context, replaced).loc[method]
        results[side] = {
            "elo": float(result.elo),
            "elo_rank": int(result.elo_rank),
            "entrants": data.method.nunique(),
            "fit_s_1k": float(paired[f"fit_s_1k_{side}"].median()),
            "infer_s_1k": float(paired[f"infer_s_1k_{side}"].median()),
            **timing_totals(paired[f"time_train_s_{side}"], paired[f"time_infer_s_{side}"]),
        }

    return {"paired_splits": len(paired), "evaluation_protocol": protocol, **results}


def evaluate_snapshot(args):
    """Replace one model at a time, preserving all other entrants and the Elo anchor."""
    with args.pages.open("rb") as pages:
        fingerprint = hashlib.file_digest(pages, "sha256").hexdigest()
    if fingerprint != PAGES_SHA256:
        raise ValueError("Use the pinned pages.sqlite and leaderboard from benchmarks/tabarena/README.md")
    data = _snapshot_points(args.pages, SNAPSHOT, METHOD_COUNT)
    _restore_ranks(data)
    published = pd.read_csv(args.leaderboard)
    published["method"] = published.Model.str.split("](", regex=False).str[0].str.removeprefix("[")
    if set(published.method) != set(data.method) or published.method.duplicated().any():
        raise ValueError("Website leaderboard and per-dataset explorer entrants differ")

    context = TabArenaContext()
    baseline = _leaderboard(context, data)
    published_key = next(column for column in published if column.startswith("Elo ["))
    baseline["published_elo"] = published.set_index("method")[published_key]
    baseline_delta = (baseline.elo - baseline.published_elo).abs()
    baseline[["elo", "published_elo", "elo_rank", "imputed"]].to_csv(args.results / "reference-elo.csv")
    data.to_parquet(args.results / "reference-observed-r0f0.parquet", index=False)
    summary = {
        "snapshot": SNAPSHOT,
        "pages_sha256": fingerprint,
        "single_model_entrants": len(baseline),
        "datasets": int(data.dataset.nunique()),
        "observed_splits": len(data),
        "imputed_splits": int(len(baseline) * data.dataset.nunique() - len(data)),
        "calibration": {"method": CALIBRATION, "elo": 1000},
        "max_abs_delta_from_published_rounded_elo": float(baseline_delta.max()),
        "models": {
            model: _summarize_pair(context, data, args.results, model) for model in args.model
        },
    }
    write_json(args.results / "lite-summary.json", summary)
    print(pd.DataFrame([
        {"model": model, "backend": side, **record[side]}
        for model, record in summary["models"].items()
        for side in ("native", "reference")
    ]).to_string(index=False))


def _evaluation_grid(ctx, env):
    """Keep the whole TabArena scope available to check coverage before scoring."""
    if env["benchmark"] == "beyondarena":
        selected = ctx.task_metadata_collection.subset_tasks(
            subset=env["predicates"], predicates=ctx.subset_predicates, dataset_names=env["datasets"],
        )
    else:
        selected = ctx.task_metadata_collection.subset_tasks(
            task_subset("tabarena", env["subset"], []), predicates=ctx.subset_predicates
        )
    return selected.task_grid()


def comparison_rows(ctx, env, scores, *, grid=None):
    """Align with the official task grid before asking the context to calculate the leaderboard."""
    arena = env["benchmark"]
    beyond = arena == "beyondarena"
    protocol = ctx.validation_protocol.key() if beyond else "8-fold-bag-refit"
    actual_protocol = env.get("evaluation_protocol")
    no_cv = beyond and actual_protocol == "no-cv"
    if not no_cv and actual_protocol != protocol:
        raise ValueError(f"Unsupported {arena} evaluation protocol {actual_protocol!r}")
    if "evaluation_protocol" in scores and not scores["evaluation_protocol"].eq(actual_protocol).all():
        raise ValueError("Scores and run metadata must use the same evaluation protocol")
    if grid is None:
        grid = _evaluation_grid(ctx, env)
    grid = grid[grid.dataset.isin(env["datasets"])]
    # Arena leaderboards call the flattened split number "fold", including repeat offsets.
    keys = ["dataset", "repeat", "fold"]
    if beyond or "split" in scores:
        keys.append("split")
    actual = scores[keys]
    if (
        len(actual) != env["num_splits"]
        or actual.duplicated().any()
        or set(grid.dataset) != set(env["datasets"])
        or set(actual.itertuples(index=False, name=None)) != set(grid[keys].itertuples(index=False, name=None))
    ):
        raise ValueError(f"Scores must cover every selected {arena} split exactly once")
    metrics = ["metric_error", "time_train_s", "time_infer_s"]
    if not no_cv:
        metrics.append("metric_error_val")
    if not np.isfinite(scores[metrics].to_numpy()).all():
        raise ValueError("Scores contain missing or non-finite errors or times")
    rows = scores[[*keys, "metric", *metrics]].merge(
        grid[["dataset", "repeat", "fold", "split", "problem_type"]], on=keys, validate="one_to_one"
    )
    label = f"{env['backend']} no-cv" if no_cv else env["backend"]
    name = f"[Local {label}] {env['model']}"
    rows = rows.drop(columns=["repeat", "fold"]).rename(columns={"split": "fold"})
    return rows.assign(method=name, method_type="baseline", ta_name=name, ta_suite="local", imputed=False)


def evaluate_run(directory, cache_root):
    env = read_run(directory)
    arena = env["benchmark"]
    if arena not in ("tabarena", "beyondarena"):
        raise ValueError("Expected a TabArena or BeyondArena run")
    cache = CacheConfig.from_root(cache_root, huggingface=None)
    if arena == "beyondarena":
        ctx = BeyondArenaContext(backend="native", cache_config=cache)
    else:
        ctx = TabArenaContext(cache_config=cache)
    scores = pd.read_csv(directory / "scores.csv", float_precision="round_trip")
    grid = _evaluation_grid(ctx, env)
    rows = comparison_rows(ctx, env, scores, grid=grid)
    if arena == "tabarena" and len(rows) != len(grid):
        label = "Lite" if env["subset"] == "lite" else "Full"
        print(f"TabArena-{label} subset ({len(rows)}/{len(grid)}). Elo requires a complete {label} run.")
        columns = ["dataset", "repeat", "fold", "metric", "metric_error", "fit_s_1k", "infer_s_1k"]
        print(scores[columns].to_string(index=False))
        return
    scope = {}
    if arena == "tabarena" and env["subset"] == "lite":
        scope = {"subset": "lite", "folds": [0]}
    board = ctx.leaderboard(new_results=rows, only_valid_tasks=True, verbose=False, **scope)
    local = board.method == rows.method.iloc[0]
    if local.sum() != 1:
        raise ValueError("Expected one local entry in the leaderboard")
    totals = timing_totals(scores.time_train_s, scores.time_infer_s)
    for key, value in totals.items():
        board.loc[local, key] = value
    board.to_csv(directory / "leaderboard.csv", index=False)
    print(f"{arena} {env['subset']} | {rows.dataset.nunique()} datasets | {len(rows)} splits")
    columns = ["method", "elo", "median_time_train_s_per_1K", "median_time_infer_s_per_1K", *totals]
    print(board.loc[local, columns].to_string(index=False))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, nargs="?", help="One completed run, including BeyondArena --no-cv")
    parser.add_argument("--cache-root", type=Path, help="Arena cache for the current baseline results")
    snapshot = parser.add_argument_group("Fixed TabArena-Lite comparison")
    snapshot.add_argument("--results", type=Path, help="Directory containing MODEL-paired.csv files")
    snapshot.add_argument("--model", nargs="+")
    snapshot.add_argument("--pages", type=Path)
    snapshot.add_argument("--leaderboard", type=Path)
    args = parser.parse_args(argv)
    fixed = (args.results, args.model, args.pages, args.leaderboard)
    if args.run and args.cache_root and not any(fixed):
        evaluate_run(args.run, args.cache_root)
    elif all(fixed) and not (args.run or args.cache_root):
        evaluate_snapshot(args)
    else:
        parser.error("Pass RUN --cache-root or all of --results --model --pages --leaderboard")


if __name__ == "__main__":
    main()

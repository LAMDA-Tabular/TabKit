"""Run TabArena v0.1 Lite, Full or BeyondArena through the official benchmark contexts."""

import argparse
import gc
import json
import os
from contextlib import contextmanager, nullcontext
from pathlib import Path
from time import perf_counter

import torch
from autogluon.core.utils.exceptions import TimeLimitExceeded
from tabarena.contexts import BeyondArenaContext, TabArenaContext

from benchmarks._common import timing_totals, write_json, write_scores
from benchmarks._inference import add_inference_options, add_model_options, batch_size, prepare_model
from benchmarks.tabarena.models import benchmark_model, official_adapter_report
from benchmarks.tabarena.records import (
    describe_run,
    mean_split_sizes,
    record_diagnostics,
    resume_scores,
    score_row,
)
from benchmarks.tabarena.suites import (
    BEYONDARENA_DATASETS,
    BEYONDARENA_SUBSETS,
    DEFAULT_DATASETS,
    TABARENA_SUBSETS,
    build_jobs,
    dataset_listing,
    make_cache_config,
    select_datasets,
    split_index,
    task_subset,
)
from tabkit import list_models, record_inference


def dataset_time_limit(value):
    name, _, seconds = value.partition("=")
    if not name or not seconds.isascii() or not seconds.isdecimal() or int(seconds) < 1:
        raise argparse.ArgumentTypeError("expected DATASET=SECONDS with positive integer seconds")
    return name, int(seconds)


def argument_parser(*, suite=None):
    prog = f"tabkit benchmark --suite {suite}" if suite else None
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    if suite:
        arena, subset = suite.split("-", 1)
        parser.set_defaults(arena=arena, subset=subset)
    else:
        parser.add_argument("--arena", choices=("tabarena", "beyondarena"), default="tabarena")
        parser.add_argument(
            "--subset", choices=sorted(set(TABARENA_SUBSETS) | BEYONDARENA_SUBSETS.keys()), default="lite",
            help="TabArena: lite (r0f0) or full (all repeats and folds, alias all). "
                 "BeyondArena: lite, quickstart, core2k or all. Default: lite.",
        )
    parser.add_argument("--filter", action="append", default=[], help="Additional BeyondArena predicate")
    parser.add_argument("--list-datasets", action="store_true", help="List tasks without fetching data")
    parser.add_argument("--list-official-adapters", nargs="*", metavar="MODEL")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--all-datasets", action="store_true", help="All supported tasks in the subset")
    selection.add_argument("--datasets", nargs="+", help="Names or task IDs (default: four examples)")
    parser.add_argument("--cache-root", type=Path)
    parser.add_argument("--openml-cache-dir", type=Path)
    parser.add_argument("--output", "--output-dir", type=Path)
    parser.add_argument("--backend", choices=("native", "official"), default="native")
    add_model_options(parser)
    parser.add_argument("--model-class", help="Custom NativeTabArenaModel subclass as module:Class")
    parser.add_argument(
        "--no-cv", action="store_true", help="Skip inner validation and fit once per outer split in either arena"
    )
    parser.add_argument("--official-batch-size", type=int, help="Batch limit for supported upstream adapters")
    parser.add_argument("--validation-query-batch-size", type=batch_size)
    parser.add_argument("--memory-budget-gib", type=float)
    parser.add_argument("--embed-weights", action="store_true")
    parser.add_argument("--no-share-weights", action="store_true")
    parser.add_argument(
        "--extra-warmup", action="store_true",
        help="Also warm up model-specific synthetic shapes on CUDA (native adapters with a warmup hook)",
    )
    parser.add_argument("--compile", action="store_true", help="Compile native prediction tensor regions")
    parser.add_argument("--compile-dynamic", choices=("all", "rows", "static"))
    parser.add_argument("--fail-on-recompile", action="store_true")
    parser.add_argument("--strict-attention", action="store_true", help="Reject registered attention fallback")
    parser.add_argument("--dataset-time-limit", type=dataset_time_limit, action="append", default=[],
                        metavar="DATASET=SECONDS")
    recovery = parser.add_argument_group("TabArena recovery")
    recovery.add_argument("--resume", action="store_true", help="Reuse matching completed splits")
    recovery.add_argument("--continue-on-error", action="store_true", help="Log fit timeouts or CUDA OOM and continue")
    recovery.add_argument("--defer-datasets", nargs="+", default=[], help="Leave datasets for a subsequent resume")
    add_inference_options(parser)
    return parser


def select_tasks(args, *, recipe=None):
    beyond = args.arena == "beyondarena"
    if beyond and (args.resume or args.continue_on_error or args.defer_datasets):
        raise ValueError("Recovery options apply to TabArena only.")
    if args.strict_attention and args.backend != "native":
        raise ValueError("--strict-attention requires --backend native")
    if not beyond and args.subset == "all":
        args.subset = "full"
    scope = task_subset(args.arena, args.subset, args.filter)
    cache = None
    if not args.list_datasets:
        hub_cache = os.environ.get("HF_HUB_CACHE") or os.environ.get("HUGGINGFACE_HUB_CACHE")
        cache = make_cache_config(args.cache_root, args.openml_cache_dir, use_env_hub_cache=bool(hub_cache))
    ctx = (BeyondArenaContext(backend="native", cache_config=cache) if beyond
           else TabArenaContext(cache_config=cache))
    metadata = ctx.task_metadata_collection.subset_tasks(scope, predicates=ctx.subset_predicates)
    args.datasets = select_datasets(
        metadata, args.datasets, all_datasets=args.all_datasets or args.list_datasets,
        model_name=None if args.model_class else args.model or "Kumo-Small",
        task=recipe.task if recipe else None,
        defaults=BEYONDARENA_DATASETS if beyond else DEFAULT_DATASETS,
    )
    splits = split_index(metadata, args.datasets)
    if not splits:
        raise ValueError("No matching splits. Use --list-datasets, then --datasets or --all-datasets.")
    return ctx, scope, splits


@contextmanager
def compilation_cache(out):
    """Share one disk cache across splits. A launcher can supply its own paths."""
    from torch._inductor.runtime.cache_dir_utils import default_cache_dir

    names = {
        "TRITON_CACHE_DIR": "triton",
        "TORCHINDUCTOR_CACHE_DIR": "inductor",
        "CUDA_CACHE_PATH": "cuda",
    }
    previous = {key: os.environ.get(key) for key in names}
    external = []
    try:
        for key, name in names.items():
            path = previous[key]
            # Importing Dynamo can itself populate TORCHINDUCTOR_CACHE_DIR.
            if path and not (key == "TORCHINDUCTOR_CACHE_DIR" and path == default_cache_dir()):
                external.append(name)
            else:
                path = out / "compile" / name
                os.environ[key] = str(path)
            Path(path).mkdir(parents=True, exist_ok=True)
        yield external
    finally:
        for key, path in previous.items():
            if path is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = path


def run_jobs(ctx, jobs, splits, run, yamls, args):
    out = args.output.resolve()
    resuming = args.resume and (out / "run.json").exists()
    limits = run["dataset_time_limit_overrides_s"]
    rows = resume_scores(out, run, yamls["experiments.yaml"], limits, splits) if resuming else []
    completed = {(row["dataset"], row["repeat"], row["fold"]) for row in rows}
    for filename, content in yamls.items():
        (out / filename).write_text(content)
    write_json(out / "run.json", run)
    sizes = mean_split_sizes(ctx)
    native = args.backend == "native"
    fp32 = run["inference_precision"] == "float32"
    failures = []
    for job in jobs:
        dataset = job.task.dataset
        key = dataset, job.task.repeat, job.task.fold
        if key in completed or dataset in args.defer_datasets:
            continue
        identity = dict(dataset=dataset, repeat=job.task.repeat, fold=job.task.fold)
        if native and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        started = perf_counter()
        try:
            with (
                record_inference(strict=args.strict_attention) if native else nullcontext() as trace,
                torch.autocast("cuda", enabled=False) if fp32 else nullcontext(),
            ):
                (result,) = ctx.run_job(job, expname=out / "raw", register=False, debug_mode=True)
        except (TimeLimitExceeded, torch.cuda.OutOfMemoryError) as error:
            if not args.continue_on_error:
                raise
            failure = dict(
                backend=args.backend, **identity,
                reason="fit_timeout" if isinstance(error, TimeLimitExceeded) else "cuda_oom",
                error=str(error) or type(error).__name__,
                fit_budget_s=limits.get(dataset, run["default_dataset_time_limit_s"]),
                elapsed_s=round(perf_counter() - started, 3),
            )
        else:
            row = score_row(result, identity, *splits[key], sizes[dataset], run)
            if native:
                record_diagnostics(out, row, trace, result)
            rows.append(row)
            completed.add(key)
            write_scores(out, run, rows)
            print(row, flush=True)
            del result
            continue
        # Drop the failed call's traceback before reclaiming GPU allocations.
        gc.collect()
        torch.cuda.empty_cache()
        failures.append(failure)
        with (out / "skipped_splits.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(failure) + "\n")
        print(f"Skipping {dataset} r{job.task.repeat}f{job.task.fold} after {failure['reason']}", flush=True)
    remaining = sorted(splits.keys() - completed)
    pending = {name for name, _, _ in remaining}
    totals = timing_totals((r["time_train_s"] for r in rows), (r["time_infer_s"] for r in rows))
    write_json(out / "run_status.json", dict(
        backend=args.backend, completed=len(rows), total=len(jobs), **totals,
        pending_splits=[dict(dataset=d, repeat=r, fold=f) for d, r, f in remaining],
        deferred=sorted(set(args.defer_datasets) & pending), failed=failures, pending=sorted(pending),
    ))
    if failures:
        raise SystemExit(f"{len(failures)} failed splits. See {out / 'skipped_splits.jsonl'}")


def main(argv=None, *, suite=None):
    parser = argument_parser(suite=suite)
    args = parser.parse_args(argv)
    if args.list_official_adapters is not None:
        names = args.list_official_adapters
        if args.model is not None:
            if names:
                parser.error("Pass model names after --list-official-adapters or with --model")
            names = [args.model]
        report = official_adapter_report(names or list_models(interface="native"), arena=args.arena)
        print(json.dumps(report, indent=2))
        return
    missing = [key for key, path in (("--cache-root", args.cache_root), ("--output", args.output)) if not path]
    if missing and not args.list_datasets:
        parser.error(f"the following arguments are required: {', '.join(missing)}")
    try:
        recipe = prepare_model(args)
        ctx, scope, splits = select_tasks(args, recipe=recipe)
        if args.list_datasets:
            print(dataset_listing(splits).to_csv(index=False), end="")
            return
        model = benchmark_model(args, recipe=recipe)
        jobs, yamls, default_limit, limits = build_jobs(ctx, scope, splits, model, args)
    except ValueError as error:
        parser.error(str(error))
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=args.resume and (out / "run.json").is_file())
    with compilation_cache(out) as external:
        try:
            run = describe_run(args, ctx, scope, model, len(jobs), default_limit, limits)
        except ValueError as error:
            parser.error(str(error))
        run["external_compilation_caches"] = external
        if run["inference_precision"] == "float32":
            if run["nvidia_tf32_override"] == "1":
                parser.error("Set NVIDIA_TF32_OVERRIDE=0 for strict FP32 inference")
            torch.set_float32_matmul_precision("highest")
        run_jobs(ctx, jobs, splits, run, yamls, args)


if __name__ == "__main__":
    main()

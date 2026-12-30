"""Record the official runner's measured results alongside native inference diagnostics."""

import json
import os
import subprocess
import sys
import tomllib
from importlib.metadata import PackageNotFoundError, distribution, version
from pathlib import Path

import pandas as pd
import torch

from benchmarks._common import optional_version, read_run, run_metadata, timing
from benchmarks.tabarena.suites import check_validation
from tabkit.nn._backends import FUSION_OPTIONS


def loaded_distribution(name):
    module_path = getattr(sys.modules.get(name), "__file__", None)
    if module_path is None:
        return None
    try:
        dist = distribution(name)
    except PackageNotFoundError:
        return None
    if Path(module_path).resolve() == Path(
        dist.locate_file(f"{name}/__init__.py")
    ).resolve():
        return dist
    return None


def package_git_commit(name):
    dist = loaded_distribution(name)
    origin = dist.read_text("direct_url.json") if dist is not None else None
    if origin and (commit := json.loads(origin).get("vcs_info", {}).get("commit_id")):
        return commit
    # The benchmark can run directly from a checkout on PYTHONPATH.
    source = getattr(sys.modules.get(name), "__file__", None)
    if source is None or Path(source).parent.parent.name != "src":
        return None
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(source).parent, text=True, stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def tabarena_package_version():
    dist = loaded_distribution("tabarena")
    if dist is not None:
        return dist.version
    # An editable install or PYTHONPATH override can load a source checkout.
    source = Path(sys.modules["tabarena"].__file__).resolve()
    for root in source.parents[1:3]:
        try:
            with (root / "pyproject.toml").open("rb") as stream:
                project = tomllib.load(stream).get("project", {})
        except (OSError, tomllib.TOMLDecodeError):
            continue
        if project.get("name") == "tabarena":
            return project.get("version")
    return None


def describe_run(args, ctx, scope, model, count, default_limit, time_limits):
    beyond = args.arena == "beyondarena"
    protocol = "no-cv"
    if not args.no_cv:
        protocol = ctx.validation_protocol.key() if beyond else "8-fold-bag-refit"
    native = args.backend == "native"
    config = model.manual_configs[0] if native else {}
    refit = config.get("ag.refit_hyperparameters", config)
    env = run_metadata(
        args.arena, args.model or args.model_class or "Kumo-Small", sorted(args.datasets),
        subset=args.subset, protocol=protocol, backend=args.backend, num_splits=count,
    )
    env.update(
        cache_policy=config.get("cache_device") if native else "official",
        cache_content=refit.get("context_options", {}).get("cache_content"),
        attention_backend=config.get("attention_backend", "native") if native else None,
        inference_precision="float32" if config.get("cuda_autocast") is False else None,
        nvidia_tf32_override=os.environ.get("NVIDIA_TF32_OVERRIDE"),
        autogluon=version("autogluon.tabular"),
        tabarena=tabarena_package_version(),
        default_dataset_time_limit_s=default_limit,
        dataset_time_limit_overrides_s=time_limits,
    )
    if native:
        warmup = config.get("warmup_hyperparameters", {})
        env["warmup_num_estimators"] = warmup.get("num_estimators", config.get("num_estimators"))
        env["extra_warmup"] = config.get("extra_warmup", False)
    if beyond:
        env.update(predicates=scope.subset, data_foundry=optional_version("data-foundry"))
        if env["data_foundry"] is None:
            raise ValueError("Install the beyondarena-benchmark dependency group to run BeyondArena")
    if args.strict_attention:
        env["strict_attention"] = True
    if args.kv_cache_format is not None and args.kv_cache_format != config.get("kv_cache_format"):
        env["requested_kv_cache_format"] = args.kv_cache_format
    for key in (
        "cache_traversal", "fp8_min_context", "fp8_query_scaling", "kv_cache_format",
        "compile_config", "feature_transform", "target_transform", "output_transform", *FUSION_OPTIONS,
    ):
        if config.get(key) is not None:
            env[key] = config[key]
    if args.no_cv:
        env["cuda_visible_devices"] = os.environ.get("CUDA_VISIBLE_DEVICES")
    if not native and hasattr(model, "model_cls"):
        package = model.model_cls.__module__.split(".")
        if package[:2] == ["tabarena", "models"] and len(package) > 2:
            env["adapter_sdk"] = optional_version(package[2])
    for name in ("tabarena", "bencheval"):
        if commit := package_git_commit(name):
            env[f"{name}_git_commit"] = commit
    return env


def resume_scores(out, environment, experiment_yaml, time_limits, splits):
    """Resume scored splits only when their experiment and budgets match."""
    previous = read_run(out)
    current = json.loads(json.dumps(environment))
    for key in previous.keys() | current.keys():
        if key != "dataset_time_limit_overrides_s" and previous.get(key) != current.get(key):
            raise ValueError(f"Cannot resume {out}: changed {key}")
    if (out / "experiments.yaml").read_text() != experiment_yaml:
        raise ValueError(f"Cannot resume {out}: the default experiment changed")

    # A job can finish before scores.csv is updated. Check its budget on resume too.
    completed = {}
    for path in (out / "raw" / "data").glob("*/*/*/results.pkl"):
        task = pd.read_pickle(path, compression="gzip")["task_metadata"]
        key = (task["name"], task["repeat"], task["fold"])
        if key not in splits or key in completed:
            raise ValueError(f"Cannot resume {out}: unexpected or duplicate result for {key}")
        completed[key] = task.get("split_idx")
    previous_limits = previous["dataset_time_limit_overrides_s"]
    default_limit = environment["default_dataset_time_limit_s"]
    for name, _, _ in completed:
        if previous_limits.get(name, default_limit) != time_limits.get(name, default_limit):
            raise ValueError(f"Cannot resume {out}: budget changed for completed dataset {name}")
    scores_path = out / "scores.csv"
    if not scores_path.is_file():
        return []
    scores = pd.read_csv(scores_path, float_precision="round_trip")
    keys = list(scores[["dataset", "repeat", "fold"]].itertuples(index=False, name=None))
    unique = set(keys)
    if len(unique) != len(keys) or not unique <= splits.keys():
        raise ValueError(f"Cannot resume {out}: invalid or duplicate split keys")
    if missing := unique - completed.keys():
        raise ValueError(f"Cannot resume {out}: missing results for {sorted(missing)}")
    if environment["subset"] == "full" and (
        "split" not in scores or scores["split"].tolist() != [completed[key] for key in keys]
    ):
        raise ValueError(f"Cannot resume {out}: split indices disagree with saved results")
    return scores.to_dict("records")


def mean_split_sizes(ctx):
    """The official reporter averages over all splits, including those outside Lite."""
    return {
        row.dataset: (row.n_samples_train_per_fold, row.n_samples_test_per_fold)
        for row in ctx.task_metadata.itertuples(index=False)
    }


def score_row(result, identity, task, split, sizes, run):
    """Read the official timers. No prediction or synchronization is repeated here."""
    no_cv = run["evaluation_protocol"] == "no-cv"
    beyond = run["benchmark"] == "beyondarena"
    # A one-split CSV must round-trip a float32 metric just like a mixed-dtype full run.
    row = dict(
        identity, metric=result["metric"], metric_error=float(result["metric_error"]),
        problem_type=task.problem_type,
    )
    if no_cv:
        outer = result["lite_outer_fit"]
        train_rows = outer["train_rows"]
        test_rows = outer["test_rows"]
        plan = outer["batch_plan"]
        row["num_cpus"] = outer["num_cpus"]
    else:
        protocol = result["validation_protocol"]
        check_validation(protocol, expected_key=run["evaluation_protocol"] if beyond else None)
        method = result["method_metadata"]
        artifacts = result["simulation_artifacts"]
        row["metric_error_val"] = float(result["metric_error_val"])
        train_rows, test_rows = len(artifacts["y_val"]), len(artifacts["y_test"])
        children = method["info"].get("children_info", {}).values()
        plan = next((child["batch_plan"] for child in children if "batch_plan" in child), None)
        row["num_cpus"] = method["fit_kwargs_extra"]["num_cpus"]
    if beyond or run["subset"] == "full":
        row["split"] = result["task_metadata"]["split_idx"]
    if beyond:
        row.update(dataset_name=task.dataset_name, task_type=task.task_type)
        if no_cv:
            if train_rows != split.num_instances_train:
                raise ValueError(f"Unexpected train size for {identity}: {train_rows}")
            row.update(
                n_val=0, validation_regime="none", num_bag_folds_fitted=0,
                num_bag_sets_fitted=0, custom_splits=False,
            )
        else:
            row.update(
                n_val=train_rows, validation_regime=protocol.get("regime"),
                num_bag_folds_fitted=protocol["num_bag_folds_fitted"],
                num_bag_sets_fitted=protocol["num_bag_sets_fitted"],
                custom_splits=protocol.get("custom_splits"),
            )
            # The first temporal training rows may have no out-of-fold predictions.
            train_rows = split.num_instances_train
        # TabArena v0.1 instead describes an average (possibly fractional) test size.
        if test_rows != split.num_instances_test:
            raise ValueError(f"Unexpected test size for {identity}: {test_rows}")
    row.update(n_train=train_rows, n_test=test_rows, mean_n_train=sizes[0], mean_n_test=sizes[1])
    metadata = result.get("experiment_metadata") or {}
    row["time_warmup_s"] = metadata.get("time_warmup_s")
    report = metadata.get("warmup_report") or {}
    row["warmup_dummy_fit_ran"] = (report.get("dummy_fit") or {}).get("ran")
    row.update(timing(result["time_train_s"], result["time_infer_s"], *sizes))
    if plan is not None:
        row.update(
            refit_member_batch_size=plan["member_batch_size"],
            refit_transfer_group_size=plan.get("transfer_group_size"),
            refit_query_group_size=plan.get("query_group_size"),
            refit_query_batch_cap=plan["query_batch_size"],
            refit_max_query_rows=min(test_rows, plan["query_batch_size"] or test_rows),
            refit_budget_bytes=plan["budget_bytes"],
        )
    return row


def record_diagnostics(out, row, trace, result):
    """Keep tracing outside the official timers, with a summary per scored split."""
    if trace.batches:
        identity = {key: row[key] for key in ("dataset", "repeat", "fold")}
        with (out / "batch_sizes.jsonl").open("a") as stream:
            for batch in trace.batches:
                stream.write(json.dumps({**identity, **batch}) + "\n")
    row.update(trace.metrics())
    row.update(result.get("test_prediction_work", {}))
    refit = [b for b in trace.batches if b["phase"] == "refit"]
    row["refit_context_kind"] = ",".join(sorted({b["context_kind"] for b in refit}))
    cached = {"kv", "context_states", "row_representation", "repr", "linear_attention_state", "mixed"}
    row["refit_cache_policy"] = ",".join(sorted({
        b["cache_device"] for b in refit if b["context_kind"] in cached
    }))
    if torch.cuda.is_available() and (trace.batches or trace.attention):
        row["peak_cuda_allocated_bytes"] = torch.cuda.max_memory_allocated()

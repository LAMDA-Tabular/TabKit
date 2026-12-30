import json
import os
from pathlib import Path

import pandas as pd
import pytest

from benchmarks.tabarena.compare import compare


@pytest.mark.tabarena_cpu
@pytest.mark.parametrize("protocol", ["no-cv", "8-fold-bag-refit"])
def test_pair_scores_on_matching_splits_and_protocol(tmp_path, protocol):
    native, reference = tmp_path / "native", tmp_path / "reference"
    run = {"benchmark": "tabarena", "evaluation_protocol": protocol}
    row = {
        "dataset": "iris", "repeat": 0, "fold": 0, "metric": "rmse", "n_train": 3,
        "n_test": 2, "fit_s_1k": 3.0, "infer_s_1k": 1.0,
        "time_train_s": 0.009, "time_infer_s": 0.002,
    }
    if protocol != "no-cv":
        row["metric_error_val"] = 0.4
    for directory, error in ((native, 0.25), (reference, 0.125)):
        directory.mkdir()
        (directory / "run.json").write_text(json.dumps(run))
        pd.DataFrame([dict(row, metric_error=error)]).to_csv(directory / "scores.csv", index=False)

    paired = compare(native, reference)
    assert paired.loc[0, "evaluation_protocol"] == protocol
    assert paired.loc[0, "error_delta"] == 0.125
    assert paired.loc[0, "infer_s_1k_native"] == 1.0
    assert paired.loc[0, "time_train_s_native"] == 0.009
    assert paired.loc[0, "time_infer_s_reference"] == 0.002
    assert ("metric_error_val_reference" in paired) == (protocol != "no-cv")

    pd.DataFrame([dict(row, metric_error=0.2, fold=1)]).to_csv(reference / "scores.csv", index=False)
    with pytest.raises(ValueError, match="same nonempty set"):
        compare(native, reference)
    (reference / "run.json").write_text(json.dumps(dict(run, evaluation_protocol="other")))
    with pytest.raises(ValueError, match="same evaluation protocol"):
        compare(native, reference)
    (reference / "run.json").write_text(json.dumps(dict(run, subset="full")))
    with pytest.raises(ValueError, match="same TabArena subset"):
        compare(native, reference)


@pytest.mark.tabarena_cpu
@pytest.mark.parametrize("subset, count, total", [("lite", 1, 51), ("full", 30, 816)])
def test_tabarena_timers_and_resume(arena_runner, tmp_path, monkeypatch, capsys, subset, count, total):
    """A real v0.1 task has integer row counts and a fractional leaderboard denominator."""
    import numpy as np
    import yaml

    from benchmarks.tabarena import evaluate

    dataset = "blood-transfusion-service-center"
    error = np.float32(0.123456789)

    fail_once = {(1, 1)}
    for key in ("TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR", "CUDA_CACHE_PATH"):
        monkeypatch.delenv(key, raising=False)
    cache_marker = tmp_path / "scores/compile/triton/marker"

    def run_job(self, job, *, expname, **kwargs):
        repeat, fold = job.task.repeat, job.task.fold
        assert Path(os.environ["TRITON_CACHE_DIR"]) == cache_marker.parent
        assert cache_marker.exists() == ((repeat, fold) != (0, 0))
        cache_marker.touch()
        if (repeat, fold) in fail_once:
            fail_once.remove((repeat, fold))
            raise arena_runner.TimeLimitExceeded("simulated timeout")
        split = expname / f"data/method/123/{repeat}_{fold}"
        assert not split.exists(), "a completed split was executed again"
        split.mkdir(parents=True)
        result = {
            "task_metadata": {
                "name": dataset, "repeat": repeat, "fold": fold, "split_idx": repeat * 3 + fold,
            },
            "metric": "roc_auc", "metric_error": error, "metric_error_val": 0.2,
            "time_train_s": 1.25, "time_infer_s": 0.25,
            "experiment_metadata": {
                "time_warmup_s": 2.75, "warmup_report": {"dummy_fit": {"ran": True}},
            },
            "method_metadata": {"info": {}, "fit_kwargs_extra": {"num_cpus": 2}},
            "simulation_artifacts": {"y_val": range(498), "y_test": range(250)},
            "validation_protocol": {
                "num_bag_folds_fitted": 8, "num_bag_sets_fitted": 1, "bag_params": {"refit_folds": True},
            },
        }
        pd.to_pickle(result, split / "results.pkl", compression="gzip")
        return [result]

    monkeypatch.setattr(arena_runner.TabArenaContext, "run_job", run_job)
    out = tmp_path / "scores"
    cache = str(tmp_path / "cache")
    args = ["--datasets", dataset, "--cache-root", cache, "--output", str(out)]
    if subset == "full":
        with pytest.raises(SystemExit, match="1 failed"):
            arena_runner.main([*args, "--subset", "all", "--continue-on-error"])
        status = json.loads((out / "run_status.json").read_text())
        assert status["completed"] == count - 1 and status["pending"] == [dataset]
        assert status["fit_total_s"] == (count - 1) * 1.25
        assert status["infer_total_s"] == (count - 1) * 0.25
        assert status["pending_splits"] == [{"dataset": dataset, "repeat": 1, "fold": 1}]
        args.extend(["--subset", "full"])
        with pytest.raises(ValueError, match="Cannot resume"):
            arena_runner.main([*args, "--resume", "--dataset-time-limit", f"{dataset}=30"])
        arena_runner.main([*args, "--resume"])
    else:
        arena_runner.main(args)
    assert "TRITON_CACHE_DIR" not in os.environ
    run = json.loads((out / "run.json").read_text())
    assert run["warmup_num_estimators"] == 1 and not run["extra_warmup"]
    assert run["external_compilation_caches"] == []
    status = json.loads((out / "run_status.json").read_text())
    assert not status["pending_splits"]
    assert status["fit_total_s"] == count * 1.25
    assert status["infer_total_s"] == count * 0.25
    run = json.loads((out / "run.json").read_text())
    assert run["subset"] == subset and run["num_splits"] == count
    experiment, = yaml.safe_load((out / "experiments.yaml").read_text())["methods"]
    protocol = experiment["validation_protocol"]
    assert (protocol["num_bag_folds"], protocol["num_bag_sets"]) == (8, 1)
    scores = pd.read_csv(out / "scores.csv", float_precision="round_trip")
    assert len(scores) == count
    if subset == "full":
        assert sorted(scores.split) == list(range(count))
    row = scores.iloc[0]
    assert row.benchmark == run["benchmark"] == "tabarena"
    assert row.evaluation_protocol == "8-fold-bag-refit"
    assert row.time_warmup_s == 2.75 and row.warmup_dummy_fit_ran
    assert row.n_test == 250 and row.metric_error == float(error)
    assert row.fit_s_1k == pytest.approx(1250 / (748 * 2 / 3))
    assert row.infer_s_1k == pytest.approx(250 / (748 / 3))
    arena_runner.main([*args, "--resume"])
    with pytest.raises(ValueError, match="Cannot resume"):
        arena_runner.main([*args, "--resume", "--num-estimators", "1"])
    evaluate.main([str(out), "--cache-root", cache])
    assert f"{count}/{total}" in capsys.readouterr().out
    assert not (out / "leaderboard.csv").exists()
    if subset == "full":
        scores.assign(split=scores.fold).to_csv(out / "scores.csv", index=False)
        with pytest.raises(ValueError, match="split indices"):
            arena_runner.main([*args, "--resume"])


@pytest.mark.tabarena_cpu
def test_tabarena_full_jobs_and_leaderboard(arena_runner, tmp_path, monkeypatch):
    """Build the official jobs without fitting and verify every flattened leaderboard fold."""
    from benchmarks.tabarena import evaluate

    args = arena_runner.argument_parser().parse_args([
        "--subset", "full", "--all-datasets", "--cache-root", str(tmp_path / "cache"),
    ])
    ctx, scope, splits = arena_runner.select_tasks(args)
    model = arena_runner.benchmark_model(args)
    jobs, _, limit, limits = arena_runner.build_jobs(ctx, scope, splits, model, args)
    assert len(args.datasets) == 51 and len(jobs) == 816
    grid = ctx.task_metadata_collection.task_grid()
    assert grid.groupby("dataset").size().value_counts().to_dict() == {9: 34, 30: 17}
    env = arena_runner.describe_run(args, ctx, scope, model, len(jobs), limit, limits)
    (tmp_path / "run.json").write_text(json.dumps(env))
    scores = grid[["dataset", "repeat", "fold", "split"]].assign(
        metric="rmse", metric_error=0.4, metric_error_val=0.5, time_train_s=1.0, time_infer_s=0.1,
    )
    scores.to_csv(tmp_path / "scores.csv", index=False)

    def leaderboard(self, *, new_results, only_valid_tasks, verbose, **options):
        assert only_valid_tasks and not options.get("folds")
        assert options.get("subset") != "lite"
        assert set(zip(new_results.dataset, new_results.fold)) == set(zip(grid.dataset, grid.split))
        return pd.DataFrame([dict(
            method=new_results.method.iloc[0], elo=1000, median_time_train_s_per_1K=1.0,
            median_time_infer_s_per_1K=0.1,
        )])

    monkeypatch.setattr(arena_runner.TabArenaContext, "leaderboard", leaderboard)
    evaluate.evaluate_run(tmp_path, args.cache_root)
    board = pd.read_csv(tmp_path / "leaderboard.csv")
    assert board.loc[0, "fit_total_s"] == len(grid)
    assert board.loc[0, "infer_total_s"] == pytest.approx(len(grid) * 0.1)
    with pytest.raises(ValueError, match="exactly once"):
        evaluate.comparison_rows(ctx, env, scores.iloc[:-1])
    with pytest.raises(ValueError, match="exactly once"):
        evaluate.comparison_rows(ctx, env, scores.assign(split=scores.fold))


@pytest.mark.tabarena_cpu
def test_beyondarena_no_cv_uses_one_refit_and_scores_the_outer_split(arena_runner, tmp_path, monkeypatch):
    import yaml

    from benchmarks.tabarena import evaluate, records

    argv = [
        "--arena", "beyondarena", "--no-cv", "--datasets", "garments_worker_productivity",
        "--cache-root", str(tmp_path / "cache"), "--output", str(tmp_path / "run"),
        "--query-batch-size", "17",
    ]
    args = arena_runner.argument_parser().parse_args(argv)
    # The CPU job uses real split metadata without downloading the Data Foundry task.
    ctx, _, splits = arena_runner.select_tasks(args)
    monkeypatch.setattr(records, "optional_version", lambda name: "test")
    (_, split), = splits.values()
    outer = dict(train_rows=split.num_instances_train, test_rows=split.num_instances_test,
                 num_cpus=2, batch_plan=None)
    result = dict(metric="rmse", metric_error=0.25, time_train_s=1.5, time_infer_s=0.1,
                  task_metadata={"split_idx": 0}, lite_outer_fit=outer)
    monkeypatch.setattr(arena_runner.BeyondArenaContext, "run_job", lambda *args, **kwargs: [result])
    for var in ("TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR", "CUDA_CACHE_PATH"):
        monkeypatch.setenv(var, str(tmp_path / "external" / var))
    arena_runner.main(argv)
    experiment, = yaml.safe_load((args.output / "experiments.yaml").read_text())["methods"]
    assert experiment["type"].endswith("AGModelOuterExperiment")
    params = experiment["model_hyperparameters"]
    assert params["cache_context"] and params["ag.max_batch_size"] == 17
    assert "ag.refit_hyperparameters" not in params
    assert params["warmup_hyperparameters"] == {"cache_context": False, "num_estimators": 1}
    run = json.loads((args.output / "run.json").read_text())
    assert run["num_splits"] == 1
    assert run["evaluation_protocol"] == "no-cv"
    assert set(run["external_compilation_caches"]) == {"triton", "inductor", "cuda"}
    assert not (args.output / "compile").exists()
    scores = pd.read_csv(args.output / "scores.csv")
    row = scores.iloc[0]
    assert pd.isna(row.time_warmup_s) and pd.isna(row.warmup_dummy_fit_ran)
    assert row.task_type == "temporal" and row.n_train == split.num_instances_train
    assert row.n_test == split.num_instances_test and row.n_val == row.num_bag_folds_fitted == 0
    assert row.fit_s_1k == pytest.approx(1500 / row.mean_n_train)
    assert row.infer_s_1k == pytest.approx(100 / row.mean_n_test)
    rows = evaluate.comparison_rows(ctx, run, scores)
    assert "metric_error_val" not in rows and "no-cv" in rows.method.iloc[0]
    with pytest.raises(ValueError, match="same evaluation protocol"):
        evaluate.comparison_rows(ctx, run, scores.assign(evaluation_protocol=ctx.validation_protocol.key()))

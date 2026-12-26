import csv
import json

import numpy as np
import pandas as pd
import pytest

from benchmarks.talent.evaluate import average_ranks
from benchmarks.talent.main import main, select_datasets


def test_talent_subsets_are_fixed_and_explicit():
    full = set(select_datasets("full"))
    diversity = set(select_datasets("tiny-diversity"))
    consistency = set(select_datasets("tiny-consistency"))
    assert len(full) == 300
    assert len(diversity) == len(consistency) == 42
    assert len(diversity & consistency) == 7
    assert diversity | consistency | set(select_datasets()) <= full
    with pytest.raises(ValueError, match="dataset names"):
        select_datasets(datasets=["../bank"])
    assert select_datasets(tasks=("classification",)) == ["bank", "mfeat-factors"]
    assert len(select_datasets("full", tasks=("regression",))) == 100
    with pytest.raises(ValueError, match="requires a regression model"):
        select_datasets(datasets=["cpu_act"], tasks=("classification",))


def test_talent_rank_uses_matched_rows_and_task_direction(tmp_path):
    scores = pd.DataFrame(
        {
            "dataset": ["a", "a", "b", "b", "c"],
            "model": ["x", "y", "x", "y", "x"],
            "task": ["binclass", "binclass", "regression", "regression", "regression"],
            "score": [0.80001, 0.7, 4.0, 2.0, 1.0],
        }
    )
    for name, row in (("cls_bin", "a | **0.8000+0.0010**"), ("regression", "b | 3.0+0.1")):
        (tmp_path / f"{name}.md").write_text(f"| Dataset | ref |\n| --- | --- |\n| {row} |\n")
    ranked = average_ranks(scores, tmp_path)
    assert ranked["compared_datasets"].eq(1).all()
    assert ranked.query("model == 'x'")["average_rank"].tolist() == [1.5, 3.0]


def test_benchmark_cli_filters_exported_tasks(tmp_path, capsys):
    import tabkit as tk
    from tabkit.__main__ import main as cli
    from tiny_models import small_kumo_head

    with pytest.raises(SystemExit, match="0"):
        cli(["benchmark", "--suite", "talent", "--help"])
    assert "--dataset-path" in capsys.readouterr().out

    head = small_kumo_head()
    recipe = tk.AutoModel.from_name("Kumo-Small", num_estimators=3, cache_device="device").recipe
    head.save_pretrained(tmp_path, inference_recipe=recipe)
    args = ["benchmark", "--suite", "talent", "--pretrained-dir", str(tmp_path), "--list-datasets"]
    cli(args)
    assert capsys.readouterr().out.splitlines() == ["bank", "mfeat-factors"]
    with pytest.raises(SystemExit, match="2"):
        cli([*args, "--datasets", "cpu_act"])
    assert "requires a regression model" in capsys.readouterr().err
    with pytest.raises(SystemExit, match="2"):
        cli([*args, "--weights-dir", str(tmp_path)])


def test_talent_binary_threshold_and_regression_scale(tmp_path, tiny_weights):
    talent = pytest.importorskip("TALENT")
    from tabkit.integrations.talent import register_talent_method

    rng = np.random.default_rng(2)
    for task in ("binclass", "regression"):
        path = tmp_path / task
        path.mkdir()
        info = {"task_type": task, "n_num_features": 2, "n_cat_features": 1}
        (path / "info.json").write_text(json.dumps(info))
        for split, n in (("train", 24), ("val", 8), ("test", 10)):
            x = rng.normal(size=(n, 2))
            c = np.where(np.arange(n) % 2, "a", "b")[:, None]
            if split != "train":
                c[0, 0] = "x"
            y = np.arange(n) % 2 if task == "binclass" else 500 + 30 * x[:, 0]
            for key, data in (("N", x), ("C", c), ("y", y)):
                np.save(path / f"{key}_{split}.npy", data)

    for task in ("binclass", "regression"):
        result = talent.run_from_dataset(
            register_talent_method(),
            task,
            str(tmp_path),
            config={
                "general": {"model_name": "Kumo-Small", "n_estimators": 1},
                "model": {"weights": str(tiny_weights), "n_jobs": 1},
            },
            save_path=str(tmp_path / "out"),
            device="cpu",
            return_method=True,
        )
        model = result.method.model
        assert model.inference_info()["input_rows"] == 24
        assert model.backend_.recipe["rmsnorm_backend"] == "auto"
        assert model.backend_.recipe["cache_device"] == "cpu_members"
        assert model.backend_.recipe["member_config"]["context_sampling"] == "balanced_permutation"
        y = np.load(tmp_path / task / "y_test.npy")
        scores = dict(zip(result.metric_names, result.metrics, strict=True))
        if task == "binclass":
            labels = result.predict_proba[:, 1] >= result.threshold
            assert scores["Accuracy"] == pytest.approx(np.mean(labels == y))
        else:
            assert scores["RMSE"] == pytest.approx(np.mean((result.predictions - y) ** 2) ** 0.5)

    out = tmp_path / "run"
    args = [
        "--dataset-path",
        str(tmp_path),
        "--datasets",
        "binclass",
        "regression",
        "--weights-dir",
        str(tiny_weights),
        "--device",
        "cpu",
        "--n-jobs",
        "1",
        "--num-estimators",
        "1",
        "--query-batch-size",
        "3",
        "--rmsnorm-backend",
        "torch",
        "--output",
        str(out),
        "--no-tune-threshold",
    ]
    main(args)
    run = json.loads((out / "run.json").read_text())
    assert run["resolved_profile"]["query_batch_size"] == 3
    assert run["resolved_profile"]["rmsnorm_backend"] == "torch"
    with (out / "scores.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert [row["metric"] for row in rows] == ["Accuracy", "RMSE"]
    assert rows[0]["benchmark"] == "talent" and rows[0]["evaluation_protocol"] == "fixed-split"
    assert float(rows[0]["fit_s_1k"]) == pytest.approx(1000 * float(rows[0]["time_train_s"]) / 24)
    assert float(rows[0]["infer_s_1k"]) == pytest.approx(100 * float(rows[0]["time_infer_s"]))
    assert (
        json.loads((out / "binclass/result.json").read_text())["per_seed"][0]["threshold"] is None
    )
    stamp = (out / "binclass/result.json").stat().st_mtime_ns
    main(args)
    assert (out / "binclass/result.json").stat().st_mtime_ns == stamp
    with pytest.raises(SystemExit):
        main(args + ["--seed-num", "2"])

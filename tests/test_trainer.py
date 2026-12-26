"""The same trainer accepts real tables, encoded batches and independent streams."""

from itertools import repeat

import numpy as np
import pytest
import torch
from tiny_models import mixed_table, small_kumo_head

import tabkit as tk


@pytest.fixture
def head():
    return small_kumo_head()


def tables():
    x = np.random.default_rng(7).normal(size=(12, 3))
    y = ["a", "b"] * 6
    return [tk.TabTask(x[:8], y[:8], x[8:n], y_query=y[8:n]) for n in (9, 11, 12)]


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_trainer_matches_saved_estimator_before_and_after_update(task, tmp_path):
    from dataclasses import replace

    head = small_kumo_head(task)
    x, y, q = mixed_table(task)
    labeled = tk.TabTask(x, y, q, y_query=y[:len(q)])
    unlabeled = replace(labeled, y_query=None)
    classification = task == "classification"
    processing = tk.ProcessingRecipe(
        feature_steps=("drop_constant", "impute_median"),
        target=None if classification else "asinh",
        output={"temperature": 1.7} if classification else {"trim_fraction": 0.1},
    )
    recipe = tk.AutoModel.from_name(
        "Kumo-Small", task=task, num_estimators=3, random_state=42,
        weights="ignored-checkpoint", processing=processing, query_batch_size=2,
    ).recipe
    processor, decoder = processing.for_episode()
    trainer = tk.Trainer(
        head, tk.TrainingArguments(max_steps=1, learning_rate=0.001),
        train_dataset=[labeled], eval_dataset=[labeled],
        processing_class=processor, output_decoder=decoder, inference_recipe=recipe,
        compute_metrics=lambda p: {"count": len(p.label_ids[0])},
    )
    trainable = [p.requires_grad for p in head.parameters()]
    config, rng = head.config, torch.get_rng_state()
    before = trainer.predict([unlabeled])
    assert before.label_ids is None and not before.metrics
    assert before.kind == ("probabilities" if classification else "mean")
    assert head.training and head.config == config
    assert [p.requires_grad for p in head.parameters()] == trainable
    torch.testing.assert_close(torch.get_rng_state(), rng)
    result = trainer.train()
    assert result.steps == 1 and len(result.validation) == 2
    output = trainer.predict([labeled])
    assert not torch.equal(output.predictions[0], before.predictions[0])
    assert output.metrics["test/count"] == len(q)
    assert result.validation[-1] == pytest.approx(output.metrics["test/loss"])
    trainer.save_model(tmp_path)
    assert "ignored-checkpoint" not in (tmp_path / "inference_config.json").read_text()
    fresh = tk.AutoModel.from_pretrained(tmp_path).fit(x, y)
    assert isinstance(tk.AutoModel.from_pretrained(tmp_path, interface="native"), type(head))
    assert fresh.backend_.head.config.num_estimators == 3
    if classification:
        expected = fresh.predict_proba(q)
        assert output.classes[0] == tuple(fresh.classes_)
        ids = np.searchsorted(fresh.classes_, labeled.y_query)
        loss = -np.log(expected[np.arange(len(q)), ids]).mean()
        np.testing.assert_array_equal(output.label_ids[0], ids)
    else:
        expected = fresh.predict(q)
        loss = np.square(expected - labeled.y_query).mean()
        np.testing.assert_array_equal(output.label_ids[0], labeled.y_query)
    assert output.metrics["test/loss"] == pytest.approx(loss)
    np.testing.assert_allclose(output.predictions[0], expected, rtol=1e-6)
    factory = tk.AutoModelForTabClassification if classification else tk.AutoModelForTabRegression
    loaded = factory.from_pretrained(tmp_path)
    assert loaded.processing_class == processor and loaded.output_decoder == decoder
    torch.testing.assert_close(tk.Trainer(loaded).predict([unlabeled]).predictions, output.predictions)
    replay = tk.InferenceRecipe.from_pretrained(tmp_path).build().fit(x, y)
    np.testing.assert_array_equal(replay.predict(q), fresh.predict(q))
    single = tk.Trainer(loaded, inference_recipe=None).predict([unlabeled])
    torch.testing.assert_close(single.predictions[0], loaded.forward_episode(unlabeled).scores)
    with pytest.raises(TypeError, match="raw TabTask"):
        trainer.predict([processor(labeled, task=task)])


def test_head_detects_mismatched_and_clears_old_inference_settings(head, tmp_path):
    factory = tk.AutoModelForTabClassification
    recipe = factory.from_name("Kumo-Small", num_estimators=2).recipe
    head.save_pretrained(tmp_path, inference_recipe=recipe)
    (tmp_path / "inference_config.json").write_text("{}")
    with pytest.raises(ValueError, match="inference_config.json"):
        factory.from_pretrained(tmp_path)
    with pytest.raises(ValueError, match="inference_config.json"):
        tk.AutoModel.from_pretrained(tmp_path, interface="estimator")
    with pytest.raises(ValueError, match="inference_config.json"):
        tk.AutoModel.from_pretrained(tmp_path)
    head.save_pretrained(tmp_path)
    assert not (tmp_path / "inference_config.json").exists()
    with pytest.raises(ValueError, match="no saved inference_recipe"):
        tk.AutoModel.from_pretrained(tmp_path, interface="estimator")


def test_inference_recipe_requires_matching_variant_and_task(head):
    for name, task in (("Kumo-Large", "classification"), ("Kumo-Small", "regression")):
        recipe = tk.AutoModel.from_name(name, task=task).recipe
        with pytest.raises(ValueError, match="does not match"):
            tk.Trainer(head, inference_recipe=recipe)


def test_trainer_batches_finite_tasks_and_weights_loss_by_query_count(head):
    tasks = tables()
    trainer = tk.Trainer(
        head,
        tk.TrainingArguments(epochs=2, batch_size=2, eval_steps=3),
        train_dataset=tasks,
        eval_dataset=tasks,
    )
    head.eval()
    with torch.no_grad():
        expected = head.batch_loss(tk.TabBatch.from_tasks(tasks)).item()
    assert trainer.evaluate() == pytest.approx(expected)
    result = trainer.train()
    assert result.steps == 4 and len(result.train_loss) == 2
    assert result.validation_steps == (0, 3, 4)
    assert result.best_step == result.validation_steps[np.argmin(result.validation)]
    assert not head.training and all(p.grad is None for p in head.parameters())


def test_trainer_respects_stream_budget_and_restores_initial_weights(head):
    task = tables()[0]
    seen = []
    before = {k: v.clone() for k, v in head.state_dict().items()}

    def stream():
        for i in range(10):
            seen.append(i)
            yield task

    scores = iter([1.0, 0.5, 0.0])
    trainer = tk.Trainer(
        head,
        tk.TrainingArguments(max_steps=3, batch_size=2, eval_steps=2, load_best_model_at_end=True),
        train_dataset=stream(),
        eval_fn=lambda m: next(scores),
        greater_is_better=True,
    )
    result = trainer.train()
    assert seen == list(range(6))
    assert result.validation_steps == (0, 2, 3)
    assert result.best_step == result.best_epoch == 0
    torch.testing.assert_close(head.state_dict(), before, atol=0, rtol=0)


def test_trainer_custom_optimizer_and_batched_input(head):
    batch = tk.TabBatch.from_tasks(tables())
    optimizer = torch.optim.SGD(head.parameters(), lr=0.01)
    trainer = tk.Trainer(
        head,
        tk.TrainingArguments(max_steps=2),
        train_dataset=repeat(batch),
        optimizer=optimizer,
    )
    assert trainer.train().steps == 2
    assert trainer.optimizer is optimizer
    with pytest.raises(ValueError, match="batch_size"):
        tk.Trainer(head, tk.TrainingArguments(batch_size=2), train_dataset=[batch]).train()


def test_trainer_rejects_bad_sources_and_settings(head):
    with pytest.raises(ValueError, match="max_steps"):
        tk.Trainer(head, train_dataset=tk.KumoPrior())
    with pytest.raises(ValueError, match="repeatable"):
        tk.Trainer(head, train_dataset=tables(), eval_dataset=iter(tables()))
    with pytest.raises(ValueError, match="Empty"):
        tk.Trainer(head, train_dataset=[]).train()
    with pytest.raises(ValueError, match="y_query"):
        tk.Trainer(head, train_dataset=[tk.TabTask([[1], [2]], [0, 1], [[3]])]).train()
    with pytest.raises(ValueError, match="batch_size"):
        tk.TrainingArguments(batch_size=0)
    with pytest.raises(ValueError, match="num_classes"):
        tk.KumoPrior(task="regression", num_classes=3)


def test_training_log_merges_periodic_and_last_validation(head):
    records = {}

    def log(metrics, *, step):
        assert step not in records
        records[step] = metrics

    def extra(model, step):
        assert not model.training and not torch.is_grad_enabled()
        return {"extra": step}

    result = tk.Trainer(
        head,
        tk.TrainingArguments(max_steps=5, batch_size=2, eval_steps=2),
        train_dataset=repeat(tables()[0]),
        eval_dataset=tables(),
        log_fn=log,
        eval_metrics=extra,
    ).train()
    assert list(records) == list(range(6))
    assert result.validation_steps == (0, 2, 4, 5)
    assert [m["extra"] for m in records.values() if "extra" in m] == [0, 2, 4, 5]
    assert [m["eval/loss"] for m in records.values() if "eval/loss" in m] == list(result.validation)
    assert "train/loss" not in records[0]
    assert records[5]["train/tables"] == 10
    assert records[5]["train/seconds"] >= records[1]["train/seconds"] > 0
    assert records[1]["train/learning_rate"] == 1e-5
    assert records[1]["train/grad_norm"] >= 0


def test_predict_reuses_forward_for_ragged_tables_and_preserves_mode(head, monkeypatch):
    from dataclasses import replace

    tasks = tables()
    tasks[1] = replace(
        tasks[1], y_context=["c", "a", "b", "a"] * 2, y_query=["b", "a", "c"]
    )
    head.train()
    calls = []
    original = head.forward_batch

    def forward(batch):
        assert not head.training and not torch.is_grad_enabled()
        calls.append(len(batch.episodes))
        return original(batch)

    monkeypatch.setattr(head, "forward_batch", forward)

    def accuracy(result):
        assert isinstance(result, tk.EvalPrediction)
        assert not head.training and not torch.is_grad_enabled()
        logits, expected = result
        hits = [x.argmax(-1) == y for x, y in zip(logits, expected, strict=True)]
        return {"accuracy": torch.cat(hits).float().mean()}

    trainer = tk.Trainer(head, tk.TrainingArguments(batch_size=2), compute_metrics=accuracy)
    result = trainer.predict(iter(tasks))
    assert isinstance(result, tk.PredictionOutput) and result.kind == "logits"
    assert head.training and calls == [2, 1]
    assert [x.shape for x in result.predictions] == [(1, 2), (3, 3), (4, 2)]
    assert all(not x.requires_grad and x.device.type == "cpu" for x in result.predictions)
    assert result.classes[1] == ("a", "b", "c") and result.label_ids[1].tolist() == [1, 0, 2]
    metrics = trainer.evaluate(tasks)
    assert metrics == {
        "eval/accuracy": result.metrics["test/accuracy"],
        "eval/loss": result.metrics["test/loss"],
    }
    assert trainer.state.log_history == [{"step": 0, "epoch": 0, **metrics}]
    unlabeled = trainer.predict([replace(t, y_query=None) for t in tasks])
    assert unlabeled.label_ids is None and unlabeled.metrics == {}
    torch.testing.assert_close(result.predictions, unlabeled.predictions)
    with pytest.raises(ValueError, match="train_dataset"):
        trainer.train()


def test_predict_regression_and_metric_validation():
    from dataclasses import replace

    head = small_kumo_head("regression").eval()
    tasks = [replace(t, y_context=np.arange(8), y_query=np.arange(len(t.x_query))) for t in tables()]
    batch = tk.TabBatch.from_tasks(tasks, task="regression")
    output = tk.Trainer(head).predict([batch], metric_key_prefix="holdout")
    assert output.kind == "quantiles" and not head.training
    torch.testing.assert_close(output.predictions, head.forward_batch(batch))
    torch.testing.assert_close(output.label_ids, tuple(e.y_query for e in batch.episodes))
    assert output.metrics["holdout/loss"] == pytest.approx(head.batch_loss(batch).item())
    with pytest.raises(ValueError, match="y_query"):
        tk.Trainer(head).predict([tasks[0], replace(tasks[1], y_query=None)])
    with pytest.raises(ValueError, match="finite"):
        tk.Trainer(head).predict(tk.GaussianPrior(task="regression"))
    with pytest.raises(ValueError, match="Empty"):
        tk.Trainer(head).predict([])
    with pytest.raises(TypeError, match="scalar"):
        tk.Trainer(head, compute_metrics=lambda _: {"bad": torch.ones(2)}).evaluate(tasks)
    with pytest.raises(ValueError, match="Duplicate"):
        tk.Trainer(head, compute_metrics=lambda _: {"loss": 0.0}).evaluate(tasks)
    with pytest.raises(FloatingPointError, match="Non-finite"):
        tk.Trainer(head, compute_metrics=lambda _: {"bad": np.nan}).evaluate(tasks)
    assert not head.training


def test_named_metric_drives_selection_and_resumed_history(head, tmp_path):
    import json

    args = tk.TrainingArguments(
        max_steps=4, eval_steps=1, output_dir=tmp_path, report_to="jsonl", save_steps=1,
        load_best_model_at_end=True, metric_for_best_model="accuracy",
    )
    scores = iter([0.7, 0.9, 0.8, 0.8])

    def make_trainer():
        return tk.Trainer(
            head, args, train_dataset=tables(), eval_dataset=tables()[:1],
            compute_metrics=lambda _: {"accuracy": next(scores)},
            callbacks=[tk.EarlyStoppingCallback(patience=1)],
        )

    trainer = make_trainer()
    result = trainer.train()
    assert result.validation == (0.7, 0.9, 0.8) and result.best_step == 1
    assert result.steps == 2
    original = {k: v.clone() for k, v in head.state_dict().items()}
    resumed = make_trainer()
    assert resumed.train(tmp_path / "checkpoint-1") == result
    torch.testing.assert_close(original, head.state_dict())
    history = resumed.state.log_history
    assert history[:2] == trainer.state.log_history[:2]
    assert [row["step"] for row in history] == [0, 1, 2]
    assert [row["eval/accuracy"] for row in history] == list(result.validation)
    assert all("eval/loss" in row for row in history)
    lines = (tmp_path / "trainer_log.jsonl").read_text().splitlines()
    assert [json.loads(line) for line in lines] == history


def test_managed_trackio_closes_on_error(head, monkeypatch):
    import sys
    from types import SimpleNamespace

    calls = []
    run = SimpleNamespace(
        log=lambda data, step: calls.append((step, data)), finish=lambda: calls.append("end")
    )

    def init(**config):
        assert config["project"] == "exp" and config["name"] == "trial"
        return run

    monkeypatch.setitem(sys.modules, "trackio", SimpleNamespace(init=init))
    args = tk.TrainingArguments(report_to="trackio", run_name="trial", trackio_project="exp")
    trainer = tk.Trainer(head, args, train_dataset=[tables()[0], None])
    with pytest.raises(TypeError, match="TabTask"):
        trainer.train()
    assert len(calls) == 2 and calls[0][0] == 1 and calls[1] == "end"
    trainer.log({"manual": torch.tensor(1)})
    assert trainer.state.log_history[-1]["manual"] == 1
    assert len(calls) == 2


def test_trainer_hub_exports_only_selected_model(tmp_path, monkeypatch, head):
    import sys
    from types import SimpleNamespace

    uploads = []

    class Hub:
        def __init__(self, token):
            self.token = token

        def create_repo(self, repo_id, private, exist_ok):
            assert private and exist_ok

        def list_repo_files(self, **kwargs):
            return []

        def upload_folder(self, *, repo_id, folder_path, allow_patterns, revision, commit_message):
            assert set(allow_patterns) == {
                "config.json", "model.safetensors", "processor_config.json", "decoder_config.json",
                "inference_config.json",
            }
            assert not (folder_path / "trainer_log.jsonl").exists()
            reloaded = tk.AutoModelForTabClassification.from_pretrained(folder_path)
            assert reloaded.processing_class == processor
            assert reloaded.output_decoder == decoder
            assert reloaded.inference_recipe.execution["num_estimators"] == 3
            torch.testing.assert_close(reloaded.state_dict(), before)
            uploads.append((repo_id, revision, self.token))
            return "commit"

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(HfApi=Hub))
    args = tk.TrainingArguments(
        max_steps=1, output_dir=tmp_path, load_best_model_at_end=True, save_steps=1,
        push_to_hub=True, hub_model_id="team/test", hub_revision="v1", report_to="jsonl",
    )
    before = {k: v.clone() for k, v in head.state_dict().items()}
    processor = tk.TabProcessor(feature_scaling="sample")
    decoder = tk.TabOutputDecoder(temperature=1.5)
    trainer = tk.Trainer(
        head, args, train_dataset=tables(), eval_fn=lambda _: 1.0,
        processing_class=processor, output_decoder=decoder,
        inference_recipe=tk.AutoModel.from_name("Kumo-Small", num_estimators=3).recipe,
    )
    assert trainer.train().best_step == 0
    assert uploads == [("team/test", "v1", None)]
    saved = trainer.save_model()
    assert saved == tmp_path
    loaded = tk.AutoModelForTabClassification.from_pretrained(saved)
    torch.testing.assert_close(loaded.state_dict(), before)
    assert trainer.push_to_hub("team/other", revision="v2", token="temporary") == "commit"
    assert uploads[-1] == ("team/other", "v2", "temporary")
    monkeypatch.setattr(trainer, "is_world_process_zero", lambda: False)
    assert trainer.save_model(tmp_path / "other") is None and trainer.push_to_hub() is None
    assert len(uploads) == 2 and not (tmp_path / "other").exists()
    with pytest.raises(ValueError, match="hub_model_id"):
        tk.TrainingArguments(push_to_hub=True)


def test_last_update_is_logged_without_validation(head):
    trainer = tk.Trainer(head, tk.TrainingArguments(logging_steps=2), train_dataset=tables())
    trainer.train()
    assert [row["step"] for row in trainer.state.log_history] == [2, 3]

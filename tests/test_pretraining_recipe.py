"""Prior registration, matched budgets and original model development."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from tiny_models import small_kumo_head

import tabkit as tk
from examples import pretrain
from examples.similarity.tabkit_similarity import SimilarityModel, register

RECIPES = Path(pretrain.__file__).parent / "recipes"


def test_registered_prior_roundtrip(monkeypatch, tmp_path):
    from tabkit.prior import auto

    monkeypatch.setattr(auto, "_PRIORS", auto._PRIORS.copy())

    @dataclass(kw_only=True)
    class Custom(tk.GaussianPrior):
        num_rows: int = 12

    tk.register_prior("custom", Custom)
    assert {"custom", "gaussian", "kumo", "tabiclv2"} <= set(tk.list_priors())
    config = tk.PriorConfig("custom", {"num_columns": (2, 4), "seed": 7})
    config.save_pretrained(tmp_path)
    assert tk.PriorConfig.from_pretrained(tmp_path) == config
    first = next(iter(tk.AutoPrior.from_config(config)))
    second = next(iter(tk.AutoPrior.from_pretrained(tmp_path)))
    assert first.x.size(0) == 12
    torch.testing.assert_close(first.x, second.x)
    with pytest.raises(ValueError, match="already registered"):
        tk.register_prior("custom", Custom)
    with pytest.raises(ValueError, match="Unknown prior"):
        tk.AutoPrior.from_name("unregistered")
    with pytest.raises(TypeError, match="OnlinePrior"):
        tk.register_prior("bad", object)


@pytest.mark.parametrize("name", ["gaussian", "tabiclv2", "kumo", "mixture"])
def test_recipe_budget_and_roundtrip(name, tmp_path):
    recipe = tk.PretrainingRecipe.load(RECIPES / f"{name}.json")
    assert recipe.training.max_steps == 300 and recipe.tables_per_step == 8
    recipe.save(tmp_path / "recipe.json")
    assert tk.PretrainingRecipe.load(tmp_path / "recipe.json") == recipe
    prior = tk.AutoPrior.from_config(recipe.prior)
    assert prior.num_rows == 64 and prior.num_columns == 8 and prior.seed == 43
    args = ["--recipe", str(RECIPES / f"{name}.json"), "--task", "regression"]
    other = pretrain.resolve_recipe(pretrain.parse_args(args))
    assert tk.AutoPrior.from_config(other.prior).task == "regression"


def test_explicit_recipe_keeps_the_same_prior_across_models():
    path = RECIPES / "kumo-stage1.json"
    expected = tk.PretrainingRecipe.load(path).prior
    for model in ("kumo", "tabpfn", "tabicl"):
        args = pretrain.parse_args(["--recipe", str(path), "--model", model])
        assert pretrain.resolve_recipe(args).prior == expected


def test_missingness_changes_processor_only():
    recipe = tk.PretrainingRecipe.load(RECIPES / "kumo-stage1.json")
    head = small_kumo_head()
    native = recipe.for_model(head)
    head.supports_missing_values = False
    imputed = recipe.for_model(head)
    assert native.prior == imputed.prior and imputed.prior.options["raw"]
    assert native.processor.missing == "preserve" and imputed.processor.missing == "zero"
    assert native.for_model(head).processor == native.processor


def test_default_pretraining_matches_small_stage_one():
    recipe = pretrain.resolve_recipe(pretrain.parse_args([]))
    prior = tk.AutoPrior.from_config(recipe.prior)
    assert isinstance(prior, tk.KumoPrior)
    assert prior.num_rows == 1024 and prior.num_columns == (2, 100)
    assert prior.num_classes == (2, 10) and prior.support_fraction == (0.3, 0.9)
    assert not prior.impute_missing and prior.keep_trivial_prob == 0
    disabled = {
        "relabel_prob",
        "coarsen_prob",
        "high_cardinality_prob",
        "near_empty_missingness_prob",
        "latent_driver_missingness_prob",
        "softmax_argmax_prob",
    }
    assert all(prior.prior_options[key] == 0 for key in disabled)
    assert recipe.tables_per_step == 64
    settings = recipe.training
    assert settings.batch_size == prior.group_size == 8
    assert settings.gradient_accumulation_steps == 8
    assert settings.max_steps == 600 and settings.eval_steps == 120
    assert settings.optim == "muon_adamw" and settings.learning_rate == 3e-4
    assert settings.weight_decay == 0.01 and settings.max_grad_norm == 10
    assert settings.lr_scheduler_type == "cosine" and settings.lr_end_factor == 0
    assert settings.get_warmup_steps(settings.max_steps) == 12
    assert settings.bf16 and not settings.fp16
    assert recipe.eval_suite == "local" and recipe.eval_seed == 11


def test_stage_one_cli_overrides():
    args = pretrain.parse_args([
        "--prior", "kumo", "--task", "regression", "--steps", "10",
        "--batch-size", "2", "--gradient-accumulation-steps", "1",
        "--optim", "adamw", "--lr", "0.0001", "--fp32",
    ])
    recipe = pretrain.resolve_recipe(args, world_size=4)
    prior = tk.AutoPrior.from_config(recipe.prior)
    assert prior.num_classes is None and prior.prior_options["y_heavy_tail_prob"] == 0
    assert recipe.tables_per_step == 8 and prior.group_size == 2
    assert recipe.training.optim == "adamw" and recipe.training.learning_rate == 1e-4
    assert not recipe.training.bf16 and recipe.training.eval_steps == 2


def test_world_size_and_accumulation_preserve_the_table_budget():
    recipe = tk.PretrainingRecipe.load(RECIPES / "gaussian.json")
    assert recipe.for_world_size(2).tables_per_step == recipe.tables_per_step
    with pytest.raises(ValueError, match="evenly"):
        recipe.for_world_size(3)

    defaults = pretrain.parse_args([])
    for world_size in (2, 4, 8):
        scaled = pretrain.resolve_recipe(defaults, world_size)
        assert scaled.tables_per_step == 64
        assert scaled.training.gradient_accumulation_steps == 8 // world_size
    with pytest.raises(ValueError, match="gradient-accumulation-steps"):
        pretrain.resolve_recipe(defaults, world_size=3)
    args = pretrain.parse_args(["--gradient-accumulation-steps", "2"])
    assert pretrain.resolve_recipe(args, world_size=3).tables_per_step == 48


def test_recipe_held_out_seed_and_cli_overrides():
    args = pretrain.parse_args([
        "--model", "kumo", "--prior", "gaussian", "--steps", "10", "--seed", "12",
        "--gradient-accumulation-steps", "2", "--optim", "muon_adamw",
    ])
    recipe = pretrain.resolve_recipe(args)
    assert recipe.tables_per_step == 16
    assert recipe.training.learning_rate == 3e-4
    assert recipe.training.eval_steps == 2 and recipe.training.warmup_ratio == 0.02
    source, validation = recipe.datasets()
    assert source.seed == 13 and not torch.equal(next(iter(source)).x, validation[0].x)
    torch.testing.assert_close(validation[0].x, recipe.datasets()[1][0].x)


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_external_registration_pretrain_finetune_and_reload(task, tmp_path, isolated_catalog):
    register(cell_dim=4)
    model = tk.AutoModel.from_name("Similarity", interface="native", task=task)
    assert isinstance(model, SimilarityModel)
    before = model.encoder[0].weight.detach().clone()
    stream = tk.GaussianPrior(task=task, seed=43)
    tk.Trainer(model, tk.TrainingArguments(max_steps=2), train_dataset=stream).train()
    assert not torch.equal(before, model.encoder[0].weight)
    model.save_pretrained(tmp_path)
    copy = tk.AutoModel.from_pretrained(tmp_path)
    assert copy.config.cell_dim == 4
    torch.testing.assert_close(model.state_dict(), copy.state_dict(), rtol=0, atol=0)
    episode = next(iter(stream))
    x = episode.x.numpy()
    events = []

    class Record(tk.TrainerCallback):
        def on_train_end(self, args, state, control, **kwargs):
            events.append(state.global_step)

    history = copy.finetune(
        x[:48],
        episode.y_context.numpy(),
        max_rows=20,
        validation_data=(x[48:], episode.y_query.numpy()),
        training_args=tk.TrainingArguments(
            gradient_accumulation_steps=2, load_best_model_at_end=True
        ),
        callbacks=[Record()],
    )
    assert events == [history.steps] and np.isfinite(history.validation).all()


def test_external_recipe_run_and_resume_preserves_forest_history(tmp_path, isolated_catalog):
    register(cell_dim=4)
    first = tmp_path / "first"
    resumed = tmp_path / "resumed"
    history = pretrain.main([
        "--model", "Similarity", "--recipe", str(RECIPES / "gaussian.json"),
        "--task", "regression", "--steps", "2", "--eval-steps", "1",
        "--workers", "2", "--batch-size", "2", "--no-trackio",
        "--save-steps", "1", "--output", str(first),
    ])
    resume = ["--resume-from-checkpoint", str(first / "checkpoint-1")]
    with pytest.raises(ValueError, match="worker count"):
        pretrain.main([*resume, "--workers", "0"])
    assert pretrain.main([*resume, "--no-trackio", "--output", str(resumed)]) == history
    scores = pd.read_csv(first / "evaluation.csv")
    assert scores.step.tolist() == [0, 1, 2]
    pd.testing.assert_frame_equal(scores, pd.read_csv(resumed / "evaluation.csv"))
    prior = tk.AutoPrior.from_pretrained(resumed)
    assert prior.task == "regression" and prior.raw
    recipe = tk.PretrainingRecipe.load(resumed / "recipe.json")
    assert recipe.processor == tk.TabProcessor.from_pretrained(resumed)
    architecture = tk.TabArchitectureConfig.from_pretrained(resumed)
    assert architecture.parameters["cell_dim"] == 4
    estimator = tk.AutoModel.from_pretrained(resumed)
    assert estimator.recipe.name == "Similarity"
    assert estimator.recipe.execution["num_estimators"] == 2
    assert estimator.task == "regression"


def test_shared_recipe_cannot_enable_hub_uploads(tmp_path):
    import json
    from dataclasses import replace

    recipe = tk.PretrainingRecipe.load(RECIPES / "gaussian.json")
    training = replace(recipe.training, push_to_hub=True, hub_model_id="team/test")
    path = tmp_path / "recipe.json"
    replace(recipe, training=training).save(path)
    assert tk.PretrainingRecipe.load(path) == recipe
    raw = json.loads(path.read_text())
    raw["training"].update(push_to_hub=True, hub_model_id="team/test")
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="push_to_hub"):
        tk.PretrainingRecipe.load(path)


def test_stage_schedule_restores_mid_stage_and_keeps_weights(tmp_path):
    recipes = [
        tk.PretrainingRecipe(
            prior=tk.PriorConfig("gaussian", {"num_rows": rows, "seed": rows}),
            training=tk.TrainingArguments(max_steps=2, save_steps=1, learning_rate=lr),
            validation_tables=1,
        )
        for rows, lr in [(12, 0.001), (20, 0.0001)]
    ]
    head = small_kumo_head()
    results = tk.train_stages(head, recipes, output_dir=tmp_path)
    assert [r.steps for r in results] == [2, 2]
    first = tk.AutoModelForTabClassification.from_pretrained(tmp_path / "stage-1")
    task = next(iter(tk.GaussianPrior(num_rows=20, seed=21, raw=True)))
    assert results[1].validation[0] == pytest.approx(tk.Trainer(first).evaluate([task]))
    again = small_kumo_head()
    resumed = tk.train_stages(
        again, recipes, output_dir=tmp_path,
        resume_from_checkpoint=tmp_path / "stage-2" / "checkpoint-1",
    )
    assert resumed == results[1:]
    torch.testing.assert_close(again.state_dict(), head.state_dict())

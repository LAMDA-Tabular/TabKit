"""From-scratch examples and the optional Kumo data source."""

from dataclasses import asdict
from itertools import islice

import numpy as np
import pytest
import torch
from tiny_models import small_kumo_head, task_factory

import tabkit as tk
from examples.training import pretrain


def test_gaussian_tasks_are_fresh_and_scaled_on_support():
    tasks = pretrain.gaussian_tasks("classification", seed=4)
    first = next(tasks)
    assert first.x.shape == (64, 8) and first.query_rows == 16
    torch.testing.assert_close(first.x, next(pretrain.gaussian_tasks("classification", 4)).x)
    assert not torch.equal(first.x, next(tasks).x)
    assert first.y_context.unique().tolist() == [0, 1]
    std, mean = torch.std_mean(first.x[:48], dim=0)
    torch.testing.assert_close(mean, torch.zeros_like(mean))
    torch.testing.assert_close(std, torch.ones_like(std))


@pytest.mark.parametrize("model", ["tabpfn", "tabicl", "kumo"])
def test_pretraining_tasks_share_backbone(model):
    def backbone(task):
        _, config = pretrain.model_config(model, task)
        fields = asdict(config)
        fields.pop("task")
        fields.pop("max_num_classes", None)
        fields.get("architecture", {}).pop("max_classes", None)
        return fields

    assert backbone("classification") == backbone("regression")


@pytest.mark.parametrize("model", ["tabpfn", "tabicl", "kumo"])
@pytest.mark.parametrize("task", ["classification", "regression"])
def test_pretraining_roundtrip(model, task, tmp_path):
    name, config = pretrain.model_config(model, task)
    factory = task_factory(task)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        head = factory.from_config(config)
        if model == "tabpfn":
            assert (head.network.emsize, head.network.nhead, len(head.network.blocks)) == (96, 4, 3)
        elif model == "tabicl":
            blocks = head.network.icl_predictor.tf_icl.blocks
            assert [block.attn.num_heads for block in blocks] == [4] * 4
        else:
            assert [layer.attn.heads for layer in head.network.icl_block.layers] == [4] * 4
        if task == "classification" and model != "tabpfn":
            assert sum(p.numel() for p in head.parameters()) == pytest.approx(2_500_000, rel=0.05)
        before = [p.detach().clone() for p in head.parameters()]
        stream = pretrain.gaussian_tasks(task, seed=43)
        valid = list(islice(stream, 2))
        history = tk.Trainer(
            head,
            tk.TrainingArguments(max_steps=2, batch_size=2, learning_rate=0.003),
            train_dataset=stream,
            eval_dataset=valid,
        ).train()
    assert history.validation_steps == (0, 2)
    assert np.isfinite(history.validation).all()
    assert any(not torch.equal(a, b) for a, b in zip(before, head.parameters(), strict=True))
    head.save_pretrained(tmp_path)
    restored = factory.from_pretrained(tmp_path, device="cpu")
    assert restored.config == head.config
    batch = tk.TabBatch(task, tuple(valid))
    with torch.no_grad():
        torch.testing.assert_close(restored.forward_batch(batch), head.forward_batch(batch))

    estimator = tk.AutoModel.from_name(
        name, task=task, device="cpu", num_estimators=1, pretrained_dir=tmp_path
    )
    episode = next(stream)
    estimator.fit(episode.x[:48], episode.y_context)
    if task == "classification":
        probabilities = estimator.predict_proba(episode.x[48:])
        assert probabilities.shape == (16, 2)
        np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, atol=1e-6)
    else:
        prediction = estimator.predict(episode.x[48:])
        assert prediction.shape == (16,) and np.isfinite(prediction).all()


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_kumo_prior_is_reproducible_and_trainable(task):
    pytest.importorskip("sdm.prior", reason="Requires the kumo-prior extra")
    prior = tk.KumoPrior(
        task=task,
        num_rows=64,
        num_columns=8,
        support_fraction=0.75,
        num_classes=3 if task == "classification" else None,
        seed=43,
        group_size=2,
        prior_options={"mcar_missingness_prob": 1.0},
    )
    rng = torch.get_rng_state()
    stream = iter(prior)
    first, second = next(stream), next(stream)
    assert not torch.equal(first.y_context, second.y_context)
    replay = next(iter(prior))
    torch.testing.assert_close(first.x, replay.x, equal_nan=True)
    torch.testing.assert_close(first.y_context, replay.y_context)
    torch.testing.assert_close(first.y_query, replay.y_query)
    torch.testing.assert_close(first.categorical, replay.categorical)
    assert torch.equal(rng, torch.get_rng_state())
    assert first.query_rows == 16 and len(first.y_context) == 48
    assert first.categorical.shape == (first.x.size(1),)
    assert first.categorical.dtype == torch.bool
    assert first.x.isnan().any()
    assert first.x[:48].nanmean(0).abs().max() < 1e-4
    if task == "classification":
        assert tuple(first.y_context.unique().tolist()) == first.classes
        assert set(first.y_query.tolist()) == set(first.classes)
    else:
        assert first.classes == ()
        assert first.y_context.mean().abs() < 1e-5
        assert first.y_context.std(correction=0).item() == pytest.approx(1)
    result = tk.Trainer(
        small_kumo_head(task),
        tk.TrainingArguments(max_steps=1, batch_size=2),
        train_dataset=prior,
    ).train()
    assert np.isfinite(result.train_loss).all()

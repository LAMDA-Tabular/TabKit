"""Online tasks from TabICLv2's optional graph generator."""

import random
import sys
from itertools import islice

import numpy as np
import pytest
import torch
from tiny_models import small_kumo_head

import tabkit as tk


def test_tabicl_prior_dependency_is_optional(monkeypatch):
    monkeypatch.setitem(sys.modules, "tabicl.prior", None)
    prior = tk.TabICLV2Prior()
    with pytest.raises(ImportError, match=r"tfmkit\[tabicl-v2-prior\]"):
        iter(prior)


@pytest.mark.parametrize(
    "options, name",
    [
        ({"task": "regression", "max_classes": 2}, "max_classes"),
        ({"max_classes": 1}, "max_classes"),
        ({"group_size": 0}, "group_size"),
        ({"num_rows": 8, "support_fraction": 0.9}, "query rows"),
        ({"num_columns": (5, 2)}, "num_columns"),
    ],
)
def test_tabicl_prior_rejects_invalid_layout(options, name):
    with pytest.raises(ValueError, match=name):
        tk.TabICLV2Prior(**options)


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_tabicl_prior_matches_upstream_and_trains_a_kumo_head(task):
    upstream = pytest.importorskip("tabicl.prior", reason="Requires the tabicl-v2-prior extra")
    from tabicl.prior.graph_lib._config import PriorConfig

    prior = tk.TabICLV2Prior(
        task=task,
        num_rows=(60, 76),
        num_columns=(3, 9),
        group_size=2,
        seed=43,
    )
    seed = random.getstate(), np.random.get_state(), torch.get_rng_state()
    stream = iter(prior)
    episodes = list(islice(stream, 4))
    assert random.getstate() == seed[0]
    np.testing.assert_equal(np.random.get_state(), seed[1])
    assert torch.equal(torch.get_rng_state(), seed[2])

    reference = upstream.PriorDataset(
        prior_type="graph_scm",
        regression=task == "regression",
        config=PriorConfig(filter_unpredictable_graphs=True, filter_unpredictable_datasets=True),
        batch_size=2,
        batch_size_per_gp=2,
        seq_len_per_gp=True,
        n_jobs=1,
        min_seq_len=60,
        max_seq_len=76,
        log_seq_len=True,
        min_features=3,
        max_features=9,
        min_train_size=0.3,
        max_train_size=0.9,
    )
    try:
        random.seed(43)
        np.random.seed(43)
        torch.default_generator.manual_seed(43)
        batches = [reference.get_batch() for _ in range(2)]
    finally:
        random.setstate(seed[0])
        np.random.set_state(seed[1])
        torch.set_rng_state(seed[2])

    for i, episode in enumerate(episodes):
        features, targets, widths, rows, splits = batches[i // 2]
        j = i % 2
        split = int(splits[j])
        x = features[j][:, : widths[j]]
        y = targets[j]
        assert episode.x.shape == (rows[j], widths[j])
        assert len(episode.y_context) == split
        assert episode.categorical.shape == (widths[j],) and not episode.categorical.any()
        std, mean = torch.std_mean(x[:split], dim=0, correction=0)
        expected = (x - mean) / torch.where(std < 1e-6, 1.0, std)
        torch.testing.assert_close(episode.x, expected.clamp(-100, 100))
        labels = torch.cat((episode.y_context, episode.y_query))
        if task == "classification":
            assert episode.y_context.unique().tolist() == list(range(len(episode.classes)))
            torch.testing.assert_close(torch.tensor(episode.classes)[labels], y)
        else:
            assert episode.classes == ()
            torch.testing.assert_close(labels, (y - y[:split].mean()) / y[:split].std(correction=0))

    result = tk.Trainer(
        small_kumo_head(task),
        tk.TrainingArguments(max_steps=1, batch_size=2),
        train_dataset=prior,
        eval_dataset=episodes[2:],
    ).train()
    assert np.isfinite(result.train_loss).all()
    assert np.isfinite(result.validation).all()

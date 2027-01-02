"""Offline checks for the Lattice 1.1 checkpoint and table contracts."""

import json
import pickle

import numpy as np
import pandas as pd
import pytest
import torch
from tiny_models import small_config, task_factory

import tabkit as tk


@pytest.mark.parametrize("alias, name", [
    ("Lattice-1.1", "Lattice-1.1-Small"),
    ("Lattice-1.1-tiny", "Lattice-1.1-Tiny"),
])
def test_size_aliases(alias, name):
    assert name in tk.list_models()
    assert tk.model_info(alias) == tk.model_info(name)
    assert tk.inference_preset(alias) is tk.inference_preset(name)
    assert tk.AutoModel.from_name(alias).options["model_name"] == name


def _head(task, **options):
    name = "Lattice-1.1-Tiny"
    return task_factory(task).from_name(
        name, interface="native", **small_config(name), **options
    ).eval()


def _table():
    frame = pd.DataFrame({"x": np.arange(24, dtype=float), "z": ["a", "b", "c"] * 8})
    frame.loc[3, "x"] = np.nan
    frame.loc[22, "z"] = "unseen"
    frame["constant"] = 1
    return frame.iloc[:18], frame.iloc[18:]


@pytest.mark.parametrize("task", ["classification", "regression"])
@pytest.mark.parametrize("shared", [False, True])
def test_mixed_table_replay(task, shared):
    x, query = _table()
    cls = task == "classification"
    y = np.array(["bee", "ant", "cat"] * 6) if cls else 200 + np.arange(len(x)) * 10
    options = {"preprocessing": {"transforms": ["identity", "power"]}} if shared else {}
    head = _head(task, member_batch_size=3, **options)

    def values(context, frame):
        result = context.predict(frame)
        if cls:
            np.testing.assert_array_equal(result.classes, np.unique(y))
            np.testing.assert_allclose(result.probabilities.sum(1), 1, atol=1e-6)
            return result.probabilities
        assert np.isfinite(result.mean).all() and (result.mean > 100).all()
        assert (np.diff(result.quantiles, axis=1) >= 0).all()
        return result.mean

    with head.prepare_support(x, y) as joint:
        expected = values(joint, query)
    with head.prepare_context(x, y, stream_from_cpu=True) as cached:
        assert cached.kind == "kv" and cached.cache_bytes > 0
        np.testing.assert_allclose(values(cached, query), expected, rtol=2e-5, atol=2e-6)
        cached.offload()
        with pickle.loads(pickle.dumps(cached)) as restored:
            rows = query[query.columns[::-1]]
            actual = np.concatenate([values(restored, rows[:1]), values(restored, rows[1:])])
            np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-6)


@pytest.mark.parametrize("seed", [0, 7])
def test_many_classes_keep_support(seed):
    x, query = _table()
    head = _head("classification", seed=seed, member_batch_size=3)
    with head.prepare_context(x, np.arange(len(x)) % 11) as context:
        assert context.kind == "support"
        result = context.predict(query)
        assert result.probabilities.shape == (6, 11)
        np.testing.assert_allclose(result.probabilities.sum(1), 1, atol=1e-6)
        context.offload()
        with pickle.loads(pickle.dumps(context)) as restored:
            np.testing.assert_allclose(restored.predict(query).probabilities, result.probabilities)


@pytest.mark.parametrize("k", [2, 3, 5, 10, 11, 14, 100, 101])
@pytest.mark.parametrize("seed", [0, 7])
def test_member_schedule(k, seed):
    from tabkit.models.lattice_v1_1.configuration_lattice_v1_1 import LatticeV11Config
    from tabkit.models.lattice_v1_1.recipe import Ensemble

    x = np.random.default_rng(9).normal(size=(2 * k, 5))
    y = np.arange(len(x)) % k
    plan = Ensemble(LatticeV11Config(task="classification", seed=seed), [], torch.device("cpu"))
    _, labels = plan.fit_transform(x, y)
    assert torch.equal(labels, plan.labels[:, y])
    assert torch.equal(plan.labels.sort(1).values, torch.arange(k).expand(8, k))
    if seed == 0 or k == 2 or k > 100:
        assert torch.equal(plan.labels, (torch.arange(k) + plan.labels[:, :1]) % k)
    elif k <= 10:
        for i in (0, 1, 4, 5):
            assert torch.equal(plan.indices[i], plan.indices[i + 2].flip(0))
            assert torch.equal(plan.signs[i], -plan.signs[i + 2].flip(0))
        for col in plan.labels.T:
            counts = col.bincount(minlength=k)
            assert counts.max() - counts.min() <= 1
    else:
        assert torch.unique(plan.labels, dim=0).size(0) == 8


@pytest.mark.parametrize("name, repo", [
    ("Lattice-1.1-Small", "hachure-ai/Lattice"),
    ("Lattice-1.1-Tiny", "hachure-ai/Lattice-tiny"),
])
@pytest.mark.parametrize("task, filename", [("classification", "cls.ckpt"), ("regression", "reg.ckpt")])
def test_versioned_checkpoint(tmp_path, monkeypatch, name, repo, task, filename):
    calls = []

    def download(self, repo_id, path, revision):
        calls.append((repo_id, path, revision))
        return tmp_path / path

    monkeypatch.setattr(tk.HubWeights, "download", download)
    preset = tk.inference_preset(name)
    index = tmp_path / "config.json"
    index.write_text(json.dumps({"versions": {"1.1": {task: f"v1.1/{filename}"}}}))
    local = tmp_path / "v1.1" / filename
    local.parent.mkdir()
    local.touch()
    assert preset.resolve_checkpoint(task) == local
    revision = calls[0][2]
    assert len(revision) == 40
    assert calls == [(repo, "config.json", revision), (repo, f"v1.1/{filename}", revision)]
    calls.clear()
    assert preset.resolve_checkpoint(task, weights=tmp_path) == local
    assert preset.resolve_checkpoint(task, weights=local) == local
    assert not calls
    index.write_text("{}")
    with pytest.raises(ValueError, match="Lattice 1.1"):
        preset.resolve_checkpoint(task)
    assert calls == [(repo, "config.json", revision)]


def test_local_checkpoint_validation(tmp_path):
    loader = tk.LatticeV11ForTabClassification.from_native_checkpoint
    path = tmp_path / "cls.ckpt"
    torch.save({"model_impl": "other"}, path)
    with pytest.raises(ValueError, match="Lattice 1.1"):
        loader(path)
    meta = {"lattice_version": "1.1", "model_size": "tiny", "task": "regression"}
    torch.save({"model_impl": "lattice_v1_1", "config": meta}, path)
    with pytest.raises(ValueError, match="task"):
        loader(path)
    with pytest.raises(ValueError, match="size"):
        tk.LatticeV11ForTabRegression.from_native_checkpoint(path, size="small")


@pytest.mark.parametrize("task", ["classification", "regression"])
@torch.no_grad()
def test_checkpoint_key_conversion_and_strict_loading(tmp_path, task):
    """A portable fixture uses the publisher's layer names and no SDK."""
    head = _head(task)
    state = {}
    for name, tensor in head.network.state_dict().items():
        if name.startswith("head."):
            name = "icl_block." + name
        name = name.replace(".sdpa.query_scaling.", ".query_scaling.")
        for part in ("gate", "up", "down"):
            name = name.replace(f".mlp.1.w_{part}.", f".mlp.1.{part}_lin.")
        state[name] = tensor
    path = tmp_path / "fixture.ckpt"
    blob = {
        "model_impl": "lattice_v1_1",
        "config": {"lattice_version": "1.1", "model_size": "tiny", "task": task},
        "state_dict": state,
    }
    torch.save(blob, path)
    options = small_config("Lattice-1.1-Tiny")
    restored = type(head).from_native_checkpoint(path, **options)
    torch.testing.assert_close(restored.state_dict(), head.state_dict())
    del state["icl_block.head.0.weight"]
    torch.save(blob, path)
    with pytest.raises(RuntimeError, match="Missing key"):
        type(head).from_native_checkpoint(path, **options)


@pytest.mark.parametrize("name, count", [("Lattice-1.1-Small", 8), ("Lattice-1.1-Tiny", 4)])
@pytest.mark.parametrize("task", ["classification", "regression"])
def test_default_members(tmp_path, name, count, task):
    head = task_factory(task).from_name(name, interface="native", **small_config(name))
    assert head.config.num_estimators == count
    assert head.config.output_policy.trim_fraction == (0.2 if task == "regression" else 0.0)
    head.save_pretrained(tmp_path)
    x, _ = _table()
    y = np.arange(len(x)) % 3 if task == "classification" else np.arange(len(x), dtype=float)
    model = tk.AutoModel.from_name(name, task=task, device="cpu", pretrained_dir=tmp_path)
    assert model.fit(x, y).inference_info()["effective_members"] == count


@pytest.mark.parametrize("count, policy, cut", [
    (4, None, 0),
    (8, None, 1),
    (8, {"quantile_tails": "clip"}, 1),
    (8, {"trim_fraction": 0.0}, 0),
])
def test_regression_pools_each_restored_quantile(monkeypatch, count, policy, cut):
    from tabkit.models.lattice_v1_1.processing_lattice_v1_1 import LatticeV11Context

    # Different members supply the extremes at different ranks.
    values = torch.tensor([
        [30, -20, 0], [100, 2, 1], [4, 2, -1], [5, 3, -2],
        [6, 4, -3], [7, 5, -4], [8, 6, -5], [9, 7, -6],
    ], dtype=torch.float32)[:count]

    def scores(state, frame):
        signs = state.recipe.labels[:count, None, None]
        return (values[:, None, :] * signs).expand(-1, len(frame), -1).clone()

    monkeypatch.setattr(LatticeV11Context, "_scores", scores)
    head = _head("regression", num_estimators=count, postprocessing=policy)
    x, query = _table()
    # Support targets have mean 10 and standard deviation 2.
    restored = np.sort(values.numpy(), axis=1) * 2 + 10
    grid = np.sort(restored, axis=0)[cut:count - cut].mean(axis=0)
    with head.prepare_support(x, np.tile([8., 12.], len(x) // 2)) as context:
        point = context.predict_point(query)
        result = context.predict(query, levels=[0.25, 0.5, 0.75])
    np.testing.assert_allclose(point, grid.mean(), rtol=1e-6)
    np.testing.assert_array_equal(result.mean, point)
    np.testing.assert_allclose(result.quantiles, np.tile(grid, (len(query), 1)), rtol=1e-6)


def test_group_and_query_limits_use_encoded_width(tmp_path, monkeypatch):
    # A high-cardinality category adds a count column after the initial plan.
    rows = np.arange(96)
    x = pd.DataFrame({"group": pd.Categorical(rows % 64), "a": rows, "b": rows**2})
    query = pd.concat([x, x.iloc[:1]], ignore_index=True)
    head = _head("classification")
    head.save_pretrained(tmp_path)

    def predict(cells=0, cap=None):
        monkeypatch.setenv("LATTICE_MAX_BATCH_ROWS", "0")
        monkeypatch.setenv("LATTICE_MAX_BATCH_CELLS", str(cells))
        model = tk.AutoModel.from_name(
            "Lattice-1.1-Tiny", task="classification", device="cpu", pretrained_dir=tmp_path,
            member_batch_size=4, query_batch_size="auto", cache_device="cpu_members",
            memory_budget_bytes=cap,
        ).fit(x, np.arange(len(x)) % 3)
        with tk.record_inference() as trace:
            scores = model.predict_proba(query)
        return scores, trace

    expected, full = predict()
    assert full.batches[0]["query_batch_size"] is None
    scores, split = predict(cells=3 * 96 * 4)
    batch = split.batches[0]
    assert batch["member_batch_size"] == batch["query_group_size"] == 3
    assert batch["internal_query_batch_size"] == 96
    assert split.metrics()["member_cache_reads"] == 2  # Each group serves both query batches.
    np.testing.assert_allclose(scores, expected, rtol=2e-5, atol=2e-6)

    # The original table fits four members. The encoded table only fits three.
    sizing = tk.inference_preset("Lattice-1.1-Tiny").serving_batch_sizing
    raw = sizing(head, x.shape, 3, torch.device("cpu"))
    _, bounded = predict(cap=4 * raw.fit_per_member)
    assert bounded.batches[0]["member_batch_size"] == 3
    with pytest.raises(MemoryError, match="workspace budget"):
        predict(cap=raw.fit_per_member)


@pytest.mark.parametrize("seed, classes", [(0, 3), (7, 3), (7, 11)])
def test_prefix_uses_the_same_member_draws(tmp_path, seed, classes):
    x, query = _table()
    y = np.arange(len(x)) % classes
    _head("classification").save_pretrained(tmp_path)

    def fit(count, batch):
        model = tk.AutoModel.from_name(
            "Lattice-1.1-Tiny", task="classification", device="cpu", pretrained_dir=tmp_path,
            num_estimators=count, member_batch_size=batch, random_state=seed,
        )
        return model.fit(x, y).predict_members(query)

    full = fit(8, 3)
    assert full.values.shape == (8, len(query), classes)
    for count in (3, 4):
        part = fit(count, 2)
        np.testing.assert_allclose(full.values[:count], part.values, rtol=2e-5, atol=2e-6)


def test_swiglu_policy_and_eager_gradients():
    from tabkit.models.lattice.layers.blocks import SwiGLU

    for name in ("Lattice-1.1-Tiny", "Lattice-1.1-Small"):
        assert tk.resolve_inference_profile(name)["swiglu_backend"] == "torch"
        assert tk.resolve_inference_profile(name, benchmark=True)["swiglu_backend"] == "auto"
    head = _head("classification", swiglu_backend="auto")
    ffn = next(m for m in head.modules() if isinstance(m, SwiGLU))
    assert ffn.swiglu_backend == "auto"
    x = torch.randn(7, ffn.w_gate.in_features, requires_grad=True)
    with tk.record_inference() as trace:
        out = ffn(x)
    assert trace.operator_backends["swiglu"] == {"torch"}
    out.sum().backward()
    assert all(t.grad is not None for t in (x, ffn.w_gate.weight, ffn.w_up.weight))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA fastpath")
@pytest.mark.parametrize("inplace", [True, False])
@torch.no_grad()
def test_encoder_fuses_residual_and_swiglu(inplace):
    pytest.importorskip("triton")
    if torch.version.cuda is None or torch.cuda.get_device_capability() < (8, 0):
        pytest.skip("requires NVIDIA compute capability 8.0+")
    from tabkit.models.lattice_v1_1.layers import LatticeBlock
    from tabkit.nn._backends import configure_operators

    torch.manual_seed(37)
    block = LatticeBlock(128, 4).eval().cuda()
    rows = torch.randn(2, 17, 128, device="cuda")
    update = torch.randn_like(rows, dtype=torch.bfloat16)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        residual = rows + update
        expected = residual + block.mlp(residual)
        configure_operators(block, swiglu_backend="auto", rmsnorm_backend="auto")
        with tk.record_inference() as trace:
            actual = block._update(rows, update, out=rows if inplace else None)
    assert (actual is rows) == inplace
    assert {"swiglu", "add_rmsnorm"} <= set(trace.triton_ops)
    torch.testing.assert_close(actual, expected, atol=4e-3, rtol=4e-3)


@pytest.mark.parametrize("width", [256, 512])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA fastpath")
@torch.inference_mode()
def test_fused_residual_bank_matches_checkpoint_order(width):
    pytest.importorskip("triton")
    from tabkit.models.lattice_v1_1.fused import Mixer
    from tabkit.models.lattice_v1_1.layers import BlockAttentionResidual

    generator = torch.Generator(device="cuda").manual_seed(17)
    module = BlockAttentionResidual(width).cuda()
    module.score.weight.normal_(generator=generator)
    inputs = torch.randn(7, 2, 13, width, device="cuda", generator=generator).bfloat16()
    mix = Mixer(inputs[0])
    completed = (inputs[0],)
    for partial in inputs[1:]:
        actual = mix(module, completed, partial)
        torch.testing.assert_close(actual, module(completed, partial), rtol=0, atol=0)
        completed = (*completed, partial)


def test_batched_hierarchy_handles_permutations_and_unequal_counts():
    from tabkit.models.lattice_v1_1.modeling_lattice_v1_1 import dense_class_probabilities

    labels = torch.tensor([[0, 0, 0, 1, 2, 3, 4], [4, 4, 4, 0, 1, 2, 3]])
    rows = torch.arange(18).float().reshape(2, 9, 1)
    calls = []

    def frequencies(joint, targets, width):
        calls.append(len(joint))
        counts = torch.nn.functional.one_hot(targets, width).float().mean(1)
        return counts[:, None].expand(-1, 2, -1)

    result = dense_class_probabilities(
        rows, labels, num_classes=5, max_classes=2, predict=frequencies
    )
    assert calls[0] == 2 and all(n == 1 for n in calls[1:])
    expected = torch.nn.functional.one_hot(labels, 5).float().mean(1)
    torch.testing.assert_close(result, expected[:, None].expand(-1, 2, -1))


@pytest.mark.parametrize("task", ["classification", "regression"])
@torch.no_grad()
def test_ranked_cells_use_full_support_for_offloaded_cache(task):
    from tabkit.fit_offload import fit_offload

    head = _head(task)
    x = torch.randn(2, 23, 5, generator=torch.Generator().manual_seed(18))
    x[:, ::4, 1] = torch.nan
    x[:, :17, 2] = torch.nan
    mask = torch.tensor([False, False, False, True, True])
    y = torch.arange(17).repeat(2, 1)
    y = y % 3 if task == "classification" else y.float()
    expected = head(x, y, mask)
    with fit_offload("cpu", x.device):
        state = head.encode_support(x[:, :17], y, mask)
    assert state[2]["reference"].shape == (2, 5, 17)
    actual = head.decode_query(x[:, 17:], state)
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)


@pytest.mark.parametrize("members,seed", [(1, 0), (4, 7), (8, 42)])
@pytest.mark.parametrize("kind", ["numeric", "mixed", "categorical"])
def test_wide_member_inputs(monkeypatch, members, seed, kind):
    from tabkit.models.lattice_v1_1.configuration_lattice_v1_1 import LatticeV11Config
    from tabkit.models.lattice_v1_1.recipe import Ensemble

    rng = np.random.default_rng(23)
    x = pd.DataFrame(rng.normal(size=(87, 1117)))
    cats = []
    if kind == "categorical":
        x = pd.DataFrame(rng.integers(0, 4, size=x.shape), dtype=float)
        x.iloc[80:] = 7
        cats = list(range(x.shape[1]))
    elif kind == "mixed":
        x["group"] = [str(i % 53) for i in range(len(x))]
        x.loc[80:, "group"] = "unseen"
        cats = [1117]
    x.iloc[::3, ::7] = np.nan
    x.iloc[:, 1] = np.nan
    x.iloc[:, 2] = 1
    y = np.arange(80) % 3
    config = LatticeV11Config(task="classification", seed=seed, num_estimators=members)
    ref = Ensemble(config, cats, torch.device("cpu"))
    support, target = ref.fit_transform(x[:80], y)
    expected = ref.transform(x[80:])
    # Exercise small blocks on CPU-only CI without changing the public recipe.
    monkeypatch.setattr(Ensemble, "_wide_budget", lambda self, rows, width: 1 << 21)
    plan = Ensemble(config, cats, torch.device("cpu"))
    values, labels = plan.fit_transform(x[:80], y)
    assert plan.wide_blocks is not None
    assert len(plan.code_columns) == plan.indices[plan.mask].unique().numel()
    assert torch.equal(labels, target[:members])
    for attr in ("indices", "signs", "labels", "mask"):
        assert torch.equal(getattr(plan, attr), getattr(ref, attr)[:members])
    restored = pickle.loads(pickle.dumps(plan))
    restored.to(torch.device("cpu"))
    for actual, full in ((values, support), (restored.transform(x[80:]), expected)):
        torch.testing.assert_close(actual, full[:members], rtol=0, atol=1e-14, equal_nan=True)


@pytest.mark.parametrize("cache", [False, True])
def test_wide_classification_replay(monkeypatch, cache):
    from tabkit.models.lattice_v1_1.recipe import Ensemble

    x = pd.DataFrame(np.random.default_rng(5).normal(size=(29, 1051)))
    x.iloc[::4, ::11] = np.nan
    x["group"] = ["a", "b", None] * 9 + ["new", "a"]
    y = np.arange(24) % 3
    head = _head("classification", member_batch_size=3)
    prepare = head.prepare_context if cache else head.prepare_support
    with prepare(x[:24], y) as context:
        expected = context.predict(x[24:]).probabilities
    monkeypatch.setattr(Ensemble, "_wide_budget", lambda self, rows, width: 1 << 24)
    with prepare(x[:24], y) as context:
        np.testing.assert_array_equal(context.predict(x[24:]).probabilities, expected)
        with pickle.loads(pickle.dumps(context)) as restored:
            np.testing.assert_array_equal(restored.predict(x[24:]).probabilities, expected)


@pytest.mark.parametrize("kept", [0, 1, 499, 500, 501])
def test_wide_retained_boundary(monkeypatch, kept):
    from tabkit.models.lattice_v1_1.configuration_lattice_v1_1 import LatticeV11Config
    from tabkit.models.lattice_v1_1.recipe import Ensemble

    config = LatticeV11Config(task="classification", seed=42, num_estimators=8)
    device = torch.device("cpu")
    x = np.random.default_rng(18).standard_normal((89, 1200), dtype=np.float32)
    x[:80, kept:] = 1
    x[:80, kept::2] = np.nan
    x[::7, :kept:3] = np.nan
    y = np.arange(80) % 3
    ref = Ensemble(config, [], device)
    support, target = ref.fit_transform(x[:80], y)
    query = ref.transform(x[80:])

    monkeypatch.setattr(Ensemble, "_wide_budget", lambda self, rows, width: 1 << 21)
    plan = Ensemble(config, [], device)
    values, labels = plan.fit_transform(x[:80], y)
    assert plan.wide_blocks is not None
    assert len(plan.positions) == kept
    assert torch.equal(labels, target)
    restored = pickle.loads(pickle.dumps(plan))
    actual = restored.transform(x[80:])
    torch.testing.assert_close(values, support, rtol=0, atol=1e-14, equal_nan=True)
    torch.testing.assert_close(actual, query, rtol=0, atol=1e-14, equal_nan=True)


def test_wide_budget_respects_fit_scope(monkeypatch):
    from tabkit.fit_offload import fit_offload
    from tabkit.models.lattice_v1_1.configuration_lattice_v1_1 import LatticeV11Config
    from tabkit.models.lattice_v1_1.recipe import Ensemble

    monkeypatch.setattr("tabkit.batching.cuda_available_bytes", lambda device: 32 << 30)
    config = LatticeV11Config(task="classification", seed=42, num_estimators=8)
    plan = Ensemble(config, [], torch.device("cuda:0"))
    with fit_offload(None, None, 256 << 20):
        assert plan._wide_budget(2500, 1776) == 256 << 20
        assert plan._wide_budget(2500, 500) is None
    assert plan._wide_budget(2500, 1776) is None

"""LightPFN member caching, checkpoint reuse and refits across both generations."""

import os
from importlib import import_module
from pathlib import Path

import numpy as np
import pytest
import torch

from tiny_models import mixed_table, save_lightpfn_checkpoint, task_factory


def small_network(family, task="classification"):
    from tabkit import AutoConfig

    module = AutoConfig.for_model(family, task=task, interface="native").model_type
    network = import_module(f"tabkit.models.{module}.layers.network")
    config = network.Config(col_dim=16, col_blocks=1, row_blocks=1, icl_blocks=1)
    if task == "regression":
        config.head = "quantiles"
    return network.LightPFN(config)


def test_column_replay_matches_joint_pass_with_nonstandard_inducing_count(monkeypatch):
    from tabkit.models.lightpfn_v2.configuration_lightpfn_v2 import LightPFNV2Architecture
    from tabkit.models.lightpfn_v2.layers import _triton_ops
    from tabkit.models.lightpfn_v2.layers.column import ColumnStage

    monkeypatch.setattr(_triton_ops, "HAS_TRITON", False)
    stage = ColumnStage(LightPFNV2Architecture(col_dim=32, n_inducing=5)).eval()
    with torch.inference_mode():
        for block in stage.cell_blocks:
            block.attn.out.reset_parameters()
            block.mlp.fc2.reset_parameters()
        cells = torch.randn(3, 11, 32)
        support, cache = stage.context_mne(cells[:, :7].clone())
        query = stage.query_mne(cells[:, 7:].clone(), cache)
        joint = stage.context_query_mne(cells.clone(), 7)
        torch.testing.assert_close(joint, torch.cat((support, query), dim=1))


@pytest.mark.parametrize("family", ["LightPFN", "LightPFN-2"])
def test_fitted_multiclass_gradients(tmp_path, family):
    from inference_checks import check_tensor_query

    model = small_network(family)
    # The zero-initialized projection makes every untrained row token identical.
    model.row.blocks[0].attn.out.reset_parameters()
    save_lightpfn_checkpoint(model, tmp_path)
    check_tensor_query(family, "classification", weights=tmp_path / "model.safetensors")


def test_missing_cell_has_zero_gradient():
    from tabkit.models._lightpfn_shared.layers import normalize_cells

    values = torch.tensor([[[torch.nan], [1.]]], requires_grad=True)
    stats = dict(mean=torch.zeros(1, 1), std=torch.ones(1, 1),
                 sorted=torch.arange(3.).view(1, 1, 3), cnt=torch.tensor([[3]]))
    z, _, _ = normalize_cells(values, stats)
    grad, = torch.autograd.grad(z.sum(), values)
    assert grad[0, 0] == 0 and grad[0, 1] > 0


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_member_cache_roundtrip(task, tmp_path):
    from tabkit.member_cache import record_member_transfers

    snapshot = os.getenv("LIGHTPFN2_WEIGHTS")
    if not snapshot or os.getenv("TEST_TAB_DEVICE") != "cuda" or not torch.cuda.is_available():
        pytest.skip("Requires LIGHTPFN2_WEIGHTS and TEST_TAB_DEVICE=cuda")
    cls = task_factory(task)
    role = "classifier" if task == "classification" else "regressor"
    head = cls.from_native_checkpoint("LightPFN-2", Path(snapshot) / role, num_estimators=3)
    head.save_pretrained(tmp_path)
    head = cls.from_pretrained(tmp_path, device="cuda")
    x, y, q = mixed_table(task)

    def output(context):
        return context.predict(q).probabilities if task == "classification" else context.predict_point(q)

    with head.prepare_context(x, y, batch_cells=0) as resident:
        expected = output(resident)
    with head.prepare_context(x, y, batch_cells=0, stream_from_cpu=True) as streamed:
        assert set(streamed.cache_info().bytes_by_device) == {"cpu"}
        backend = streamed._state.backend
        net = backend.model_
        streamed._state.move_offloaded_with_owner("cuda")
        assert backend.model_ is net
        with record_member_transfers() as stats:
            np.testing.assert_allclose(output(streamed), expected, rtol=2e-5, atol=2e-5)
        assert stats.groups >= 3 and stats.nbytes > 0
        streamed.offload()
        streamed.move_with_owner("cpu")
        assert np.isfinite(output(streamed)).all()
        streamed.move_with_owner("cuda")
        np.testing.assert_allclose(output(streamed), expected, rtol=2e-5, atol=2e-5)


def test_public_table_budget_splits_released_members(tmp_path):
    from tabkit import AutoModel

    network = small_network("LightPFN-2")
    save_lightpfn_checkpoint(network, tmp_path)
    x, y, q = mixed_table("classification")
    options = dict(task="classification", device="cpu", weights=tmp_path / "model.safetensors",
                   num_estimators=3, n_jobs=1)

    grouped = AutoModel.from_name("LightPFN-2", **options).fit(x, y)
    # Enough workspace for one encoder view of this table.
    budget = len(x) * (4 * x.shape[1] * network.cfg.col_dim + 12 * network.cfg.icl_dim)
    split = AutoModel.from_name(
        "LightPFN-2", memory_budget_bytes=budget, cache_device="cpu_members", query_batch_size=2, **options
    ).fit(x, y)
    # Auxiliary binary subproblems select query rows independently.
    assert split.recipe.execution["cache_traversal"] == "member_first"
    assert split.inference_info()["cache_traversal"] == "query_first"
    assert grouped.inference_info()["member_batch_size"] == 3
    assert split.inference_info()["member_batch_size"] == 1
    np.testing.assert_allclose(split.predict_proba(q), grouped.predict_proba(q), atol=2e-5)


@pytest.mark.parametrize("family, task", [
    ("LightPFN", "classification"),
    ("LightPFN-2", "classification"),
    ("LightPFN-2", "regression"),
])
def test_lightpfn_fixed_groups_obey_request_limit(tmp_path, monkeypatch, family, task):
    from tabkit import AutoModel
    from tabkit.member_cache import record_member_transfers

    network = small_network(family, task)
    save_lightpfn_checkpoint(network, tmp_path)
    x, y, q = mixed_table(task)
    if task == "classification":
        y = y == y[0]  # Fixed binary groups, without auxiliary multiclass heads.
    options = dict(
        task=task, device="cpu", weights=tmp_path / "model.safetensors",
        num_estimators=3, member_batch_size=1, query_batch_size=3, cache_device="cpu_members",
    )
    model = AutoModel.from_name(family, **options).fit(x, y)
    assert model.inference_info()["cache_traversal"] == "member_first"
    predict = model.predict_proba if task == "classification" else model.predict
    expected = np.concatenate([predict(q.iloc[:3]), predict(q.iloc[3:])])
    sizes = []
    name = "predict_logits" if task == "classification" else "predict_quantiles"
    original = getattr(type(network), name)

    def forward(self, ctx, query, *args, **kwargs):
        sizes.append(query.shape[1])
        return original(self, ctx, query, *args, **kwargs)

    monkeypatch.setattr(type(network), name, forward)
    with record_member_transfers() as stats:
        np.testing.assert_allclose(predict(q), expected, atol=2e-5)
    assert stats.reads == 3
    assert sizes == [3, 1] * 3


def test_readonly_lightpfn_network_is_scoped_to_operator_choices(tmp_path):
    from tabkit.inference.loading import load_inference_head

    save_lightpfn_checkpoint(small_network("LightPFN"), tmp_path)

    def load(backend):
        head, _ = load_inference_head(
            "LightPFN", task="classification", shape=(16, 4), num_classes=2,
            weights=tmp_path, readonly_modules=("network",), cached=False,
            rmsnorm_backend=backend, layernorm_backend=backend, rotary_backend=backend,
        )
        return head.network

    daily = load("torch")
    auto = load("auto")
    assert load("auto") is auto and auto is not daily
    assert daily.row.rotary_backend == daily.row.blocks[0].norm_q.rmsnorm_backend == "torch"
    folded = auto.folded()
    assert folded.row.rotary_backend == folded.row.blocks[0].norm_q.rmsnorm_backend == "auto"
    assert any(getattr(m, "layernorm_backend", None) == "auto" for m in folded.modules())


@pytest.mark.parametrize("family", ["LightPFN", "LightPFN-2"])
def test_checkpoint_roundtrip_reuses_only_pristine_execution_weights(tmp_path, family):
    import io
    import pickle

    from tabkit import AutoModelForTabClassification
    from tabkit.frozen_weights import checkpoint_reductions, frozen_checkpoint_head
    from tabkit.member_cache import dump_with_member_buffers
    from tabkit.models._lightpfn_shared import precision

    save_lightpfn_checkpoint(small_network(family), tmp_path)
    path = tmp_path / "model.safetensors"

    def new_head():
        return frozen_checkpoint_head(
            AutoModelForTabClassification, family, path, device="cpu", seed=0,
            num_estimators=1, checkpoint_sidecars=("config.json",), reference=True,
        )

    head = new_head()
    raw, folded = precision.shared_inference_nets(head.network, "cpu", True)
    assert precision.shared_inference_nets(new_head().network, "cpu", True)[1] is folded
    refs = checkpoint_reductions(head)
    assert {id(raw), id(folded)} <= refs.keys()
    stream = io.BytesIO()
    dump_with_member_buffers((head, raw, folded, folded), stream, refs)
    artifact = stream.getvalue()
    assert len(artifact) < path.stat().st_size
    restored_head, restored_raw, restored_folded, alias = pickle.loads(artifact)
    assert restored_raw is raw and restored_folded is folded and alias is folded
    assert id(folded) in checkpoint_reductions(restored_head)

    expected = next(folded.parameters()).detach().clone()
    with torch.no_grad():
        next(folded.parameters()).add_(1)
    assert id(folded) not in checkpoint_reductions(head)
    # Loading a saved fit must also work after edits or in a fresh execution cache.
    for clear in (False, True):
        if clear:
            precision._INFERENCE_NETS.clear()
        _, _, rebuilt, alias = pickle.loads(artifact)
        assert alias is rebuilt and rebuilt is not folded
        torch.testing.assert_close(next(rebuilt.parameters()), expected, atol=0, rtol=0)


@pytest.mark.parametrize(("family", "weights_env"), [("LightPFN", "LIGHTPFN_WEIGHTS_DIR"), ("LightPFN-2", "LIGHTPFN2_WEIGHTS")])
def test_refits_share_only_the_source_network_and_isolate_device_moves(arena_model, tmp_path, family, weights_env):
    import pandas as pd

    snapshot = os.getenv(weights_env)
    if not snapshot or os.getenv("TEST_TAB_DEVICE") != "cuda" or not torch.cuda.is_available():
        pytest.skip("Requires the release weights and CUDA to exercise a live device move")

    config = arena_model(family, weights_dir=Path(snapshot))
    hp = config.manual_configs[0].copy()
    hp.update(hp.pop("ag.refit_hyperparameters"))
    x, y, query = mixed_table("classification")
    labels = pd.Series(pd.Categorical(y).codes, index=x.index)

    def fit(name, target):
        model = config.model_cls(path=str(tmp_path), name=name, problem_type="multiclass",
                                 eval_metric="log_loss", hyperparameters=hp)
        model.fit(X=x, y=target, num_gpus=1, num_cpus=2)
        assert model._borrows_network
        return model

    first, second = fit("first", labels), fit("second", (labels + 1) % 3)
    source = second.model.head.network
    assert first.model.head.network is source
    first_cache, *_ = first.model.context._state.staging_caches()
    second_cache, *_ = second.model.context._state.staging_caches()
    assert first_cache is not second_cache
    expected, other = first.predict_proba(query), second.predict_proba(query)
    assert not np.array_equal(expected, other)
    first.set_device("cpu")
    assert first.model.head.network is not source and next(source.parameters()).is_cuda
    first.set_device("cuda")
    np.testing.assert_array_equal(first.predict_proba(query), expected)
    np.testing.assert_array_equal(second.predict_proba(query), other)


def test_automatic_cell_budget_respects_device_and_explicit_overrides(monkeypatch):
    from tabkit import batching
    from tabkit.models._lightpfn_shared.batching import GPU_CHUNK_CELLS, cell_chunk_size

    model = small_network("LightPFN")
    device = torch.device("cuda")
    monkeypatch.setattr(batching, "chunk_memory_limit", lambda _: 1 << 20)
    with torch.inference_mode():
        assert cell_chunk_size("auto", device, model) == 2048
        assert cell_chunk_size("auto", "cpu", model) == 1024 * torch.get_num_threads()
        assert cell_chunk_size(123, device, model) == 123
        assert cell_chunk_size(None, device, model) is None
        monkeypatch.setattr(batching, "chunk_memory_limit", lambda _: 1 << 40)
        assert cell_chunk_size("auto", device, model) == GPU_CHUNK_CELLS

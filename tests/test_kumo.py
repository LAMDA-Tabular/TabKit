import numpy as np
import pandas as pd
import pytest
import torch
from tiny_models import small_kumo_architecture

from tabkit import (
    KumoConfig,
    TabTask,
)
from tabkit import AutoModelForTabClassification as AutoClassifier


def test_icl_head_count_defaults_and_overrides():
    for size, heads in (("small", 8), ("medium", 8), ("large", 16)):
        assert KumoConfig(size=size).num_icl_heads == heads
    with pytest.raises(ValueError, match="positive integer"):
        KumoConfig(num_icl_heads=0)
    with pytest.raises(ValueError, match="ICL width"):
        KumoConfig(icl_channels=64, num_icl_heads=3)
    with pytest.raises(ValueError, match="divisible by 2"):
        KumoConfig(size="medium", icl_channels=48, num_icl_heads=3)


def test_named_size_rejects_another_checkpoint(tmp_path):
    # The size is encoded by the tensor dimensions even if the file is renamed.
    path = tmp_path / "renamed.pt"
    torch.save(
        {
            "row_embedding.readout_token": torch.zeros(4, 256),
            "icl_block.norm.weight": torch.ones(1024),
        },
        path,
    )
    with pytest.raises(ValueError, match="medium.*large"):
        AutoClassifier.from_native_checkpoint("Kumo-Medium", path)


def test_half_precision_member_logits_are_averaged_in_float32():
    from tabkit.models.kumo.processing_kumo import KumoContext
    from tabkit.models.kumo.recipe import KumoRecipe

    x = pd.DataFrame({"x": [0.0, 1.0, 2.0]})
    recipe = KumoRecipe(x, [0, 1, 2], None, KumoConfig(num_estimators=2), "cpu")
    recipe.members[0].offset.fill_(1)
    recipe.members[1].offset.fill_(2)
    state = KumoContext(None, recipe, batch_size=2)
    logits = torch.tensor(
        [[[2.4140625, -1.0, 0.5]], [[2.416015625, -1.0, 0.75]]], dtype=torch.float16
    )
    # Each member predicts its own cyclic class order.
    scores = [
        recipe.scores(m, row.roll(-int(m.offset), -1))
        for m, row in zip(recipe.members, logits)
    ]
    actual = state._aggregate(scores, levels=()).probabilities
    expected = logits.roll(-1, -1).float().mean(0).softmax(-1).roll(1, -1)
    np.testing.assert_array_equal(actual, expected.numpy())


def test_query_fusion_respects_rotary_and_norm_hooks():
    from tabkit.models.kumo.attention import Attention, QueryScaling, Rotary
    from tabkit.nn import configure_operators

    scaling = QueryScaling(2)
    rotary = Rotary(16)
    attn = Attention(32, 2, scaling, rotary, "sdpa", 256, "row")
    configure_operators(attn, rmsnorm_backend="auto")
    x = torch.randn(2, 7, 32)
    rotated = rotary(attn.project_query(x))
    norm = attn.query_transform[-1]
    with norm.register_forward_pre_hook(lambda _, args: torch.testing.assert_close(args[0], rotated)):
        attn.scaled_query(x, 7)
    with rotary.register_forward_hook(lambda _, args, output: torch.zeros_like(output)):
        assert torch.count_nonzero(attn.scaled_query(x, 7)) == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("backend", ["torch", "triton"])
def test_kumo_norm_returns_autocast_dtype_during_inference(backend):
    from tabkit.models.kumo.layers import ICLBlock

    if backend == "triton":
        pytest.importorskip("triton")
        if torch.version.cuda is None or torch.cuda.get_device_capability() < (8, 0):
            pytest.skip("requires supported NVIDIA hardware")
    norm = ICLBlock(KumoConfig(icl_channels=64, num_icl_layers=1)).norm.cuda()
    norm.rmsnorm_backend = backend
    x = torch.randn(7, 64, device="cuda")
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        result = norm(x)
        expected = torch.nn.functional.rms_norm(x, (64,), norm.weight, norm.eps).half()
    torch.testing.assert_close(result, expected)


@torch.inference_mode()
def test_row_rotations_share_the_table_only_within_one_forward(monkeypatch):
    from tabkit.models.kumo.attention import Rotary

    head = AutoClassifier.from_config(KumoConfig(**small_kumo_architecture(num_embedding_layers=2))).eval()
    original = Rotary.tables
    calls = []

    def record(self, x):
        cos, sin = original(self, x)
        calls.append(cos)
        return cos, sin

    monkeypatch.setattr(Rotary, "tables", record)
    x, y = torch.randn(1, 13, 5), torch.arange(9).remainder(3)[None]
    head(x, y)
    first, *rest = calls
    assert len(rest) == 3 and len(rest[-1]) < len(first)
    assert all(t.data_ptr() == first.data_ptr() for t in rest)
    calls.clear()
    head(x, y)
    assert calls[0].data_ptr() != first.data_ptr()


def test_predictions_and_contexts():
    model = AutoClassifier.from_config(
        KumoConfig(**small_kumo_architecture(num_icl_layers=2))
    ).eval()
    x = pd.DataFrame({"n": range(12), "color": ["red", "blue", None] * 4})
    q = pd.DataFrame({"color": ["blue", "other"], "n": [1.0, np.nan]})
    y = np.array(["x", "y"] * 6)
    direct = model.predict(TabTask(x, y, q))
    a = model.prepare_context(x, y)
    b = model.prepare_context(x, np.where(y == "x", 31, 29))
    np.testing.assert_allclose(
        a.predict(q).probabilities, direct.probabilities, atol=2e-5
    )
    assert b.predict(q).classes.tolist() == [29, 31]
    assert a.predict(q).classes.tolist() == ["x", "y"]
    np.testing.assert_allclose(
        a.predict(q.iloc[:1]).probabilities, direct.probabilities[:1], atol=2e-5
    )


@pytest.mark.parametrize("size", ["small", "medium", "large"])
@torch.inference_mode()
def test_fp8_cache_attends_to_the_stored_precision_during_fit(size, monkeypatch):
    from tabkit.models.kumo.layers import Block, ICLBlock
    from tabkit.nn.kv_cache import FP8PerHeadTensor

    config = KumoConfig(
        size=size, icl_channels=64, num_icl_layers=2, kv_cache_format="fp8_per_head"
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(706)
        block = ICLBlock(config).eval()
        for layer in block.layers:
            # The default zero output projection would hide errors in attention.
            torch.nn.init.normal_(layer.attn.out_lin.weight, std=0.1)
        rows = torch.randn(2, 19, 64)
        y = torch.randint(0, 3, (2, 13))

    cache = {}
    block(rows[:, :13], y, cache)
    replay = block(rows[:, 13:], y[:, :0], cache)
    record_with_queries = block(rows, y, {})

    # Independent reference: round every projected head before uncached attention.
    projections = Block.projections

    def rounded_projections(self, history):
        return tuple(
            FP8PerHeadTensor.pack(t).dense(t.dtype) for t in projections(self, history)
        )

    monkeypatch.setattr(Block, "projections", rounded_projections)
    expected = block(rows, y)
    torch.testing.assert_close(replay, expected)
    torch.testing.assert_close(record_with_queries, expected)


def test_chunked_cells_share_support_mean_and_preserve_readout(monkeypatch):
    from tabkit.models.kumo.layers import CellEmbedding
    from tabkit.nn import fourier

    layer = CellEmbedding(32)
    x = torch.randn(2, 11, 5)
    x[:, ::2, 1] = torch.nan
    x[:, :7, 3] = torch.nan
    categorical = torch.tensor([[False, True, False, False, True]]).expand(2, -1)
    expected = layer(x.requires_grad_(), categorical, 7, None)
    (grad,) = torch.autograd.grad(expected.sum(), x)
    assert grad.isfinite().all() and not grad[:, :7, 3].count_nonzero()
    expected = expected.detach()

    monkeypatch.setattr(fourier, "fourier_chunk_rows", lambda *args, **kwargs: 3)
    sizes = []
    layer.nan_lin.register_forward_pre_hook(lambda _, args: sizes.append(args[0].size(-3)))
    cache = {}
    workspace = torch.zeros(2, 11, 7, 32)
    with torch.inference_mode():
        cells = layer(x, categorical, 7, cache, out=workspace[..., 2:, :])
        assert sizes == [3, 3, 3, 2]
        replay = layer(x[:, 7:], categorical, 0, cache)
    torch.testing.assert_close(cells, expected)
    torch.testing.assert_close(replay, expected[:, 7:])
    assert cells.data_ptr() == workspace[..., 2:, :].data_ptr()
    assert not workspace[..., :2, :].count_nonzero()


def test_row_encoder_reuses_one_workspace_across_layers():
    from tabkit.models.kumo.layers import RowEmbedding

    encoder = RowEmbedding(KumoConfig(cell_channels=32, num_embedding_layers=2))
    x = torch.randn(2, 9, 5)
    y = torch.randint(0, 3, (2, 6))
    categorical = torch.zeros(2, 5, dtype=torch.bool)
    with torch.enable_grad():
        expected = encoder(x, y, categorical).detach()

    storage = []

    def record_workspace(module, args, kwargs):
        storage.append(kwargs["out"].untyped_storage().data_ptr())

    for module in (
        encoder.cell_embedding,
        *encoder.row_blocks,
        *(col.output_block for col in encoder.col_blocks),
    ):
        module.register_forward_pre_hook(record_workspace, with_kwargs=True)
    with torch.no_grad():
        actual = encoder(x, y, categorical)
    assert len(storage) == 5 and len(set(storage)) == 1
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("query_length", [2, 7])
def test_row_block_chunks_projections_and_mlp_in_place(monkeypatch, query_length):
    from tabkit.models.kumo import layers

    block = layers.RowEmbedding(KumoConfig(cell_channels=32)).row_blocks[0]
    with torch.no_grad():
        torch.nn.init.normal_(block.attn.out_lin.weight, std=0.1)
        torch.nn.init.normal_(block.mlp[-1].weight, std=0.1)
        tokens = torch.randn(2, 5, 7, 32)
        expected = block(tokens[..., :query_length, :], block.projections(tokens))
        workspace = tokens.clone()
        monkeypatch.setattr(layers, "_block_batch_limit", lambda *_: 3)
        sizes = []
        block.key_value_norm.register_forward_pre_hook(
            lambda _, args: sizes.append(args[0].shape[0])
        )
        actual = layers.RowEmbedding._mix_rows(block, workspace, query_length, inplace=True)
    assert sizes == [3, 3, 3, 1]
    assert actual.data_ptr() == workspace.data_ptr()
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(workspace[..., query_length:, :], tokens[..., query_length:, :])


@pytest.mark.parametrize("kv_format", ["native", "fp8_per_head"])
def test_column_output_chunks_strided_features_with_matching_keys(monkeypatch, kv_format):
    from tabkit.models.kumo import layers
    from tabkit.nn.kv_cache import cache_projections

    block = layers.ColumnBlock(32, 3)
    with torch.no_grad():
        torch.nn.init.normal_(block.output_block.attn.out_lin.weight, std=0.1)
        torch.nn.init.normal_(block.output_block.mlp[-1].weight, std=0.1)
        workspace = torch.randn(2, 9, 6, 32)
        readout = workspace[:, :, :1].clone()
        features = workspace[:, :, 1:].transpose(1, 2)
        kv = cache_projections(block.projections(features), kv_format)
        expected = block(features, kv, inplace=False)
        monkeypatch.setattr(layers, "_block_batch_limit", lambda *_: 3)
        sizes = []
        block.output_block.mlp.register_forward_pre_hook(
            lambda _, args: sizes.append(args[0].shape[0])
        )
        actual = block(features, kv, inplace=True)
    assert sizes == [3, 3, 3, 1]
    assert actual.data_ptr() == features.data_ptr()
    torch.testing.assert_close(workspace[:, :, :1], readout)
    torch.testing.assert_close(actual, expected)


def test_train_new_readout_and_reload(tmp_path):
    config = KumoConfig(
        readout="gated",
        num_icl_layers=2,
        num_embedding_layers=1,
        cell_channels=32,
        icl_channels=64,
    )
    model = AutoClassifier.from_config(config)
    features = torch.randn(2, 10, 3)
    context_labels = torch.randint(0, 2, (2, 8))
    query_targets = torch.randint(0, 2, (2, 2))
    categorical = torch.zeros(2, 3, dtype=torch.bool)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    scores = model(features, context_labels, categorical)
    torch.nn.functional.cross_entropy(
        scores.reshape(-1, 10), query_targets.flatten()
    ).backward()
    gate = model.network.row_project.score.weight
    before = gate.detach().clone()
    assert torch.isfinite(gate.grad).all() and gate.grad.abs().sum() > 0
    optimizer.step()
    assert not torch.equal(gate, before)
    model.save_pretrained(tmp_path)
    restored = AutoClassifier.from_pretrained(tmp_path)
    assert restored.config == config
    with torch.no_grad():
        torch.testing.assert_close(
            restored(features, context_labels, categorical),
            model.eval()(features, context_labels, categorical),
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA workspace sizing")
@pytest.mark.parametrize("batch", [(5,), (2, 3)])
def test_column_induction_respects_chunk_limit_and_member_order(monkeypatch, batch):
    from math import prod
    from tabkit.models.kumo import layers

    block = layers.ColumnBlock(32, 4).cuda().eval()
    cells = torch.randn(*batch[:-1], 11, batch[-1], 32, device="cuda")
    context = cells.transpose(-2, -3)
    with torch.no_grad():
        block.inducing_block.attn.out_lin.weight.normal_(std=0.1)
        monkeypatch.setattr(layers, "chunk_memory_limit", lambda device: 2**40)
        expected = block._induce_columns(context)
        # At FP32 SDM budgets eight intermediates for each column.
        monkeypatch.setattr(
            layers, "chunk_memory_limit", lambda device: 2 * 8 * 11 * 32 * 4
        )
        batches = []
        hook = block.inducing_block.register_forward_pre_hook(
            lambda module, args: batches.append(args[0].size(0))
        )
        try:
            result = block._induce_columns(context)
        finally:
            hook.remove()
    assert batches == [
        min(2, prod(batch) - start) for start in range(0, prod(batch), 2)
    ]
    torch.testing.assert_close(result, expected)


def test_batch_budget_caps_members_and_query_rows():
    from tabkit.models.kumo.inference import KumoBatchSizing

    config = KumoConfig(num_estimators=8)
    cost = KumoBatchSizing.from_config(config, 4096, 16, 3, torch.float16)
    assert cost.members(8, None) == 1 and cost.queries(1, None) is None
    assert cost.members(8, cost.fit_per_member * 2) == 2
    assert cost.members(8, cost.fit_per_member * 9) == 8
    assert (
        cost.queries(4, 32 * (4 * cost.query_per_member_row + 8 * 8 * (8 * 16 + 4 * 3)))
        == 32
    )

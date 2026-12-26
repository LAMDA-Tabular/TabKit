"""RefineICL-2 keeps exchanged readouts and task registers out of table axes."""

import numpy as np
import pytest
import torch
from safetensors.torch import save_file
from tiny_models import mixed_table, small_config, task_factory

import tabkit as tk
from tabkit.fit_offload import fit_offload


def test_readout_exchange_and_register_cache():
    options = small_config("RefineICLV2")
    head = tk.RefineICLV2ForTabClassification(tk.RefineICLV2Config(**options)).eval()
    # A fresh residual projection is zero. Activate it to exercise register gradients.
    for layer in head.network.icl_block.layers:
        torch.nn.init.normal_(layer.update_out.weight, std=0.02)
    x = torch.randn(2, 17, 3)
    y = torch.arange(12).repeat(2, 1) % 3
    scores = head(x, y)
    scores.square().mean().backward()
    grad = head.network.icl_block.task_registers.grad
    assert grad.isfinite().all() and grad.abs().sum() > 0
    with torch.no_grad(), fit_offload("cpu", x.device):
        state = head.encode_support(x[:, :12], y)
        _, kind, cache = state
        assert kind == "kv"
        assert cache["column_attention", 0][0].size(-4) == 3
        assert cache["column_attention", 1][0].size(-4) == 3 + 4
        assert cache["row_attention", 0][0].shape[-3:-1] == (12 + 8, 2)
        torch.testing.assert_close(head.decode_query(x[:, 12:], state), scores)


def test_release_layout_and_regression_attention(tmp_path):
    name = "RefineICLV2"
    options = small_config(name)
    head = task_factory("regression").from_name(name, interface="native", **options)
    raw = {
        ("icl_block." + key if key.startswith("head.") else key): value.clone()
        for key, value in head.network.state_dict().items()
    }
    raw["row_embedding.readout_exchange_version"] = torch.tensor(1)
    path = tmp_path / "release.safetensors"
    save_file(raw, path)
    with pytest.raises(ValueError, match="classification"):
        tk.RefineICLV2ForTabClassification.from_native_checkpoint(path, **options)
    loaded = tk.RefineICLV2ForTabRegression.from_native_checkpoint(path, **options)
    loaded.save_pretrained(tmp_path / "model")
    model = tk.AutoModel.from_name(
        "RefineICL-2", task="regression", pretrained_dir=tmp_path / "model",
        device="cpu", num_estimators=3, member_batch_size=2, random_state=7,
    )
    x, y, query = mixed_table("regression")
    weights, positions = model.fit(x, y).get_attention_readout(query, layer="last_icl")
    np.testing.assert_array_equal(positions, np.random.default_rng(86427).permutation(len(x)))
    assert weights.shape == (len(query), len(x))
    np.testing.assert_allclose(weights.sum(-1), 1, atol=1e-6)

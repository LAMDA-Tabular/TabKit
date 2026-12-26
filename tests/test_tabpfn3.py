"""SDK-independent dispatch, checkpoint task selection and member KV for TabPFN-3."""

import numpy as np
import pytest
import torch
from tiny_models import small_tabpfn3_architecture

import tabkit as tk
from tabkit.models.tabpfn_v3.inference import checkpoint, release_member_count


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_task_checkpoint_and_common_context(task, tmp_path, block_model_sdks):
    block_model_sdks("tabpfn")
    clf = task == "classification"
    factory = (
        tk.AutoModelForTabClassification
        if clf
        else tk.AutoModelForTabRegression
    )
    other = (
        tk.AutoModelForTabRegression
        if clf
        else tk.AutoModelForTabClassification
    )
    architecture = small_tabpfn3_architecture(
        max_num_classes=4 if clf else 0, nlayers=2, icl_num_kv_heads_test=1,
    )
    network = factory.from_name(
        "TabPFN-3", interface="native", architecture=architecture
    )
    path = checkpoint(task, tmp_path)
    torch.save(
        dict(
            architecture_name="tabpfn_v3",
            config=architecture,
            inference_config={"N_ESTIMATORS": 3},
            state_dict=network.network.state_dict(),
        ),
        path,
    )
    with pytest.raises(ValueError, match="checkpoint"):
        other.from_native_checkpoint("TabPFN-3", path)
    head = factory.from_native_checkpoint("TabPFN-3", path, member_batch_size=2)
    assert head.config.num_estimators == 3
    head.save_pretrained(tmp_path / "saved")
    restored = factory.from_pretrained(tmp_path / "saved")
    x = np.random.default_rng(15).normal(size=(24, 3))
    y = np.arange(16) % 3 if clf else np.sin(x[:16, 1])
    with torch.no_grad():
        output = restored.forward_tables(
            torch.tensor(x[None], dtype=torch.float32),
            torch.tensor(y[None], dtype=torch.float32),
            output_row_embeddings=True,
        )
    assert output.row_embeddings.shape[:2] == output.scores.shape[:2] == (1, 8)
    assert output.logits is output.scores
    predict = "probabilities" if clf else "mean"
    uncached = getattr(restored.predict(tk.TabTask(x[:16], y, x[16:])), predict)
    with restored.prepare_context(x[:16], y, stream_from_cpu=True) as ctx:
        assert ctx.cache_bytes > 0
        for start in (16, 20):
            actual = getattr(ctx.predict(x[start : start + 4]), predict)
            np.testing.assert_allclose(
                actual, uncached[start - 16 : start - 12], rtol=2e-5, atol=2e-5
            )
    model = tk.AutoModel.from_name(
        "TabPFN-3",
        task=task,
        recipe="common",
        weights=tmp_path,
        n_estimators=3,
        device="cpu",
    ).fit(x[:16], y)
    pred = model.predict_proba(x[16:]) if clf else model.predict(x[16:])
    np.testing.assert_allclose(pred, uncached, rtol=2e-5, atol=2e-5)
    weights, positions = model.get_attention_readout(x[16:], layer="last_icl", average_over_estimators=False)
    assert weights.shape == (3, 8, 16)
    np.testing.assert_array_equal(positions, np.arange(16))
    np.testing.assert_allclose(weights.sum(-1), 1, atol=1e-6)


def test_release_counts_follow_task_feature_budget():
    assert release_member_count("classification", 1774) == 9
    assert release_member_count("regression", 1774) == 8
    assert release_member_count("classification", 8000) == 32

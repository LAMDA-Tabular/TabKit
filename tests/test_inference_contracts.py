"""Public cache and query semantics on synthetic or locally installed weights."""

import os

import pandas as pd
import pytest
import torch
from inference_checks import check_tensor_query

import tabkit as tk
from tabkit.testing import check_inference


def test_category_policy_reports_the_original_width():
    from tabkit.inference.runtime import prepare_profile_inputs

    table = pd.DataFrame({"x": [0.1, 0.2], "c": pd.Categorical(["a", "b"])})
    inputs = prepare_profile_inputs(
        "Lattice", "classification", table, [0, 1], {"column_types": "category"}, 0
    )
    assert inputs.categorical == ("c",)
    assert inputs.summary["input_features"] == 2


@pytest.mark.parametrize("task", ["classification", "regression"])
@pytest.mark.parametrize("name", ["Kumo-Small", "TabFM"])
def test_table_inference_contract(tiny_weights, task, name):
    # Exercise a full member group and a partial one. Release checks use the full preset.
    check_inference(name, task, weights=tiny_weights, num_estimators=3, member_batch_size=2)


@pytest.mark.parametrize("task", ["classification", "regression"])
@pytest.mark.parametrize("name", ["Kumo-Small", "TabFM"])
def test_tensor_query_contract(tiny_weights, task, name):
    check_tensor_query(name, task, weights=tiny_weights)


@pytest.mark.parametrize("name,options", [
    ("Kumo-Small", {"cache_content": "repr"}),
    ("TabFM", {}),
    ("TabFM", {"forward_numerics": "sdm", "preprocessing": {"backend": "torch"}}),
])
def test_fit_offload_across_row_and_column_tiles(tiny_weights, monkeypatch, name, options):
    import tabkit.fit_offload as staging

    # Force uneven tiles while retaining complete columns for inducing attention.
    monkeypatch.setattr(staging, "fit_chunk_bytes", lambda _: 4096)
    x = torch.randn(34, 7, generator=torch.Generator().manual_seed(42))
    x[::4, 0] = torch.nan
    y = torch.arange(29) % 3
    settings = dict(
        task="classification", weights=tiny_weights, device="cpu", cache_device="cpu_members",
        num_estimators=3, member_batch_size=2, **options,
    )
    reference = tk.AutoModel.from_name(name, **settings).fit(x[:29], y)
    expected = reference.predict_proba(x[29:])
    model = tk.AutoModel.from_name(name, offload="cpu", **settings).recipe.build().fit(x[:29], y)
    assert not staging.offloading_fit()
    assert model.inference_info()["largest_fit_buffer_bytes"] > 4096
    assert model.cache_info().bytes_by_device == reference.cache_info().bytes_by_device
    for _ in range(2):
        torch.testing.assert_close(model.predict_proba(x[29:]), expected, rtol=1e-5, atol=1e-6)


def test_fit_offload_validates_capabilities_and_scope():
    assert "TabICLv2" in tk.list_models(requires="fit_offload")
    with pytest.raises(ValueError, match="does not support fit activation offload"):
        tk.resolve_inference_profile("TabPFN-3", offload="cpu")
    with pytest.raises(ValueError, match="offload must be"):
        tk.resolve_inference_profile("Kumo-Small", offload="gpu")
    with pytest.raises(ValueError, match="requires a cached context"):
        tk.AutoModel.from_name(
            "Kumo-Small", task="regression", offload="cpu", cache_context=False
        ).recipe


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA staging")
def test_member_transfers_preserve_backwards_across_groups(tiny_weights):
    generator = torch.Generator().manual_seed(42)
    x = torch.randn(24, 5, generator=generator)
    query = torch.randn(4, 5, generator=generator, requires_grad=True)

    def run(placement):
        model = tk.AutoModel.from_name(
            "Kumo-Small", task="classification", weights=tiny_weights, device="cuda",
            num_estimators=4, member_batch_size=1, cache_device=placement,
        ).fit(x, torch.arange(len(x)) % 3)

        def observe_query(event):
            # Only the first group should have started moving at this point.
            assert trace.transfers.groups == int(placement == "cpu_members")

        with tk.record_inference() as trace, tk.inference_callback(observe_query, stages="query"):
            scores = model.predict_tensor(query).scores
        grad, = torch.autograd.grad(scores[:, 0].sum(), query)
        before = model.cache_info()
        prepared = model.prepare_query(query, stage="members")
        assert model.cache_info() == before
        assert all(x.is_cuda for x in prepared.values)
        torch.testing.assert_close(model.predict_tensor(prepared).scores, scores)
        return scores.detach(), grad, trace.metrics()

    expected, ref_grad, resident = run("device")
    scores, grad, staged = run("cpu_members")
    assert resident["member_h2d_bytes"] == 0 < staged["member_h2d_bytes"]
    assert staged["member_cache_reads"] == staged["member_h2d_groups"] == 4
    torch.testing.assert_close(scores, expected)
    torch.testing.assert_close(grad, ref_grad)
    offloaded, _, _ = run("cpu")
    torch.testing.assert_close(offloaded, expected)


def _releases(*, requires=None):
    selection = os.environ.get("TABKIT_CHECK_MODELS", "")
    names = tk.list_models() if selection == "all" else filter(None, selection.split(","))
    for name in names:
        for task, flags in tk.model_info(name)["capabilities_by_task"].items():
            if requires is None or requires in flags:
                yield name, task


@pytest.mark.parametrize("name,task", list(_releases()))
def test_installed_inference_contract(name, task):
    check_inference(name, task)


@pytest.mark.parametrize("name,task", list(_releases(requires="tensor_query")))
def test_installed_tensor_query(name, task):
    check_tensor_query(name, task)

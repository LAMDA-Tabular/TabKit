import json

import numpy as np
import pandas as pd
import pytest
import torch
from tiny_models import small_lightpfn_architecture

import tabkit as tk
from tabkit.inference import plan_batches


def test_planner_respects_query_size_and_cpu_staging():
    memory = tk.BatchMemory(20, 100, 10, 10)
    kwargs = dict(
        total_members=8,
        members="auto",
        queries=4,
        cached=True,
        cache_device="cpu_members",
        memory=memory,
        budget=500,
    )
    assert plan_batches(**kwargs) == tk.BatchPlan(1, 4, 500)
    assert plan_batches(**{**kwargs, "queries": "auto"}) == tk.BatchPlan(2, 3, 500)
    with pytest.raises(MemoryError):
        plan_batches(**{**kwargs, "cache_device": "device"})
    with pytest.raises(MemoryError):
        plan_batches(**{**kwargs, "members": 4})
    assert plan_batches(
        total_members=8, members=2, queries=512, cached=True, cache_device="device"
    ) == tk.BatchPlan(2, 512, None)


def test_query_windows_use_current_cuda_device_unless_indexed(monkeypatch):
    from types import SimpleNamespace

    from tabkit import batching

    fractions = {torch.device("cuda:0"): 0.5, torch.device("cuda:1"): 1.0}
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_per_process_memory_fraction", fractions.__getitem__)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda d: SimpleNamespace(total_memory=1024))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda d: (1024, 1024))
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda d: 0)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda d: 0)
    monkeypatch.setattr(batching, "host_query_budget", lambda: 1024)
    monkeypatch.setenv("SDM_CHUNK_MEMORY_FRACTION", "0.125")

    def spans(device):
        return [w.span for w in batching.query_windows(8, 2, bytes_per_row=16, device=device)]

    assert spans("cuda") == spans("cuda:1") == [slice(0, 8)]
    assert spans("cuda:0") == [slice(0, 4), slice(4, 8)]

    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda d: (128, 1024))
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda d: 160)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda d: 416)
    assert batching.cuda_available_bytes("cuda:0") == 352  # Process fraction limits this GPU.
    assert batching.cuda_available_bytes("cuda") == 384  # Free plus reusable allocator blocks.
    assert batching.cuda_available_bytes("cuda", ceiling=200) == 40
    assert batching.cuda_available_bytes("cuda", ceiling=100) == 0
    assert batching.workspace_budget("cuda", None) == 192
    assert batching.workspace_budget("cuda", None, retained_bytes=256) == 128
    assert batching.workspace_budget("cuda", 96, retained_bytes=256) == 96


def test_serving_budget_respects_joint_members_and_prefetch(monkeypatch):
    from tabkit import batching

    cost = tk.ServingBatchSizing(100, 10, 4, minimum_group_size=2)
    cpu = torch.device("cpu")
    assert cost.fit_plan(4, None, 4, "auto", cpu, 250) == tk.BatchPlan(2, None, 250)
    with pytest.raises(ValueError, match="at least 2"):
        cost.fit_plan(4, 1, 1, None, cpu, None)
    with pytest.raises(MemoryError, match="minimum member group"):
        cost.fit_plan(4, "auto", 4, None, cpu, 150)

    monkeypatch.setattr(batching, "workspace_budget", lambda device, cap: 1024)
    monkeypatch.setattr(batching, "chunk_memory_limit", lambda device: 800)
    cuda = torch.device("cuda")
    assert cost.query_budget(cuda, 600, 125) == 350
    with pytest.raises(MemoryError, match="staging"):
        cost.query_budget(cuda, 250, 125)


def test_fitted_query_plan_uses_forward_width_and_debits_actual_staging(monkeypatch):
    from tabkit import batching
    from tabkit.context import ManagedCache, PreparedContext
    from tabkit.batching import query_batch_plan

    class Cached(ManagedCache):
        max_query_group_size = 2
        max_transfer_group_size = 4
        staging_buffer_bytes = 128

    class Owner:
        def _context_version(self):
            return ()

    monkeypatch.setattr(batching, "workspace_budget", lambda device, cap: 4096)
    monkeypatch.setattr(batching, "chunk_memory_limit", lambda device: 4096)
    cost = tk.ServingBatchSizing(64, 8, 16)
    fit = tk.BatchPlan(8, None, 384)
    cu = torch.device("cuda")
    ctx = PreparedContext(Cached(), kind="kv", rows=10, owner=Owner())
    query, staged = query_batch_plan(fit, cost, cu, 384, "cpu_members", ctx, None)
    assert query == tk.BatchPlan(8, 8, 384, query_group_size=2, transfer_group_size=4)
    assert staged == 128
    fixed = tk.BatchPlan(8, 3, 384)
    resolved, _ = query_batch_plan(fixed, cost, cu, 384, "cpu_members", ctx, None, auto_query_rows=False)
    assert resolved == tk.BatchPlan(8, 3, 384, query_group_size=2, transfer_group_size=4)
    raw, _ = query_batch_plan(fit, cost, cu, 384, "device", None, None)
    assert raw == tk.BatchPlan(8, 4, 384, query_group_size=8)
    support = PreparedContext(Cached(), kind="support", rows=10, owner=Owner())
    assert support.max_query_group_size is None


@pytest.mark.parametrize("name", tk.list_models(interface="native"))
def test_registered_recipe_capabilities(name):
    """Check every size and task without loading weights or writing a bundle."""
    from tabkit.nn._backends import FUSION_OPTIONS

    native = tk.model_info(name)["native"]
    preset = tk.inference_preset(name)
    daily = tk.resolve_inference_profile(name)
    profile = native["inference_profile"]
    assert daily["cache_device"] == profile["cache_device"] == preset.default_cache_device == "device"
    assert daily.get("cache_traversal") == profile.get("cache_traversal")
    assert native["member_batching"] == (preset.member_batch_size is not None)
    assert native["independent_queries"] == preset.independent_queries
    assert (daily["query_batch_size"] == "auto") == preset.independent_queries
    if preset.independent_queries:
        assert callable(preset.serving_batch_sizing)
    else:
        for option in ("query_batch_size", "validation_query_batch_size"):
            with pytest.raises(ValueError, match="independent query rows"):
                tk.resolve_inference_profile(name, **{option: 4})
    if not native["member_batching"]:
        assert daily["member_batch_size"] is None

    operators = {key for key in FUSION_OPTIONS if native[key + "s"]}
    assert daily.keys() & FUSION_OPTIONS.keys() == operators
    automatic = dict.fromkeys(operators, "auto")
    benchmark = tk.resolve_inference_profile(name, benchmark=True)
    assert daily["num_estimators"] == benchmark["num_estimators"] == profile["num_estimators"]
    assert benchmark["cache_device"] == profile["benchmark_cache_device"] == "cpu_members"
    assert benchmark.get("cache_traversal") == profile.get("benchmark_cache_traversal")
    if native["cache_traversals"] and preset.independent_queries:
        assert daily["cache_traversal"] == "query_first"
        assert benchmark["cache_traversal"] == ("query_first" if name == "TabFM" else "member_first")
        for order in native["cache_traversals"]:
            custom = tk.resolve_inference_profile(name, benchmark=True, cache_traversal=order)
            assert custom == benchmark | {"cache_traversal": order}
        with pytest.raises(ValueError, match="cache_traversal"):
            tk.resolve_inference_profile(name, cache_traversal="typo")
    members = profile.get("benchmark_member_options", {})
    for device in ("cpu_members", "device"):
        expected = tk.resolve_inference_profile(name, cache_device=device, member_options=members)
        actual = tk.resolve_inference_profile(name, benchmark=True, cache_device=device)
        assert expected.pop("random_state") == 0
        # Omitted benchmark seeds are supplied by the suite.
        assert actual.pop("random_state", None) == {
            "Causilo": 42, "TabSil-1.5": 0, "TabPFN-2.6": 0,
        }.get(name)
        assert actual == expected | automatic
    if operators:
        assert native["inference_profile"]["benchmark_operators"] == automatic
        assert tk.resolve_inference_profile(name, **automatic) == daily | automatic

    for task in native["tasks"]:
        base = tk.AutoModel.from_name(name, task=task).recipe
        assert base.execution["cache_device"] == "device"
        for key in operators:
            assert daily[key] == base.execution[key] == "torch"
        assert base.processing["view_source"] == "family"
        shared = base.with_transforms("identity", "power", source="shared")
        assert shared.processing["view_source"] == "shared"
        assert tuple(shared.processing["features"]["transforms"]) == ("identity", "power")
        assert shared.processing["output"] == base.processing["output"]
        assert shared.execution.get("forward_numerics") == base.execution.get("forward_numerics")
        if native["native_transform_names"] and base.processing.get("features", {}).get("transforms"):
            assert base.processing.get("transform_option")
        if base.processing.get("transform_option"):
            # TabPFN-3 can defer its schedule to the checkpoint.
            cycle = tuple(reversed(base.processing["features"]["transforms"])) or ("identity",)
            edited = base.with_transforms(*cycle)
            assert edited.processing["view_source"] == "family"
            assert tuple(edited.processing["features"]["transforms"]) == cycle
            assert edited.processing["output"] == base.processing["output"]
            assert edited.execution["cache_device"] == base.execution["cache_device"]
            restored = shared.with_transforms(*cycle, source="family")
            assert restored.processing == edited.processing
        patch = {"temperature": 0.876} if task == "classification" else {"quantile_tails": "exponential"}
        tuned = base.replace(postprocessing=patch)
        assert tuned.processing["features"] == base.processing["features"]
        assert tuned.processing["output"] == base.processing["output"] | patch

        allowed = set(native["members_with_preprocessing"]) & set(native["member_options_by_task"][task])
        flags = dict.fromkeys(allowed & {"feature_shuffle", "class_shuffle"}, "none")
        if "context_sampling" in allowed:
            default = "native" if name == "EXAONE-Tabular-1.5" else "independent"
            assert base.processing["context_sampling"] == default
            assert "balanced_permutation" in native["context_sampling_strategies"]
            flags["context_sampling"] = "balanced_permutation"
        if flags:
            assert shared.with_members(**flags).processing["members"] == flags
        if "sdpa" in native["attention_backends"]:
            assert base.replace(attention_backend="sdpa").execution["attention_backend"] == "sdpa"
        if "fp8_per_head" in native["kv_cache_formats"]:
            quantized = tk.AutoModel.from_name(
                name, task=task, kv_cache_format="fp8_per_head", **native["kv_cache_requires"]
            )
            assert quantized.recipe.execution["kv_cache_format"] == "fp8_per_head"


def test_query_budget_preserves_family_limits_and_accounts_for_wide_inputs():
    cost = tk.ServingBatchSizing.transformer(
        100, 4, elements_per_row=128, outputs=10, max_query_rows=256
    )
    assert cost.queries(1, None) == cost.queries(1, 2**30) == 256
    assert 1 <= cost.queries(2, 64_000) < cost.queries(1, 64_000) < 256

    def row_cost(columns):
        return tk.ServingBatchSizing.row_encoder(
            (256, columns), 8, 2, torch.device("cpu"),
            cell_width=128, row_width=512, readouts=4, inducing_points=128,
            column_layers=3, icl_layers=12,
        )

    narrow, wide = row_cost(50), row_cost(800)
    assert narrow.fit_per_member < wide.fit_per_member
    assert narrow.queries(2, 2**28) > wide.queries(2, 2**28)


def test_tabpfn_releases_use_local_cache_without_sdk(monkeypatch, tmp_path, block_model_sdks):
    monkeypatch.setenv("TABPFN_MODEL_CACHE_DIR", str(tmp_path))
    block_model_sdks("tabpfn")
    releases = {
        "TabPFNv2": ("tabpfn-v2-classifier-finetuned-zk73skhh.ckpt", "tabpfn-v2-regressor.ckpt"),
        "RealTabPFN-2.5": (
            "tabpfn-v2.5-classifier-v2.5_default.ckpt", "tabpfn-v2.5-regressor-v2.5_default.ckpt",
        ),
        "TabPFN-2.6": (
            "tabpfn-v2.6-classifier-v2.6_default.ckpt", "tabpfn-v2.6-regressor-v2.6_default.ckpt",
        ),
        "TabPFN-3": ("tabpfn-v3-classifier-v3_default.ckpt", "tabpfn-v3-regressor-v3_default.ckpt"),
        "TabPFN-3.5-Fast": ("tabpfn-v3.5-fast-20260909.safetensors",) * 2,
    }
    explicit = tmp_path / "custom.ckpt"
    for name, filenames in releases.items():
        preset = tk.inference_preset(name)
        if name in ("TabPFNv2", "RealTabPFN-2.5", "TabPFN-2.6"):
            assert preset.num_estimators_for_features("classification", 32) == 8
        for task, filename in zip(("classification", "regression"), filenames, strict=True):
            cached = tmp_path / filename
            cached.touch()
            assert preset.checkpoint(task, tmp_path) == cached
            assert preset.checkpoint(task, "auto") == cached
            assert preset.checkpoint(task, explicit) == explicit
            assert preset.resolve_weights(task, None) == cached


@pytest.mark.parametrize(
    "size, retained_width", [("small", 512), ("medium", 128), ("large", 128)]
)
def test_kumo_estimate_counts_retained_kv_heads(size, retained_width):
    config = tk.KumoConfig(size=size)
    estimate = tk.inference_preset(f"Kumo-{size}").estimate_memory
    first = estimate(config, 100, 10, 2, torch.float16)
    second = estimate(config, 101, 10, 2, torch.float16)
    # Keys and values, two bytes per element, at every ICL layer.
    assert (
        second.kv_per_member - first.kv_per_member
        == 4 * retained_width * config.num_icl_layers
    )


def test_default_member_counts_follow_the_model_profile():
    from tabkit.auto import native_family
    from tabkit.inference.profiles import default_member_count

    family = native_family("TabICLv2")
    assert [default_member_count(family, "classification", n) for n in (699_999, 700_000)] == [8, 1]
    for name in ("TabFM", "LimiX-2-1016"):
        assert default_member_count(native_family(name), "regression", 100) == 32


def test_tabiclv2_member_batches_and_local_weights(tmp_path):
    preset = tk.inference_preset("TabICLv2")
    cells = (4_000_000, 4_000_001, 6_000_001, 500_000_001)
    assert [preset.member_batch_for_shape(n, 1, 8) for n in cells] == [8, 4, 2, 1]
    assert preset.member_batch_for_shape(10, 5, 1) == 1
    assert preset.checkpoint("regression", tmp_path / "weights") == (
        tmp_path / "weights" / "tabicl-regressor-v2-20260212.ckpt"
    )


def test_cache_placement_and_output_views(tiny_weights, monkeypatch):
    from tabkit.nn.attention import record_attention_backends

    x = pd.DataFrame({"n": np.arange(18.0), "group": ["a", "b", "c"] * 6})
    y = np.array(["left", "right"] * 9)
    reference = None
    for cache_device in ("device", "cpu", "cpu_members"):
        estimator = tk.AutoModel.from_name(
            "Kumo-Small",
            task="classification",
            weights=tiny_weights,
            device="cpu",
            attention_backend="chunked_sdpa",
            cache_device=cache_device,
            num_estimators=2,
        )
        with record_attention_backends() as calls:
            estimator.fit(x, y)
            probabilities = estimator.predict_proba(x.iloc[:4])
        assert ("kumo.icl.rows", "chunked_sdpa") in calls
        assert ("kumo.rows.features", "sdpa") in calls
        assert estimator.cache_info().status == (
            "offloaded" if cache_device == "cpu" else "ready"
        )
        if reference is None:
            reference = probabilities
        np.testing.assert_allclose(probabilities, reference, atol=2e-5)

    from tabkit import postprocessing

    monkeypatch.setattr(postprocessing, "_OUTPUT_TRANSFORMS", {})
    tk.register_output_transform(
        "smooth", lambda x, *, kind: 0.9 * x + 0.1 / x.shape[-1]
    )
    expected = 0.9 * reference + 0.05

    # A view uses the exact fitted support. Only prediction settings are private.
    view = estimator.with_output_transform("smooth")
    assert view.backend_ is not estimator.backend_
    assert view.backend_.fitted is not estimator.backend_.fitted
    assert view.backend_.head is estimator.backend_.head
    assert view.backend_.context is estimator.backend_.context
    assert view.inference_info()["output_transform"] == "smooth"
    assert estimator.inference_info()["output_transform"] is None
    np.testing.assert_allclose(view.predict_proba(x.iloc[:4]), expected, atol=2e-5)
    original = view.with_output_transform(None)
    np.testing.assert_allclose(original.predict_proba(x.iloc[:4]), reference, atol=2e-5)
    with pytest.raises(ValueError, match="Unknown output_transform"):
        estimator.with_output_transform("unknown")
    view.fit(x.iloc[:12], y[:12])
    assert view.backend_.context is not estimator.backend_.context
    np.testing.assert_allclose(estimator.predict_proba(x.iloc[:4]), reference, atol=2e-5)
    with pytest.raises(ValueError, match="no replaceable attention"):
        tk.AutoModel.from_name(
            "LimiX-2-1016", attention_backend="sdpa", weights="missing"
        ).fit(x, y)


def test_hub_weights_use_size_task_revision_and_offline_cache(tmp_path):
    pytest.importorskip("huggingface_hub")
    commit = "a" * 40
    repo = tmp_path / "models--test--mirror"
    (repo / "refs").mkdir(parents=True)
    (repo / "refs" / "release").write_text(commit)
    file = repo / "snapshots" / commit / "medium" / "regressor.pt"
    file.parent.mkdir(parents=True)
    file.touch()
    source = tk.HubWeights(
        repo_id="test/mirror",
        revision="release",
        cache_dir=tmp_path,
        local_files_only=True,
    )
    preset = tk.inference_preset("Kumo-Medium")
    assert preset.resolve_weights("regression", source) == file
    config = tk.AutoConfig.for_model(
        "Kumo-Medium", interface="estimator", weights=source
    )
    config.save_pretrained(tmp_path)
    restored = tk.AutoConfig.from_pretrained(tmp_path)
    assert restored == config
    assert preset.resolve_weights("regression", restored.options["weights"]) == file
    with pytest.raises(FileNotFoundError):
        preset.resolve_weights("regression", tmp_path / "absent")


@pytest.mark.parametrize("model,task,repo", [
    ("TabPFNv2", "classification", "TabPFN-v2-clf"),
    ("TabPFNv2", "regression", "TabPFN-v2-reg"),
    ("RealTabPFN-2.5", "classification", "tabpfn_2_5"),
    ("TabPFN-2.6", "regression", "tabpfn_2_6"),
    ("TabPFN-3.5-Fast", "regression", "tabpfn_3_5"),
])
def test_tabpfn_hub_uses_the_matching_release(model, task, repo, tmp_path):
    pytest.importorskip("huggingface_hub")
    preset = tk.inference_preset(model)
    filename = preset.checkpoint(task, tmp_path).name
    revision = "a" * 40
    path = tmp_path / f"models--Prior-Labs--{repo}" / "snapshots" / revision / filename
    path.parent.mkdir(parents=True)
    path.touch()
    source = tk.HubWeights(revision=revision, cache_dir=tmp_path, local_files_only=True)
    assert preset.resolve_weights(task, source) == path


def test_registered_attention_can_decline_an_unsupported_call(monkeypatch):
    from tabkit.nn import attention

    monkeypatch.setattr(attention, "_BACKENDS", dict(attention._BACKENDS))
    tk.register_attention_backend(
        "half_only",
        attention.sdpa,
        supports=lambda q, k, v, **kw: q.dtype == torch.float16,
    )
    tensor = torch.ones(1, 1, 2, 8)
    with pytest.raises(ValueError, match="half_only.*icl.rows.*cpu"):
        attention.attend_heads(
            "half_only", tensor, tensor, tensor, site="icl.rows", chunk_size=2
        )


def test_lightpfn_icl_backend_sees_gqa_in_joint_and_cached_prediction(monkeypatch):
    from tabkit.nn import attention

    calls = []

    def observe(q, k, v, **options):
        assert options["site"] == "lightpfn.icl.rows"
        calls.append(k.shape[-3])
        return attention.sdpa(q, k, v, **options)

    monkeypatch.setattr(attention, "_BACKENDS", attention._BACKENDS.copy())
    attention.register_attention_backend("inspect_lightpfn", observe)
    head = tk.AutoModelForTabClassification.from_config(tk.LightPFNConfig(
        network=small_lightpfn_architecture(),
        attention_backend={"icl": "inspect_lightpfn"},
    )).eval()
    icl = head.network.icl
    x = torch.randn(2, 11, 64)
    y = torch.arange(8).repeat(2, 1) % 3
    with torch.no_grad():
        train, query = icl.context_query(x, 8, y)
        assert calls == [4, 1, 4, 1]
        calls.clear()
        context, cache = icl.context(x[:, :8], y)
        torch.testing.assert_close(context, train)
        torch.testing.assert_close(icl.query(x[:, 8:], cache), query)
        assert calls == [4, 4, 1, 1]


def test_custom_processing_selects_configurable_context_for_both_phases():
    from tabkit.inference.profiles import profile_context, profile_parameters

    for name in ("Lattice-tiny", "LimiX-2-1016", "TabPFN-3", "TabFM", "EXAONE-Tabular", "TabPFNv2"):
        default = tk.resolve_inference_profile(name)
        policy = {"temperature": 2.0}
        assert tk.resolve_inference_profile(name, postprocessing=policy) == {
            **default, "postprocessing": policy,
        }
        recipe = tk.resolve_inference_profile(name, preprocessing={"transforms": ["power"]})
        for phase in ("validation", "refit"):
            params = profile_parameters(recipe) | profile_context(recipe, phase)
            assert params["context_options"]["recipe"] == (
                "official" if name == "TabFM" else "common"
            )
            assert "batch_size" not in params["context_options"]
            if name == "TabFM":
                assert params["forward_numerics"] == "google"
                assert params["cuda_autocast_dtype"] == "bfloat16"
        assert tk.resolve_inference_profile(name)["context_options"]["recipe"] == "official"
    with pytest.raises(ValueError, match="common"):
        tk.resolve_inference_profile(
            "Lattice", preprocessing={"transforms": ["power"]}, context_options={"recipe": "official"}
        )


def test_profile_overrides_are_isolated_and_preserve_refit_options():
    recipe = tk.resolve_inference_profile("Kumo-Small", postprocessing={"temperature": 2.0})
    assert recipe["postprocessing"]["temperature"] == 2.0
    default = tk.resolve_inference_profile("Kumo-Small")
    assert default["num_estimators"] == 8
    assert "preprocessing" not in default and "postprocessing" not in default
    assert tk.resolve_inference_profile("Kumo-Small", random_state=None)["random_state"] is None
    canonical = tk.resolve_inference_profile("Kumo-Small", num_estimators=8, member_batch_size=2, seed=17)
    assert canonical == tk.resolve_inference_profile("Kumo-Small", n_estimators=8, member_batch_size=2, random_state=17)
    assert (canonical["num_estimators"], canonical["member_batch_size"], canonical["random_state"]) == (8, 2, 17)
    with pytest.raises(ValueError, match="only one of seed and random_state"):
        tk.resolve_inference_profile("Kumo-Small", seed=17, random_state=0)
    light = tk.resolve_inference_profile("LightPFN", context_options={"recipe": "common"})
    assert light["context_options"] == {"recipe": "common", "cache_context": False}
    assert light["refit_context_options"] == {"recipe": "common", "cache_context": True}


def test_profile_file_rejects_unknown_context_modes_and_misspelled_overrides(tmp_path, monkeypatch):
    from tabkit.inference import profiles

    monkeypatch.setattr(profiles, "files", lambda _: tmp_path)
    resource = tmp_path / "profiles.json"
    base = {"validation_context": "raw", "refit_context": "cache"}
    for overrides, message in [({"refit_context": "cahce"}, "refit_context.*cahce"),
                               ({"refiit_context": "cache"}, "unknown recipe fields.*refiit_context")]:
        raw = {"execution": base, "models": {"Kumo-Tabular-Small": overrides}}
        resource.write_text(json.dumps(raw))
        with pytest.raises(ValueError, match="Kumo-Tabular-Small.*" + message):
            profiles._read_profiles()


def test_named_profile_validates_context_capabilities_before_loading_weights(monkeypatch):
    from tabkit.inference import profiles

    official = profiles._RECIPES
    name = "Kumo-Tabular-Small"
    with pytest.raises(ValueError, match="cache policies"):
        tk.resolve_inference_profile(name, cache_device="nowhere")
    monkeypatch.setitem(official, name, {**official[name], "refit_context": "support"})
    with pytest.raises(ValueError, match="does not support refit_context='support'"):
        tk.resolve_inference_profile(name)


def test_joint_plan_reduces_forwards_without_increasing_the_workspace():
    sizing = tk.ServingBatchSizing(100, 10, 0, query_fixed_per_member=1000)
    # Eight members at 64 rows need four passes. Four at 228 rows need two.
    assert sizing.joint_query_plan(8, 200, 64) == (4, 228)
    assert sizing.joint_query_plan(8, 100, 64) == (8, 64)
    capped = tk.ServingBatchSizing(100, 10, 0, query_fixed_per_member=1000, max_query_rows=64)
    assert capped.joint_query_plan(8, 200, 64) == (8, 64)
    cpu = torch.device("cpu")
    assert sizing.fit_plan(16, "auto", 2, "auto", cpu, 1300).member_batch_size == 8
    assert sizing.fit_plan(16, 13, 13, "auto", cpu, 1300).member_batch_size == 13
    assert sizing.fit_plan(16, "auto", 2, "auto", cpu, 900).member_batch_size == 9

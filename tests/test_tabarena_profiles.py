"""The TabArena profiles must reach bagging, refit and prediction as configured."""

from argparse import Namespace

import numpy as np
import pandas as pd
import pytest
import torch

from tabkit import (
    AutoModel,
    FTFMConfig,
    FTFMForTabClassification,
    list_models,
    model_info,
    resolve_inference_profile,
)
from tabkit.context import ManagedCache, PreparedContext
from tabkit.modeling_utils import SupportSetPredictionMixin, TabModel
from tabkit.nn._backends import FUSION_OPTIONS
from tabkit.task import ClassificationPrediction


pytestmark = [pytest.mark.tabarena_cpu, pytest.mark.usefixtures("arena_runner")]


def test_training_export_selects_task_and_keeps_benchmark_policy(arena_runner, tmp_path):
    from tiny_models import small_kumo_head

    head = small_kumo_head()
    recipe = AutoModel.from_name("Kumo-Small", num_estimators=3, cache_device="device").recipe
    head.save_pretrained(tmp_path, inference_recipe=recipe)
    args = arena_runner.argument_parser().parse_args([
        "--pretrained-dir", str(tmp_path), "--list-datasets",
    ])
    source = arena_runner.prepare_model(args)
    _, _, splits = arena_runner.select_tasks(args, recipe=source)
    assert splits and all(task.problem_type != "regression" for task, _ in splits.values())
    params = arena_runner.benchmark_model(args, recipe=source).manual_configs[0]
    assert params["pretrained_dir"] == str(tmp_path)
    assert params["model_name"] == "Kumo-Tabular-Small"
    assert params["num_estimators"] == 3 and params["cache_device"] == "cpu_members"
    assert not params["cache_context"] and params["ag.refit_hyperparameters"]["cache_context"]
    estimator = AutoModel.from_name(source.name, task=source.task, **source.benchmark_options())
    assert estimator.options["pretrained_dir"] == params["pretrained_dir"]
    for key in ("num_estimators", "cache_device", "rmsnorm_backend"):
        assert estimator.recipe.execution[key] == params[key]
    args.model = "Kumo-Large"
    with pytest.raises(ValueError, match="Expected --model"):
        arena_runner.prepare_model(args)


@pytest.mark.parametrize(("name", "size"), [("Nori", "nori-6m"), ("Nori-30M", "nori-30m")])
def test_official_nori_uses_local_weights(arena_model, tmp_path, name, size):
    weights = tmp_path / "nori.pt"
    weights.touch()
    model = arena_model(name, backend="official", weights_dir=tmp_path)
    assert model.manual_configs == [{"model_path": str(weights.resolve()), "model": size}]


def test_ftfm_refit_decodes_all_chunks_per_member(arena_model, monkeypatch, tmp_path):
    config = arena_model("FTFM", weights_dir=tmp_path, num_estimators=2, query_batch_size=3)
    from tabkit.inference import loading

    (tmp_path / "config.json").touch()
    (tmp_path / "model.safetensors").touch()
    head = FTFMForTabClassification(FTFMConfig(dim=16, num_heads=2, num_layers=2, num_estimators=2))
    monkeypatch.setattr(loading, "frozen_checkpoint_head", lambda *args, **kwargs: head)
    hp = config.manual_configs[0].copy()
    hp.update(hp.pop("ag.refit_hyperparameters"))
    model = config.model_cls(
        path=str(tmp_path), name="ftfm", problem_type="multiclass", eval_metric="log_loss", hyperparameters=hp,
    )
    frame = pd.DataFrame({"value": np.arange(23, dtype=float)})
    model.fit(X=frame, y=pd.Series(np.arange(23) % 3), num_cpus=1, num_gpus=0)
    query = frame.iloc[:7]
    expected = np.concatenate([
        model.predict_proba(query.iloc[i:i + 3], normalize=True) for i in range(0, len(query), 3)
    ])
    calls = []
    decode = head.decode_query

    def record(inputs, state):
        calls.append((state.layers[0].kv[0].data_ptr(), inputs.shape[1]))
        return decode(inputs, state)

    monkeypatch.setattr(head, "decode_query", record)
    np.testing.assert_allclose(model.predict_proba(query, normalize=True), expected, atol=1e-6)
    first, second = calls[0][0], calls[3][0]
    assert first != second
    assert calls == [(member, rows) for member in (first, second) for rows in (3, 3, 1)]


def test_member_cache_options_reach_tabarena_recipe(arena_model):
    from benchmarks._inference import name_or_mapping

    config = arena_model(
        "Kumo-Small",
        member_options={"feature_shuffle": "random"},
        kv_cache_format="fp8_per_head",
        cache_traversal="member_first",
        query_batch_size=32,
    ).manual_configs[0]
    assert config["kv_cache_format"] == "fp8_per_head"
    assert config["member_config"] == {"feature_shuffle": "random", "context_sampling": "balanced_permutation"}
    assert config["cache_traversal"] == "member_first"
    assert config["ag.refit_hyperparameters"]["ag.max_batch_size"] == 32
    with pytest.raises(ValueError, match="official baseline"):
        arena_model(
            "Kumo-Small", backend="official", member_options={"feature_shuffle": "random"}
        )
    selected = arena_model("TabPFN-3.5-Fast", kv_cache_format="int8").manual_configs[0]
    assert selected["kv_cache_format"] == "int8"
    assert selected["cache_traversal"] == "member_first"
    for name in ("Lattice-tiny", "TabPFN-3.5-Fast"):
        default = arena_model(name).manual_configs[0]
        external = arena_model(name, cache_traversal="query_first").manual_configs[0]
        assert default["cache_traversal"] == "member_first"
        assert external == default | {"cache_traversal": "query_first"}
    with pytest.raises(ValueError, match="requires cache_content"):
        arena_model("TabPFN-3.5-Fast", cache_content="repr", kv_cache_format="int8")
    assert arena_model("TabPFN-3", kv_cache_format="fp8").manual_configs[0]["kv_cache_format"] == "fp8"
    grouped = name_or_mapping('{"row_embedding":"fp8_per_head"}')
    assert arena_model("TabICLv2", kv_cache_format=grouped).manual_configs[0]["kv_cache_format"] == grouped
    with pytest.raises(ValueError, match="forward_numerics"):
        arena_model("TabFM", kv_cache_format=grouped)
    with pytest.raises(ValueError, match="Unknown KV cache layer"):
        arena_model("TabICLv2", kv_cache_format={"typo": "native"})
    with pytest.raises(ValueError, match="does not support kv_cache_format"):
        arena_model("EXAONE-Tabular", kv_cache_format="fp8_per_head")


def _check_cache_overrides(arena_model, name, native, params, recipe):
    if "cache_content" in recipe:
        refit = params["ag.refit_hyperparameters"]
        options = refit["context_options"]
        assert options["cache_content"] == "auto"
        for mode in ("kv", "repr"):
            selected = arena_model(name, cache_content=mode).manual_configs[0]
            # Switching cache content must leave the prediction recipe intact.
            expected = refit | {"context_options": options | {"cache_content": mode}}
            assert selected == params | {"ag.refit_hyperparameters": expected}

    if "fp8" in native["attention_backends_by_group"].get("icl", ()) and not native["kv_cache_requires"]:
        attention = {"icl": "fp8"}
        selected = arena_model(name, attention_backend=attention).manual_configs[0]
        assert selected["attention_backend"] == attention
        assert selected["fp8_query_scaling"] == "support" and selected["fp8_min_context"] == 8193
        assert "kv_cache_format" not in selected
        automatic = arena_model(name, attention_backend=attention, kv_cache_format="auto")
        assert automatic.manual_configs[0]["kv_cache_format"] == "fp8_per_head_centered"


@pytest.mark.parametrize("name", list_models(interface="native"))
def test_profile_reaches_validation_warmup_and_refit(arena_model, name):
    from tabarena.models.warmup import cheap_hyperparameters

    recipe = resolve_inference_profile(name, benchmark=True)
    for task in model_info(name)["tasks"]:
        assert AutoModel.from_name(name, task=task).recipe.benchmark_profile() == recipe
    model = arena_model(name)
    params = model.manual_configs[0]
    resolve = model.model_cls._get_model_params_static
    validation = resolve(params)
    warmup = resolve(params | cheap_hyperparameters(model.model_cls))
    refit = resolve(params | params["ag.refit_hyperparameters"])
    native = model_info(name)["native"]
    _check_cache_overrides(arena_model, name, native, params, recipe)
    sampling = {
        "Kumo-Tabular-Small": "balanced_permutation",
        "Kumo-Tabular-Medium": "balanced_permutation",
        "Kumo-Tabular": "balanced_permutation",
        "RefineICLV2": "balanced_permutation",
        "Seldon-Mini": "balanced_permutation",
        "Seldon": "balanced_permutation",
        "TabSil-1.5": "shared",
    }.get(name)
    if sampling:
        for phase in (validation, refit):
            assert phase["member_config"]["context_sampling"] == sampling
        assert "member_config" not in resolve_inference_profile(name)
        custom = arena_model(name, member_options={"context_sampling": "independent"})
        assert custom.manual_configs[0]["member_config"]["context_sampling"] == "independent"
    assert native["inference_preset"]
    assert params["model_name"] == name
    assert validation["torch_threads"] == warmup["torch_threads"] == refit["torch_threads"] == "allocated"
    independent = native["independent_queries"]
    assert params["ag.refit_hyperparameters"].get("ag.max_batch_size") == (
        "auto" if independent else None
    )
    assert params["family_context_sampling"]
    assert params["member_batch_size"] == recipe["member_batch_size"]
    assert refit["member_batch_size"] == recipe.get(
        "refit_member_batch_size", recipe["member_batch_size"]
    )
    assert validation["defer_preprocessing"] == (recipe["validation_context"] == "raw")
    assert not validation["cache_context"] and not warmup["cache_context"]
    assert validation["cache_device"] == "cpu_members"
    assert refit["cache_context"] and refit["cache_device"] == "cpu_members"
    assert (
        validation["num_estimators"]
        == refit["num_estimators"]
        == recipe["num_estimators"]
    )
    assert warmup["num_estimators"] == 1
    for key in (
        "preprocessing",
        "postprocessing",
        "forward_numerics",
        "cuda_autocast",
        "cuda_autocast_dtype",
    ):
        assert validation.get(key) == refit.get(key) == recipe.get(key), key
    operators = {key for key in FUSION_OPTIONS if native[key + "s"]}
    assert recipe.keys() & FUSION_OPTIONS.keys() == operators
    if operators:
        forced = arena_model(name, **dict.fromkeys(operators, "torch")).manual_configs[0]
        for key in operators:
            assert recipe[key] == validation[key] == refit[key] == warmup[key] == "auto"
            assert forced[key] == "torch"
    if "refit_member_batch_size" in recipe:
        fixed = arena_model(name, member_batch_size=2).manual_configs[0]
        assert (fixed | fixed["ag.refit_hyperparameters"])["member_batch_size"] == 2


class _SmallTableContext(ManagedCache):
    def cache_blocks(self):
        return ()

    def move_cache(self, device):
        pass

    def predict_point(self, x_query):
        return x_query["value"].to_numpy()

    def predict(self, x_query):
        positive = (self.predict_point(x_query) + 2) / 4
        return ClassificationPrediction(np.column_stack((1 - positive, positive)), np.arange(2))


class _SmallTableHead(SupportSetPredictionMixin, TabModel):
    supports_member_cache = True

    def __init__(self, config):
        super().__init__(config)
        self.weight = torch.nn.Parameter(torch.zeros(()), requires_grad=False)

    def prepare_support(self, x, y, *, categorical_columns=None, recipe="official", max_query_rows=None):
        return PreparedContext(_SmallTableContext(), owner=self, kind="support", rows=len(x))

    def prepare_context(self, x, y, *, categorical_columns=None, recipe="official", stream_from_cpu=False, max_query_rows=None):
        return PreparedContext(_SmallTableContext(), owner=self, kind="kv", rows=len(x))


@pytest.mark.parametrize("name,problem_type", [
    ("FTFM", "binary"), ("Nori", "regression"), ("Nori-30M", "regression"),
    ("SAP-RPT-OSS", "binary"), ("SAP-RPT-OSS", "regression"),
])
def test_new_family_small_table_bag_refit(arena_model, monkeypatch, tmp_path, name, problem_type):
    from autogluon.tabular import TabularPredictor

    from tabkit.inference import loading
    from tabkit.auto import native_family
    from tabkit.integrations.tabarena import record_batch_sizes

    weights = tmp_path / "weights"
    weights.mkdir()
    for file in ("config.json", "model.safetensors", "nori.pt", "2025-11-04_sap-rpt-one-oss.pt"):
        (weights / file).touch()

    def small_checkpoint(factory, model_name, path, *, device, seed, num_estimators, **options):
        task = "regression" if problem_type == "regression" else "classification"
        config = native_family(model_name).config(task=task, seed=seed, num_estimators=num_estimators)
        return _SmallTableHead(config).to(device).eval()

    # Keep the real capability checks and AutoGluon lifecycle without requiring model downloads in CI.
    monkeypatch.setattr(loading, "frozen_checkpoint_head", small_checkpoint)
    # A mixed benchmark uses the target stage only for regression. This head
    # echoes the query column, so the refit's inverse has an exact reference.
    transform = {"Nori": "standard", "SAP-RPT-OSS": "asinh"}.get(name)
    model = arena_model(name, weights_dir=weights, target_transform=transform)
    hp = model.manual_configs[0]
    assert hp["member_batch_size"] is None
    assert "preprocessing" not in hp and "postprocessing" not in hp
    data = pd.DataFrame({"value": np.linspace(-1, 1, 32)})
    query = pd.DataFrame({"value": [-0.8, -0.2, 0.3, 0.9]})
    classification = problem_type == "binary"
    data["target"] = np.arange(len(data)) % 2 if classification else data.value**2
    predictor = TabularPredictor(
        label="target", problem_type=problem_type, path=str(tmp_path / "ag"), verbosity=0,
    )

    with record_batch_sizes() as records:
        predictor.fit(
            data, hyperparameters={model.model_cls: hp}, num_bag_folds=8, num_bag_sets=1,
            num_cpus=1, num_gpus=0, calibrate=False,
            fit_weighted_ensemble=False, raise_on_model_failure=True,
        )
        oof = predictor.predict_proba_oof() if classification else predictor.predict_oof()
        predicted = predictor.predict_proba(query) if classification else predictor.predict(query)

    assert len(oof) == len(data) and np.isfinite(np.asarray(oof)).all()
    assert len(predicted) == len(query) and np.isfinite(np.asarray(predicted)).all()
    if not classification and transform == "standard":
        expected = query.value * data.target.std(ddof=0) + data.target.mean()
        np.testing.assert_allclose(predicted, expected, atol=1e-6)
    if not classification and transform == "asinh":
        np.testing.assert_allclose(oof, np.sinh(data.value), atol=1e-6)
        np.testing.assert_allclose(predicted, np.sinh(query.value), atol=1e-6)
    validation = [record for record in records if record["phase"] == "validation"]
    assert len(validation) >= 8 and all(record["context_rows"] < len(data) for record in validation)
    refit = [record for record in records if record["phase"] == "refit"]
    assert any(
        record["context_rows"] == len(data) and record["query_rows"] == len(query)
        and record["context_kind"] == "kv"
        for record in refit
    )


def test_classification_only_dataset_selection():
    from benchmarks.tabarena.suites import select_datasets

    classification = Namespace(tabarena_task_name="anneal", problem_type="multiclass")
    regression = Namespace(tabarena_task_name="QSAR_fish_toxicity", problem_type="regression")
    tasks = [classification, regression]
    assert select_datasets(tasks, None, model_name="TabICL", all_datasets=True) == ["anneal"]
    with pytest.raises(ValueError, match="QSAR_fish_toxicity"):
        select_datasets(tasks, ["QSAR_fish_toxicity"], model_name="TabICL", all_datasets=False)


def test_only_timed_queries_contribute_to_test_work(monkeypatch):
    from tabkit import record_inference
    from tabkit.integrations._tabarena_api import AGSingleBagWrapper
    from tabkit.integrations._tabarena_measure import MeasuredBagWrapper

    with record_inference() as trace:
        def deliver(rows, retries=0):
            trace.batches.append({"query_rows": rows, "query_oom_retries": retries})
            trace.transfers.groups += 1
            trace.transfers.nbytes += 256
            trace.transfers.pinned_bytes += 192
            trace.transfers.reads += 3
            trace.transfers.staging_reuses += 2

        def run(wrapper):
            deliver(11, retries=1)  # validation
            wrapper.pre_predict()
            deliver(3, retries=2)
            deliver(2)
            wrapper.post_predict()
            return {}

        monkeypatch.setattr(AGSingleBagWrapper, "fit_custom", run)
        monkeypatch.setattr(AGSingleBagWrapper, "pre_predict", lambda self: deliver(7))
        monkeypatch.setattr(AGSingleBagWrapper, "post_predict", lambda self: deliver(9))
        wrapper = object.__new__(MeasuredBagWrapper)
        assert wrapper.fit_custom()["test_prediction_work"] == {
            "test_query_batches": 2, "test_query_rows": 5, "test_query_oom_retries": 2,
            "test_member_cache_reads": 6, "test_member_staging_reuses": 4,
            "test_member_h2d_groups": 2, "test_member_h2d_bytes": 512,
            "test_member_h2d_pinned_bytes": 384,
        }
        assert trace.transfers.groups == 5


@pytest.mark.parametrize("name, count", [("Lattice-1.1-Small", 8), ("Lattice-1.1-Tiny", 4)])
def test_lattice_11_member_defaults(arena_model, name, count):
    cfg = arena_model(name).manual_configs[0]
    assert cfg["num_estimators"] == count
    assert cfg["cache_device"] == "cpu_members"


def test_extra_warmup_is_native_and_opt_in(arena_model, monkeypatch):
    from unittest.mock import Mock

    from tabkit.integrations import tabarena

    with pytest.raises(ValueError, match="--extra-warmup"):
        arena_model("LightPFN-2", backend="official", extra_warmup=True)
    with pytest.raises(ValueError, match="--extra-warmup"):
        arena_model("Kumo-Small", extra_warmup=True)
    default = arena_model("LightPFN-2").manual_configs[0]
    model = arena_model("LightPFN-2", extra_warmup=True)
    enabled = model.manual_configs[0]
    assert model.model_cls._get_model_params_static(enabled) == model.model_cls._get_model_params_static(default)
    preset = Mock()
    monkeypatch.setattr(tabarena, "inference_preset", lambda name: preset)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    model.model_cls.warmup(problem_type="binary", hyperparameters=default, num_gpus=1)
    model.model_cls.warmup(problem_type="binary", hyperparameters=enabled, num_gpus=0)
    preset.benchmark_warmup.assert_not_called()
    model.model_cls.warmup(problem_type="binary", hyperparameters=enabled, num_gpus=1)
    preset.benchmark_warmup.assert_called_once_with("binary", enabled)


def test_lattice_official_scheduler_receives_the_member_override(arena_model):
    assert arena_model("Lattice").manual_configs[0]["column_types"] == "category"
    assert arena_model("Lattice-tiny").manual_configs[0]["column_types"] == "category"
    assert arena_model("Lattice", column_types="dtype").manual_configs[0]["column_types"] == "dtype"
    assert arena_model("Lattice").manual_configs[0]["context_options"] == {
        "recipe": "official", "batch_size": "auto"
    }
    cfg = arena_model(
        "Lattice-tiny", member_batch_size=2, num_estimators=3
    ).manual_configs[0]
    assert cfg["context_options"]["batch_size"] == cfg["member_batch_size"] == 2
    assert cfg["num_estimators"] == 3 and cfg["warmup_hyperparameters"]["num_estimators"] == 1


@pytest.mark.parametrize(
    "selection", ["chunked_sdpa", {"row_embedding": "chunked_sdpa"}]
)
def test_experiment_yaml_and_overrides(arena_model, selection):
    import json

    model = arena_model(
        "TabICLv2",
        attention_backend=selection,
        hub_weights={"local_files_only": True},
        preprocessing={"transforms": ["identity"]},
        postprocessing={"temperature": 1.25},
        query_batch_size=20,
        validation_query_batch_size=10,
        member_batch_size=2,
    )
    import yaml
    from benchmarks._inference import attention_selection
    from tabkit.integrations._tabarena_api import TabArenaV0pt1ExperimentBundle, YamlExperimentSerializer

    cli_value = selection if isinstance(selection, str) else json.dumps(selection)
    assert attention_selection(cli_value) == selection
    experiments = TabArenaV0pt1ExperimentBundle(
        models=[(model, 0)], model_verbosity=2
    ).build_experiments(num_cpus=None, num_gpus=1, memory_limit=None, time_limit=3600)
    (method,) = yaml.safe_load(
        YamlExperimentSerializer.to_yaml_str(experiments=experiments)
    )["methods"]
    hp = method["model_hyperparameters"]
    assert hp["attention_backend"] == selection
    assert hp["weights"] == {"local_files_only": True}
    assert hp["forward_numerics"] == "tabicl"
    assert "TabICLv2" in method["name"] and "TabICLv2" in hp["ag_args"]["name_suffix"]
    assert hp["preprocessing"]["transforms"] == ["identity"]
    assert hp["postprocessing"]["temperature"] == 1.25
    assert hp["member_batch_size"] == 2 and hp["ag_args_fit"]["max_batch_size"] == 10
    assert hp["ag.refit_hyperparameters"]["ag.max_batch_size"] == 20


def test_operator_overrides_are_native_only(arena_model):
    assert arena_model("Kumo-Small", backend="official") == "Kumo-Tabular-Small"
    for name, key in [("Kumo-Small", "rmsnorm_backend"), ("Inpriora", "swiglu_backend")]:
        override = {key: "torch"}
        with pytest.raises(ValueError, match="official"):
            arena_model(name, backend="official", **override)


@pytest.mark.parametrize("name", ["TabSwift", "OrionMSP"])
@pytest.mark.parametrize("phase", ["validation", "refit"])
def test_default_processing_reaches_prediction(arena_model, name, phase, tmp_path):
    import importlib

    from tabkit.auto import native_family

    profile = arena_model(name)
    params = profile.manual_configs[0].copy()
    refit_params = params.pop("ag.refit_hyperparameters")
    if phase == "refit":
        params.update(refit_params)
    family = native_family(name)
    arch = (
        {"embed_dim": 16, "icl_num_blocks": 1, "register_tokens": 2}
        if name == "TabSwift"
        else {
            "embed_dim": 16,
            "col_num_blocks": 1,
            "col_nhead": 2,
            "col_num_inds": 8,
            "row_num_blocks": 1,
            "row_nhead": 2,
            "row_num_cls": 2,
            "icl_num_blocks": 1,
            "icl_nhead": 2,
            "num_memory_heads": 2,
        }
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        head = family.classification(family.config(architecture=arch))
    state = head.network.state_dict() if name == "TabSwift" else head.state_dict()
    key = name.lower()
    resolver = importlib.import_module(f"tabkit.models.{key}.inference")
    checkpoint = tmp_path / resolver.FILENAME
    torch.save({"config": arch, "state_dict": state}, checkpoint)
    params["weights"] = str(tmp_path)
    model = profile.model_cls(
        path=str(tmp_path), name=phase, problem_type="binary", hyperparameters=params
    )
    rng = np.random.default_rng(42)
    x = pd.DataFrame(rng.normal(size=(32, 5)))
    y = pd.Series(np.arange(len(x)) % 2)
    query = pd.DataFrame(rng.normal(size=(8, 5)))
    y_val = pd.Series(np.arange(len(query)) % 2)
    fit_options = {"X_val": query, "y_val": y_val} if phase == "validation" else {}
    model.fit(X=x, y=y, num_cpus=2, num_gpus=0, **fit_options)

    assert model._validation_fold == (phase == "validation")
    config = model.model.head.config
    if name == "TabSwift":
        assert config.preprocessing.transforms == ("identity", "power")
        assert config.postprocessing.temperature == 0.9
    else:
        assert config.preprocessing is None
        assert config.postprocessing is None
    assert np.isfinite(model.predict_proba(query)).all()


@pytest.mark.parametrize("mode, policy, traversal", [
    ("repr", "cpu_members", "member_first"),
    ("kv", "cpu_members", "member_first"),
    ("kv", "cpu_members", "query_first"),
    ("auto", "device", "query_first"),
])
def test_named_table_profile_matches_refit_and_trace(
    arena_model, tmp_path, monkeypatch, tiny_weights, mode, policy, traversal
):
    import tabkit as tk

    options = dict(
        num_estimators=4, member_batch_size=2, query_batch_size=3,
        cache_device=policy, cache_content=mode, cache_traversal=traversal,
    )
    if policy != "cpu_members":
        options["column_types"] = "category_codes"
        options["context_selector"] = {"kind": "stratified", "size": 12, "seed": 9}
    elif mode == "repr":
        from tabkit import postprocessing

        monkeypatch.setattr(postprocessing, "_OUTPUT_TRANSFORMS", {})
        tk.register_output_transform(
            "uniform", lambda x, *, kind: np.full_like(x, 1 / x.shape[-1])
        )
        options["output_transform"] = "uniform"
    generated = arena_model("Kumo-Small", weights_dir=tiny_weights, **options)
    params = generated.manual_configs[0]
    if policy == "device":
        resolve = generated.model_cls._get_model_params_static
        assert resolve(params)["context_selector"] == options["context_selector"]
        assert "context_selector" not in resolve(params | {"use_warmup_hyperparameters": True})
    path = tiny_weights / "small" / "classifier.pt"
    x = pd.DataFrame({"n": np.arange(18.0), "kind": pd.Categorical(["a", "b", "c"] * 6)})
    y = pd.Series(np.arange(len(x)) % 3)
    query = x.iloc[:7].copy()
    query.index = [14, 6, 5, 21, 3, 1, 2]
    query["kind"] = pd.Categorical(["new", "a", "b", "c", "a", "b", "a"],
                                   categories=["c", "new", "a", "b"])
    hp = generated.manual_configs[0].copy()
    hp.update(hp.pop("ag.refit_hyperparameters"))
    adapter = generated.model_cls(path=str(tmp_path), name="refit", problem_type="multiclass",
                                  eval_metric="log_loss", hyperparameters=hp)
    adapter.fit(X=x, y=y, num_cpus=1, num_gpus=0)
    with tk.record_inference() as reference:
        expected = adapter.predict_proba(query)
    if "output_transform" in options:
        np.testing.assert_allclose(expected, 1 / 3, atol=1e-6)
    else:
        # A non-contiguous index must not change how AutoGluon slices query rows.
        chunks = [adapter.predict_proba(query.iloc[i:i+3]) for i in range(0, len(query), 3)]
        np.testing.assert_allclose(expected, np.concatenate(chunks), atol=1e-6)

    model = tk.AutoModel.from_name("Kumo-Small", task="classification", weights=path,
                                   device="cpu", n_jobs=1, seed=adapter.random_seed, **options)
    assert type(model) is type(tk.AutoModel.from_name("Kumo-Small", task="classification"))
    model.fit(x, y)
    with tk.record_inference() as observed:
        actual = model.predict_proba(query[["kind", "n"]])
    np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=1e-6)
    assert observed.batches == reference.batches
    assert observed.batches[0]["model_name"] == "Kumo-Tabular-Small"
    rows = [b["query_rows"] for b in observed.batches]
    assert rows == ([7] if traversal == "member_first" else [3, 3, 1])
    with tk.record_inference() as small:
        model.predict_proba(query.iloc[:2])
    assert small.batches[0]["internal_query_batch_size"] is None
    assert observed.attention and observed.metrics() == reference.metrics()
    assert observed.attention.summary("predict") == observed.attention.summary()
    assert observed.attention.summary("refit")["attention_calls"] == 0
    summary = model.inference_info()
    refit_summary = adapter.get_info()["inference"]
    assert {key: summary[key] for key in refit_summary} == refit_summary
    assert summary["member_batch_size"] == 2
    assert summary["cache_device"] == policy
    np.testing.assert_array_equal(model.context_indices_, adapter.model.context_indices())
    assert summary["context_rows"] == (18 if policy == "cpu_members" else 12)
    assert summary["effective_members"] == 4
    assert model.cache_info().kind == ("repr" if mode == "auto" else mode)


@pytest.mark.parametrize("reuse_openml", [False, True])
@pytest.mark.parametrize("use_env_hub_cache", [False, True])
def test_cache_config(tmp_path, reuse_openml, use_env_hub_cache):
    from benchmarks.tabarena.suites import make_cache_config

    root = tmp_path / "arena"
    shared_openml = tmp_path / "shared" / "openml"
    openml_cache_dir = shared_openml if reuse_openml else None

    config = make_cache_config(
        root, openml_cache_dir, use_env_hub_cache=use_env_hub_cache
    )

    assert config.openml == (shared_openml if reuse_openml else root / "openml")
    assert config.huggingface == (None if use_env_hub_cache else root / "huggingface")
    assert config.data_foundry == root / "data_foundry"
    assert config.tabarena == root / "tabarena"
    assert config.results == root / "results"


def test_compilation_is_opt_in_and_only_changes_native_execution(arena_model):
    baseline = arena_model("Kumo-Small").manual_configs[0].copy()
    selected = arena_model("Kumo-Small", compile=True, fail_on_recompile=True).manual_configs[0].copy()
    assert selected.pop("compile_config") == dict(
        backend="inductor", dynamic=True, fullgraph=False, fail_on_recompile=True
    )
    assert selected == baseline
    rows = (
        arena_model("Kumo-Small", compile=True, compile_dynamic="rows").manual_configs[0].copy()
    )
    assert rows.pop("compile_config")["dynamic"] == "rows" and rows == baseline
    with pytest.raises(ValueError, match="requires --compile"):
        arena_model("Kumo-Small", compile_dynamic="rows")
    with pytest.raises(ValueError, match="requires --compile"):
        arena_model("Kumo-Small", fail_on_recompile=True)
    with pytest.raises(ValueError, match="official baseline"):
        arena_model("Kumo-Small", backend="official", compile=True)


def test_beyondarena_core2k_native_jobs_and_scoring(arena_model):
    model = arena_model("Kumo-Small")
    from tabarena.contexts import BeyondArenaContext

    from benchmarks.tabarena.suites import experiment_bundle
    from benchmarks.tabarena.evaluate import comparison_rows
    from benchmarks.tabarena.suites import select_datasets, split_index, task_subset

    ctx = BeyondArenaContext(backend="native")
    meta = ctx.task_metadata_collection
    scope = task_subset("beyondarena", "core2k", [])
    selected = meta.subset_tasks(scope, predicates=ctx.subset_predicates)
    names = select_datasets(selected, ["airfoil_self_noise"], model_name="Kumo-Small", all_datasets=False)
    assert names[0].startswith("airfoil_self_noise-")
    with pytest.raises(ValueError, match="unique"):
        select_datasets(selected, ["airfoil_self_noise", *names], model_name="Kumo-Small", all_datasets=False)

    bundle = experiment_bundle(model, arena="beyondarena")
    experiments = bundle.build_experiments(num_gpus=1)
    assert bundle.DEFAULT_TIME_LIMIT == 4 * 3600
    jobs = ctx.build_jobs(experiments, task_subset=scope, dataset_names=names)
    expected = split_index(selected, names)
    assert {(j.task.dataset, j.task.repeat, j.task.fold) for j in jobs} == set(expected)
    assert any(j.task.repeat > 0 for j in jobs)

    env = dict(
        benchmark="beyondarena", predicates=scope.subset, datasets=names, num_splits=len(jobs),
        evaluation_protocol=ctx.validation_protocol.key(), model="Kumo-Small", backend="native",
    )
    grid = selected.task_grid()
    scores = grid[grid.dataset.isin(names)].assign(
        metric="rmse", metric_error=1.0, metric_error_val=1.0, time_train_s=2.0, time_infer_s=0.1,
    )
    rows = comparison_rows(ctx, env, scores)
    assert rows.fold.is_unique and rows.fold.tolist() == scores.split.tolist()
    with pytest.raises(ValueError, match="exactly once"):
        comparison_rows(ctx, env, scores.iloc[:-1])
    with pytest.raises(ValueError, match="exactly once"):
        comparison_rows(ctx, env, scores.iloc[[0] * len(scores)])

import json
import subprocess
import sys
import tomllib
from importlib import import_module
from pathlib import Path
from textwrap import dedent

import numpy as np
import pandas as pd
import pytest

import tabkit as tk


def test_builtin_discovery_imports_only_the_requested_network():
    # Other tests import network classes during collection. Use a clean interpreter.
    code = dedent("""
        import sys
        import tabkit as tk

        def networks():
            return {m for m in sys.modules if m.startswith("tabkit.models.")
                    and m.split(".")[-1].startswith("modeling_")}

        names = tk.list_models()
        assert "Kumo-Tabular-Small" in tk.list_models("regression", interface="native")
        assert "KumoConfig" in dir(tk) and "TabICLV2Config" in tk.__all__
        assert not ({"torch", "pandas", "sklearn", "triton"} & sys.modules.keys())
        assert not networks()
        for name in names:
            tk.AutoConfig.for_model(name, interface="native")
            tk.AutoModel.from_name(name)
        assert not networks()
        assert len(tk.__all__) == len(set(tk.__all__))
        from tabkit.models.kumo import KumoBackbone
        assert tk.KumoBackbone is KumoBackbone
        assert networks() == {"tabkit.models.kumo.modeling_kumo"}
    """)
    subprocess.run([sys.executable, "-c", code], check=True)


def test_catalog_cli(capsys):
    from tabkit.__main__ import main

    with pytest.raises(SystemExit) as done:
        main(["--version"])
    assert done.value.code == 0
    assert capsys.readouterr().out.strip() == f"tabkit {tk.__version__}"
    main(["list-models"])
    assert capsys.readouterr().out.splitlines() == tk.list_models()
    main(["list-models", "--task", "regression", "--interface", "native"])
    assert capsys.readouterr().out.splitlines() == tk.list_models("regression", interface="native")
    main(["list-models", "--task", "regression", "--requires", "tensor_query", "attention_readout"])
    matched = capsys.readouterr().out.splitlines()
    assert matched == tk.list_models("regression", requires=["tensor_query", "attention_readout"])
    assert {"Seldon-Mini", "TabICLv2", "Lattice", "TabPFN-3.5-Fast"} <= set(matched)
    main(["model-info", "Kumo-Large"])
    info = json.loads(capsys.readouterr().out)
    assert info["name"] == "Kumo-Tabular"
    assert "tensor_query" in info["capabilities_by_task"]["regression"]
    assert info["native"]["inference_profile"]["cache_traversal"] == "query_first"
    with pytest.raises(SystemExit):
        main(["model-info", "not-a-model"])
    with pytest.raises(SystemExit, match="2"):
        main(["list-models", "--task", "invalid"])
    assert "invalid choice" in capsys.readouterr().err


def test_capability_filters_are_task_specific():
    assert "LightPFN-2" in tk.list_models("classification", requires="decoder_readout")
    both = tk.list_models("classification", requires=["last_icl_readout", "decoder_readout"])
    assert {"TabSil-1.5", "TabPFN-3", "TabPFN-3.5", "TabPFN-3.5-Fast"} <= set(both)
    assert not tk.list_models("regression", requires="decoder_readout")
    with pytest.raises(ValueError, match="Unknown capabilities"):
        tk.list_models(requires="attention_redout")


def test_configured_capabilities_before_loading_weights():
    required = ("tensor_query", "attention_readout")
    defaults = tk.list_models("classification", requires=required, options={"device": "cpu"})
    assert "Kumo-Tabular-Small" in defaults and "Lattice" not in defaults
    options = {"preprocessing": {"backend": "torch"}}
    shared = tk.list_models("classification", requires=required, options=options)
    assert {"Lattice", "TabPFN-3.5"} <= set(shared)
    assert not tk.list_models("classification", requires=required, options={"cache_context": False})

    model = tk.AutoModel.from_name("TabFM", task="classification", device="cpu")
    with pytest.raises(ValueError, match="forward_numerics"):
        model.check_capabilities("tensor_query", "kv_quantization", strict=True)
    sdm = model.recipe.for_tensor_query()
    assert sdm.execution["forward_numerics"] == "sdm"
    assert sdm.for_tensor_query() is sdm
    assert not model.check_capabilities("tensor_query")["compatible"]
    assert sdm.check_capabilities("tensor_query", "kv_quantization")["compatible"]
    assert "fp8_attention" in sdm.check_capabilities()["unavailable"]


def test_tensor_query_recipe_keeps_member_and_processing_choices():
    base = tk.AutoModel.from_name(
        "Lattice", task="regression", num_estimators=3, cache_context=False,
        preprocessing={"transforms": ("identity", "robust")},
    ).recipe
    selected = base.for_tensor_query()
    assert selected.execution["num_estimators"] == 3
    assert selected.processing["features"]["backend"] == "torch"
    assert selected.processing["features"]["transforms"] == ("identity", "robust")
    selected.build().check_capabilities("tensor_query", strict=True)


def test_catalog_imports_and_task_dispatch(tmp_path):
    from sklearn.base import clone, is_classifier
    from torch.nn import Module

    from tabkit.auto import native_family

    names = tk.list_models()
    assert len(names) == len(set(names))
    factories = {
        "classification": tk.AutoModelForTabClassification,
        "regression": tk.AutoModelForTabRegression,
    }
    listed = {task: tk.list_models(task) for task in factories}
    for task in factories:
        assert listed[task] == tk.list_models(task, interface="native")
    for name in names:
        info = tk.model_info(name)
        json.dumps(info, allow_nan=False)
        native = info["native"]
        family = native_family(name)
        module = family.config.model_type
        config = tk.AutoConfig.for_model(name, interface="native")
        assert isinstance(config, tk.TabConfig)
        assert config == tk.AutoConfig.for_model(module, task=None, interface="native", **native["config_defaults"])
        estimator_config = tk.AutoConfig.for_model(name)
        assert isinstance(estimator_config, tk.TabEstimatorConfig)
        assert estimator_config == tk.AutoConfig.for_model(name.lower(), task=None)
        assert estimator_config.name == name
        assert family.backbone.__name__ == family.config.__name__.removesuffix("Config") + "Backbone"
        package = import_module(f"tabkit.models.{module}")
        assert family.config.__module__ == f"{package.__name__}.configuration_{module}"
        for cls in (family.config, family.backbone, family.classification, family.regression):
            if cls is None:
                continue
            assert getattr(package, cls.__name__) is getattr(tk, cls.__name__) is cls
            if cls is not family.config:
                assert issubclass(cls, tk.TabModel)
                assert cls.__module__ == f"{package.__name__}.modeling_{module}"
                assert cls.config_class is family.config and cls.forward is not Module.forward
        assert set(info["tasks"]) == set(native["tasks"]) == {t for t in listed if name in listed[t]}
        assert info["estimator"]["distribution"] == native["distribution"], name
        model_type = getattr(import_module(info["module"]), info["class"])
        assert type(tk.AutoModel.from_name(name)) is model_type
        for task, factory in factories.items():
            if task not in info["tasks"]:
                with pytest.raises(ValueError, match=task):
                    factory.from_name(name)
                continue
            prefix = family.config.__name__.removesuffix("Config")
            assert getattr(tk, f"{prefix}ForTab{task.title()}") is getattr(family, task)
            model = factory.from_name(name)
            assert type(model) is model_type and isinstance(model, tk.NativeTabEstimator)
            assert model.options["model_name"] == model.model_name == name
            for interface in ("estimator", "native"):
                cfg = tk.AutoConfig.for_model(name, interface=interface, task=task)
                cfg.save_pretrained(tmp_path)
                assert tk.AutoConfig.from_pretrained(tmp_path) == cfg
            other = clone(model)
            assert other.get_params() == model.get_params()
            assert is_classifier(other) == (task == "classification")
    assert tk.model_info("tab_icl_v2") == tk.model_info("TabICLv2")
    assert tk.model_info("Kumo-Small") == tk.model_info("kumo")
    assert tk.model_info("Kumo-Large") == tk.model_info("Kumo-Tabular")
    assert tk.model_info("LimiX-2") == tk.model_info("LimiX-2-1016")


def test_saved_architecture_ids_are_exact_even_when_they_match_a_catalog_alias(tmp_path):
    from safetensors.torch import save_file

    payload = json.dumps({"model_type": "lightpfn_2"})
    (tmp_path / "config.json").write_text(payload)
    (tmp_path / "architecture.json").write_text(payload)
    with pytest.raises(ValueError, match="Unknown architecture"):
        tk.AutoConfig.from_pretrained(tmp_path)
    with pytest.raises(ValueError, match="Unknown architecture"):
        tk.TabArchitectureConfig.from_pretrained(tmp_path)
    save_file({}, tmp_path / "model.safetensors", metadata={"config": payload})
    with pytest.raises(ValueError, match="Unknown architecture"):
        tk.AutoConfig.from_pretrained(tmp_path)


def test_kumo_variants_bind_their_own_size():
    for size, members in (("small", 8), ("medium", 8), ("large", 16)):
        name = f"Kumo-{size}"
        preset = tk.inference_preset(name)
        assert tk.AutoConfig.for_model(name).name == tk.model_info(name)["name"]
        assert tk.model_info(name)["native"]["config_defaults"] == {"size": size}
        assert preset is tk.inference_preset(f"Kumo-Tabular-{size}")
        assert tk.resolve_inference_profile(name)["num_estimators"] == members
        assert preset.checkpoint("regression", "local").as_posix() == f"local/{size}/regressor.pt"
    with pytest.raises(ValueError, match="requires size"):
        tk.AutoConfig.for_model("Kumo-Medium", interface="native", size="large")


def test_group_capabilities_and_recipe_constraints_are_discoverable():
    pfn = tk.model_info("TabPFN-3.5-Fast")["native"]
    assert pfn["feature_axis_by_task"]["classification"] == "groups"
    assert set(pfn["member_options_by_task"]["classification"]) == {
        "class_shuffle", "feature_shuffle", "transforms"
    }
    assert set(pfn["member_options_by_task"]["regression"]) == {
        "target_transforms", "feature_shuffle", "transforms"
    }
    assert tk.model_info("Xiaomi-TabLDM")["native"]["attention_groups"] == {
        "icl": ("tabldm.icl.rows",)
    }
    with pytest.raises(ValueError, match="Unknown attention layer groups"):
        tk.TabLDMConfig(attention_backend={"row_embedding": "sdpa"})
    native = tk.model_info("Kumo-Small")["native"]
    assert native["feature_axis_by_task"]["regression"] == "columns"
    groups = native["attention_backends_by_group"]
    assert "fp8" in groups["icl"] and "fp8" not in groups["row_embedding"]
    assert "fp8" not in tk.model_info("EXAONE-Tabular")["native"]["attention_backends"]
    native = tk.model_info("TabFM")["native"]
    assert native["kv_cache_requires"] == {"forward_numerics": "sdm"}
    profile = native["inference_profile"]
    assert profile["forward_numerics"] == "google"
    assert not profile["custom_preprocessing"]
    profile["alternate_forward"]["context_options"]["recipe"] = "test"
    for opts in ({"context_options": {"recipe": "common"}}, native["kv_cache_requires"]):
        recipe = tk.resolve_inference_profile("TabFM", kv_cache_format="fp8_per_head", **opts)
        assert recipe["context_options"]["recipe"] == "common"
        assert recipe["forward_numerics"] == "sdm"


def test_unknown_model_suggestions():
    with pytest.raises(ValueError, match="Did you mean 'TabICLv2'"):
        tk.AutoModel.from_name("TabICL-v3")
    with pytest.raises(ValueError, match=r"qqq-xyz-unrelated'\. Use list_models"):
        tk.model_info("qqq-xyz-unrelated")


def test_model_name_suggestions_deduplicate_aliases_and_limit_candidates(monkeypatch):
    from tabkit import catalog

    monkeypatch.setattr(
        catalog,
        "_NAMES",
        {
            "alpha": "Alpha",
            "enginebasea": "Alpha",
            "enginebaseb": "Alpha",
            "enginebasec": "Alpha",
            "enginebase20": "Beta",
            "enginebase30x": "Gamma",
            "enginebase40xy": "Delta",
        },
    )
    assert catalog.canonical_name("Engine-Base-A") == "Alpha"
    with pytest.raises(ValueError, match=r"Did you mean 'Alpha', 'Beta', 'Gamma'\?"):
        catalog.canonical_name("enginebase")


def test_each_documented_model_has_its_own_package():
    root = Path(__file__).resolve().parents[1]
    catalog = root / "docs" / "models.md"
    project = tomllib.loads((root / "pyproject.toml").read_text("utf8"))["project"]
    extras = project["optional-dependencies"]
    packages = set()
    seen = set()
    contents = catalog.read_text(encoding="utf8")
    for row in contents.splitlines():
        if not row.startswith("|") or "/estimator.py)" not in row:
            continue
        names_cell, modeling_cell, estimator_cell, _, install_cell = row.split("|")[1:6]
        names = [name.strip() for name in names_cell.split(",")]
        install_extras = {extra.strip() for extra in install_cell.split(",")}
        module = tk.model_info(names[0])["module"]
        assert module not in packages
        packages.add(module)
        assert f"../src/{module.replace('.', '/')}.py)" in row
        for name in names:
            info = tk.model_info(name)
            assert info["module"] == module
            assert f"[{info['class']}]" in estimator_cell
            if info["extra"]:
                assert info["extra"] in extras, name
                assert info["extra"] in install_extras, name
                package = f"{project['name']}[{info['extra']}]"
                assert info["install"] == f"python -m pip install '{package}'"
            assert set(info["variants"]) == set(names)
            model_type = info["native"]["model_type"]
            assert f"../src/tabkit/models/{model_type}/modeling_{model_type}.py)" in modeling_cell
            seen.add(name)
    assert seen == set(tk.list_models())
    coverage = f"{len(seen)} variants across {len(packages)} model families"
    assert coverage in contents
    assert coverage in (root / "README.md").read_text(encoding="utf8")


@pytest.fixture
def table():
    rng = np.random.default_rng(23)
    x = pd.DataFrame({"amount": rng.normal(size=75), "kind": ["cat", None, "dog"] * 25})
    y = np.where(x.amount > 0.3, "up", np.where(x.amount < -0.5, "down", "steady"))
    x.iloc[0, 0] = np.nan
    query = pd.DataFrame({"kind": ["dog", "new", None], "amount": [0.2, np.nan, -1.0]})
    return x, y, query


def test_fit_predict_both_tasks(table, test_estimator_name):
    x, y, query = table
    clf = tk.AutoModelForTabClassification.from_name(test_estimator_name)
    from sklearn.exceptions import NotFittedError

    with pytest.raises(NotFittedError, match="fit"):
        clf.predict(query)
    clf.fit(x, y)
    proba = clf.predict_proba(query)
    assert proba.shape == (3, 3)
    np.testing.assert_array_equal(clf.classes_, ["down", "steady", "up"])
    np.testing.assert_allclose(proba.sum(axis=1), 1, atol=1e-5)
    np.testing.assert_array_equal(
        clf.predict(query), clf.classes_[proba.argmax(axis=1)]
    )
    np.testing.assert_allclose(proba, clf.predict_proba(query[x.columns]))
    reg = tk.AutoModelForTabRegression.from_name(test_estimator_name)
    result = reg.fit(x, x.amount.fillna(2)).predict(query)
    assert result.shape == (3,) and np.isfinite(result).all()
    with reg.prepare_context(x, x.amount.fillna(2)) as context:
        np.testing.assert_array_equal(context.predict_point(query), result)


def test_independent_tasks_and_config(table, tmp_path, test_estimator_name):
    x, y, query = table
    cfg = tk.AutoConfig.for_model(test_estimator_name, strategy="prior")
    cfg.save_pretrained(tmp_path)
    restored = tk.AutoConfig.from_pretrained(tmp_path)
    assert restored == cfg
    model = tk.AutoModel.from_config(restored).fit(x, y)
    assert type(model) is type(tk.AutoModel.from_name(test_estimator_name))
    expected = model.predict_proba(query)
    other = model.predict(tk.TabTask(x, np.arange(len(x)) % 2, query))
    np.testing.assert_array_equal(other.classes, [0, 1])
    assert other.probabilities.shape == (3, 2)
    np.testing.assert_allclose(model.predict_proba(query), expected)
    with pytest.raises(ValueError, match="columns"):
        model.predict(query.drop(columns="amount"))
    with pytest.raises(ValueError, match="regression"):
        tk.AutoModelForTabRegression.from_config(cfg)

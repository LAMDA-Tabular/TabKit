"""Registration through tensor-only backbones, task heads, table estimators and plugins."""

import numpy as np
import pandas as pd
import pytest
import torch
from inference_checks import check_tensor_query
from tiny_models import mixed_table, small_config

import tabkit as tk
from tabkit.testing import check_inference


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_derived_model_train_export_and_cache_replay(task, tmp_path, isolated_catalog):
    from examples.templates.gated_kumo.gated_kumo import register
    from examples.templates.gated_kumo.gated_kumo.modeling_gated_kumo import GatedRows

    register()
    model = tk.AutoModel.from_name("GatedKumo", task=task, interface="native")
    assert isinstance(model.components["row_encoder"], GatedRows)
    assert tk.KumoBackbone.network_class.row_encoder_class is not GatedRows
    with pytest.raises(ValueError, match="Pass weights"):
        tk.inference_preset("GatedKumo").resolve_checkpoint(task)

    recipe = tk.AutoModel.from_name("GatedKumo", task=task, num_estimators=3, member_batch_size=2).recipe
    trainer = tk.Trainer(
        model, tk.TrainingArguments(max_steps=1, output_dir=tmp_path),
        train_dataset=tk.GaussianPrior(task=task, seed=42), export_recipe=recipe,
    )
    assert trainer.inference_recipe is None
    before = model.components["row_encoder"].gate.weight.detach().clone()
    trainer.train()
    assert not torch.equal(before, model.components["row_encoder"].gate.weight)
    trainer.save_model()
    restored = tk.AutoModel.from_pretrained(tmp_path, interface="native")
    torch.testing.assert_close(restored.state_dict(), model.state_dict(), rtol=0, atol=0)
    estimator = tk.AutoModel.from_pretrained(tmp_path)
    assert estimator.recipe.execution["num_estimators"] == 3
    assert estimator.task == task
    result = tk.check_model("GatedKumo", task, pretrained_dir=tmp_path)
    assert {"parameter_gradients", "cache_replay", "tensor_query"} <= set(result["checks"])
    assert "update" not in result["checks"]


def test_derived_family_keeps_checkpoint_member_schedule(isolated_catalog):
    class Config(tk.TabPFNV35Config):
        model_type = "derived_pfn"

    class Classifier(tk.TabPFNV35ForTabClassification):
        config_class = Config

    tk.register_family(base="TabPFN-3.5-Fast", catalog_name="DerivedPFN", classification=Classifier)
    assert tk.model_info("DerivedPFN")["tasks"] == ("classification",)
    recipe = tk.AutoModel.from_name("DerivedPFN", task="classification").recipe
    assert recipe.benchmark_profile()["num_estimators"] == "checkpoint"
    assert tk.AutoConfig.for_model("DerivedPFN", interface="native").size == "fast"


@pytest.mark.parametrize("base, policy, expected", [
    ("TabPFNv2", "auto", 8),
    ("TabPFN-3.5-Fast", "checkpoint", 5),
])
def test_dynamic_members_override_a_fixed_variant_default(isolated_catalog, base, policy, expected):
    tk.register_variant("TwoMembers", base=base, num_estimators=2)
    source = tk.AutoModelForTabClassification.from_name(
        "TwoMembers", interface="native", num_estimators=5, **small_config(base)
    )
    model = tk.AutoModel.from_name("TwoMembers", num_estimators=policy)
    head, _ = tk.load_inference_head(
        "TwoMembers", task="classification", shape=(100, 3), num_classes=3,
        source_head=source, num_estimators=model.recipe.benchmark_profile()["num_estimators"],
    )
    assert head.config.num_estimators == expected


def test_derived_family_requires_compatible_heads(isolated_catalog):
    from examples.templates.gated_kumo.gated_kumo import GatedClassifier

    with pytest.raises(TypeError, match="distinct model_type"):
        tk.register_family(base="Kumo-Small", classification=tk.KumoForTabClassification)
    with pytest.raises(TypeError, match="SeldonConfig"):
        tk.register_family(base="Seldon-Mini", classification=GatedClassifier)
    assert "gated_kumo" not in tk.list_models()


def test_tensor_only_family_roundtrip(tmp_path, isolated_catalog):
    class Config(tk.TabConfig):
        model_type = "unit_linear"

    class Backbone(tk.TabModel):
        def __init__(self, config):
            super().__init__(config)
            self.layer = torch.nn.Linear(2, 3)

    class ReservedConfig(tk.TabConfig):
        model_type = "table_estimator"

    with pytest.raises(ValueError, match="reserved"):
        tk.register_family(config=ReservedConfig, backbone=Backbone)
    tk.register_family(config=Config, backbone=Backbone)
    cfg = tk.AutoConfig.for_model("unit_linear", interface="native")
    model = tk.AutoModel.from_config(cfg).double()
    model.save_pretrained(tmp_path)
    assert tk.AutoConfig.from_pretrained(tmp_path) == cfg
    loaded = tk.AutoModel.from_pretrained(tmp_path)
    torch.testing.assert_close(loaded.layer.weight, model.layer.weight, atol=0, rtol=0)
    with pytest.raises(ValueError, match="regression"):
        tk.AutoModelForTabRegression.from_pretrained(tmp_path)


class ExampleConfig(tk.TabConfig):
    model_type = "example-native"


class ExampleHead(tk.TabModel):
    config_class = ExampleConfig
    task = "classification"

    def __init__(self, config):
        super().__init__(config)
        self.scale = torch.nn.Parameter(torch.ones(()))

    @classmethod
    def from_native_checkpoint(cls, path, **options):
        assert path.read_text() == "example"
        return cls(ExampleConfig(**options))

    def predict(self, task):
        assert task.categorical_columns == ("category",)
        return tk.ClassificationPrediction(
            np.tile([0.25, 0.75], (len(task.x_query), 1)), np.array([0, 1])
        )


@pytest.fixture
def raw_preset(isolated_catalog, tmp_path):
    checkpoint = tmp_path / "weights"
    checkpoint.write_text("example")
    return tk.InferencePreset(
        checkpoint=lambda task, root: checkpoint,
        categorical_columns=lambda df: ("category",),
        independent_queries=True,
    )


def test_registration_rolls_back_on_error(raw_preset):
    class ExampleEstimator(tk.NativeTabEstimator):
        model_name = "Example-Small"
        tasks = ("classification",)

    family = dict(
        backbone=ExampleHead,
        estimator=ExampleEstimator,
        aliases=("example-s",),
        inference=raw_preset,
    )
    with pytest.raises(ValueError, match="task heads"):
        tk.register_family(**family, regression=ExampleHead)
    with pytest.raises(ValueError, match="positive"):
        tk.register_family(**family, profile={"num_estimators": 0})
    with pytest.raises(ValueError, match="refit_context"):
        tk.register_family(**family, profile={"refit_context": "cache"})
    assert "Example-Small" not in tk.list_models()
    assert "Example-Small" not in tk.list_models(interface="native")
    with pytest.raises(ValueError, match="Unknown model"):
        tk.model_info("example-s")

    tk.register_family(**family, profile={"num_estimators": 1})
    assert tk.model_info("example-s")["tasks"] == ("classification",)
    assert isinstance(tk.AutoModel.from_config(ExampleConfig()), ExampleHead)
    assert tk.resolve_inference_profile("example-s")["refit_context"] == "raw"


def test_dependent_queries_reject_batching(isolated_catalog):
    tk.register_family(backbone=ExampleHead, inference=tk.InferencePreset())
    with pytest.raises(ValueError, match="independent query rows"):
        tk.load_inference_head("example-native", task="classification", shape=(12, 2), query_batch_size=2)


class LocalConfig(tk.NumericalICLConfig):
    model_type = "local-reg"


class LocalRegressor(tk.NumericalICLModel):
    config_class = LocalConfig
    task = "regression"

    def __init__(self, config):
        super().__init__(config)
        self.scale = torch.nn.Parameter(torch.ones(()))

    def forward(self, x, y):
        n = y.size(1)
        return ((x[:, n:] @ x[:, :n].mT * self.scale).softmax(-1) @ y.unsqueeze(-1)).squeeze(-1)


def test_local_head_needs_only_forward_and_weights(isolated_catalog, tmp_path):
    from safetensors.torch import save_file

    tk.register_family(
        backbone=LocalRegressor, catalog_name="Local", aliases=("lr",),
        checkpoint=tk.Checkpoint({"regression": "reg.safetensors"}),
    )
    assert "Local" in tk.list_models("regression")
    assert "Local" not in tk.list_models("classification")
    assert tk.resolve_inference_profile("lr")["refit_context"] == "support"
    assert tk.AutoModel.from_name("lr", interface="native").config.task == "regression"
    assert tk.AutoConfig.for_model("local-reg").task == "regression"
    save_file({"scale": torch.tensor(2.)}, tmp_path / "reg.safetensors")
    model = tk.AutoModel.from_name("lr", weights=tmp_path, device="cpu")
    x = torch.tensor([[-1.], [-0.5], [0.5], [1.]])
    y = torch.tensor([40., 40., 60., 60.])
    model.fit(x, y)
    expected = model.predict(x)
    assert expected[0] < 50 < expected[-1]
    assert model.inference_info()["context_kind"] == "support"
    assert model.backend_.head.scale.item() == 2
    recipe = model.recipe.with_transforms("robust", "identity")
    assert recipe.processing["view_source"] == "family"
    shared = recipe.with_transforms("power", source="shared")
    assert shared.with_transforms("robust", "identity", source="family") == recipe
    save_file({"scale": torch.tensor(3.)}, tmp_path / "large.safetensors")
    tk.register_variant(
        "Local2", base="Local", checkpoint="large.safetensors",
        num_estimators=2,
    )
    other = tk.AutoModel.from_name("Local2", weights=tmp_path, device="cpu")
    assert other.fit(x, y).inference_info()["effective_members"] == 2
    assert other.get_params()["model_name"] == "Local2"
    assert other.backend_.head.scale.item() == 3
    assert tk.inference_preset("Local2").independent_queries
    assert np.isfinite(recipe.build().fit(x, y).predict(x)).all()


def test_register_task_heads_without_separate_backbone(isolated_catalog, tmp_path):
    class LocalClassifier(LocalRegressor):
        task = "classification"

        def forward(self, x, y):
            scores = super().forward(x, y.float())
            return torch.stack((-scores, scores), dim=-1)

    class DifferentContext(LocalClassifier):
        context_kind = "kv"

    with pytest.raises(ValueError, match="backbone"):
        tk.register_family()
    with pytest.raises(ValueError, match="regression"):
        tk.register_family(regression=LocalClassifier)
    with pytest.raises(ValueError, match="context_kind"):
        tk.register_family(classification=DifferentContext, regression=LocalRegressor)
    tk.register_family(classification=LocalClassifier, regression=LocalRegressor)
    assert tk.model_info("local-reg")["tasks"] == ("classification", "regression")
    for task, cls in [("classification", LocalClassifier), ("regression", LocalRegressor)]:
        head = tk.AutoModel.from_name("local-reg", interface="native", task=task)
        assert type(head) is cls
        head.save_pretrained(tmp_path)
        assert type(tk.AutoModel.from_pretrained(tmp_path)) is cls


@pytest.fixture
def deepnw_weights(isolated_catalog, tmp_path):
    from examples.templates.deepnw.tabkit_deepnw import register

    register()
    path = tmp_path / "weights"
    for task in ("classification", "regression"):
        head = tk.AutoModel.from_name("DeepNW", task=task, interface="native")
        head.save_pretrained(path / task)
    return path


def test_registered_example_uses_standard_inference(deepnw_weights, tmp_path, monkeypatch):
    from examples.templates.deepnw.tabkit_deepnw import DeepNWModel

    weights = deepnw_weights
    info = tk.model_info("deepnw")
    assert info["tasks"] == ("classification", "regression")
    assert info["native"]["managed_cache"]
    assert info["native"]["inference_profile"]["refit_context"] == "cache"
    for task in info["tasks"]:
        restored = tk.AutoModel.from_native_checkpoint("DeepNW", weights=weights, task=task)
        assert isinstance(restored, DeepNWModel) and restored.task == task
        check_inference("DeepNW", task, weights=weights)
        check_tensor_query("DeepNW", task, weights=weights)
    x, y, q = mixed_table("classification")
    model = tk.AutoModel.from_name("DeepNW", device="cpu", weights=weights).fit(x, y)
    assert model.cache_info().total_bytes > 0
    with monkeypatch.context() as patch:
        patch.setattr(DeepNWModel, "encode_support", lambda *_: pytest.fail("unexpected prefill"))
        expected = model.predict_proba(q)
        prepared = model.prepare_query(q, stage="members")
        # Stacking prepared tensors can change the memory layout and FP32 rounding.
        actual = model.predict_proba(prepared)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=np.finfo(expected.dtype).eps)
        np.testing.assert_array_equal(actual.argmax(axis=1), expected.argmax(axis=1))
    model.save_pretrained(tmp_path / "bundle")
    fresh = tk.AutoModel.from_pretrained(tmp_path / "bundle")
    np.testing.assert_array_equal(fresh.fit(x, y).predict_proba(q), expected)


@pytest.mark.tabarena_cpu
def test_registered_example_shares_validation_and_refit(deepnw_weights, tmp_path):
    pytest.importorskip("autogluon.tabular")
    from tabkit.inference.profiles import profile_context, profile_parameters
    from tabkit.integrations.tabarena import NativeTabArenaModel, record_batch_sizes

    path = deepnw_weights
    x = pd.DataFrame(np.random.default_rng(1).normal(size=(18, 3)), columns=list("abc"))
    y = pd.Series(np.arange(len(x)) % 2)
    model = tk.AutoModel.from_name("DeepNW", weights=path, device="cpu")
    expected = model.fit(x, y).predict_proba(x[:5])[:, 1]
    recipe = tk.resolve_inference_profile("DeepNW")
    for phase, kind in (("validation", "raw"), ("refit", "kv")):
        adapter = NativeTabArenaModel(
            path=str(tmp_path), name=phase, problem_type="binary", eval_metric="roc_auc",
            hyperparameters={
                **profile_parameters(recipe), **profile_context(recipe, phase),
                "model_name": "DeepNW", "weights": str(path), "ag.max_batch_size": 3,
            },
        )
        adapter.fit(X=x, y=y, num_gpus=0, num_cpus=1)
        with record_batch_sizes() as calls:
            actual = adapter.predict_proba(x[:5])
        np.testing.assert_allclose(actual, expected, atol=1e-6)
        assert [call["query_rows"] for call in calls] == [3, 2]
        assert {call["context_kind"] for call in calls} == {kind}


@pytest.mark.tabarena_cpu
def test_tensor_only_family_runs_with_the_generic_adapter(raw_preset, tmp_path):
    pytest.importorskip("autogluon.tabular")
    from tabkit.integrations.tabarena import (
        NativeTabArenaModel,
        record_batch_sizes,
    )

    tk.register_family(backbone=ExampleHead, inference=raw_preset)
    model = NativeTabArenaModel(
        path=str(tmp_path),
        name="Example",
        problem_type="binary",
        eval_metric="roc_auc",
        hyperparameters={
            "model_name": ExampleConfig.model_type,
            "cache_context": False,
            "ag.max_batch_size": 4,
        },
    )
    x = pd.DataFrame({"category": np.arange(12) % 3, "number": np.arange(12)})
    model.fit(X=x, y=pd.Series(np.arange(12) % 2), num_gpus=0, num_cpus=1)
    with record_batch_sizes() as calls:
        probabilities = model.predict_proba(x.iloc[:10])
    np.testing.assert_allclose(probabilities, 0.75)
    assert [c["query_rows"] for c in calls] == [4, 4, 2]
    assert calls[0]["model_name"] == ExampleConfig.model_type


def test_external_variant_registration(isolated_catalog):
    from tabkit.models.kumo.estimator import KumoSmallModel

    tk.register_model("MyKumo", KumoSmallModel)
    assert type(tk.AutoModel.from_name("my-kumo")) is KumoSmallModel
    assert tk.model_info("MyKumo")["native"] is None
    with pytest.raises(ValueError, match="registered"):
        tk.register_model("my_kumo", KumoSmallModel)
    tk.register_family_variant(
        "kumo", "MyKumo", inference=tk.inference_preset("Kumo-Small"),
        aliases=("custom-kumo",), size="small",
    )
    variants = tk.model_info("Kumo-Small")["variants"]
    assert "MyKumo" in variants and tk.model_info("custom-kumo")["variants"] == variants
    with pytest.raises(ValueError, match="positive"):
        tk.register_inference_profile("MyKumo", base="Kumo-Small", num_estimators=-1)
    tk.register_inference_profile("MyKumo", base="Kumo-Small", num_estimators=1)
    with pytest.raises(ValueError, match="registered"):
        tk.register_inference_profile("MyKumo")
    assert tk.resolve_inference_profile("Kumo-Small")["num_estimators"] == 8
    assert tk.AutoModel.from_name("custom-kumo").recipe.execution["num_estimators"] == 1


def test_installed_plugin_and_atomic_variant(isolated_catalog, monkeypatch, tmp_path, tiny_weights):
    from tabkit import plugins

    monkeypatch.setattr(plugins, "_loaded", plugins._loaded.copy())
    metadata = tmp_path / "example-1.0.dist-info"
    metadata.mkdir()
    (metadata / "entry_points.txt").write_text(
        "[tabkit.plugins.v1]\nexample_test = example_tfm:register\n"
    )
    (tmp_path / "example_tfm.py").write_text(
        "def register():\n"
        "    import tabkit as tk\n"
        "    tk.register_variant('Research-Kumo', base='Kumo-Small', aliases=('rk1',), num_estimators=1)\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    assert "example_test" in tk.list_plugins()
    assert "Research-Kumo" not in tk.list_models()
    with pytest.raises(ValueError, match="positive"):
        tk.register_variant(
            "Research-Kumo", base="Kumo-Small", aliases=("rk1",), num_estimators=-1
        )
    assert "Research-Kumo" not in tk.list_models()
    tk.load_plugin("example_test")
    tk.load_plugin("example_test")
    model = tk.AutoModel.from_name("rk1", weights=tiny_weights, device="cpu")
    assert model.recipe.execution["num_estimators"] == 1
    x, y, q = mixed_table("classification")
    ref = tk.AutoModel.from_name("Kumo-Small", weights=tiny_weights, device="cpu", num_estimators=1)
    np.testing.assert_allclose(model.fit(x, y).predict_proba(q), ref.fit(x, y).predict_proba(q))

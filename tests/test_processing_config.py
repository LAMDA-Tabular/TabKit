"""Shared transform selection, member reduction and native checkpoint entry points."""

import os

import numpy as np
import pandas as pd
import pytest
import torch
from tiny_models import small_kumo_architecture, small_tabfm_architecture

import tabkit as tk
from tabkit.postprocessing import (
    align_class_logits,
    classification_probabilities,
    decode_class_mean,
    mean_aligned_class_scores,
    mean_array_members,
    mean_members,
)
from tabkit.preprocessing.transforms import fit_numerical


@pytest.fixture
def processing_hooks(monkeypatch):
    from tabkit import postprocessing as output

    monkeypatch.setattr(output, "_MEMBER_REDUCERS", {})
    monkeypatch.setattr(output, "_OUTPUT_TRANSFORMS", {})
    return output


@pytest.mark.parametrize("average_logits", [True, False])
def test_reducer_sees_all_aligned_members(processing_hooks, average_logits):
    seen = []

    def last(members):
        seen.append(members.clone())
        return members[-1]

    tk.register_member_reducer("last", last)
    logits = torch.randn(3, 4, 2, dtype=torch.float64)
    policy = tk.PostprocessingConfig(
        member_reducer="last", average_logits=average_logits, temperature=2.0,
    )
    expected = (logits / 2).softmax(-1)
    result = classification_probabilities(iter(logits.split(2)), policy)
    torch.testing.assert_close(result, expected[-1])
    torch.testing.assert_close(seen[0], logits if average_logits else expected)
    assert len(seen) == 1
    actual = processing_hooks.numpy_classification_probabilities(logits.numpy(), policy)
    np.testing.assert_allclose(actual, result.numpy())
    np.testing.assert_array_equal(
        mean_array_members(iter(logits.numpy()), reducer="last"), logits[-1].numpy()
    )


def test_saved_logits_apply_member_reducer_and_final_transform_once(processing_hooks, tiny_classifier):
    calls = []

    def calibrate(p, *, kind):
        calls.append(kind)
        return 0.9 * p + 0.1 / p.shape[-1]

    tk.register_output_transform("smooth", calibrate)
    tk.register_member_reducer("last", lambda members: members[-1])
    x = np.random.default_rng(3).normal(size=(24, 4))
    model = tiny_classifier.set_params(
        num_estimators=3, postprocessing={"member_reducer": "last"}, output_transform="smooth"
    ).fit(x[:18], np.arange(18) % 3)
    raw = model.predict_raw_logits(x[18:])
    assert not calls
    result = model.logits_to_probabilities(raw)
    assert calls == ["probabilities"]
    np.testing.assert_allclose(result, model.predict_proba(x[18:]), atol=1e-6)


def test_registered_processing_config_and_guardrails(processing_hooks, tmp_path):
    tk.register_member_reducer("first", lambda x: x[0])
    tk.register_output_transform("keep", lambda x, *, kind: x)
    assert tk.member_reducers() == ("first",)
    assert tk.output_transforms() == ("keep",)
    opts = {"member_reducer": "first"}
    with pytest.raises(ValueError, match="already registered"):
        tk.register_member_reducer("first", lambda x: x[0])
    with pytest.raises(ValueError, match="trim_fraction"):
        tk.PostprocessingConfig(**opts, trim_fraction=0.1)
    assert tk.LatticeConfig(task="regression", postprocessing=opts).postprocessing.trim_fraction == 0
    for name in ("TabFM", "Nori", "TabH2O", "Causilo-1.5", "LightPFN-2", "TabDPT-1.3"):
        assert not tk.model_info(name)["native"]["member_reducer_requires_preprocessing"]
    native = tk.LightPFNV2Config(task="regression", postprocessing=opts)
    assert native.preprocessing is None and native.postprocessing.member_reducer == "first"
    config = tk.AutoConfig.for_model(
        "LightPFN-2", task="regression", interface="estimator",
        preprocessing={"transforms": ["identity"]}, postprocessing=opts, output_transform="keep",
    )
    config.save_pretrained(tmp_path)
    assert tk.AutoConfig.from_pretrained(tmp_path) == config
    processing_hooks._OUTPUT_TRANSFORMS.clear()
    with pytest.raises(ValueError, match="Unknown output_transform"):
        tk.AutoConfig.from_pretrained(tmp_path)


def test_processing_recipe_keeps_other_stages_and_sparse_defaults(tmp_path):
    recipe = tk.ProcessingRecipe(target="asinh")
    for name in ("TabFM", "Lattice", "TabPFN-3.5-Fast"):
        default = tk.resolve_inference_profile(name)
        assert tk.resolve_inference_profile(name, processing=recipe) == {
            **default, "target_transform": "asinh",
        }
    full = tk.ProcessingRecipe(
        feature_steps=tk.Sequential(
            "drop_constant", tk.Dispatch(numerical="impute_median", categorical="frequency")
        ),
        features=tk.PreprocessingConfig(transforms=tk.Choice("identity", "power")),
        members={"feature_shuffle": "none"},
        target="log1p",
        output={"trim_fraction": 0.1},
    )
    config = tk.AutoConfig.for_model(
        "Kumo-Small", interface="estimator", task="regression", processing=full,
    )
    config.save_pretrained(tmp_path)
    restored = tk.AutoConfig.from_pretrained(tmp_path)
    assert restored == config
    assert tk.AutoModel.from_config(restored).processing_recipe == full
    with pytest.raises(ValueError, match="only once"):
        tk.resolve_inference_profile("Kumo-Small", processing=recipe, target_transform="standard")
    with pytest.raises(ValueError, match="regression"):
        tk.AutoModel.from_name("Kumo-Small", task="classification", processing=recipe)
    with pytest.raises(ValueError, match="Unknown target_transform"):
        tk.ProcessingRecipe(target="invalid")


def test_partial_recipe_roundtrip_keeps_tabswift_feature_and_output_defaults(tmp_path):
    recipe = tk.ProcessingRecipe(
        features={"input_encoding": "ordinal"}, output={"trim_fraction": 0.1},
    )
    direct = tk.resolve_inference_profile("TabSwift", processing=recipe)
    config = tk.AutoConfig.for_model(
        "TabSwift", task="regression", interface="estimator", processing=recipe,
    )
    config.save_pretrained(tmp_path)
    restored = tk.AutoConfig.from_pretrained(tmp_path)
    assert restored == config
    assert restored.options["preprocessing"] == {"input_encoding": "ordinal"}
    assert tk.resolve_inference_profile("TabSwift", **restored.options) == direct
    assert direct["preprocessing"]["backend"] == "sklearn"
    assert direct["preprocessing"]["transforms"] == ["identity", "power"]
    assert direct["postprocessing"]["temperature"] == 0.9


def test_target_fits_selected_support_once_and_preserves_series(monkeypatch):
    from types import SimpleNamespace

    from sklearn.preprocessing import RobustScaler

    from tabkit.inference import runtime
    from tabkit.preprocessing import targets

    monkeypatch.setattr(targets, "_CUSTOM_TARGETS", {})
    tk.register_target_transform("robust", RobustScaler)
    assert "robust" in tk.target_transforms()
    with pytest.raises(ValueError, match="already registered"):
        tk.register_target_transform("standard", RobustScaler)

    def sample(x, y, **kwargs):
        return np.arange(3)

    preset = SimpleNamespace(context_selector=sample, independent_queries=True)
    monkeypatch.setattr(runtime, "resolve_preset", lambda n: (n, preset))
    x = pd.DataFrame({"a": range(4)}, index=[9, 7, 3, 6])
    y = pd.Series([4.0, 6.0, 8.0, 1e6], index=x.index, name="cost")
    params = {"column_types": "dtype", "target_transform": "robust"}
    unmodified, identity = targets.fit_target(y, 4, "identity")
    assert unmodified is y and identity.decode(y) is y
    inputs = runtime.prepare_profile_inputs("test", "regression", x, y, params, 0)
    pd.testing.assert_series_equal(inputs.targets, (y.iloc[:3] - 6.0) / 2.0)
    second = runtime.prepare_profile_inputs("test", "regression", x, y + 10, params, 0)
    assert second.target.transformer is not inputs.target.transformer
    np.testing.assert_allclose(inputs.target.decode(np.array([-1, 0, 1])), y.iloc[:3])
    np.testing.assert_allclose(second.target.decode(np.zeros(2)), 16)
    with pytest.raises(ValueError, match="greater than -1"):
        targets.fit_target([-1, 2], 2, "log1p")
    with pytest.raises(ValueError, match="non-finite"):
        targets.fit_target([0, 2], 2, "log1p")[1].decode([1e6])
    tk.register_target_transform("bad", object)
    with pytest.raises(TypeError, match="implement fit"):
        targets.fit_target(y, 4, "bad")


def test_regression_target_decodes_before_final_output(processing_hooks, tiny_weights):
    x = pd.DataFrame({"n": np.arange(18.0), "x": np.cos(np.arange(18))})
    y = pd.Series(np.arange(18.0) / 3)
    q, levels = x.iloc[:5], (0.9, 0.2)
    options = dict(task="regression", device="cpu", weights=tiny_weights, num_estimators=2, query_batch_size=2)
    baseline = tk.AutoModel.from_name("Kumo-Small", **options).fit(x, np.log1p(y))
    model = tk.AutoModel.from_name("Kumo-Small", target_transform="log1p", **options).fit(x, y)
    assert model.inference_info()["target_transform"] == "log1p"
    tk.register_output_transform("shift", lambda values, *, kind: values + 4)
    view = model.with_output_transform("shift")
    expected = baseline.predict_distribution(q, levels=levels)
    result = view.predict_distribution(q, levels=levels)
    assert result.levels == levels
    np.testing.assert_allclose(result.quantiles, np.expm1(expected.quantiles.astype(float)) + 4)
    np.testing.assert_allclose(result.mean, np.expm1(expected.mean.astype(float)) + 4)
    assert result.distribution_kind == "quantile_grid"
    assert result.as_distribution().x.shape == (len(q), 99)
    plain = model.predict_distribution(q, levels=(0.5,))
    np.testing.assert_allclose(result.cdf(plain.mean + 4), plain.cdf(plain.mean))
    np.testing.assert_allclose(result.sample(4, random_state=3), plain.sample(4, random_state=3) + 4)
    np.testing.assert_allclose(result.quantile(0.9), result.quantiles[:, 0])
    np.testing.assert_array_equal(result.quantile([0.2, 0.9]), result.quantiles[:, ::-1])
    np.testing.assert_allclose(result.expected_improvement(4), plain.expected_improvement(0))
    np.testing.assert_allclose(model.predict(q), np.expm1(baseline.predict(q).astype(float)))
    np.testing.assert_allclose(view.predict(q), model.predict(q) + 4)


def test_custom_output_validation_and_metadata(processing_hooks):
    from tabkit.task import ClassificationPrediction, RegressionPrediction

    tk.register_member_reducer("bad", lambda x: x)
    with pytest.raises(ValueError, match="member axis"):
        mean_members(torch.ones(3, 2), reducer="bad")
    tk.register_member_reducer("nan", lambda x: x[0] * torch.nan)
    with pytest.raises(ValueError, match="non-finite"):
        mean_members(torch.ones(3, 2), reducer="nan")

    def shift(x, *, kind):
        assert kind in ("mean", "quantiles", "probabilities")
        x += 1
        return x

    tk.register_output_transform("shift", shift)
    dist = RegressionPrediction(np.zeros(3), np.ones((3, 2)), (0.1, 0.9))
    out = processing_hooks.transform_prediction(dist, "shift")
    assert out.levels is dist.levels
    np.testing.assert_array_equal(out.mean, 1)
    np.testing.assert_array_equal(out.quantiles, 2)
    np.testing.assert_array_equal(dist.mean, 0)
    cls = ClassificationPrediction(np.array([[0.25, 0.75]]), np.array(["a", "b"]))
    with pytest.raises(ValueError, match="normalized probabilities"):
        processing_hooks.transform_prediction(cls, "shift")
    tk.register_output_transform("wrong", lambda x, *, kind: x[0])
    with pytest.raises(ValueError, match="shape"):
        processing_hooks.transform_prediction(dist, "wrong")


def test_member_reduction_and_tails():
    logits = torch.tensor([[[0.0, 1.0]], [[4.0, -1.0]]])
    for average in (True, False):
        cfg = tk.PostprocessingConfig(average_logits=average, temperature=2.0)
        scores = logits / 2
        expected = scores.mean(0).softmax(-1) if average else scores.softmax(-1).mean(0)
        torch.testing.assert_close(classification_probabilities(logits, cfg), expected)
    x = torch.tensor([[1.0, 100.0, 2.0, 4.0, 3.0]]).T
    assert mean_members(x, 0.2).item() == 3
    # Published NumPy recipes add one member at a time, preserving FP32 rounding.
    source = np.array([[1e8], [1.0], [-1e8], [4.0]], dtype=np.float32)
    np.testing.assert_array_equal(mean_array_members(iter(source)), [1.0])
    np.testing.assert_array_equal(mean_array_members(iter(source), 0.25), [2.5])
    assert source[0, 0] == 1e8
    grid = torch.arange(1, 10).float()[None]
    levels = (0.02, 0.5, 0.98)
    clipped = tk.RegressionPrediction.from_quantile_grid(grid, levels)
    extended = tk.RegressionPrediction.from_quantile_grid(
        grid, levels, tails="exponential"
    )
    assert clipped.quantiles.tolist() == [[1.0, 5.0, 9.0]]
    assert extended.quantiles[0, 0] < 1 and extended.quantiles[0, -1] > 9
    with pytest.raises(ValueError, match="grid"):
        tk.RegressionPrediction.from_quantile_grid(grid, levels, tails="error")


@pytest.mark.parametrize("logits", [True, False])
def test_aligned_class_means_preserve_temperature_and_member_order(logits):
    scores = torch.tensor([[[2., -1.]], [[1., 3.]], [[0., 0.]]])
    orders = [None, [1, 0], [0, 1]]
    if not logits:
        scores = scores.softmax(-1)
    expected = (scores[0] + scores[1].flip(-1) + scores[2]) / 3
    options = dict(average_logits=logits, temperature=0.7)
    probs = (expected / 0.7).softmax(-1) if logits else expected
    raw = expected if logits else probs.log()
    groups = [(orders[:1], scores[:1].numpy()), (orders[1:], scores[1:].numpy())]
    for mean in (mean_aligned_class_scores(groups), align_class_logits(scores, orders).mean(0)):
        np.testing.assert_allclose(decode_class_mean(mean, **options), probs, atol=1e-7)
        np.testing.assert_allclose(
            decode_class_mean(mean, return_logits=True, **options), raw, atol=1e-7
        )


@pytest.mark.parametrize("backend", ["torch", "sklearn"])
def test_common_view_fits_context_only(backend):
    opts = tk.PreprocessingConfig(backend=backend, transforms=["robust"])
    x = torch.arange(16, dtype=torch.float64).reshape(8, 2)
    x[3, 0] = torch.nan
    transform = fit_numerical(x, "robust", opts)
    query = torch.tensor([[1e6, -4.0], [1.0, 4.0]], dtype=x.dtype)
    expected = transform(query)
    torch.testing.assert_close(
        expected, torch.cat([transform(q) for q in query.split(1)])
    )
    assert torch.isfinite(expected).all()


def test_processing_configuration_roundtrip(tmp_path):
    cfg = tk.TabICLV2Config(
        preprocessing={"backend": "sklearn", "transforms": ["identity", "power"]},
        postprocessing={"temperature": 0.75, "quantile_tails": "exponential"},
    )
    cfg.save_pretrained(tmp_path)
    assert tk.AutoConfig.from_pretrained(tmp_path) == cfg
    est_cfg = tk.AutoConfig.for_model(
        "TabICLv2", preprocessing=cfg.preprocessing, postprocessing=cfg.postprocessing
    )
    est_cfg.save_pretrained(tmp_path)
    assert tk.AutoConfig.from_pretrained(tmp_path) == est_cfg
    with pytest.raises(ValueError, match="transform"):
        tk.TabICLV2Config(preprocessing={"transforms": ["missing"]})
    with pytest.raises(ValueError, match="positive"):
        tk.TabICLV2Config(postprocessing={"temperature": 0})


def test_partial_output_policy_preserves_release_and_checkpoint_defaults(tmp_path):
    sparse = {"temperature": 1.7}
    cfg = tk.AutoConfig.for_model("LightPFN", postprocessing=sparse)
    cfg.save_pretrained(tmp_path)
    assert tk.AutoConfig.from_pretrained(tmp_path).options["postprocessing"] == sparse
    assert not tk.LightPFNConfig(postprocessing=sparse).postprocessing.average_logits
    assert tk.LightPFNV2Config(postprocessing=sparse).postprocessing.average_logits
    assert tk.TabICLV2Config(postprocessing={"average_logits": False}).postprocessing.temperature == 0.9
    config = tk.TabPFNV3Config(
        inference_config={"SOFTMAX_TEMPERATURE": 0.73, "AVERAGE_BEFORE_SOFTMAX": False},
        postprocessing=sparse,
    )
    assert config.postprocessing == tk.PostprocessingConfig(temperature=1.7, average_logits=False)
    common = tk.TabPFNV3Config(
        inference_config=config.inference_config,
        preprocessing={"transforms": ("identity",)},
        postprocessing={"trim_fraction": 0.1},
    )
    assert common.postprocessing == tk.PostprocessingConfig(
        temperature=0.73, average_logits=False, trim_fraction=0.1
    )
    assert tk.LatticeConfig(postprocessing=sparse).postprocessing.trim_fraction == 0.2


def test_lightpfn2_reduces_aligned_members_across_groups(processing_hooks, tmp_path):
    from tabkit.models.lightpfn_v2.layers.network import Config, LightPFN
    from tiny_models import mixed_table, save_lightpfn_checkpoint

    tk.register_member_reducer("first", lambda group: group[0])
    for task in ("classification", "regression"):
        network = Config(
            col_dim=16, col_blocks=1, row_blocks=1, icl_blocks=1,
            head="classification" if task == "classification" else "quantiles",
        )
        save_lightpfn_checkpoint(LightPFN(network), tmp_path)
        x, y, query = mixed_table(task)
        if task == "classification":
            # Binary labels isolate native pooling from the later multiclass correction.
            y = y == y[0]
        options = dict(
            task=task, device="cpu", weights=tmp_path / "model.safetensors", n_jobs=1,
            num_estimators=3, member_batch_size=1, postprocessing={"member_reducer": "first"},
        )
        for cached in (False, True):
            fitted = tk.AutoModel.from_name("LightPFN-2", cache_context=cached, **options).fit(x, y)
            members = fitted.predict_members(query)
            assert members.values.shape[:2] == (3, len(query))
            if task == "classification":
                first = torch.as_tensor(members.values[0]).softmax(-1)
                np.testing.assert_allclose(fitted.predict_proba(query), first, atol=1e-6)
            else:
                assert members.kind == "quantiles" and members.metadata.target_space == "original"
                first = np.sort(members.values[0], axis=1)
                expected = .001 * (first.sum(1) + .5 * (first[:, 0] + first[:, -1]))
                np.testing.assert_allclose(fitted.predict(query), expected, atol=1e-6)


def test_lightpfn_categorical_detection_preserves_release_policies():
    from tabkit.models.lightpfn.ensemble.classification import auto_categorical as v1
    from tabkit.models.lightpfn_v2.ensemble.classification import auto_categorical as v2

    frame = pd.DataFrame({
        "finite": [0, 1, 0, 1],
        "infinite": [0.0, 1.0, np.inf, np.nan],
        "constant": [1, 1, 1, 1],
    })
    for table in (frame, frame.to_numpy(), tk.TabTensor.from_pandas(frame)):
        np.testing.assert_array_equal(v1(table), [True, False, False])
        np.testing.assert_array_equal(v2(table), [True, True, False])
    frame["time"] = pd.to_datetime(["2026-01-01", None, "2026-01-02", None], utc=True)
    assert v2(frame)[-1]


def test_lightpfn_typed_support_reuses_blocks_and_keeps_full_precision():
    from tabkit.models.lightpfn_v2.ensemble.classification import _encode_frame, _fit_frame

    frame = pd.DataFrame({
        "id": np.arange(2**54, 2**54 + 4),
        "value": [0.0, 1.0, np.nan, 3.5],
        "label": ["b", "a", "a", "new"],
        "ordered": pd.Categorical(["a", "b", "b", "c"], categories=["c", "b", "a"]),
    })
    table = tk.TabTensor.from_pandas(frame)
    with tk.record_inference() as trace:
        encoded, categories, origins, mask = _fit_frame(table[:3], detect=True)
    assert trace.table_conversions["cpu->numpy"] == 2  # int64 and float64, one read each
    assert categories[2].tolist() == ["a", "b"]
    assert categories[3].tolist() == ["c", "b", "a"]
    assert mask.all()
    np.testing.assert_array_equal(encoded[:, 0], [0, 1, 2])
    query = _encode_frame(table[3:], categories, origins)
    np.testing.assert_array_equal(query, [[3, 3.5, np.nan, 0]])


@pytest.mark.parametrize("average", [False, True])
def test_lightpfn_member_groups_apply_temperature_once(average):
    from tabkit.models._lightpfn_shared.classification import (
        LightPFNClassPooling,
        configure_class_pooling,
    )

    policy = tk.PostprocessingConfig(temperature=1.7, average_logits=average)
    logits = torch.randn(3, 5, 4, generator=torch.Generator().manual_seed(222))
    pool = LightPFNClassPooling()
    configure_class_pooling(pool, policy)
    acc = np.zeros((5, 4))
    for group in logits.split(2):
        for start in range(0, 5, 2):
            rows = slice(start, start + 2)
            pool._accumulate_logits(acc, group[:, rows], rows)
    np.testing.assert_allclose(
        pool._finalize_proba(acc, len(logits)), classification_probabilities(logits, policy), atol=1e-7,
    )


@pytest.mark.parametrize(
    "name,var",
    [
        ("Kumo-Small", "KUMO"),
        ("TabICLv2", "TABICL"),
        ("Seldon-Mini", "SELDON_MINI"),
    ],
)
@pytest.mark.parametrize(
    "task,backend", [("classification", "sklearn"), ("regression", "torch")]
)
def test_release_with_common_options(name, var, task, backend):
    cls = task == "classification"
    path = os.getenv(
        var + "_WEIGHTS"
        if var == "SELDON_MINI"
        else var + ("_CLASSIFIER" if cls else "_REGRESSOR")
    )
    if not path:
        pytest.skip(f"Provide local {name} weights")
    family_opts = (
        {"clip_margin": 0.1, "recipe": {"half_shuffle": True}}
        if var == "SELDON_MINI"
        else {}
    )
    options = dict(
        preprocessing=tk.PreprocessingConfig(
            backend=backend, input_encoding="ordinal", transforms=("robust", "identity")
        ),
        postprocessing=tk.PostprocessingConfig(
            average_logits=False,
            temperature=0.7,
            trim_fraction=0.25,
            quantile_tails="exponential",
        ),
    )
    factory = (
        tk.AutoModelForTabClassification
        if cls
        else tk.AutoModelForTabRegression
    )
    rng = np.random.default_rng(32)
    frame = pd.DataFrame(
        {"n": rng.normal(size=66), "c": pd.Categorical(np.arange(66) % 3)}
    )
    frame.loc[::11, "n"] = np.nan
    x, q = frame[:60], frame[60:]
    y = np.arange(60) % 3 if cls else rng.standard_normal(60)
    members = 4
    est = factory.from_name(
        name, device="cpu", weights=path, num_estimators=members,
        member_batch_size=2, seed=42, **family_opts, **options
    ).fit(x, y)
    head, plan = tk.load_inference_head(
        name,
        task=task,
        shape=x.shape,
        num_classes=3 if cls else 0,
        num_estimators=members,
        member_batch_size=2,
        weights=path,
        seed=42,
        **options,
    )
    assert (head.config.preprocessing, head.config.postprocessing) == tuple(
        options.values()
    )
    assert plan.member_batch_size == 2
    levels = (0.0001, 0.5, 0.9999)
    expected = (
        est.predict_proba(q)
        if cls
        else est.predict_distribution(q, levels=levels).quantiles
    )
    with head.prepare_context(x, y, stream_from_cpu=True) as ctx:
        ctx.offload()
        parts = [
            ctx.predict(part, **({} if cls else {"levels": levels}))
            for part in (q[:2], q[2:])
        ]
    actual = np.concatenate([p.probabilities if cls else p.quantiles for p in parts])
    np.testing.assert_allclose(actual, expected, atol=2e-4, rtol=2e-4)
    assert np.isfinite(actual).all()
    if cls:
        np.testing.assert_allclose(actual.sum(1), 1, atol=2e-6)
        from dataclasses import replace

        head.config = replace(
            head.config, postprocessing=tk.PostprocessingConfig(temperature=2)
        )
        hotter = head.predict(tk.TabTask(x, y, q)).probabilities
        assert not np.allclose(hotter, actual, atol=1e-5)


def test_register_fitted_view(monkeypatch):
    from tabkit.preprocessing import transforms

    class Center(torch.nn.Module):
        def __init__(self, context):
            super().__init__()
            self.register_buffer("center", context.mean(0))

        def forward(self, query):
            return query - self.center

    monkeypatch.setattr(transforms, "_CUSTOM_TRANSFORMS", {})
    tk.register_numerical_transform("center", lambda x, *, config, seed: Center(x))
    cfg = tk.PreprocessingConfig(transforms=["center"])
    x = torch.tensor([[0.0], [4.0]])
    assert fit_numerical(x, "center", cfg)(torch.tensor([[5.0]])).item() == 3
    schedule = tk.PreprocessingConfig(transforms=tk.Choice("identity", "center"))
    views = tk.NumericalViews(schedule, 4).fit(x)
    assert views.for_member(0) is views.for_member(2)
    assert views.for_member(1) is not views.for_member(3)
    query = torch.tensor([[5.0]])
    third, first, fourth = views.transform(query, members=(2, 0, 3))
    assert third is first and fourth.item() == 3.0
    torch.testing.assert_close(first, fit_numerical(x, "identity", schedule)(query))
    assert views.fit(x + 1).transform(query, members=(1,))[0].item() == 2.0
    assert "center" in tk.numerical_transforms()
    with pytest.raises(ValueError, match="registered"):
        tk.register_numerical_transform("power", Center)


def test_fitted_views_share_transforms_within_one_request(monkeypatch):
    from types import SimpleNamespace

    from tabkit.models._table_views import TabViewEnsemble
    from tabkit.preprocessing import transforms

    calls = []

    class Record(torch.nn.Module):
        def forward(self, x):
            calls.append(len(x))
            return x

    def prepare(head, x, y, *, categorical_columns):
        assert categorical_columns == ()
        return SimpleNamespace(
            kind="support", _state=SimpleNamespace(predict_point=lambda q: q.iloc[:, 0].to_numpy())
        )

    monkeypatch.setattr(transforms, "_CUSTOM_TRANSFORMS", {})
    tk.register_numerical_transform("record", lambda x, **kw: Record())
    pre = tk.PreprocessingConfig(input_encoding="ordinal", transforms=("record",))
    head = SimpleNamespace(config=tk.KumoConfig(num_estimators=4, preprocessing=pre))
    train = pd.DataFrame({"c": ["z", "a", "z"]})
    fitted = TabViewEnsemble(prepare, head, train, [1, 2, 3], ("c",), {})
    np.testing.assert_array_equal(fitted.predict_point(pd.DataFrame({"c": ["z", "new"]})), [1, -1])
    np.testing.assert_array_equal(fitted.predict_point(pd.DataFrame({"c": ["a"]})), [0])
    assert calls == [3, 2, 1]


def test_common_ordinal_encoder_uses_training_vocabulary_and_mean():
    from tabkit.preprocessing.sklearn import OrdinalFrameEncoder
    from tabkit.task import TabSchema

    x = pd.DataFrame({"n": [2.0, 4.0, np.nan], "c": ["z", "a", None]})
    schema, frame = TabSchema.fit(x)
    encoder = OrdinalFrameEncoder(frame, schema)
    q = pd.DataFrame({"c": ["new", "z", None], "n": [np.nan, 8.0, 0.0]})
    np.testing.assert_array_equal(encoder.transform(q), [[-1, 3], [1, 8], [-1, 0]])
    assert encoder.transform(q[:0]).shape == (0, 2)
    column = torch.tensor(q.n.to_numpy(), requires_grad=True)
    table = tk.TabTensor.from_pandas(q).with_numeric_columns({"n": column})
    values, _ = encoder.transform_tensor(table).dense(dtype=column.dtype)
    np.testing.assert_array_equal(values.detach(), encoder.transform(q))
    grad, = torch.autograd.grad(values.sum(), column)
    np.testing.assert_array_equal(grad, [0., 1., 1.])


@pytest.mark.parametrize(
    "config",
    [
        tk.KumoConfig(**small_kumo_architecture()),
        tk.TabFMConfig(**small_tabfm_architecture(num_embedding_repeats=1)),
    ],
    ids=lambda c: c.model_type,
)
def test_native_ordinal_context_accepts_positional_tables(config):
    from dataclasses import replace

    config = replace(
        config,
        preprocessing=tk.PreprocessingConfig(
            input_encoding="ordinal", transforms=("identity",)
        ),
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(23)
        head = tk.AutoModelForTabClassification.from_config(config).eval()
    x = np.array([[1.0, "a"], [2.0, "b"], [np.nan, "b"], [5.0, "c"]], dtype=object)
    query = np.array([[np.nan, "new"], [3.0, "a"]], dtype=object)
    y = [1, 0, 0, 1]
    with head.prepare_context(
        pd.DataFrame(x).infer_objects(), y, categorical_columns=[1]
    ) as named:
        expected = named.predict(pd.DataFrame(query).infer_objects()).probabilities
    with head.prepare_context(x, y, categorical_columns=[1]) as positional:
        np.testing.assert_array_equal(positional.predict(query).probabilities, expected)


def test_configured_weights_and_fitted_context_roundtrip(tmp_path):
    import pickle

    factory = tk.AutoModelForTabRegression
    cfg = tk.KumoConfig(
        task="regression",
        **small_kumo_architecture(),
        num_estimators=2,
        preprocessing={
            "backend": "sklearn",
            "transforms": ["robust"],
            "input_encoding": "ordinal",
        },
        postprocessing={"quantile_tails": "exponential"},
    )
    head = factory.from_config(cfg).eval()
    head.save_pretrained(tmp_path)
    restored = factory.from_pretrained(tmp_path)
    assert restored.config == cfg
    frame = pd.DataFrame({"n": np.arange(16), "c": ["b", "a"] * 8})
    table = tk.TabTask(frame[:12], np.arange(12), frame[12:])
    opts = {"levels": (0.0001, 0.9999)}
    expected = head.predict(table, **opts)
    with restored.prepare_context(
        table.x_context, table.y_context, stream_from_cpu=True
    ) as ctx:
        ctx.offload()
        with pickle.loads(pickle.dumps(ctx)) as loaded:
            actual = loaded.predict(table.x_query, **opts)
    np.testing.assert_allclose(
        actual.quantiles, expected.quantiles, rtol=2e-4, atol=2e-4
    )

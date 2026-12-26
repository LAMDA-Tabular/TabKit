"""Public interfaces used by experimenters outside TabArena."""

import numpy as np
import pandas as pd
import pytest
import torch
from tiny_models import small_icl_architecture, small_seldon_architecture

import tabkit as tk


def episode():
    x = pd.DataFrame(
        np.random.default_rng(11).normal(size=(26, 3)), columns=list("abc")
    )
    return x[:22].copy(), np.arange(22) % 2, x[22:].copy()


def test_factory_signatures_and_sparse_overrides(test_estimator_name):
    from inspect import Parameter, signature
    from typing import get_overloads, get_type_hints

    factory = tk.AutoModel.from_name
    estimator, native = get_overloads(factory)
    hints = get_type_hints(factory)
    assert get_type_hints(estimator)["return"] is tk.TabEstimator
    assert get_type_hints(native)["return"] is tk.TabModel
    for key, hint in get_type_hints(estimator).items():
        if key not in ("interface", "return"):
            assert hints[key] == hint

    params = signature(factory).parameters
    assert params["num_estimators"].kind is Parameter.KEYWORD_ONLY
    assert params["cache_device"].kind is Parameter.KEYWORD_ONLY
    assert tk.AutoModelForTabRegression.from_name(test_estimator_name).options == {}
    options = dict(random_state=None, query_batch_size=None, cache_context=False, strategy="prior")
    clf = tk.AutoModelForTabClassification.from_name(test_estimator_name, **options)
    assert clf.options == options


def test_table_options_use_one_spelling_across_recipe_edits(tmp_path):
    config = tk.AutoConfig.for_model(
        "Kumo-Small", interface="estimator", n_estimators=np.int64(2), seed=np.int64(4)
    )
    config.save_pretrained(tmp_path)
    assert tk.AutoConfig.from_pretrained(tmp_path).options == {"num_estimators": 2, "random_state": 4}
    with pytest.raises(ValueError, match="only one of seed and random_state"):
        tk.AutoConfig.for_model("Kumo-Small", interface="estimator", seed=1, random_state=2)

    model = tk.AutoModel.from_name("Kumo-Small", task="classification", n_estimators=3, seed=11)
    params = model.get_params()
    assert (params["num_estimators"], params["random_state"]) == (3, 11)
    assert {"n_estimators", "seed"}.isdisjoint(params)
    model.set_params(num_estimators=2, random_state=7)
    recipe = model.recipe.replace(n_estimators=1, seed=9)
    assert (recipe.options["num_estimators"], recipe.options["random_state"]) == (1, 9)
    assert recipe.build().get_params() == model.set_params(n_estimators=1, seed=9).get_params()
    assert model.set_params(seed=None).recipe.execution["random_state"] is None
    with pytest.raises(ValueError, match="only one of n_estimators and num_estimators"):
        model.set_params(n_estimators=1, num_estimators=2)
    for name, option in (("TabICL", "kv_cache"), ("Inpriora", "cache"), ("Kumo-Small", "model_path")):
        with pytest.raises(ValueError, match=f"Unknown profile options.*{option}"):
            tk.AutoModel.from_name(name, **{option: True}).recipe


@pytest.mark.parametrize("key", ["num_estimators", "n_estimators", "random_state", "seed"])
def test_context_options_cannot_override_ensemble_settings(key):
    model = tk.AutoModel.from_name("LightPFN", num_estimators=1)
    with pytest.raises(ValueError, match="outside context_options"):
        model.set_params(context_options={key: 2})
    with pytest.raises(ValueError, match="outside context_options"):
        tk.resolve_inference_profile("TabDPT", context_options={key: 2})


def test_integer_and_global_fit_seeds(tiny_classifier, tmp_path):
    x, y, q = episode()
    model = tiny_classifier.set_params(context_selector=tk.StratifiedContext(10))
    assert model.fit(x, y).inference_info()["seed"] == 0
    model.set_params(random_state=None)
    state = np.random.get_state()
    try:
        np.random.seed(31)
        reference = np.random.RandomState(31)
        assert model.recipe.execution["random_state"] is None
        for expected in reference.randint(np.iinfo(np.int32).max, size=2):
            model.fit(x, y)
            assert model.get_params()["random_state"] is None
            assert model.inference_info()["seed"] == expected
            scores = model.predict_proba(q)
            np.testing.assert_array_equal(model.predict_proba(q), scores)
        assert np.random.randint(2**31) == reference.randint(2**31)
    finally:
        np.random.set_state(state)

    model.save_fitted(tmp_path / "table.pt")
    restored = tk.AutoModel.load_fitted(tmp_path / "table.pt", trusted=True)
    np.testing.assert_array_equal(restored.predict_proba(q), scores)
    for _ in range(2):
        model.set_params(random_state=expected).fit(x, y)
        np.testing.assert_array_equal(model.predict_proba(q), scores)


@pytest.mark.parametrize("task", ("classification", "regression"))
def test_sklearn_interface(task, tiny_weights):
    from inspect import signature

    from sklearn.utils.estimator_checks import check_estimator
    from sklearn.base import clone, is_classifier, is_regressor
    from sklearn.model_selection import GridSearchCV
    from sklearn.pipeline import make_pipeline
    from sklearn.utils.validation import check_is_fitted
    from sklearn.exceptions import NotFittedError

    x, y, q = episode()
    cls = task == "classification"
    if not cls:
        y = x.a.values
    model = tk.AutoModel.from_name(
        "Kumo-Small", task=task, weights=tiny_weights, device="cpu"
    )
    assert is_classifier(model) == cls and is_regressor(model) != cls
    assert hasattr(model, "predict_proba") == cls
    # The modern API checks do not make assumptions about predictive quality.
    if "legacy" in signature(check_estimator).parameters:
        check_estimator(model, legacy=False)
    with pytest.raises(NotFittedError):
        model.predict(q)
    with pytest.raises(ValueError, match="requires y"):
        model.fit(x, None)
    if cls:
        with pytest.raises(ValueError, match="Unknown label type"):
            model.fit(x, x.a)
    search = GridSearchCV(
        make_pipeline(model), {"kumosmallmodel__num_estimators": [1, 2]}, cv=2
    )
    best = search.fit(x, y).best_estimator_[-1]
    assert np.isfinite(best.score(x, y)) and best.predict(q).shape == (4,)
    assert list(best.feature_names_in_) == list(x) and best.n_features_in_ == 3
    with pytest.raises(ValueError, match="expecting 3 features"):
        best.predict(q.iloc[:, :1])
    other = clone(best)
    with pytest.raises(NotFittedError):
        check_is_fitted(other)
    assert best.set_params(seed=9) is best and best.backend_ is None


@pytest.mark.parametrize("task", ("classification", "regression"))
def test_private_fit_and_portable_bundle(task, tiny_weights, tmp_path, monkeypatch):
    from tabkit.auto import native_family

    x, y, q = episode()
    model = tk.AutoModel.from_name(
        "Kumo-Small",
        task=task,
        weights=tiny_weights,
        device="cpu",
        num_estimators=2,
        seed=19,
        max_context=15,
        member_options={"context_sampling": "balanced_permutation"},
        preprocessing={"transforms": ("identity",)},
    )
    model.fit(x, y)
    predict = "predict_proba" if task == "classification" else "predict"
    expected = getattr(model, predict)(q)
    model.save_fitted(tmp_path / "table.pt")
    model.save_pretrained(tmp_path / "bundle")
    model.clear()
    assert model.backend_ is None
    with pytest.raises(ValueError, match="trusted"):
        tk.AutoModel.load_fitted(tmp_path / "table.pt")
    restored = tk.AutoModel.load_fitted(tmp_path / "table.pt", trusted=True)
    np.testing.assert_allclose(getattr(restored, predict)(q), expected)

    def unexpected_load(*args, **kwargs):
        pytest.fail("A portable bundle must work without upstream files")

    family = native_family("Kumo-Small")
    monkeypatch.setattr(
        getattr(family, task), "from_native_checkpoint", unexpected_load
    )
    bundle = (tmp_path / "bundle").rename(tmp_path / "moved")
    assert str(tiny_weights) not in (bundle / "config.json").read_text()
    fresh = tk.AutoModel.from_pretrained(bundle)
    assert fresh.backend_ is None and fresh.task == task
    assert fresh.recipe.processing["context_sampling"] == "balanced_permutation"
    np.testing.assert_allclose(getattr(fresh.fit(x, y), predict)(q), expected)
    factory = tk.AutoModelForTabClassification if task == "classification" else tk.AutoModelForTabRegression
    head = factory.from_pretrained(bundle, interface="native")
    replay = tk.Trainer(head).predict([tk.TabTask(x, y, q)])
    np.testing.assert_allclose(replay.predictions[0], expected)


def test_family_recipe_edits_and_path_changes(tmp_path):
    pfn = tk.AutoModel.from_name("TabPFN-3.5-Fast").recipe
    edited = pfn.with_transforms("identity", "power")
    assert edited.processing["input_recipe"] == "official"
    assert edited.processing["features"]["views"] == pfn.processing["features"]["views"]
    with pytest.raises(ValueError, match="expects transforms"):
        pfn.with_transforms("unknown")
    with pytest.raises(ValueError, match="allow_path_change"):
        pfn.replace(preprocessing={"transforms": ["identity"]})
    seldon = tk.AutoModel.from_name("Seldon-Mini").recipe
    adjusted = seldon.replace(recipe={"max_features": 100})
    assert adjusted.processing["family_recipe"]["half_shuffle"]
    assert adjusted.processing["features"]["max_features"] == 100
    lattice = tk.AutoModel.from_name("Lattice", task="classification").recipe
    changed = lattice.replace(lattice_views={"max_features": 250})
    assert changed.processing["features"]["max_features"] == 250
    assert changed.execution["context_options"]["recipe"] == "official"
    assert lattice.processing["features"]["max_features"] == 500
    assert (
        changed.replace(postprocessing={"temperature": 1.2}).processing["output"][
            "temperature"
        ]
        == 1.2
    )
    tabfm = tk.AutoModel.from_name("TabFM", task="classification").recipe
    custom = tabfm.replace(preprocessing={"transforms": ["identity"]})
    assert custom.execution["forward_numerics"] == "google"
    assert custom.execution["context_options"]["recipe"] == "official"
    with pytest.raises(ValueError, match="allow_path_change"):
        tabfm.replace(forward_numerics="sdm")
    assert (
        tabfm.replace(forward_numerics="sdm", allow_path_change=True).execution["forward_numerics"]
        == "sdm"
    )
    changed.save_pretrained(tmp_path)
    assert tk.InferenceRecipe.from_pretrained(tmp_path) == changed
    with pytest.raises(ValueError, match="lattice_views"):
        changed.replace(
            preprocessing={"transforms": ("identity",)}, allow_path_change=True
        )


def test_sparse_output_preserves_native_pooling_overrides():
    for name, options in (
        ("TabICLv2", {"context_options": {"average_logits": False, "softmax_temperature": 0.8}}),
        ("Inpriora", {"context_options": {"average_logits": False, "temperature": 0.8}}),
        ("Seldon-Mini", {"recipe": {"average_logits": False, "softmax_temperature": 0.8}}),
    ):
        base = tk.AutoModel.from_name(name, **options).recipe
        output = base.processing["output"]
        assert output["temperature"] == 0.8 and not output["average_logits"]
        for patch in ({"temperature": 1.2}, {"average_logits": True}):
            assert base.replace(postprocessing=patch).processing["output"] == output | patch


def test_explicit_view_source_keeps_other_stages_and_forward():
    family = tk.ProcessingRecipe(
        feature_steps="drop_constant", output={"temperature": 0.7},
        members={"feature_shuffle": "random"},
    ).with_transforms("none", source="family")
    shared = family.with_transforms("identity", source="shared")
    assert shared.members == {"feature_shuffle": "random"}
    assert shared.with_transforms("none", source="family") == family
    with pytest.raises(ValueError, match="source"):
        shared.with_transforms("power", source="typo")
    for name in ("Lattice", "TabPFN-3.5", "TabFM"):
        original = tk.AutoModel.from_name(name, processing=family).recipe
        edited = original.with_transforms("identity", source="shared")
        assert edited.processing["input_recipe"] == ("official" if name == "TabFM" else "common")
        assert edited.processing["feature_steps"] == ("drop_constant",)
        assert edited.processing["output"]["temperature"] == 0.7
        assert edited.build().processing_recipe == shared
    fixed = tk.AutoModel.from_name("LightPFN").recipe
    with pytest.raises(ValueError, match="source='shared'"):
        fixed.with_transforms("power")
    assert fixed.with_transforms("power", source="shared").processing["view_source"] == "shared"


def test_typed_table_and_structured_forward(tiny_weights, monkeypatch):
    x, y, q = episode()
    x["c"] = pd.Categorical(["a", "b"] * 11)
    q["c"] = pd.Categorical(["b", "a", "new", "a"])
    table = tk.TabTensor.from_pandas(pd.concat([x, q]), support_rows=len(x))
    dense, mask = table.dense()
    assert table.types["c"] == "categorical" and dense[-2, -1] == -1
    assert mask.tolist() == [False, False, True]
    late = tk.TabTensor.from_pandas(pd.concat([x, q]))
    torch.testing.assert_close(late.dense(support_rows=len(x))[0], dense)
    with pytest.raises(ValueError, match="support_rows"):
        table.dense(support_rows=len(x) - 1)
    head = tk.AutoModelForTabClassification.from_native_checkpoint(
        "Kumo-Small", weights=tiny_weights
    )
    labels = torch.as_tensor(y)
    expected = head.forward_tables(dense[None], labels[None], mask[None])
    result = head.forward_tables(
        table, labels, output_row_embeddings=True, hidden_layers=("network.head.0",)
    )
    assert result.logits is result.scores and result.quantiles is None
    torch.testing.assert_close(expected, result.scores)
    assert result.row_embeddings.shape == (1, len(q), 64)
    assert result.hidden_states["network.head.0"][0].shape == (1, len(q), 128)
    torch.testing.assert_close(head.network.head(result.row_embeddings), expected)
    assert not head.network.head._forward_hooks
    with pytest.raises(AttributeError):
        head.forward_tables(
            table, labels, output_row_embeddings=True, hidden_layers=("missing",)
        )
    assert not head.network.head._forward_hooks
    model = tk.AutoModel.from_name(
        "Kumo-Small", device="cpu", weights=tiny_weights, num_estimators=1
    )
    probs = model.fit(x, y).predict_proba(q)

    def forbid_frame(self):
        pytest.fail("Tensor-native table execution materialized a full DataFrame")

    monkeypatch.setattr(tk.TabTensor, "to_pandas", forbid_frame)
    wrapped = model.fit(tk.TabTensor.from_pandas(x), y)
    np.testing.assert_allclose(
        probs, wrapped.predict_proba(tk.TabTensor.from_pandas(q[list("cba")]))
    )


def test_tensor_episode_and_fitted_vocabulary(monkeypatch, tiny_weights):
    x, y, q = episode()
    x["c"] = pd.Categorical(["a", "b"] * 11)
    q["c"] = ["b", None, "new", "a"]
    x.iloc[0, 0] = np.nan
    q.iloc[1, 0] = np.inf
    train = tk.TabTensor.from_pandas(x)
    query = tk.TabTensor.from_pandas(q[list("cba")])

    def encode(train, query):
        task = tk.TabTask(train, y, query)
        return tk.TabBatch.from_tasks([task]).episodes[0]

    expected = encode(x, q)
    model = tk.AutoModel.from_name(
        "Kumo-Small",
        device="cpu",
        weights=tiny_weights,
        num_estimators=2,
        query_batch_size=2,
    )
    q.iloc[1, 0] = np.nan
    baseline = model.fit(x, y).predict_proba(q)
    monkeypatch.setattr(
        tk.TabTensor,
        "to_pandas",
        lambda self: pytest.fail("Unexpected pandas conversion"),
    )
    monkeypatch.setattr(
        tk.TabTensor, "series", lambda *_: pytest.fail("Unexpected category column decode")
    )
    actual = encode(train, query)
    torch.testing.assert_close(actual.x, expected.x, rtol=0, atol=0)
    assert actual.x[-4:, -1].tolist() == [1, -1, -1, 0]
    assert train[:4].shape == (4, 3)
    assert train[1:4].to("cpu").index.equals(x.index[1:4])
    assert train.select_columns(("a",)).shape == (len(x), 1)
    predicted = model.fit(train, y).predict_proba(tk.TabTensor.from_pandas(q))
    np.testing.assert_array_equal(baseline, predicted)
    raw = torch.tensor(np.c_[x.a, x.b, np.arange(len(x)) % 2])
    model.fit(raw, y, categorical_columns=(2,))
    assert model.backend_.fitted.categorical == (2,)
    assert model.predict_proba(raw[:3]).shape == (3, 2)


def test_tensor_ordinal_avoids_frame_materialization(monkeypatch, tiny_weights):
    x, y, q = episode()
    x["c"] = pd.Categorical(["b", "a", None, "a"] * 5 + ["b", "a"])
    q["c"] = ["a", "new", None, "b"]
    x.iloc[0, 0] = q.iloc[1, 0] = np.nan
    calls = []
    original = tk.TabTensor.to_pandas

    def materialize(table):
        calls.append(len(table))
        return original(table)

    model = tk.AutoModel.from_name(
        "Kumo-Small",
        weights=tiny_weights,
        device="cpu",
        preprocessing={"input_encoding": "ordinal"},
        query_batch_size=2,
    )
    expected = model.fit(x, y).predict_proba(q)
    monkeypatch.setattr(tk.TabTensor, "to_pandas", materialize)
    result = model.fit(tk.TabTensor.from_pandas(x), y).predict_proba(
        tk.TabTensor.from_pandas(q)
    )
    name = q.columns[0]
    column = torch.tensor(q[name].to_numpy(), requires_grad=True)
    table = tk.TabTensor.from_pandas(q).with_numeric_columns({name: column})
    scores = model.predict_tensor(table).scores
    np.testing.assert_allclose(scores.detach(), expected, atol=1e-6)
    grad, = torch.autograd.grad(scores[:, 0].sum(), column)
    assert grad.isfinite().all() and grad[1] == 0
    assert calls == []
    np.testing.assert_array_equal(result, expected)


def test_editing_one_step_preserves_the_remaining_recipe():
    stages = tk.ProcessingRecipe(target=("asinh", "asinh"), output={"temperature": 0.9})
    updated = stages.replace_step("target", 1, "log1p")
    assert updated.steps("target") == ("asinh", "log1p")
    assert stages.steps("target") == ("asinh", "asinh")
    assert updated.output == stages.output
    with pytest.raises(ValueError, match="Unknown"):
        updated.replace_step("target", 0, "unknown_target")


def test_kumo_column_policy_controls_the_fitted_members(tiny_weights):
    x, y, q = episode()
    base = tk.AutoModel.from_name(
        "Kumo-Small", device="cpu", weights=tiny_weights
    ).recipe
    assert base.processing["features"]["max_features"] == 500
    changed = base.replace(max_features=2, feature_shuffle="random", num_estimators=2)
    model = changed.build().fit(x, y)
    assert all(len(m.order) == 2 for m in model.backend_.context._state.recipe.members)
    assert model.predict(q).shape == (len(q),)
    with pytest.raises(ValueError, match="max_features"):
        base.replace(max_features=0)


def test_table_types_and_gradients():
    frame = pd.DataFrame(
        {
            "when": pd.date_range("2025-05-01", periods=3, tz="UTC"),
            "count": pd.array([1, None, 3], dtype="Int64"),
            "name": ["a", "b", "a"],
            "id": [5, 6, 7],
        }
    )
    table = tk.TabTensor.from_pandas(frame, types={"name": "text", "id": "id"})
    pd.testing.assert_frame_equal(table.to("cpu").to_pandas(), frame)
    with pytest.raises(ValueError, match="Encode datetime"):
        table.dense()
    raw = torch.randn(2, 3, requires_grad=True)
    encoded = tk.TabTensor.from_tensor(raw).to("cpu")
    assert encoded.dense()[0] is raw
    encoded.dense()[0].sum().backward()
    torch.testing.assert_close(raw.grad, torch.ones_like(raw))


@pytest.mark.parametrize(
    "name, config",
    [
        ("TabICLv2", tk.TabICLV2Config(architecture=small_icl_architecture(zero_init=False))),
        ("Seldon-Mini", tk.SeldonConfig(architecture=small_seldon_architecture())),
        ("TabDPT", tk.TabDPTConfig()),
    ],
)
def test_eval_input_gradients_preserve_forward_and_grad_mode(name, config):
    assert tk.model_info(name)["native"]["input_gradients"]
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(13)
        head = tk.AutoModelForTabClassification.from_config(config).eval().requires_grad_(False)
        x = torch.randn(1, 13, 5, requires_grad=True)
        y = torch.arange(10)[None] % 3
        with torch.no_grad():
            expected = head.forward_tables(x, y)
        out = head.forward_tables(x, y, return_dict=True)
        torch.testing.assert_close(out.scores, expected)
        grad, = torch.autograd.grad(out.scores[0, 0, 0], x)
        assert torch.isfinite(grad).all() and grad[0, 10].abs().sum() > 0
        assert not head.training and not expected.requires_grad
        assert not head.forward_tables(x.detach(), y).requires_grad


def test_literal_nulls_round_trip_for_semantic_encoders():
    values = pd.Series(["a", None, pd.NA, pd.NaT, np.nan, "b"], dtype=object)
    table = tk.TabTensor.from_pandas(values.to_frame("text"), support_rows=5)
    # Unknowns and missing values have the same ID. A tokenizer can still tell
    # the original missing markers apart when it converts the column to text.
    np.testing.assert_array_equal(table.dense()[0][:, 0], [0, -1, -1, -1, -1, -1])
    rows = [3, 0, 2, 1, 4]
    text = table[rows].to_pandas()["text"]
    assert text.astype(str).tolist() == values.iloc[rows].astype(str).tolist()
    assert pd.isna(table[5:].series("text").iloc[0])


def test_mixed_profile_columns_keep_declared_categories_distinct_from_booleans(monkeypatch):
    from tabkit.inference.runtime import prepare_profile_inputs
    from tabkit.inference.table import TabInference
    from tabkit.task import TabSchema

    frame = pd.DataFrame({
        "value": pd.array([1, None, 3, 4], dtype="Int64"),
        "level": pd.Categorical([7, 3, 7, None], categories=[3, 7, 2], ordered=True),
        "name": ["b", "a", "b", None],
        "flag": [True, False, False, True],
        "missing": [np.nan] * 4,
    })
    table = tk.TabTensor.from_pandas(frame)
    assert table.category_columns == ("level", "name")
    assert table.with_categorical_columns(["flag"]).category_columns == ("level", "name", "flag")
    assert table.all_missing_columns().tolist() == [False, False, False, False, True]
    mapped = table.map_categories(("level",), str)
    pd.testing.assert_series_equal(
        mapped.series("level"), frame.level.cat.rename_categories(str), check_names=False
    )
    monkeypatch.setattr(tk.TabTensor, "to_pandas", lambda _: pytest.fail("unexpected frame"))
    schema, _ = TabSchema.fit(table, preserve_tensor=True)
    for name in ("TabPFNv2", "Lattice-tiny", "TabSil-1.5"):
        backend = TabInference("classification", model_name=name, profile="default")
        y = np.arange(len(frame)) % 2
        results = [
            prepare_profile_inputs(
                name, "classification", backend.prepare_table_features(x, schema),
                y, backend.params, 0,
            )
            for x in (frame, table)
        ]
        reference, typed = results
        assert isinstance(typed.frame, tk.TabTensor)
        assert typed.categorical == reference.categorical == ("level", "name")
        if backend.params["column_types"] == "category_codes":
            for column in typed.categorical:
                np.testing.assert_array_equal(typed.frame.series(column), reference.frame[column])


def test_tensor_dictionary_and_integer_offsets_preserve_precision(monkeypatch):
    from tabkit.preprocessing.columns import ordinal_array, ordinal_matrix
    from tabkit.tab_tensor import _Column

    origin = 2**60
    data = torch.tensor([[origin + i, i % 3] for i in range(5)])
    table = tk.TabTensor.from_tensor(data, columns=["id", "level"], categorical_columns=["level"])
    monkeypatch.setattr(_Column, "series", lambda *_: pytest.fail("decoded the full column"))
    assert table.category_levels("level").tolist() == [0, 1, 2]
    assert table.category_counts("level")[1].tolist() == [2, 2, 1]
    half = tk.TabTensor.from_pandas(pd.DataFrame({"level": np.array([1, np.nan, 0], dtype=np.float16)}))
    assert half.with_categorical_columns(["level"]).category_levels("level").tolist() == [0, 1]
    out = ordinal_matrix(table, {"level": pd.Index([1, 0])}, dtype=torch.float32, offsets={"id": origin})
    torch.testing.assert_close(out[:, 0], torch.arange(5.))
    torch.testing.assert_close(out[:, 1], torch.tensor([1., 0., torch.nan, 1., 0.]), equal_nan=True)
    array = ordinal_array(table, {"level": pd.Index([1, 0])}, offsets={"id": origin}, missing=-1, order="F")
    assert array.flags.f_contiguous
    np.testing.assert_array_equal(array, out.nan_to_num(nan=-1).numpy())
    dense = torch.ones(4, 2)
    ordinal_array(tk.TabTensor.from_tensor(dense), {}).fill(0)
    assert dense.all()


def test_numeric_table_uses_host_array_once(monkeypatch):
    from tabkit.inference.table import TabInference
    from tabkit.task import TabSchema

    frame, _, _ = episode()
    frame.iloc[0, 1] = np.nan
    table = tk.TabTensor.from_pandas(frame)
    schema, _ = TabSchema.fit(table, preserve_tensor=True)
    monkeypatch.setattr(
        tk.TabTensor, "to_pandas", lambda _: pytest.fail("unexpected frame")
    )
    for name in (
        "TabICLv2", "Lattice-tiny", "TabPFN-3.5-Fast", "Inpriora", "TabPFNv2",
        "RealTabPFN-2.5", "TabPFN-2.6", "TabPFN-3", "TabSwift", "OrionMSP",
        "TabSil-1.5", "TabFM", "TabAbax", "Nori", "Nori-30M", "EXAONE-Tabular-1.5",
    ):
        task = "regression" if name.startswith("Nori") else "classification"
        backend = TabInference(task, model_name=name, profile="default")
        assert backend.prepare_table_features(table, schema) is table
    backend = TabInference(
        "classification", model_name="LimiX-2-1016", profile="default", preprocessing={"backend": "torch"},
    )
    assert backend.prepare_table_features(table, schema) is table
    schema, values = TabSchema.fit_array(table)
    np.testing.assert_array_equal(values, frame.to_numpy())
    np.testing.assert_array_equal(
        schema.align_array(table.select_columns("cba")), values
    )
    x = torch.randn(13, 2)
    assert tk.TabTensor.from_tensor(x).numeric_array().ctypes.data == x.data_ptr()


def test_edit_member_generation_independently():
    processing = (
        tk.ProcessingRecipe()
        .with_members(feature_shuffle="random", outlier_threshold=2.5)
        .with_output(temperature=1.1)
    )
    for name in ("Kumo-Small", "Seldon-Mini", "TabICLv2", "Inpriora", "Lattice-tiny"):
        model = tk.AutoModel.from_name(name, task="classification")
        before = model.recipe
        changed = model.with_processing(processing)
        after = changed.recipe
        assert changed.processing_recipe == processing
        assert after.processing["features"]["feature_shuffle"] == "random"
        assert after.processing["features"]["outlier_threshold"] == 2.5
        assert after.processing["output"]["temperature"] == 1.1
        assert (
            after.processing["features"]["transforms"]
            == before.processing["features"]["transforms"]
        )
        assert after.execution.get("forward_numerics") == before.execution.get(
            "forward_numerics"
        )
        assert after.execution["num_estimators"] == before.execution["num_estimators"]
        cycle = tuple(reversed(before.processing["features"]["transforms"]))
        a = before.with_members(feature_shuffle="random").with_transforms(*cycle)
        b = before.with_transforms(*cycle).with_members(feature_shuffle="random")
        assert a.processing == b.processing
        assert tuple(a.processing["features"]["transforms"]) == cycle
        assert a.processing["features"]["feature_shuffle"] == "random"
    assert after.execution["context_options"]["recipe"] == "official"
    for invalid in (0, -1, True, "2", np.nan, np.inf):
        with pytest.raises(ValueError, match="outlier_threshold"):
            processing.with_members(outlier_threshold=invalid)
    tabpfns = ("TabPFNv2", "RealTabPFN-2.5", "TabPFN-2.6", "TabPFN-3", "TabPFN-3.5-Fast")
    for name in tabpfns:
        pfn = tk.AutoModel.from_name(name).recipe
        edited = pfn.with_members(feature_shuffle="none", class_shuffle="shift")
        assert edited.processing["input_recipe"] == "official"
        assert edited.processing["features"]["feature_shuffle"] is None
        assert (
            edited.processing["features"]["transforms"] == pfn.processing["features"]["transforms"]
        )
        assert edited.processing["member_target"] == "rotate"
        assert edited.processing["output"] == pfn.processing["output"]
    for name in ("Inpriora", *tabpfns):
        reg = tk.AutoModel.from_name(name, task="regression").recipe
        reg = reg.with_members(target_transforms=("none", "safepower"))
        assert list(reg.processing["member_target"]) == ["none", "safepower"]
    with pytest.raises(ValueError, match="only applies to regression"):
        pfn.with_members(target_transforms=("none",))
    with pytest.raises(ValueError, match="no editable"):
        tk.AutoModel.from_name("Kumo-Small").recipe.with_members(class_shuffle="none")
    with pytest.raises(ValueError, match="only applies"):
        tk.AutoModel.from_name(
            "TabICLv2",
            task="regression",
            processing=processing.with_members(class_shuffle="none"),
        )


@pytest.mark.parametrize("name", ["TabSwift", "OrionMSP"])
def test_class_shuffle_preserves_numeric_views(name):
    base = tk.AutoModel.from_name(name).recipe
    edited = base.with_members(transforms=("none",)).with_members(class_shuffle="none")
    assert not edited.processing["member_target"]["class_shift"]
    assert tuple(edited.processing["features"]["transforms"]) == ("none",)
    with pytest.raises(ValueError):
        edited.with_members(class_shuffle="random")


def test_frozen_profile_survives_default_change_and_detects_corruption(
    tiny_weights, tmp_path, monkeypatch
):
    from tabkit.inference import profiles

    x, y, q = episode()
    name = "Kumo-Tabular-Small"
    tmp_path = tmp_path / "portable"
    m = tk.AutoModel.from_name(name, device="cpu", weights=tiny_weights, seed=7)
    m = m.with_processing(m.processing_recipe.with_members(feature_shuffle="random"))
    m.fit(x, y)
    p = m.predict_proba(q)
    m.save_pretrained(tmp_path)
    report = tk.InferenceRecipe.inspect_bundle(tmp_path)
    assert str(tiny_weights) not in str(report)
    assert report["processing"]["features"]["feature_shuffle"] == "random"
    assert report["execution"]["fitted"]["seed"] == 7
    monkeypatch.setitem(profiles._RECIPES[name], "cache_device", "cpu_members")
    monkeypatch.setitem(profiles._RECIPES[name], "num_estimators", 1)
    model = tk.AutoModel.from_pretrained(tmp_path)
    assert model.recipe.execution["cache_device"] == "device"
    np.testing.assert_allclose(model.fit(x, y).predict_proba(q), p)
    with (tmp_path / "head/model.safetensors").open("ab") as weights:
        weights.write(b"corrupted")
    with pytest.raises(ValueError, match="mismatched bundle"):
        tk.AutoModel.from_pretrained(tmp_path)


def test_query_representations_and_cleanup(tiny_weights):
    head = tk.AutoModelForTabClassification.from_native_checkpoint(
        "Kumo-Small", weights=tiny_weights
    )
    x = torch.randn(2, 13, 5, requires_grad=True)
    y = torch.arange(10).repeat(2, 1) % 2
    ref = head.forward_tables(x, y)
    out = head.forward_tables(
        x,
        y,
        output_row_embeddings=True,
        output_hidden_states=True,
        output_feature_embeddings=True,
    )
    torch.testing.assert_close(out.scores, ref)
    assert out.feature_axis == "columns"
    assert out.feature_embeddings.shape[:3] == (2, 3, 5)
    assert len(out.row_hidden_states) == head.config.num_icl_layers
    assert all(
        layer.shape == out.row_embeddings.shape for layer in out.row_hidden_states
    )
    (out.feature_embeddings.mean() + out.row_hidden_states[-1].mean()).backward()
    assert x.grad.isfinite().all()
    assert not any(module._forward_hooks for module in head.modules())


def test_split_gqa_records_only_query_rows():
    head = tk.AutoModelForTabClassification.from_config(
        tk.KumoConfig(
            size="medium",
            cell_channels=32,
            icl_channels=64,
            num_embedding_layers=1,
            num_icl_layers=2,
        )
    ).eval()
    x = torch.randn(2, 13, 5)
    y = torch.arange(5).repeat(2, 1) % 2
    with torch.no_grad():
        out = head.forward_tables(
            x, y, output_hidden_states=True, output_row_embeddings=True
        )
        assert len(out.row_hidden_states) == 2
        assert all(h.shape == (2, 8, 64) for h in out.row_hidden_states)
        torch.testing.assert_close(
            head.network.icl_block.norm(out.row_hidden_states[-1]), out.row_embeddings
        )
        torch.testing.assert_close(out.scores, head.forward_tables(x, y))


def test_hub_round_trip_is_weights_only(monkeypatch, tmp_path, tiny_weights):
    import shutil
    import sys
    from types import SimpleNamespace

    seen = {}

    class Hub:
        def __init__(self, token):
            assert token == "temporary"

        def create_repo(self, repo_id, private, exist_ok):
            assert private and exist_ok

        def list_repo_files(self, **kwargs):
            return []

        def upload_folder(self, *, repo_id, folder_path, allow_patterns, **kwargs):
            destination = tmp_path / repo_id
            for name in allow_patterns:
                (destination / name).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(folder_path / name, destination / name)
            seen[repo_id] = set(allow_patterns)
            return "commit"

    def download(repo_id, *, revision, local_files_only, allow_patterns, **kwargs):
        assert revision == "abc" and local_files_only
        assert seen[repo_id] <= set(allow_patterns)
        return str(tmp_path / repo_id)

    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        SimpleNamespace(HfApi=Hub, snapshot_download=download),
    )
    x, y, q = episode()
    m = tk.AutoModel.from_name("Kumo-Small", weights=tiny_weights, device="cpu").fit(
        x, y
    )
    opts = dict(revision="abc", local_files_only=True)
    assert m.push_to_hub("team/test", token="temporary") == "commit"
    assert seen["team/test"] == {
        "config.json",
        "head/config.json",
        "head/model.safetensors",
        "inference.json",
    }
    assert "temporary" not in (tmp_path / "team/test/config.json").read_text()
    fresh = tk.AutoModel.from_pretrained("team/test", **opts)
    assert fresh.backend_ is None
    np.testing.assert_allclose(fresh.fit(x, y).predict_proba(q), m.predict_proba(q))
    assert (
        tk.InferenceRecipe.inspect_bundle("team/test", **opts)["task"]
        == "classification"
    )
    head = m.backend_.head
    head.push_to_hub("team/head", token="temporary")
    assert seen["team/head"] == {"config.json", "model.safetensors"}
    loaded = tk.AutoModelForTabClassification.from_pretrained("team/head", **opts)
    torch.testing.assert_close(loaded.state_dict(), head.state_dict())

    processor = tk.TabProcessor(clip=1.5)
    decoder = tk.TabOutputDecoder(temperature=1.5)
    trainer = tk.Trainer(head, processing_class=processor, output_decoder=decoder)
    trainer.push_to_hub("team/head", token="temporary")
    assert tk.AutoProcessor.from_pretrained("team/head", **opts) == processor
    loaded = tk.AutoModelForTabClassification.from_pretrained("team/head", **opts)
    table = tk.TabTask(x, y, q)
    torch.testing.assert_close(
        loaded.forward_episode(table).scores, trainer.predict([table]).predictions[0]
    )

    (tmp_path / "team/head/inference.json").write_text("{}")
    with pytest.raises(ValueError, match="separate Hub repositories"):
        tk.AutoModel.from_pretrained("team/head", **opts)
    (tmp_path / "team/test/head/config.json").unlink()
    with pytest.raises(ValueError, match="Incomplete Hub model.*head/config.json"):
        tk.AutoModel.from_pretrained("team/test", **opts)

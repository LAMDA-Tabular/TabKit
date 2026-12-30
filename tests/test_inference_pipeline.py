"""Public processing, observation and compiled query contracts, without downloads."""

import pickle

import numpy as np
import pandas as pd
import pytest
import torch

import tabkit as tk


@pytest.fixture
def table(tiny_weights):
    def make(task, **options):
        return tk.AutoModel.from_name(
            "Kumo-Small",
            task=task,
            device="cpu",
            weights=tiny_weights,
            n_jobs=1,
            num_estimators=4,
            member_batch_size=2,
            **options,
        )

    frame = pd.DataFrame(
        {"n": np.arange(24.0), "s": np.sin(np.arange(24))}, index=np.arange(24) + 10
    )
    return make, frame.iloc[:18], frame.iloc[18:]


def test_nested_cpu_budget_recovers_after_failed_prediction():
    from tabkit.inference.threads import bounded_jobs, prediction_threads

    original = torch.get_num_threads()
    with pytest.raises(RuntimeError, match="failed query"):
        with prediction_threads(1), prediction_threads(-1):
            assert torch.get_num_threads() == bounded_jobs(8) == bounded_jobs(-1) == 1
            raise RuntimeError("failed query")
    assert torch.get_num_threads() == original
    assert bounded_jobs(-1) == -1


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_replay_fitted_inputs_in_member_windows(table, task):
    make, x, q = table
    y = np.array(["b", "a", "c"] * 6) if task == "classification" else x.n.to_numpy()
    model = make(
        task, feature_transform=("standardize",), query_batch_size=2,
        cache_device="cpu_members", target_transform="standard" if task == "regression" else None,
    ).fit(x, y)
    predict = model.predict_proba if task == "classification" else model.predict
    expected = predict(q)
    frame = model.prepare_query(q[["s", "n"]])
    assert frame.stage == "table"
    np.testing.assert_allclose(predict(frame), expected)
    prepared = model.prepare_query(q, stage="members")
    assert isinstance(prepared, tk.PreparedQuery) and len(prepared.values) == 4
    for values, order, mask in zip(
        prepared.values, prepared.column_orders, prepared.categorical_masks, strict=True
    ):
        assert values.shape == (len(q), len(order)) and mask.shape == order.shape
    output = "proba" if task == "classification" else "prediction"
    np.testing.assert_allclose(model.predict_prepared(prepared, output=output), expected)
    np.testing.assert_allclose(predict(prepared[2:]), expected[2:])
    view = model.with_output_transform(None)
    with pytest.raises(ValueError, match="shape"):
        prepared.with_values([t[:, :1] for t in prepared.values])
    model.fit(x, y)
    with pytest.raises(ValueError, match="different fit"):
        predict(prepared)
    np.testing.assert_allclose(view.predict_prepared(prepared, output=output), expected)


def test_prepare_table_on_uncached_integer_queries(table):
    make, x, q = table
    model = make("classification", cache_context=False).fit(
        torch.tensor(x.values).long(), np.arange(len(x)) % 3
    )
    query = torch.tensor(q.values).long()
    assert model.inference_info()["query_stages"] == ("table",)
    np.testing.assert_allclose(model.predict_proba(model.prepare_query(query)), model.predict_proba(query))
    with pytest.raises(ValueError, match="cached fit"):
        model.prepare_query(query, stage="members")


def test_prepared_member_edits_and_gradients(table):
    make, x, q = table
    model = make("classification", feature_transform=("standardize",)).fit(x, np.arange(len(x)) % 3)
    values = torch.tensor(q.values, dtype=torch.float32, requires_grad=True)
    expected = model.predict_tensor(values, return_logits=True)
    for stage in ("table", "members"):
        prepared = model.prepare_query(values, stage=stage)
        snapshots = []
        with tk.inference_callback(snapshots.append, stages="query"):
            out = model.predict_tensor(prepared, return_logits=True)
        observed = snapshots[0].value
        assert not observed.requires_grad
        if stage == "members":
            torch.testing.assert_close(model.predict_tensor(observed).scores, out.scores)
            observed.values[0].zero_()
            assert not torch.equal(observed.values[0], prepared.values[0])
        torch.testing.assert_close(out.logits, expected.logits)
        grad, = torch.autograd.grad(out.logits[:, 0].sum(), values)
        assert grad.isfinite().all() and grad.abs().max() > 0
    changed = prepared.with_values([torch.zeros_like(x) for x in prepared.values])
    assert not torch.equal(model.predict_prepared(changed, output="tensor").scores, expected.scores)


def test_tensor_query_reuses_fitted_steps_and_aligns_classes(table):
    make, train, query = table
    labels = np.array(["red", "blue", "green"] * 6)
    selector = tk.IndexContext(np.flatnonzero(labels != "green").tolist())
    model = make(
        "classification", context_selector=selector, query_batch_size=2,
        feature_transform=("impute_mean", "standardize"),
        postprocessing={"temperature": 0.8, "average_logits": False},
    )
    query = query.copy()
    query.iloc[0, 0] = np.nan
    values = torch.from_numpy(query[["s", "n"]].to_numpy(copy=True)).requires_grad_()
    with model.prepare_context(train, labels) as ctx:
        expected = ctx.predict(query).probabilities
        members = ctx.predict_members(query)
        np.testing.assert_array_equal(members.classes, ["blue", "green", "red"])
        np.testing.assert_allclose(members.prediction, expected, atol=1e-6)
        assert not members.values[..., 1].any()
        assert ctx.get_embeddings(query, layer=-1).shape == (len(query), 64)
        for _ in range(2):
            table_query = tk.TabTensor.from_tensor(values, columns=("s", "n"))
            output = ctx.predict_tensor(
                table_query, return_logits=True, return_members=True, return_embeddings=True
            )
            assert output.member_kind == "probabilities"
            assert torch.isneginf(output.logits[:, 1]).all()
            torch.testing.assert_close(output.member_logits.mean(0), output.logits)
            torch.testing.assert_close(
                (output.member_logits / 0.8).softmax(-1), output.member_scores
            )
            np.testing.assert_allclose(output.member_scores.detach(), members.values, atol=1e-6)
            assert output.row_embeddings.shape == (len(query), 64)
            objective = output.logits[:, 0].sum() + output.row_embeddings.square().mean()
            grad, = torch.autograd.grad(objective, values, retain_graph=True)
            assert grad.isfinite().all() and grad[1:].abs().max() > 0
            np.testing.assert_array_equal(output.classes, ["blue", "green", "red"])
            np.testing.assert_allclose(output.scores.detach(), expected, atol=1e-6)
            grad, = torch.autograd.grad(output.scores[:, 0].sum(), values)
            assert grad.isfinite().all() and grad[0, 1] == 0
            assert grad[1:].abs().max() > 0
    with pytest.raises(RuntimeError, match="closed"):
        ctx.predict_tensor(values)
    model.fit(train, labels)
    raw = model.predict_raw_logits(query)
    assert np.isneginf(raw[..., 1]).all()
    np.testing.assert_allclose(model.logits_to_probabilities(raw), expected, atol=1e-6)


def test_tensor_pipeline_reuses_custom_target_and_output_without_detaching(table, monkeypatch):
    from tabkit import postprocessing
    from tabkit.preprocessing import targets

    monkeypatch.setattr(targets, "_CUSTOM_TARGETS", {})
    monkeypatch.setattr(postprocessing, "_OUTPUT_TRANSFORMS", {})

    class Center:
        def fit(self, column):
            self.offset = float(column.mean())

        def transform(self, column):
            return column - self.offset

        def inverse_transform(self, column):
            return column + self.offset

        inverse_tensor = inverse_transform

    tk.register_target_transform("center", Center)
    tk.register_output_transform("scale", lambda x, *, kind: x * 2, tensor_input=True)
    tk.register_output_transform("detach", lambda x, *, kind: x.detach(), tensor_input=True)
    make, train, _ = table
    model = make("regression", target_transform=("center", "asinh"), query_batch_size=2)
    model.fit(train, train.n)
    view = model.with_output_transform("scale")
    q = torch.tensor(train.iloc[:4].values, requires_grad=True)
    snapshots = []
    with tk.inference_callback(snapshots.append, stages=("query", "forward", "output")):
        scores = view.predict_tensor(q).scores
    expected = view.predict(train.iloc[:4])
    np.testing.assert_allclose(scores.detach(), expected, atol=1e-5)
    assert [s.stage for s in snapshots] == ["query", "forward", "output"] * 2
    assert not snapshots[-1].value.scores.requires_grad
    grad, = torch.autograd.grad(scores.sum(), q)
    baseline, = torch.autograd.grad(model.predict_tensor(q).scores.sum(), q)
    torch.testing.assert_close(grad, 2 * baseline)
    with pytest.raises(ValueError, match="detached"):
        model.with_output_transform("detach").predict_tensor(q)


def test_tensor_query_requires_a_compatible_cached_fit(table):
    make, train, _ = table
    query = torch.ones(2, 2, requires_grad=True)
    model = make("regression", cache_context=False).fit(train, train.n)
    with pytest.raises(ValueError, match="cached fit"):
        model.predict_tensor(query)
    model = make("regression").fit(train, train.n)
    with pytest.raises(ValueError, match="floating query"):
        model.predict_tensor(torch.ones(2, 1))
    with pytest.raises(TypeError, match="torch.Tensor"):
        model.predict_tensor(train)
    with pytest.raises(ValueError, match="one query"):
        model.predict_tensor(query[:0])
    assert not model.predict_tensor(query.detach()).scores.requires_grad


@pytest.mark.parametrize("tensor", [False, True])
def test_context_selection_precedes_fitted_steps_and_survives_replay(table, tmp_path, tensor):
    make, train, query = table
    train = train.assign(extra=np.r_[np.ones(12), np.arange(6)])
    query = query.assign(extra=2.0)
    labels = pd.Series(["b", "c", "a"] * 6, index=train.index)
    positions = [4, 3, 8, 1, 6, 2, 11, 9, 10]
    processing = tk.ProcessingRecipe(feature_steps=tk.Sequential("drop_constant"))
    model = make("classification", context_selector=tk.IndexContext(positions), processing=processing)
    model.recipe.save_pretrained(tmp_path)
    replay = tk.InferenceRecipe.from_pretrained(tmp_path).build()
    reference = make("classification", processing=processing).fit(
        train.iloc[positions], labels.iloc[positions]
    )
    x = tk.TabTensor.from_pandas(train) if tensor else train
    with tk.record_inference() as trace:
        replay.fit(x, labels)
        actual = replay.predict_proba(query)
    np.testing.assert_allclose(actual, reference.predict_proba(query), atol=1e-6)
    replay.context_indices_[0] = 0
    np.testing.assert_array_equal(replay.context_indices_, positions)
    info = replay.inference_info()
    assert info["context_selection"] == "indices"
    assert (info["input_rows"], info["context_rows"]) == (18, 9)
    assert (info["input_features"], info["context_features"]) == (3, 2)
    assert info["member_features"] == trace.batches[0]["member_features"]
    assert trace.batches[0]["torch_num_threads"] == 1
    assert info["effective_members"] == len(info["member_features"]) == 4
    assert info["independent_queries"] is True


def test_context_selectors_are_positional_and_fit_local(table):
    make, train, _ = table
    x = train.assign(time=[1, 2, 1, 5, 5, 3] * 3)
    y = np.array([0] * 14 + [1] * 3 + [2])
    for frame in (x, tk.TabTensor.from_pandas(x)):
        model = make("classification", context_selector=tk.StratifiedContext(6, seed=9))
        indices = model.fit(frame, y).context_indices_
        assert len(indices) == 6 and set(y[indices]) == {0, 1, 2}
        np.testing.assert_array_equal(model.fit(frame, y).context_indices_, indices)
        recent = make("regression", context_selector=tk.RecentContext(4, time_column="time"))
        np.testing.assert_array_equal(recent.fit(frame, train.n).context_indices_, [9, 10, 15, 16])
    selector = tk.RandomContext(8)
    np.testing.assert_array_equal(
        selector(x, y, task="classification", seed=4),
        np.sort(np.random.default_rng(4).choice(len(x), 8, replace=False)),
    )
    with pytest.raises(ValueError, match="all classes"):
        tk.StratifiedContext(2)(x, y, task="classification", seed=4)
    with pytest.raises(ValueError, match="classification"):
        tk.StratifiedContext(5)(x, y, task="regression", seed=4)


def test_custom_context_selector_replaces_family_sampling(monkeypatch):
    from tabkit.inference.runtime import prepare_profile_inputs

    def choose(X, y, *, task, seed):
        assert task == "regression" and seed == 17
        return np.flatnonzero(X["n"] < 5)

    def unexpected(*args, **kwargs):
        pytest.fail("A second context selection would change the experiment")

    from dataclasses import replace

    preset = replace(tk.inference_preset("Inpriora"), context_selector=unexpected)
    monkeypatch.setattr("tabkit.inference.runtime.resolve_preset", lambda n: (n, preset))
    x = pd.DataFrame({"n": [9, 2, 3]}, index=[4, 2, 4])
    y = pd.Series([9, 2, 3], index=x.index)
    params = dict(context_selector=choose, column_types="dtype", target_transform="standard")
    prepared = prepare_profile_inputs("Inpriora", "regression", x, y, params, 17)
    assert prepared.frame.index.tolist() == [2, 4]
    np.testing.assert_allclose(prepared.targets, [-1.0, 1.0])
    categories = x.assign(city=pd.Categorical(["held-out", "b", "a"], ordered=True))
    for frame in (categories, tk.TabTensor.from_pandas(categories)):
        selected = prepare_profile_inputs(
            "Inpriora", "regression", frame, y,
            {"column_types": "category_codes", "context_selector": tk.IndexContext([2, 1])}, 17,
        )
        assert selected.vocabularies["city"].tolist() == ["a", "b"]
    for bad in ([0, 0], [3], [-1], [0.1], [True], [], [[1]]):
        params["context_selector"] = lambda *a, **kw: bad
        with pytest.raises(ValueError, match="[Cc]ontext positions"):
            prepare_profile_inputs("Inpriora", "regression", x, y, params, 17)


@pytest.mark.parametrize("encoding", ["ordinal", "frequency", "one_hot"])
def test_builtin_steps_fit_support_once_for_both_table_types(encoding, monkeypatch):
    from tabkit.preprocessing.features import fit_features

    support = pd.DataFrame({
        "n": [1.0, 3.0, np.nan, 11.0],
        "c": pd.Categorical(["z", "a", "z", None], categories=["a", "z", "unused"]),
        "constant": [2] * 4,
    }, index=[9, 2, 4, 8])
    query = pd.DataFrame({
        "n": [np.nan, 5.0, 2.0], "c": ["z", "unused", None], "constant": [2, 9, 8]
    }, index=[8, 5, 4])
    recipe = tk.ProcessingRecipe(feature_steps=("drop_constant", "impute_mean", encoding))
    steps = recipe.replace_step("features", 1, "impute_median").feature_steps
    assert recipe.feature_steps[1] == "impute_mean"
    expected = {
        "ordinal": [[1], [-1], [-1]],
        "frequency": [[0.5], [0.0], [0.0]],
        "one_hot": [[0, 1], [0, 0], [0, 0]],
    }[encoding]
    monkeypatch.setattr(tk.TabTensor, "to_pandas", lambda *_: pytest.fail("unexpected fallback"))
    monkeypatch.setattr(
        tk.TabTensor, "series", lambda *_: pytest.fail("unexpected column decode")
    )
    for x in (support, tk.TabTensor.from_pandas(support)):
        train, fitted = fit_features(x, steps)
        assert train.index.equals(support.index)
        assert "constant" not in train.columns
        for q in (query, tk.TabTensor.from_pandas(query)):
            result = fitted.transform(q)
            assert result.index.equals(query.index)
            assert tuple(result.columns) == tuple(train.columns)
            matrix = (
                result.host_array() if isinstance(result, tk.TabTensor) else result.to_numpy()
            )
            np.testing.assert_array_equal(matrix[:, 0], [3, 5, 2])
            np.testing.assert_array_equal(matrix[:, 1:], expected)
    assert support.n.isna().sum() == 1


def test_column_dispatch_uses_support_types_statistics_and_order(monkeypatch):
    x = pd.DataFrame({"a": [1.0, 3.0, None], "b": ["x", "x", "y"], "c": [1, 2, 3]})
    q = pd.DataFrame({"c": [3], "b": [8], "a": [np.nan]}, index=[17])
    pipeline = tk.Sequential(tk.Dispatch(numerical="impute_mean", categorical="frequency"))
    monkeypatch.setattr(tk.TabTensor, "to_pandas", lambda *_: pytest.fail("unexpected fallback"))
    for support in (x, tk.TabTensor.from_pandas(x)):
        fitted = pipeline.fit_transform(support)
        assert tuple(fitted.columns) == ("a", "b", "c")
        for query in (q, tk.TabTensor.from_pandas(q)):
            result = pipeline.transform(query)
            assert result.index.equals(q.index)
            values = result.numeric_array() if isinstance(result, tk.TabTensor) else result.to_numpy()
            np.testing.assert_array_equal(values, [[2.0, 0.0, 3.0]])
    with pytest.raises(ValueError, match="Dispatch"):
        tk.ProcessingRecipe(feature_steps=({"typo": "frequency"},))


def test_sequential_fits_support_only_and_inverts_targets():
    combined = tk.TabTensor.from_pandas(
        pd.DataFrame({"x": [1.0, 3.0, 900.0, np.nan]}), support_rows=2
    )
    pipeline = tk.Sequential("impute_mean")
    assert pipeline.fit_transform(combined).numeric_array()[-1, 0] == 2.0
    assert pipeline.transform(combined[2:]).numeric_array()[-1, 0] == 2.0
    target = tk.Sequential("asinh", "standard")
    y = np.array([-1.0, 2.0, 8.0])
    np.testing.assert_allclose(target.inverse_transform(target.fit_transform(y)), y)
    recipe = tk.ProcessingRecipe(feature_steps=pipeline, target=target)
    assert recipe.steps("target") == ("asinh", "standard")
    assert recipe.steps("features") == ("impute_mean",)


def test_parameterized_feature_steps_share_support_projection_and_keep_gradients():
    frame = pd.DataFrame({
        "x": [0.0, 2.0, 4.0, 6.0], "bias": [3.0, 3.0, 3.0, 1e6],
        "group": ["a", "a", "b", "new"], "ignored": range(4),
    }, index=[8, 3, 9, 2])
    pipeline = tk.Sequential(
        {"name": "select", "columns": ["bias", "group", "x"]},
        tk.Dispatch(numerical={"name": "pca", "n_components": 1}, categorical="frequency"),
    )
    combined = tk.TabTensor.from_pandas(frame, support_rows=3)
    result = pipeline.fit_transform(combined)
    assert result.columns == ("group", "pca__0") and result.support_rows == 3
    np.testing.assert_allclose(result.numeric_array(), [[2 / 3, -2], [2 / 3, 0], [1 / 3, 2], [0, 4]])
    fitted = tk.Sequential(*tk.ProcessingRecipe(feature_steps=pipeline).feature_steps)
    fitted.fit(frame.iloc[:3])
    pd.testing.assert_frame_equal(fitted.transform(frame), result.to_pandas())
    x = torch.tensor([[6.0, 1e6, 1.0, 0.0]], requires_grad=True)
    query = tk.TabTensor.from_tensor(x, columns=frame.columns)
    projected = fitted.transform(query).numeric_values(["pca__0"])
    grad, = torch.autograd.grad(projected.sum(), x)
    torch.testing.assert_close(grad, torch.tensor([[1.0, 0.0, 0.0, 0.0]]))
    with pytest.raises(ValueError, match="n_components"):
        tk.Sequential({"name": "pca", "n_components": 4}).fit(frame.iloc[:3])


def test_calendar_expands_only_typed_dates_in_local_time(table, monkeypatch):
    frame = pd.DataFrame({
        "date": pd.to_datetime(["2026-01-01 01:00", None]).tz_localize("Asia/Shanghai"),
        "label": ["2026-01-01", "unknown"],
    })
    expected = tk.Sequential("calendar").fit_transform(frame)
    assert expected.iloc[0].tolist() == [2026, 1, 1, 3, "2026-01-01"]
    assert expected.iloc[1, :4].isna().all()
    actual = tk.Sequential("calendar").fit_transform(tk.TabTensor.from_pandas(frame))
    pd.testing.assert_frame_equal(actual.to_pandas(), expected)
    make, x, q = table
    x = x.assign(date=pd.date_range("2026-01-01", periods=len(x)))
    q = q.assign(date=pd.date_range("2026-02-01", periods=len(q)))
    model = make("classification", feature_transform="calendar")
    monkeypatch.setattr(tk.TabTensor, "to_pandas", lambda *_: pytest.fail("full table decode"))
    model.fit(tk.TabTensor.from_pandas(x), np.arange(len(x)) % 2)
    assert np.isfinite(model.predict_proba(tk.TabTensor.from_pandas(q))).all()


def test_tensor_feature_statistics_preserve_nullable_values_and_sliced_vocabularies():
    from tabkit.preprocessing.features import fit_features

    frame = pd.DataFrame({
        "missing": [np.nan] * 5,
        "count": pd.array([2, None, 7, None, 103], dtype="Int64"),
        "unique": [2**54, 2**54 + 1, 2**54, 2**54, 2**54],
        "group": ["z", "a", "z", None, "held-out"],
    })
    table = tk.TabTensor.from_pandas(frame)
    for impute in ("impute_median", "impute_mean"):
        prepared, plan = fit_features(table[:4], (impute, "frequency", "drop_constant"))
        assert prepared.columns == ("count", "unique", "group")
        assert prepared.device == table.device
        np.testing.assert_array_equal(prepared.numeric_array()[:, 0], [2, 4.5, 7, 4.5])
        assert plan.transform(table[4:]).numeric_array()[0, -1] == 0
    pd.testing.assert_frame_equal(table.to_pandas(), frame)


def test_feature_steps_handle_empty_columns_and_one_hot_collisions():
    from tabkit.preprocessing.features import fit_features

    frame = pd.DataFrame({"n": [np.nan, np.nan], "s": [None, None]})
    fitted, _ = fit_features(frame, ("impute_mean", "one_hot"))
    assert list(fitted.columns) == ["n", "s__0"]
    assert not fitted.to_numpy().any()
    with pytest.raises(ValueError, match="collide"):
        fit_features(frame.assign(s__0=1), ("one_hot",))


def test_builtin_steps_keep_table_encoding_and_native_member_settings(table, monkeypatch):
    make, x, q = table
    x = x.assign(c=["red", "blue", None] * 6, missing=np.nan)
    q = q.assign(c=["blue", "new", None] * 2, missing=42.0)
    recipe = tk.ProcessingRecipe(feature_steps=("impute_mean", "one_hot")).with_members(
        outlier_threshold=2.5
    )
    y = np.arange(len(x)) % 2
    model = make("classification", processing=recipe)
    reference = model.fit(x, y).predict_proba(q)
    monkeypatch.setattr(tk.TabTensor, "to_pandas", lambda *_: pytest.fail("unexpected fallback"))
    typed = make("classification", processing=recipe).fit(tk.TabTensor.from_pandas(x), y)
    np.testing.assert_array_equal(typed.predict_proba(tk.TabTensor.from_pandas(q)), reference)
    assert typed.recipe.processing["features"]["outlier_threshold"] == 2.5


def test_composable_recipe_is_fold_local_and_roundtrips(table, tmp_path, monkeypatch):
    from tabkit import postprocessing
    from tabkit.preprocessing import features

    monkeypatch.setattr(features, "_FACTORIES", {})
    monkeypatch.setattr(postprocessing, "_OUTPUT_TRANSFORMS", {})
    fits = []

    class Center:
        def fit(self, frame):
            self.center = frame.n.mean()
            fits.append(self.center)

        def transform(self, frame):
            return frame.assign(extra=frame.n - self.center)

    tk.register_feature_transform("center", Center)
    tk.register_output_transform("shift", lambda x, *, kind: x + 2)
    tk.register_output_transform("double", lambda x, *, kind: x * 2)
    base = tk.ProcessingRecipe(target="standard")
    recipe = (
        base.append("features", "center")
        .prepend("target", "asinh")
        .append("output", "shift", "double", "shift")
        .remove("output", "shift")
    )
    assert base.steps("target") == ("standard",)
    assert recipe.steps("output") == ("double", "shift")
    config = tk.AutoConfig.for_model(
        "Kumo-Small",
        interface="estimator",
        task="regression",
        processing=recipe,
        compile_config=tk.CompileConfig(backend="eager"),
    )
    config.save_pretrained(tmp_path)
    assert tk.AutoConfig.from_pretrained(tmp_path) == config
    make, x, q = table
    original = make("regression", query_batch_size=2, cache_device="device")
    model = original.with_processing(recipe)
    assert original.processing_recipe == tk.ProcessingRecipe()
    assert model.processing_recipe == recipe
    report = model.check_capabilities("tensor_input", "tensor_query")
    assert set(report["unavailable"]) == {"tensor_input", "tensor_query"}
    output_only = original.with_output_transform("double")
    with pytest.raises(ValueError, match="tensor_input=True"):
        output_only.check_capabilities("tensor_query", strict=True)
    events = []
    with tk.inference_callback(events.append):
        model.fit(tk.TabTensor.from_pandas(x), x.n)
        result = model.predict(tk.TabTensor.from_pandas(q))
    io = model.inference_info()["table_io"]
    for phase in ("fit", "query"):
        assert io[phase]["pandas_fallback"] == "feature_transform"
        assert io[phase]["conversions"]["cpu->pandas"] == 1
    assert fits == [x.n.mean()]
    assert [e.stage for e in events] == ["context"] + [
        "query",
        "members",
        "forward",
        "output",
    ] * 3
    assert events[0].value[0].index.equals(x.index)
    assert events[1].value.extra.tolist() == (q.n.iloc[:2] - x.n.mean()).tolist()
    raw = np.concatenate([e.value for e in events if e.stage == "forward"])
    encoded = np.arcsinh(x.n)
    expected = np.sinh(raw.astype(float) * encoded.std(ddof=0) + encoded.mean())
    np.testing.assert_allclose(result, expected * 2 + 2, rtol=1e-6)
    assert "extra" not in x and "extra" not in q
    assert model.predict_members(q).values.shape == (4, 6, 999)
    model.fit(x.iloc[2:], x.n.iloc[2:])
    assert fits == [x.n.mean(), x.n.iloc[2:].mean()]


def test_tensor_feature_extension_receives_isolated_tables(table, monkeypatch):
    from tabkit.preprocessing import features

    make, x, q = table
    monkeypatch.setattr(features, "_FACTORIES", dict(features._FACTORIES))
    calls = []

    class Scale:
        def fit(self, frame):
            assert isinstance(frame, tk.TabTensor)
            frame.dense()[0].zero_()  # A third-party processor cannot mutate caller-owned data.

        def transform(self, frame):
            calls.append(len(frame))
            frame.dense()[0].mul_(2)
            return frame

    tk.register_feature_transform("scale", Scale, tensor_input=True)
    y = np.arange(len(x)) % 2
    train, query = (torch.tensor(t.to_numpy(), dtype=torch.float32) for t in (x, q))
    expected = make("classification").fit(2 * train, y).predict_proba(2 * query)
    original = train.clone(), query.clone()
    monkeypatch.setattr(tk.TabTensor, "to_pandas", lambda *_: pytest.fail("unexpected fallback"))
    fitted = make("classification", feature_transform="scale").fit(train, y)
    np.testing.assert_allclose(fitted.predict_proba(query), expected)
    assert calls[0] == len(x) and sum(calls[1:]) == len(q)
    torch.testing.assert_close(train, original[0])
    torch.testing.assert_close(query, original[1])


def test_feature_processor_rejects_row_reordering(monkeypatch):
    from tabkit.preprocessing import features

    class Reverse:
        def fit(self, x):
            pass

        def transform(self, x):
            return x.iloc[::-1]

    monkeypatch.setattr(features, "_FACTORIES", {})
    tk.register_feature_transform("reverse", Reverse)
    with pytest.raises(ValueError, match="row order"):
        features.fit_features(pd.DataFrame({"a": [1, 2]}), "reverse")


@pytest.mark.parametrize("average_logits", [True, False])
def test_member_predictions_preserve_classes_batches_and_callbacks(
    table, average_logits
):
    make, x, q = table
    model = make(
        "classification",
        query_batch_size=2,
        postprocessing={"average_logits": average_logits, "temperature": 0.8},
    )
    y = np.array(["z", "cat", "b"] * 6)
    model.fit(x, y)
    expected = model.predict_proba(q)
    seen = []
    with tk.inference_callback(seen.append, stages="members"):
        with tk.inference_callback(
            lambda event: event.value.values.fill(0), stages="members"
        ):
            outputs = model.predict_members(q)
    assert outputs.kind == ("logits" if average_logits else "probabilities")
    assert outputs.metadata is None
    assert outputs.values.shape == (4, len(q), 3)
    np.testing.assert_allclose(outputs.prediction, expected, atol=1e-6)
    assert all(event.value.prediction is None for event in seen)
    np.testing.assert_array_equal(outputs.classes, np.unique(y))
    mean = outputs.values.mean(0)
    if average_logits:
        mean = torch.as_tensor(mean / 0.8).softmax(-1).numpy()
    np.testing.assert_allclose(mean, expected, atol=1e-6)
    count = len(seen)
    np.testing.assert_array_equal(model.predict_proba(q), expected)
    assert count == len(seen) and count > 0


def test_regression_output_coordinates_match_the_scoring_stage(table, tiny_weights):
    make, x, q = table
    y = np.arange(len(x), dtype=np.float32)
    head = tk.AutoModelForTabRegression.from_native_checkpoint(
        "Kumo-Small", weights=tiny_weights
    )
    rows = torch.tensor(pd.concat([x, q]).to_numpy(), dtype=torch.float32)
    scores = head.forward_tables(rows[None], torch.from_numpy(y)[None], return_dict=True)
    assert scores.kind == "quantiles"
    assert isinstance(scores.metadata, tk.OutputMetadata)
    assert scores.metadata.target_space == "model" and scores.metadata.borders is None
    assert scores.metadata.levels.device == scores.scores.device
    width = scores.quantiles.size(-1)
    torch.testing.assert_close(scores.metadata.levels, torch.arange(1, width + 1) / (width + 1))
    model = make("regression", target_transform=("asinh", "standard"), query_batch_size=2)
    model.fit(x, y)
    members = model.predict_members(q)
    np.testing.assert_allclose(members.prediction, model.predict(q), atol=1e-6)
    assert members.metadata.target_space == "transformed"
    assert members.metadata.target_transforms == ("asinh", "standard")
    np.testing.assert_array_equal(members.metadata.levels, scores.metadata.levels.numpy())
    members.metadata.levels[0] = 1
    assert model.predict_members(q).metadata.levels[0] < 0.5


def test_member_grid_uses_actual_quantiles_and_rejects_incompatible_batches():
    from types import SimpleNamespace

    from tabkit.callbacks import collect_members, forward_phase, observe_members
    from tabkit.models.causilo_v1_5.execution.outputs import MEAN_LEVELS, _average_members

    def collect(change_levels):
        with forward_phase("test", head=SimpleNamespace(task="regression")):
            _average_members(np.zeros((8, 2, len(MEAN_LEVELS))), 2, levels=MEAN_LEVELS)
            shifted = MEAN_LEVELS + (1e-5 if change_levels else 0)
            observe_members(
                np.zeros((8, 1, len(shifted))), "standardized_quantiles", quantile_levels=shifted
            )

    members = collect_members(lambda: collect(False), 3, None)
    np.testing.assert_array_equal(members.metadata.levels, MEAN_LEVELS)
    assert members.metadata.target_space == "standardized"
    with pytest.raises(NotImplementedError, match="aligned member axis"):
        collect_members(lambda: collect(True), 3, None)


def test_context_checked_once_per_prediction(table):
    from unittest.mock import patch

    make, x, q = table
    model = make(
        "classification", cache_device="cpu_members", query_batch_size=2, cache_traversal="query_first",
    ).fit(x, np.arange(len(x)) % 3)
    head = model.backend_.head
    with patch.object(head, "_context_version", wraps=head._context_version) as version:
        model.predict_proba(q)
        version.assert_called_once_with()

    # Even a failed request must release the check before a direct cache call.
    cache = model.backend_.context
    with patch.object(cache, "predict", side_effect=RuntimeError("failed query")):
        with pytest.raises(RuntimeError, match="failed query"):
            model.predict_proba(q)
    with torch.no_grad():
        next(head.parameters()).add_(0.01)
    with pytest.raises(RuntimeError, match="Model changed"):
        cache.predict(q)
    with pytest.raises(RuntimeError, match="Model changed"):
        model.predict_proba(q)


def test_cache_info_reports_one_member_traversal(table):
    make, x, q = table
    model = make("classification", cache_device="cpu_members", query_batch_size=2)
    model.fit(x, np.arange(len(x)) % 3)
    cache = model.backend_.context
    info = cache.cache_info()
    assert info.transfer_groups == 2
    assert 0 < info.transfer_bytes <= info.total_bytes
    assert info.staging_buffer_bytes >= info.transfer_bytes
    with tk.record_inference() as trace:
        model.predict_proba(q)
    metrics = trace.metrics()
    assert metrics["query_rows"] == len(q)
    assert metrics["query_batches"] == 1
    assert trace.batches[0]["internal_query_batch_size"] == 2
    assert metrics["member_cache_reads"] == info.transfer_groups
    assert metrics["member_h2d_groups"] == metrics["member_staging_reuses"] == 0
    assert cache.cache_info().transfer_bytes == info.transfer_bytes


@pytest.mark.parametrize("cached,limit", [(True, 4), (True, 16), (False, 5)])
def test_query_oom_retries_only_independent_rows(table, monkeypatch, cached, limit):
    from contextlib import nullcontext

    from tabkit.inference import runtime

    make, x, q = table
    q = q.iloc[[4, 0, 3, 2, 1]]
    if not cached:
        q = pd.concat([q, q.iloc[::-1]])
    task = "classification" if cached else "regression"
    model = make(
        task, cache_context=cached, cache_device="cpu_members" if cached else "device",
        query_batch_size=limit, target_transform=None if cached else "standard",
    ).fit(x, np.arange(len(x)) % 3 if cached else x.n)
    predict = model.predict_proba if cached else model.predict
    if cached:
        q = model.prepare_query(q, stage="members")
    expected = predict(q)

    calls, retries = [], []
    forward = runtime.predict_with_context

    def limited(head, context, support, categorical, query, *args, **kwargs):
        size = kwargs["query_batch_size"] or len(query)
        calls.append((len(query), size))
        if size > 2:
            raise torch.cuda.OutOfMemoryError("injected query OOM")
        return forward(head, context, support, categorical, query, *args, **kwargs)

    monkeypatch.setattr(runtime, "predict_with_context", limited)
    # Simulate the CUDA execution policy, keeping the actual model and tensors on CPU.
    monkeypatch.setattr(runtime, "inference_mode", lambda *a, **kw: nullcontext(torch.device("cuda")))
    monkeypatch.setattr(torch.cuda, "device", lambda _: nullcontext())
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: retries.append(True))
    with torch.no_grad(), tk.record_inference() as trace:
        np.testing.assert_allclose(predict(q), expected, atol=1e-6)
    if cached:
        assert calls == [(5, min(limit, 5)), (5, 2)]
    else:
        assert calls == [(5, 5)] + [(2, 2), (2, 2), (1, 1)] * 2
    assert len(retries) == trace.metrics()["query_oom_retries"] == 1
    assert all(b["retry_query_batch_size"] == 2 for b in trace.batches)
    assert trace.metrics()["query_rows"] == len(q)
    model.backend_.fitted.summary["independent_queries"] = False
    with pytest.raises(torch.cuda.OutOfMemoryError, match="injected query OOM"):
        predict(q)
    assert calls[-1] == calls[0] and len(retries) == 1


def test_query_backoff_stops_at_one_row_and_propagates_unrelated_errors(monkeypatch):
    from contextlib import nullcontext

    from tabkit.batching import run_with_oom_backoff

    device = torch.device("cuda")
    monkeypatch.setattr(torch.cuda, "device", lambda _: nullcontext())
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    for error, expected in (
        (torch.cuda.OutOfMemoryError, [7, 3, 1]),
        (RuntimeError, [7]),
        (MemoryError, [7]),
    ):
        attempts = []

        def fail(width):
            attempts.append(width)
            raise error("unrecoverable")

        with pytest.raises(error, match="unrecoverable"):
            run_with_oom_backoff(fail, 7, device=device)
        assert attempts == expected


def test_compilation_is_scoped_to_query_and_strict_after_warmup(table):
    make, x, q = table
    model = make("classification").fit(x, np.arange(len(x)) % 3)
    baseline = model.predict_proba(q)
    view = model.with_output_transform(None).compile(
        backend="eager", fail_on_recompile=True
    )
    assert view.recipe.execution["compile_config"]["backend"] == "eager"
    with tk.record_inference() as warmup:
        view.warmup(q)
    assert not any(warmup.operator_backends.values())
    assert view.inference_info()["compilation"]["phase"] == "warmup"
    np.testing.assert_array_equal(view.predict_proba(q), baseline)
    report = view.inference_info()["compilation"]
    assert report["phase"] == "refit" and report["calls"]
    assert "compilation" not in model.inference_info()
    assert "_torch_compile_cache" not in vars(model.backend_.head)
    pickle.dumps(view.backend_.head)
    assert view.disable_compile() is view
    assert "compile_config" not in view.recipe.execution
    assert view.backend_.context is model.backend_.context
    np.testing.assert_array_equal(view.predict_proba(q), baseline)
    assert "compilation" not in view.inference_info()


def test_dynamic_compile_report_counts_the_whole_request(table):
    from collections import Counter

    make, x, q = table
    model = make("classification", query_batch_size=2, cache_device="device")
    model.fit(x, np.arange(len(x)) % 3).compile(backend="eager", dynamic="rows")
    with tk.record_inference() as trace:
        model.predict_proba(q)
    calls = Counter()
    assert len(trace.batches) == 3
    for batch in trace.batches:
        calls.update(batch["compilation"]["calls"])
    assert model.inference_info()["compilation"]["calls"] == calls
    model.predict_proba(q[:2])
    assert (
        model.inference_info()["compilation"]["calls"]
        == trace.batches[0]["compilation"]["calls"]
    )


def test_attention_checks_distinguish_planned_and_observed_compiled_routes(table):
    make, x, q = table
    model = make("classification", attention_backend={"icl": "fp8"}, kv_cache_format="auto")
    assert model.check_attention()["icl"]["reason"] == "requires_cuda"
    y = np.arange(len(x)) % 3
    with tk.record_inference(strict=True), pytest.raises(RuntimeError, match="requires_cuda"):
        model.fit(x, y)
    model.fit(x, y).compile(backend="eager")
    with tk.record_inference() as trace:
        model.predict(q)
    decisions = [d for d in trace.attention.decisions("predict") if d["requested"] == "fp8"]
    assert len(decisions) == 1
    assert decisions[0]["effective"] == "sdpa" and decisions[0]["reasons"] == ["requires_cuda"]
    assert trace.attention.summary("predict")["fp8_coverage"] is None
    with tk.record_inference(strict=True), pytest.raises(RuntimeError, match="requires_cuda"):
        model.predict(q)
    valid = make("classification", attention_backend="sdpa").fit(x, y).compile(backend="eager")
    with tk.record_inference(strict=True) as trace:
        valid.predict(q)
    assert trace.attention.decisions("predict") and valid.inference_info()["compilation"]["calls"]


def test_dynamic_rows_compile_once_without_marking_caller_tensors():
    from tabkit.compilation import compile_execution, compile_region

    @compile_region
    def region(values):
        return values.sin() + 1

    with pytest.raises(ValueError, match="dynamic"):
        tk.CompileConfig(dynamic="columns")
    options = tk.CompileConfig(backend="eager", dynamic="rows", fail_on_recompile=True)
    for phase, rows in (("warmup", 7), ("refit", 13), ("refit", 3)):
        x = torch.randn(2, rows, 8)
        with compile_execution(options, phase=phase) as report:
            torch.testing.assert_close(region(x), x.sin() + 1)
        assert report["dynamic"] == "rows"
        assert not hasattr(x, "_dynamo_weak_dynamic_indices")


def test_compiled_cache_replay_reuses_dynamic_context_and_preserves_storage():
    from tabkit.compilation import compile_execution
    from tabkit.nn.kv_cache import cache_projections, unpack_kv

    options = tk.CompileConfig(
        backend="eager", dynamic="rows", fullgraph=True, fail_on_recompile=True
    )
    for axis in (-2, -3):
        for phase, n in (("warmup", 7), ("predict", 13)):
            x = torch.randn(2, 3, n, 8).movedim(-2, axis)
            pair = cache_projections((x, -x), "int8_per_member", row_dim=axis)
            expected = unpack_kv(*pair, dtype=x.dtype, row_dim=axis)
            with compile_execution(options, phase=phase) as report:
                actual = unpack_kv(*pair, dtype=x.dtype, row_dim=axis)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            assert sum(report["calls"].values()) == 1
            assert not hasattr(pair[0].data, "_dynamo_weak_dynamic_indices")


def test_recompile_guard_rejects_an_unwarmed_shape():
    from tabkit.compilation import compile_execution, compile_region

    @compile_region
    def region(values):
        return values.sin() + 1

    options = tk.CompileConfig(backend="eager", dynamic=False, fail_on_recompile=True)
    with compile_execution(options, phase="warmup"):
        region(torch.ones(4))
    with pytest.raises(RuntimeError, match="(?i)recompil"):
        with compile_execution(options, phase="refit"):
            region(torch.ones(6))
    with compile_execution(None, phase="refit"):
        region(torch.ones(6))


def test_query_dependent_context_groups_and_aligns(table):
    make, x, q = table
    y = np.array(["blue", "red", "green"] * 6)
    rng = np.random.RandomState(13)
    _, selection_seed, next_seed = np.random.RandomState(13).randint(np.iinfo(np.int32).max, size=3)
    model = make("classification", random_state=rng).fit(x, y)
    before = model.predict_proba(q)
    chosen = tuple(np.flatnonzero(y != "green"))
    constant = (2, 5, 8)
    selections = [chosen, constant, chosen, chosen, constant, chosen]
    calls = []

    def select(support, labels, query, *, task, seed):
        assert seed == selection_seed
        assert query.columns.equals(x.columns) and task == "classification"
        np.testing.assert_array_equal(labels, y)
        return selections

    task = tk.TabTask(x, y, q.iloc[:, ::-1], y_query=["unseen"] * len(q))
    with tk.inference_callback(calls.append, stages="context"):
        result, rows = model.predict_with_context(task, selector=select, return_indices=True)
    assert len(calls) == 1 and rows == tuple(selections)
    assert rng.randint(np.iinfo(np.int32).max) == next_seed
    np.testing.assert_array_equal(result.classes, model.classes_)
    ids = [0, 2, 3, 5]
    reference = make(
        "classification", random_state=selection_seed, context_selector=tk.IndexContext(chosen)
    ).fit(x, y)
    np.testing.assert_allclose(result.probabilities[ids], reference.predict_proba(q.iloc[ids]))
    np.testing.assert_array_equal(result.probabilities[[1, 4]], [[0, 1, 0], [0, 1, 0]])
    np.testing.assert_array_equal(model.predict_proba(q), before)
    with pytest.raises(ValueError, match="one context"):
        model.predict_with_context(task, selector=lambda *a, **kw: [chosen])


def test_nearest_context_and_attention_follow_support_positions(table):
    make, x, q = table
    y = x.n.to_numpy()
    model = make("regression", query_batch_size=2)
    values = torch.tensor(x[["n"]].to_numpy(copy=True))
    queries = torch.tensor([[2.5], [15.0], [2.5]])
    preds, indices = model.predict_with_context(
        tk.TabTask(values, y, queries),
        selector=tk.NearestContext(6, batch_size=1), return_indices=True,
    )
    assert indices == (tuple(range(6)), tuple(range(12, 18)), tuple(range(6)))
    np.testing.assert_allclose(preds[0], preds[2])
    selected = (8, 4, 6, 10, 0, 14)
    model.set_params(context_selector=tk.IndexContext(selected))
    with model.prepare_context(x, y) as context:
        weights, positions = context.get_attention_readout(
            q, layer="last_icl", average_over_estimators=False
        )
        last, ids = context.get_attention_readout(q, layer=-1)
        np.testing.assert_allclose(last, weights.mean(0), atol=1e-6)
        np.testing.assert_array_equal(ids, positions)
    assert weights.shape == (4, len(q), len(selected))
    np.testing.assert_array_equal(selected, positions)
    np.testing.assert_allclose(weights.sum(axis=-1), 1, atol=1e-6)


def test_multioutput_contexts_and_support_gradients(table):
    make, x, q = table
    base = make("regression", query_batch_size=2)
    targets = x.rename(columns={"n": "first", "s": "second"})
    multi = tk.MultiOutputRegressor(base).fit(x, targets)
    assert multi.target_names_ == ("first", "second") and base.backend_ is None
    expected = np.column_stack([base.fit(x, targets[c]).predict(q) for c in targets])
    np.testing.assert_allclose(multi.predict(q), expected, atol=1e-6)
    distributions = multi.predict_distribution(q)
    np.testing.assert_allclose(distributions[0].mean, expected[:, 0], atol=1e-6)
    query = torch.tensor(q.to_numpy(copy=True), requires_grad=True)
    values = multi.predict_tensor(query).scores
    np.testing.assert_allclose(values.detach(), expected, atol=1e-5)
    assert torch.autograd.grad(values.sum(), query)[0].abs().max() > 0
    with pytest.raises(ValueError, match="index"):
        multi.fit(x, targets.iloc[::-1])
    contexts = multi.contexts_
    multi.clear()
    assert all(ctx.closed for ctx in contexts)

    output = base.predict_tensor(query, return_members=True)
    assert output.member_metadata.levels.device == output.member_scores.device
    assert output.member_scores.requires_grad
    head = base.backend_.head
    support = torch.tensor(x.to_numpy(copy=True), requires_grad=True)
    labels = torch.tensor(x.n.to_numpy(copy=True), requires_grad=True)
    out = head.forward_episode(tk.TabTask(support, labels, query, y_query=["unused"]))
    for grad in torch.autograd.grad(out.scores[0, 0], (support, labels, query)):
        assert grad.isfinite().all() and grad.abs().max() > 0

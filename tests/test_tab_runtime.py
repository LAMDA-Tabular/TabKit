import os
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import torch
from tiny_models import small_config, task_factory

import tabkit as tk

# The same set drives tensor tests and opt-in released checkpoint checks.
CHECKPOINTS = {
    "Kumo-Tabular-Small": "KUMO",
    "Kumo-Tabular-Medium": "KUMO_MEDIUM",
    "Kumo-Tabular": "KUMO_LARGE",
    "TabPFNv2": "TABPFN",
    "RealTabPFN-2.5": "TABPFN25",
    "TabPFN-2.6": "TABPFN26",
    "TabICLv2": "TABICL",
    "Inpriora": "INPRIORA",
}


def episode(task, n=36, q=5, h=3):
    rng = np.random.default_rng(27)
    frame = pd.DataFrame(rng.normal(size=(n + q, h)))
    frame["group"] = np.resize(["a", "b", "c"], n + q)
    frame.loc[n, "group"] = "unseen"
    target = frame[0].to_numpy(copy=True)
    if task == "classification":
        target = np.where(target > 0.2, "higher", "lower")
    return tk.TabTask(
        frame.iloc[:n], target[:n], frame.iloc[n:, ::-1], y_query=target[n:]
    )


@pytest.mark.parametrize(
    "name,task",
    [(name, task) for task in ("classification", "regression") for name in tk.list_models(task)],
)
def test_training_batch(name, task):
    if name == "SAP-RPT-OSS":
        pytest.importorskip("transformers")
        pytest.importorskip("pyarrow")
    factory = task_factory(task)
    assert tk.model_info(name)["native"]["trainable"]
    model = factory.from_name(name, interface="native", **small_config(name, task)).train().to(
        os.getenv("TEST_TAB_DEVICE", "cpu")
    )
    assert {"head", "icl_layers"} <= model.components.keys()
    assert all(isinstance(part, torch.nn.Module) for part in model.components.values())
    batch = tk.TabBatch.from_tasks(
        [episode(task), episode(task, 18, 3, 2), episode(task)], task=task
    )
    assert batch.episodes[0].x[36, -1] == -1
    loss, results = model.batch_loss(batch, return_outputs=True)
    assert [r.shape[0] for r in results] == [5, 3, 5]
    assert torch.isfinite(loss)
    if task == "regression" and name in ("TabPFNv2", "RealTabPFN-2.5", "TabPFN-2.6"):
        assert not model.criterion.losses_per_bucket.count_nonzero()
    loss.backward()
    gradients = [p.grad for p in model.parameters() if p.grad is not None]
    assert torch.stack([g.isfinite().all() for g in gradients]).all()
    assert torch.stack([g.abs().max() for g in gradients]).max() > 0
    if name == "SAP-RPT-OSS":
        x = batch.episodes[0].x.to(next(model.parameters())).requires_grad_()
        y = batch.episodes[0].y_context.to(x.device)
        scores = model.eval().forward_tables(x[None], y[None])
        (grad,) = torch.autograd.grad(scores.square().mean(), x)
        assert grad.isfinite().all() and grad.abs().sum() > 0


def test_replace_component_rebuilds_context_and_preserves_state_keys():
    name = "Kumo-Tabular-Small"
    head = tk.AutoModelForTabClassification.from_name(
        name, interface="native", num_estimators=1, **small_config(name)
    ).eval()
    x = torch.randn(20, 4)
    y = torch.arange(16) % 3
    keys = tuple(head.state_dict())
    logits = head.forward_tables(x[None], y[None])
    with head.prepare_context(x[:16], y) as context:
        with pytest.raises(ValueError, match="Unknown component"):
            head.replace_component("unknown", torch.nn.Identity())
        with pytest.raises(ValueError, match="ModuleList"):
            head.replace_component("icl_layers", torch.nn.ModuleList())
        context.predict(x[16:])
        old = head.replace_component("head", torch.nn.Sequential(head.components["head"], torch.nn.Sigmoid()))
        assert not head.components["head"].training
        torch.testing.assert_close(head.forward_tables(x[None], y[None]), logits.sigmoid())
        head.replace_component("head", old)
        with pytest.raises(RuntimeError, match="prepare a new context"):
            context.predict(x[16:])
    assert tuple(head.state_dict()) == keys
    torch.testing.assert_close(head.forward_tables(x[None], y[None]), logits)


def test_batch_context_only_processing():
    table = episode("regression")
    table.x_context.iloc[0, 0] = np.nan
    query = table.x_query.copy()
    query[0] = 1e8
    other = replace(table, x_query=query, y_query=np.zeros(len(query)))
    a, b = tk.TabBatch.from_tasks([table, other], task="regression").episodes
    assert isinstance(a, tk.TabEpisode)
    torch.testing.assert_close(a.x[:36], b.x[:36])
    assert a.x[0, 0].item() == pytest.approx(np.nanmedian(table.x_context[0]))
    torch.testing.assert_close(a.y_context, b.y_context)
    assert not a.y_query.equal(b.y_query)


@pytest.mark.parametrize("name", ["Kumo-Tabular-Small", "TabICLv2", "TabPFNv2", "FTFM"])
@torch.no_grad()
def test_batch_first_tensor_forward_and_hooks(name):
    head = tk.AutoModelForTabClassification.from_name(
        name, interface="native", **small_config(name)
    ).eval()
    x = torch.randn(2, 19, 5)
    y = torch.arange(16).repeat(2, 1) % 3
    mask = torch.zeros(2, 5, dtype=torch.bool)
    mask[:, 0] = True
    x[:, :, 0] = torch.arange(19) % 4
    if name == "FTFM":
        expected = head(x[:, :16], y, x[:, 16:])
    elif name == "TabPFNv2":
        expected = head(x.transpose(0, 1), y.T).transpose(0, 1)
    elif name == "Kumo-Tabular-Small":
        expected = head(x, y, mask)
        numerical = head(x, y, torch.zeros_like(mask))
        torch.testing.assert_close(head(x, y), numerical)
        torch.testing.assert_close(head.forward_tables(x, y), numerical)
    else:
        expected = head(x, y)
    calls = []
    with head.register_forward_hook(lambda *args: calls.append(1)):
        actual = head.forward_tables(x, y, categorical_mask=mask)
    assert calls == [1]
    assert actual.shape[:2] == (2, 3)
    torch.testing.assert_close(actual, expected)
    tables = [tk.TabTensor.from_tensor(rows, categorical_columns=[0]) for rows in x]
    torch.testing.assert_close(head.forward_tables(tables, y), expected)


def replay_cases():
    # Cover each architecture once. The training test above already checks every size and task.
    regression = {
        "LightPFN-2", "Seldon", "TabICLv2", "RealTabPFN-2.5", "TabPFN-3",
        "Causilo-1.5", "EXAONE-Tabular", "LimiX-2-1016", "TabDPT", "TabH2O", "TabSil-1.5",
    }
    for name in tk.list_models(interface="native"):
        info = tk.model_info(name)
        if name == info["variants"][0]:
            task = "regression" if name in regression else info["tasks"][0]
            yield name, task


@pytest.mark.parametrize("name,task", list(replay_cases()))
@torch.no_grad()
def test_encoded_support_replays_independent_queries(name, task):
    if name == "SAP-RPT-OSS":
        pytest.importorskip("transformers")
    native = tk.model_info(name)["native"]
    assert task in native["encoded_support"]
    factory = task_factory(task)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(15)
        head = factory.from_name(name, interface="native", **small_config(name, task)).eval()
        x = torch.randn(2, 21, 4)
        y = torch.randn(2, 16) if task == "regression" else torch.arange(16).repeat(2, 1) % 3
        options = {}
        if head.uses_categorical_mask:
            x[:, :, 0] = torch.randint(3, (2, 21))
            options["categorical_mask"] = torch.tensor([[True, False, False, False]]).expand(2, -1)
        features = task in native["feature_embeddings"]
        output = head.forward_tables(
            x, y, **options, output_row_embeddings=True, output_hidden_states=True,
            output_feature_embeddings=features,
        )
        assert output.row_embeddings.shape[:2] == (2, 5)
        assert output.row_hidden_states and all(
            h.ndim == 3 and h.shape[:2] == (2, 5) for h in output.row_hidden_states
        )
        if features:
            assert output.feature_embeddings.shape[:2] == (2, 5)
        expected = output.scores
        state = head.encode_support(x[:, :16], y, **options)
        first, last = x[:, 16:].split(3, dim=1)
        tail = head.decode_query(last, state)
        actual = torch.cat((head.decode_query(first, state), tail), dim=1)
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(head.decode_query(last, state), tail)


def test_independent_tables_preserve_labels_and_gradients():
    name = "Inpriora"
    head = tk.AutoModelForTabClassification.from_name(
        name, interface="native", **small_config(name)
    ).eval()
    x = torch.randn(2, 16, 3, requires_grad=True)
    q = torch.randn(2, 4, 3, requires_grad=True)
    batch = tk.TabBatch.from_tasks([
        tk.TabTask(x[i], [a, b] * 8, q[i])
        for i, (a, b) in enumerate([("apple", "pear"), ("blue", "red")])
    ])
    a, b = head.forward_batch(batch, output_hidden_states=True, output_row_embeddings=True)
    assert a.classes.tolist() == ["apple", "pear"] and b.classes.tolist() == ["blue", "red"]
    assert a.row_embeddings.size(0) == b.row_hidden_states[0].size(0) == 4
    for grad in torch.autograd.grad(a.scores[0, 0], (x, q)):
        assert grad[0].isfinite().all() and grad[0].count_nonzero()
        assert not grad[1].count_nonzero()


def test_stacked_tables_have_independent_vocabularies_and_scoped_conversions():
    tables = [
        tk.TabTensor.from_pandas(pd.DataFrame({"col": col}))
        for col in (["a", "b", "b"], ["b", "c", "a"])
    ]
    with tk.record_inference() as trace:
        rows, mask = tk.TabTensor.stack(tables, support_rows=2)
        assert rows[:, -1, 0].tolist() == [1, -1] and mask.all()
        assert not trace.table_conversions
        tables[0].to_pandas()
        with tk.record_inference() as nested:
            tables[1].host_array()
        assert nested.table_conversions == {"cpu->numpy": 1}
    assert trace.metrics()["table_conversions"] == "cpu->pandas=1"
    with pytest.raises(ValueError, match="equal shapes"):
        tk.TabTensor.stack([tables[0], tables[1][:2]])
    # The held-out category may have a lower original ID than the support.
    shuffled = tables[1][[2, 1, 0]]
    rows, _ = tk.TabTensor.stack([shuffled], support_rows=2)
    assert rows[0, :, 0].tolist() == [0, 1, -1]


def test_dense_table_input_contract():
    head = tk.AutoModelForTabClassification.from_name("TabDPT", interface="native")
    x, y = torch.ones(2, 6, 3), torch.ones(2, 4)
    with pytest.raises(ValueError, match="batch"):
        head.forward_tables(x, y[:1])
    with pytest.raises(ValueError, match="support and query"):
        head.forward_tables(x[:, :4], y)
    with pytest.raises(ValueError, match="categorical_mask"):
        head.forward_tables(x, y, torch.ones(2, 3))
    assert tk.model_info("SAP-RPT-OSS")["native"]["dense_tables"]


def test_fitted_handles_are_independent(test_estimator_name):
    table = episode("classification")
    model = tk.AutoModel.from_name(test_estimator_name)
    with model.prepare_context(table.x_context, table.y_context) as first:
        assert first.kind == "fitted_estimator" and first.cache_bytes is None
        assert not first.cache_info().managed
        with pytest.raises(NotImplementedError, match="movable"):
            first.offload()
        expected = first.predict(table.x_query)
        with model.prepare_context(
            table.x_context, table.y_context == "lower"
        ) as second:
            assert second.predict(table.x_query).classes.tolist() == [False, True]
        np.testing.assert_allclose(
            first.predict(table.x_query).probabilities, expected.probabilities
        )
    assert first.closed and first.cache_bytes == 0


def test_cache_info_counts_shared_storage_and_does_not_retain_it():
    import weakref

    class State(tk.ManagedCache):
        def __init__(self):
            self.tensor = torch.arange(16)

        def cache_blocks(self):
            yield tk.CacheBlock("row_attention", self.tensor[2:6], (0, 1), 1, "key")
            yield tk.CacheBlock("row_attention", self.tensor[5:12], (0, 1), 1, "value")

        def move_cache(self, device):
            if should_fail:
                raise RuntimeError("transfer failed")
            self.tensor = self.tensor.to(device)

    owner = tk.TabModel(tk.KumoConfig())
    owner.weight = torch.nn.Parameter(torch.ones(1))
    state = State()
    ref = weakref.ref(state.tensor)
    ctx = tk.PreparedContext(state, kind="kv", rows=8, owner=owner)
    del state
    snapshot = ctx.cache_info()
    key, value = snapshot.tensors
    assert snapshot.bytes_by_device == {"cpu": 16 * 8}
    assert key.storage_id == value.storage_id
    assert (key.shape, value.shape) == ((4,), (7,))
    should_fail = True
    with pytest.raises(RuntimeError, match="transfer failed"):
        ctx.offload()
    assert ctx.cache_info().status == "ready"
    should_fail = False
    ctx.offload()
    should_fail = True
    with pytest.raises(RuntimeError, match="transfer failed"):
        ctx.prefetch()
    assert ctx.cache_info().status == "offloaded"
    ctx.close()
    ctx.close()
    assert ref() is None and ctx.cache_info().total_bytes == 0
    for action in (ctx.offload, ctx.prefetch):
        with pytest.raises(RuntimeError, match="closed"):
            action()


@pytest.mark.parametrize("name,prefix", CHECKPOINTS.items())
def test_ensemble_cache_migration(name, prefix):
    path = os.getenv(prefix + "_CLASSIFIER")
    if not path:
        pytest.skip(f"Provide {prefix}_CLASSIFIER checkpoint")
    device = os.getenv("TEST_TAB_DEVICE", "cpu")
    model = tk.AutoModelForTabClassification.from_native_checkpoint(
        name, path, device=device, num_estimators=3
    )
    table = episode("classification")
    cache_options = {"cache_content": "kv"} if name == "TabICLv2" else {}
    with model.prepare_context(table.x_context, table.y_context, **cache_options) as ctx:
        before = ctx.predict(table.x_query)
        ctx.prefetch()
        expected = "repr" if name in ("Kumo-Tabular-Small", "Inpriora") else "kv"
        assert ctx.kind == expected
        component = "row_representation" if expected == "repr" else "row_attention"
        info = ctx.cache_info()
        assert info.managed and info.status == "ready"
        assert info.total_bytes == sum(info.bytes_by_device.values()) > 0
        assert set(info.bytes_by_device) == {str(next(model.parameters()).device)}
        members = {m for t in info.tensors if t.component == component for m in t.members}
        assert members == {0, 1, 2}
        if device.startswith("cuda"):
            torch.cuda.synchronize()
            allocated = torch.cuda.memory_allocated()
        ctx.offload()
        if device.startswith("cuda"):
            torch.cuda.synchronize()
            assert torch.cuda.memory_allocated() < allocated
        ctx.offload()  # Already offloaded.
        parked = ctx.cache_info()
        assert parked.status == "offloaded" and set(parked.bytes_by_device) == {"cpu"}
        restored = ctx.predict(table.x_query)
        assert ctx.cache_info().status == "ready"
        np.testing.assert_allclose(
            restored.probabilities, before.probabilities, atol=2e-4, rtol=2e-4
        )
        np.testing.assert_array_equal(restored.classes, before.classes)


@pytest.mark.parametrize("name", CHECKPOINTS)
def test_custom_attention_receives_context_keys(name, monkeypatch):
    from tabkit.nn import attention

    calls = []

    def backend(q, k, v, **options):
        calls.append((q.shape, k.shape, options["site"]))
        return attention.chunked_sdpa(q, k, v, **options)

    # Isolate process-wide plugin registration for the other tests.
    monkeypatch.setattr(attention, "_BACKENDS", dict(attention._BACKENDS))
    tk.register_attention_backend("test_rows", backend)
    kwargs = small_config(name)
    make = tk.AutoModelForTabClassification.from_name
    device = os.getenv("TEST_TAB_DEVICE", "cpu")
    native = make(name, interface="native", **kwargs).to(device)
    custom = make(
        name,
        interface="native",
        **kwargs,
        attention_backend="test_rows",
        attention_chunk_size=2,
    ).to(device)
    custom.load_state_dict(native.state_dict())
    batch = tk.TabBatch.from_tasks([episode("classification")])
    x = native.batch_loss(batch)
    y = custom.batch_loss(batch)
    torch.testing.assert_close(x, y, atol=2e-5, rtol=2e-5)
    x.backward()
    y.backward()
    for p, q in zip(native.parameters(), custom.parameters(), strict=True):
        if p.grad is not None:
            torch.testing.assert_close(p.grad, q.grad, atol=3e-5, rtol=3e-4)
    assert calls and all(
        k[-2] == 36 + kwargs.get("num_thinking_rows", 0)
        and site == tk.model_info(name)["native"]["attention_site"]
        for _, k, site in calls
    )


@pytest.mark.parametrize("name", ["Kumo-Tabular-Small", "TabICL", "TabICLv2"])
def test_attention_groups_dispatch_and_reload(name, tmp_path):
    from tabkit.nn.attention import record_attention_backends

    groups = tk.model_info(name)["native"]["attention_groups"]
    factory = tk.AutoModelForTabClassification
    cfg = tk.AutoConfig.for_model(name, interface="native", **small_config(name))
    native = factory.from_config(cfg).eval()
    native.save_pretrained(tmp_path)
    selected = {"row_embedding": "chunked_sdpa", "icl": "sdpa"}
    switched = factory.from_pretrained(
        tmp_path, attention_backend=selected, attention_chunk_size=2
    )
    switched.save_pretrained(tmp_path)
    restored = factory.from_pretrained(tmp_path).eval()
    assert restored.config.attention_backend == selected

    batch = tk.TabBatch.from_tasks([episode("classification", n=11, q=3)])
    with torch.no_grad():
        (expected,) = native.forward_batch(batch)
        with record_attention_backends() as calls:
            (actual,) = restored.forward_batch(batch)
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-5)
    assert calls == {
        (site, selected[group]) for group, sites in groups.items() for site in sites
    }
    partial = factory.from_pretrained(
        tmp_path, attention_backend={"row_embedding": "chunked_sdpa"}
    ).eval()
    with torch.no_grad(), record_attention_backends() as calls:
        partial.forward_batch(batch)
    expected_calls = {(site, "chunked_sdpa") for site in groups["row_embedding"]}
    expected_calls.add((groups["icl"][0], "sdpa"))
    assert calls == expected_calls
    with pytest.raises(ValueError, match="Unknown attention layer groups"):
        replace(cfg, attention_backend={"bad_group": "sdpa"})
    with pytest.raises(ValueError, match="Unknown attention backend"):
        replace(cfg, attention_backend={"icl": "unknown"})


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_tabicl_backbone_features_reconstruct_head(task):
    cfg = tk.AutoConfig.for_model("tabicl_v2", task=task, **small_config("TabICLv2"))
    backbone = tk.AutoModel.from_config(cfg)
    head = task_factory(task).from_config(cfg)
    head.load_state_dict(backbone.state_dict())
    batch = tk.TabBatch.from_tasks([episode(task)], task=task)
    (features,) = backbone.forward_batch(batch)
    (expected,) = head.forward_batch(batch)
    torch.testing.assert_close(head.network.icl_predictor.decoder(features), expected)
    with pytest.raises(ValueError, match="task head"):
        backbone.batch_loss(batch)


def summary(output, task):
    if task == "classification":
        np.testing.assert_array_equal(output.classes, ["higher", "lower"])
        np.testing.assert_allclose(output.probabilities.sum(axis=1), 1, atol=1e-5)
        return output.probabilities
    assert output.levels == (0.1, 0.5, 0.9)
    bounds = output.interval()
    assert bounds.shape == (len(output.mean), 2)
    assert np.isfinite(bounds).all() and (bounds[:, 0] <= bounds[:, 1]).all()
    return np.column_stack((output.mean, output.quantiles))


@pytest.mark.parametrize("name,prefix", CHECKPOINTS.items())
@pytest.mark.parametrize(
    "task,suffix", [("classification", "CLASSIFIER"), ("regression", "REGRESSOR")]
)
def test_released_weights(name, prefix, task, suffix, tmp_path):
    path = os.getenv(prefix + "_" + suffix)
    if not path:
        pytest.skip(f"Provide {prefix}_{suffix} checkpoint")
    factory = task_factory(task)
    device = os.getenv("TEST_TAB_DEVICE", "cpu")
    # Compare query batch sizes at fixed precision. AMP may choose different kernels by shape.
    precision = {"inference_precision": torch.float32} if prefix.startswith("TABPFN") else {}
    native = factory.from_native_checkpoint(name, path, device=device, **precision)
    table = episode(task)
    # The direct PyTorch call runs outside the table estimator's CUDA autocast.
    estimator = factory.from_name(
        name, device=device, weights=path, num_estimators=1, seed=native.config.seed,
        cuda_autocast=False, **precision,
    ).fit(table.x_context, table.y_context)
    if task == "classification":
        reference = estimator.predict_proba(table.x_query)
        assert reference.shape == (len(table.x_query), 2)
        np.testing.assert_array_equal(estimator.classes_, ["higher", "lower"])
    else:
        dist = estimator.predict_distribution(table.x_query)
        assert dist.mean.shape == (len(table.x_query),) and np.isfinite(dist.mean).all()
        np.testing.assert_allclose(
            dist.mean, estimator.predict(table.x_query), atol=1e-4, rtol=1e-4
        )
        reference = summary(dist, task)
        if prefix == "TABICL":
            with native.prepare_support(table.x_context, table.y_context) as support:
                expected_q = support.predict(
                    table.x_query, output_type="quantiles", alphas=list(dist.levels)
                )
            np.testing.assert_allclose(dist.quantiles, expected_q, atol=2e-4, rtol=2e-4)
    if name == "TabICLv2":
        backbone = tk.AutoModel.from_native_checkpoint(name, path, device=device)
        assert backbone.config.task == task
    for backend in tk.model_info(name)["native"]["attention_backends"]:
        model = (
            native
            if backend == "native"
            else factory.from_native_checkpoint(
                name, path, device=device, attention_backend=backend, attention_chunk_size=7, **precision
            )
        )
        output = summary(model.predict(table), task)
        np.testing.assert_allclose(output, reference, atol=2e-4, rtol=2e-4)
        cache_options = {"cache_content": "kv"} if name in ("TabICLv2", "Kumo-Tabular-Small", "Inpriora") else {}
        with model.prepare_context(table.x_context, table.y_context, **cache_options) as ctx:
            assert ctx.kind == "kv" and ctx.cache_bytes > 0
            assert any(
                t.component == "row_attention" and t.layer == 0 and t.members == (0,)
                for t in ctx.cache_info().tensors
            )
            for part in (slice(0, 2), slice(2, None)):
                actual = summary(ctx.predict(table.x_query.iloc[part]), task)
                np.testing.assert_allclose(actual, reference[part], atol=2e-4, rtol=2e-4)

    native.save_pretrained(tmp_path)
    restored = factory.from_pretrained(tmp_path, device=device)
    np.testing.assert_allclose(
        summary(restored.predict(table), task), reference, atol=2e-4, rtol=2e-4
    )
    if task == "classification":
        other_targets = np.where(table.y_context == "lower", "b", "a")
    else:
        other_targets = 2 * table.y_context + 10
    with (
        restored.prepare_context(table.x_context, table.y_context) as ctx,
        restored.prepare_context(table.x_context, other_targets) as other,
    ):
        ctx.offload()
        second = other.predict(table.x_query)
        assert ctx.cache_info().status == "offloaded"
        if task == "classification":
            np.testing.assert_array_equal(second.classes, ["a", "b"])
        else:
            assert second.mean.mean() > reference[:, 0].mean() + 5
        ctx.prefetch()
        np.testing.assert_allclose(
            summary(ctx.predict(table.x_query), task), reference, atol=2e-4, rtol=2e-4
        )


@pytest.mark.parametrize(
    "name,path",
    [
        ("Causilo", "feature_embedding.projection"),
        ("TabAbax", "col_embedder.in_linear.projection"),
        ("Inpriora", "column_stage.value_embedding.rank_linear"),
        ("Inpriora", "column_stage.value_embedding.output"),
        ("Inpriora", "fusion_gate"),
        ("Seldon-Mini", "icl_predictor.tf_icl.blocks.0.attn.out_proj"),
        ("TabPFN-3.5", "x_embed.metadata_linear"),
    ],
)
@torch.no_grad()
def test_projection_can_be_wrapped_without_exposing_weights(name, path):
    head = tk.AutoModelForTabClassification.from_name(
        name, interface="native", **small_config(name)
    ).eval()
    x = torch.randn(1, 19, 5)
    y = torch.arange(16)[None] % 3
    expected = head.forward_tables(x, y)

    projection = head.network.get_submodule(path)
    wrapper = torch.nn.Sequential(projection)
    head.network.set_submodule(path, wrapper)
    calls = []
    with wrapper.register_forward_hook(lambda *args: calls.append(1)):
        actual = head.forward_tables(x, y)
    assert calls
    torch.testing.assert_close(actual, expected)

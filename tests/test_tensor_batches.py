"""Tensor inputs to raw tasks, encoded batches and supervised adaptation."""

import os

import numpy as np
import pandas as pd
import pytest
import torch
from tiny_models import small_icl_architecture, task_factory

import tabkit as tk

DEVICE = torch.device(os.getenv("TEST_TAB_DEVICE", "cpu"))


@pytest.mark.parametrize("step", ["ordinal", "frequency", "one_hot"])
def test_numeric_category_steps_stay_on_device(step, monkeypatch):
    from tabkit.preprocessing.columns import InputColumns
    from tabkit.task import TabSchema

    # Distinct integer categories that would collide in a floating point dictionary.
    ids = torch.tensor([4, 3, 4, 5, 3, 7, 4], device=DEVICE) + 2**56
    missing = torch.tensor([0, 0, 0, 1, 0, 0, 1], device=DEVICE, dtype=torch.bool)
    table = tk.TabTensor.from_columns(
        {"key": ids}, categorical_columns=("key",), missing_masks={"key": missing},
    )
    support, query = table[:4], table[4:]
    schema, _ = TabSchema.fit(support, preserve_tensor=True)

    def forbidden(*args, **kwargs):
        pytest.fail("Unexpected host conversion of numerical categories")

    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "cpu", forbidden)
        patch.setattr(torch.Tensor, "numpy", forbidden)
        patch.setattr(tk.TabTensor, "to_pandas", forbidden)
        pipeline = tk.Sequential(step).fit(support)
        encoded = pipeline.transform(query)
        values = encoded.numeric_values(encoded.columns)
        columns = InputColumns(schema, support, DEVICE, count_min_cardinality=1)
        _, codes = columns(query, DEVICE)
    expected = {
        "ordinal": [[0], [-1], [-1]],
        "frequency": [[0.25], [0], [0]],
        "one_hot": [[1, 0], [0, 0], [0, 0]],
    }
    torch.testing.assert_close(values, values.new_tensor(expected[step]))
    torch.testing.assert_close(codes[:, -1], codes.new_tensor([0, -1, -1]))
    torch.testing.assert_close(codes[:, 0], codes.new_ones(3).log1p())
    assert values.device == codes.device == ids.device


@pytest.mark.parametrize("source,target", [(torch.int32, torch.int64), (torch.float64, torch.float32)])
def test_category_alignment_widens_on_device(monkeypatch, source, target):
    def table(values, dtype):
        data = torch.tensor(values, device=DEVICE, dtype=dtype)
        return tk.TabTensor.from_columns({"c": data}, categorical_columns=("c",))

    support = table([4, 2, 2], source)
    query = table([2, 4, 9], target)
    levels, _ = support.category_histogram("c")
    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "cpu", lambda *_: pytest.fail("unexpected host conversion"))
        codes = query.category_codes("c", levels)
        # An unsorted pandas vocabulary retains its declared order on the device.
        declared = pd.Index([4, 2] if source == torch.int32 else [4.0, 2.0])
        matrix = query.category_matrix({"c": declared})
        episode = support.episode_codes("c", query)
    torch.testing.assert_close(codes, codes.new_tensor([0, 1, -1]))
    torch.testing.assert_close(matrix, codes.new_tensor([[1], [0], [-1]]))
    torch.testing.assert_close(episode, codes.new_tensor([0, 1, 1, 1, 0, -1]))


def test_target_pipeline_fits_support_and_inverts_after_pooling(monkeypatch):
    target = tk.Sequential("log1p", "standard")
    processor, decoder = tk.ProcessingRecipe(target=target).for_episode()
    x = torch.zeros(5, 1, device=DEVICE)
    y = torch.tensor([0., 3., 15., 1., 7.], device=DEVICE, requires_grad=True)
    table = tk.TabTask(x[:3], y[:3], x[3:], y_query=y[3:])

    def forbidden(*args, **kwargs):
        pytest.fail("Regression transforms must preserve the tensor graph")

    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "cpu", forbidden)
        patch.setattr(torch.Tensor, "numpy", forbidden)
        ref = target.fit_transform(y[:3])
        episode = processor.encode(table, task="regression")
        restored = decoder.decode_target(episode)
        members = [tk.TabModelOutput(episode.y_context[i:i + 1], "mean") for i in (0, 2)]
        pooled = decoder.pool(members, (episode, episode))
    assert pooled.metadata.target_space == "original"
    torch.testing.assert_close(episode.y_context, ref)
    torch.testing.assert_close(episode.y_query, target.transform(y[3:]))
    torch.testing.assert_close(target.inverse_transform(ref), y[:3])
    torch.testing.assert_close(restored, y[3:])
    torch.testing.assert_close(pooled.scores, y.new_tensor([3.0]))
    restored.sum().backward()
    torch.testing.assert_close(y.grad, y.new_tensor([0, 0, 0, 1, 1]), atol=1e-5, rtol=1e-5)
    moved = episode.to("cpu")
    torch.testing.assert_close(decoder.decode_target(moved), y[3:].cpu())
    with pytest.raises(ValueError, match="greater than -1"):
        target.transform(y.new_tensor([-1.0]))
    with pytest.raises(ValueError, match="regression"):
        processor.encode(table, task="classification")


def test_tensor_categories_and_label_ids_stay_on_device(monkeypatch):
    x = torch.tensor(
        [[1, 8], [float("nan"), 7], [5, 8], [7, float("nan")],
         [float("inf"), 9], [17, 7], [-4, float("nan")]],
        device=DEVICE, requires_grad=True,
    )
    y = torch.tensor([100, -3, -3, 100, -3, 100, -3], device=DEVICE)

    def encode(y):
        t = tk.TabTask(x[:4], y[:4, None], x[4:], (1,), y[4:])
        return tk.TabBatch.from_tasks([t]).episodes[0]

    def forbidden(*args, **kwargs):
        pytest.fail("Unexpected host conversion during tensor encoding")

    with monkeypatch.context() as patch:
        patch.setattr(tk.TabTensor, "to_pandas", forbidden)
        patch.setattr(torch.Tensor, "cpu", forbidden)
        patch.setattr(torch.Tensor, "numpy", forbidden)
        episode = encode(y)
    assert episode.x.device == episode.y_context.device == episode.y_query.device == x.device
    assert episode.classes == (-3, 100)
    assert episode.y_context.tolist() == [1, 0, 0, 1] and episode.y_query.tolist() == [0, 1, 0]
    assert episode.categorical.tolist() == [False, True]
    assert episode.x[:, 1].tolist() == [0, 1, 0, -1, -1, 1, -1]
    assert episode.x[:, 0].tolist() == [1, 5, 5, 7, 5, 17, -4]
    episode.x.sum().backward()
    assert x.grad[:, 0].tolist() == [1, 0, 3, 1, 0, 1, 1]
    assert x.grad[:, 1].count_nonzero() == 0
    with pytest.raises(ValueError, match="absent"):
        encode(y.index_fill(0, y.new_tensor([4]), 777))


def test_regression_targets_and_raw_feature_gradients():
    x = torch.randn(8, 3, device=DEVICE, requires_grad=True)
    y = torch.arange(8.0, device=DEVICE, requires_grad=True)
    task = tk.TabTask(x[:5], y[:5], x[5:], y_query=y[5:, None])
    batch = tk.TabBatch.from_tasks([task], task="regression").to(DEVICE)
    ep, = batch.episodes
    assert ep.classes == ()
    expected = (y - y[:5].mean()) / y[:5].std(correction=0)
    torch.testing.assert_close(torch.cat((ep.y_context, ep.y_query)), expected)
    (ep.y_query.sum() + ep.x.square().sum()).backward()
    assert torch.isfinite(y.grad).all() and y.grad[5:].abs().min() > 0
    torch.testing.assert_close(x.grad, 2 * x)
    query_only = tk.TabTask(x[:5], y[:5].detach(), x[5:], y_query=y[5:])
    out = tk.TabBatch.from_tasks([query_only], task="regression").episodes[0]
    assert out.y_query.requires_grad


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_encoded_tensor_batches_match_forward_and_support_training(task):
    x = torch.randn(2, 10, 3, device=DEVICE, requires_grad=True)
    mask = torch.tensor([False, True, False], device=DEVICE)
    y = torch.arange(10, device=DEVICE)[None] % torch.tensor([[2], [3]], device=DEVICE)
    if task == "regression":
        y = y.float()
    batch = tk.TabBatch.from_tensors(x, y[:, :7], y_query=y[:, 7:], categorical_mask=mask, task=task)
    assert batch.episodes[0].x.data_ptr() == x.data_ptr()
    assert batch.episodes[1].classes == ((0, 1, 2) if task == "classification" else ())
    # Nonzero residual projections let the input receive gradients before the first step.
    config = tk.TabICLV2Config(task=task, architecture=small_icl_architecture(zero_init=False))
    factory = task_factory(task)
    head = factory.from_config(config).to(DEVICE).eval()
    outputs = head.forward_batch(batch)
    for i, output in enumerate(outputs):
        expected = head.forward_tables(x[i:i + 1], y[i:i + 1, :7], mask[None])
        torch.testing.assert_close(output, expected[0])
    head.batch_loss(batch).backward()
    assert torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0
    moved = batch.to("cpu", non_blocking=False)
    assert moved.episodes[0].y_query.device.type == "cpu"
    single = tk.TabBatch.from_tensors(x[0], y[0, :7], categorical_mask=mask, task=task)
    prediction = tk.Trainer(head).predict([single])
    assert prediction.metrics == {} and prediction.label_ids is None
    assert prediction.predictions[0].shape[0] == 3
    labeled = tk.Trainer(head).predict([batch])
    assert labeled.metrics["test/loss"] == pytest.approx(head.batch_loss(batch).item())
    assert tk.Trainer(head, train_dataset=[batch]).train().steps == 1


def test_tensor_batch_checks():
    x = torch.randn(5, 2)
    y = torch.tensor([0, 1, 0])
    with pytest.raises(ValueError, match="contiguous"):
        tk.TabBatch.from_tensors(x, y * 2)
    with pytest.raises(ValueError, match="absent"):
        tk.TabBatch.from_tensors(x, y, y_query=torch.tensor([0, 2]))
    with pytest.raises(ValueError, match="y_query"):
        tk.TabBatch.from_tensors(x, y, y_query=y)
    with pytest.raises(ValueError, match="categorical_mask"):
        tk.TabBatch.from_tensors(x, y, categorical_mask=torch.ones(2))


def test_tensor_index_retains_support_boundaries_and_nulls():
    frame = pd.DataFrame({"kind": ["x", None, "y", "x", None]}, index=list("abcde"))
    table = tk.TabTensor.from_pandas(frame, support_rows=3, device=DEVICE)
    for rows in ([2, 1, 1, 3], [True, False, True, False, True]):
        selected = table[torch.tensor(rows, device=DEVICE)]
        assert selected.support_rows == (3 if len(rows) == 4 else 2)
        pd.testing.assert_frame_equal(selected.to_pandas(), frame.iloc[rows])
    with pytest.raises(ValueError, match="precede"):
        table[torch.tensor([4, 1], device=DEVICE)]


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_tensor_finetuning_splits_match_numpy(task):
    x = np.random.default_rng(23).normal(size=(26, 3))
    y = np.array([0, 1] * 12 + [0, 2]) if task == "classification" else x[:, 0]
    options = dict(task=task, max_rows=12, num_estimators=2, seed=7)
    reference = tk.training_batches(x, y, **options)
    features = torch.tensor(x, device=DEVICE, requires_grad=True)
    batches = tk.training_batches(features, torch.tensor(y, device=DEVICE), **options)
    for batch, expected in zip(batches, reference, strict=True):
        for ep, other in zip(batch.episodes, expected.episodes, strict=True):
            assert ep.classes == other.classes and ep.x.device == features.device
            assert ep.x.requires_grad
            for key in ("x", "y_context", "categorical", "y_query"):
                torch.testing.assert_close(getattr(ep, key).cpu(), getattr(other, key))


def test_mixed_dataframe_and_tensor_preserve_query_graph_and_column_order(monkeypatch):
    support = pd.DataFrame({"a": [1, 2, 3], "b": [8, 6, 8]})
    raw = torch.tensor([[6.0, 4.0], [7.0, 5.0]], device=DEVICE, requires_grad=True)
    query = tk.TabTensor.from_tensor(raw, columns=("b", "a"))
    task = tk.TabTask(support, ["x", "y", "x"], query, categorical_columns=("b",))
    monkeypatch.setattr(tk.TabTensor, "to_pandas", lambda _: pytest.fail("Unexpected decoding"))
    ep, = tk.TabBatch.from_tasks([task]).episodes
    assert ep.x.device == raw.device
    assert ep.x[-2:].tolist() == [[4.0, 1.0], [5.0, -1.0]]
    ep.x.sum().backward()
    assert raw.grad.tolist() == [[0.0, 1.0], [0.0, 1.0]]


def test_typed_columns_align_dictionaries_and_nullable_values_on_device(monkeypatch):
    x = torch.tensor([1.0, 3.0, 5.0], device=DEVICE, requires_grad=True)
    mask = torch.tensor([False, True, False], device=DEVICE)
    support = tk.TabTensor.from_columns(
        {"x": x, "count": torch.arange(3, device=DEVICE), "group": torch.tensor([1, 0, 1], device=DEVICE)},
        missing_masks={"count": mask}, vocabularies={"group": ["a", "b", "unused"]},
    )
    query = tk.TabTensor.from_columns(
        {"group": torch.tensor([0, 1, -1], device=DEVICE), "count": torch.arange(3, device=DEVICE), "x": x},
        vocabularies={"group": ["unused", "a"]},
    )
    assert torch.equal(support.missing_mask()[:, 1], mask)
    assert str(support.to_pandas()["count"].dtype) == "Int64"
    assert query.missing_mask()[:, 0].tolist() == [False, False, True]

    def forbidden(*args, **kwargs):
        pytest.fail("Unexpected host conversion")

    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "cpu", forbidden)
        patch.setattr(tk.TabTensor, "to_pandas", forbidden)
        table = tk.TabTask(support, torch.tensor([0, 1, 0], device=DEVICE), query)
        episode = tk.TabProcessor().encode(table)
    assert episode.x[:, 1].tolist() == [0, 1, 2, 0, 1, 2]
    assert episode.x[:, 2].tolist() == [0, 1, 0, -1, 1, -1]
    episode.x.sum().backward()
    torch.testing.assert_close(x.grad, torch.full_like(x, 2))
    with pytest.raises(ValueError, match="vocabulary"):
        tk.TabTensor.from_columns({"c": torch.tensor([1])}, vocabularies={"c": ["a"]})


def test_streaming_typed_chunks_align_labels_without_decoding(monkeypatch):
    frame = pd.DataFrame(
        {
            "cat": pd.Categorical(["a", "b", None, "b", "c", "a", "a", "d", "c"] * 4),
            "text": ["x", None, "y", np.nan] * 9,
            "time": pd.date_range("2026-10-24", periods=36, freq="h", tz="Europe/Paris"),
            "id": pd.array([2**55 + i if i % 7 else None for i in range(36)], dtype="Int64"),
        },
        index=np.arange(36) % 4,
    )
    y = np.arange(len(frame)) % 3

    def chunks():
        for i in range(0, len(frame), 5):
            part = frame.iloc[i : i + 5].copy()
            part["cat"] = part.cat.cat.remove_unused_categories()
            if i % 2:
                part["cat"] = part.cat.cat.reorder_categories(part.cat.cat.categories[::-1])
            yield tk.TabTensor.from_pandas(part, device=DEVICE), y[i : i + 5]

    with monkeypatch.context() as patch:
        patch.setattr(tk.TabTensor, "to_pandas", lambda *_: pytest.fail("decoded stream"))
        patch.setattr(tk.TabTensor, "series", lambda *_: pytest.fail("decoded column"))
        result = tk.StratifiedContext(19, seed=7).sample_stream(chunks())
        table = result.X
        assert table.device.type == DEVICE.type
        picked = tk.RecentContext(3, time_column="time").fit(table, result.y)
        np.testing.assert_array_equal(picked.select(), [16, 17, 18])
    expected = frame.iloc[result.indices].copy()
    expected["cat"] = expected.cat.cat.remove_unused_categories()
    pd.testing.assert_frame_equal(table.to_pandas(), expected, check_categorical=False)
    np.testing.assert_array_equal(result.y, y[result.indices])


def test_tensor_row_concat_masks_gradients_and_dense_views():
    x = torch.randn(4, 5, device=DEVICE, requires_grad=True)
    a, b = x[:2], x[2:]
    dense = tk.TabTensor.concat_rows([tk.TabTensor.from_tensor(t) for t in (a, b)])
    view = dense.select_columns([1, 2, 3]).numeric_values([2, 3])
    assert view.untyped_storage().data_ptr() == dense.dense()[0].untyped_storage().data_ptr()
    sample = tk.RandomContext(2, seed=9).sample_stream([(dense, np.arange(4))])
    assert sample.X.device == x.device and not sample.X.requires_grad
    repeats = dense.numeric_values([4, 0, 4], dtype=torch.float64)
    torch.testing.assert_close(repeats, x[:, [4, 0, 4]].double())
    (view.sum() + repeats.sum()).backward()
    torch.testing.assert_close(x.grad, x.new_tensor([1, 0, 1, 1, 2]).expand_as(x))

    left = tk.TabTensor.from_columns({"x": a[:, 0]})
    mask = torch.tensor([True, False], device=x.device)
    right = tk.TabTensor.from_columns({"x": b[:, 0]}, missing_masks={"x": mask})
    mixed = tk.TabTensor.concat_rows((left, right))
    torch.testing.assert_close(mixed.missing_mask().flatten(), mask.new_tensor([0, 0, 1, 0]))
    with pytest.raises(ValueError, match="missing"):
        tk.RecentContext(2, time_column="x").fit(mixed, [0, 1, 0, 1])
    with pytest.raises(ValueError, match="columns"):
        tk.TabTensor.concat_rows([left, right.rename_columns(["other"])])
    joint = tk.TabTensor.from_pandas(pd.DataFrame({"x": [1, 2]}), support_rows=1)
    with pytest.raises(ValueError, match="queries"):
        tk.TabTensor.concat_rows([joint, joint])


@pytest.mark.parametrize("method", ["identity", "robust", "power", "rank_gaussian"])
def test_sklearn_tensor_replay_preserves_query_device_and_imputation(method, monkeypatch):
    from tabkit.preprocessing.transforms import ArrayNumericalView

    policy = tk.PreprocessingConfig(transforms=(method,), backend="sklearn")
    support = torch.randn(
        1024, 3, device=DEVICE, generator=torch.Generator(device=DEVICE).manual_seed(3)
    )
    support[::23, 0] = torch.nan
    support[:, 1] = (support[:, 1] > 0).float()
    view = ArrayNumericalView(support, method, policy, seed=1)
    query = support[:12].clone()
    query[2, 1] = torch.inf
    expected = view.transform(query.cpu().numpy())
    with monkeypatch.context() as patch:

        def forbidden(*args, **kwargs):
            pytest.fail("Query returned to the host")

        patch.setattr(torch.Tensor, "cpu", forbidden)
        patch.setattr(torch.Tensor, "numpy", forbidden)
        if query.is_cuda:
            with torch.no_grad():
                result = view.transform_tensor(query)
        query.requires_grad_()
        training = view.transform_tensor(query)
        training.sum().backward()
    if query.is_cuda:
        torch.testing.assert_close(result, training.detach())
    assert training.device == query.device and query.grad.isfinite().all()
    np.testing.assert_allclose(training.detach().cpu().numpy(), expected, atol=1e-6)


def test_recent_tensor_rows_preserve_integer_precision_and_ties(monkeypatch):
    times = torch.tensor([3, 1, 4, 3, 1], device=DEVICE) + 2**56
    table = tk.TabTensor.from_columns({"time": times})
    monkeypatch.setattr(tk.TabTensor, "series", lambda *_: pytest.fail("decoded clock column"))
    selected = tk.RecentContext(3, time_column="time").fit(table, [0, 1, 0, 1, 0])
    np.testing.assert_array_equal(selected.select(), [0, 3, 2])

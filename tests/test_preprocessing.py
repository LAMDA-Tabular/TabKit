"""Shared tensor transforms and ensemble processing."""

import numpy as np
import pandas as pd
import pytest
import torch

from tabkit.preprocessing.numerical import rank_gaussian, rank_gaussian_knots
from tabkit.task import TabSchema


def test_schema_alignment():
    frame = pd.DataFrame({"b": [1], "a": ["cat"]})
    schema, _ = TabSchema.fit(frame)
    assert schema.categorical == ("a",)
    assert schema.align(frame[["a", "b"]]).equals(frame)
    with pytest.raises(ValueError, match="columns"):
        schema.align(frame[["a"]])


def test_positional_mixed_columns():
    x = np.array([[2, "red"], [5, "blue"]], dtype=object)
    schema, _ = TabSchema.fit(x)
    assert schema.categorical == (1,)
    assert schema.align(x).iloc[:, 0].dtype.kind in "iu"
    assert TabSchema.fit(x, categorical_columns=(0, 1))[0].categorical == (0, 1)


@pytest.mark.parametrize("method", ["standardize", "robust", "rank_gaussian", "power"])
def test_numeric_processor_fits_only_support_and_preserves_mixed_table(method, monkeypatch):
    import tabkit as tk

    frame = pd.DataFrame({
        "n": pd.array([-2, 1, None, 4, 1, 1000, None], dtype="Int64"),
        "cat": ["a", "a", "b", None, "b", "new", "a"],
    }, index=np.arange(10, 17))
    steps = ("impute_median", method)
    expected = tk.Sequential(*steps).fit(frame[:5]).transform(frame)
    joint = tk.TabTensor.from_pandas(frame, support_rows=5)
    monkeypatch.setattr(tk.TabTensor, "to_pandas", lambda *_: pytest.fail("decoded table"))
    pipeline = tk.Sequential(*steps)
    actual = pipeline.fit_transform(joint)
    assert actual.device == joint.device and actual.support_rows == 5
    assert actual.index.equals(frame.index) and actual.columns == ("n", "cat")
    assert actual.types["cat"] == "categorical"
    torch.testing.assert_close(
        actual.numeric_values(["n"]).flatten(), torch.as_tensor(expected.n.values).float()
    )
    query = frame.iloc[5:][["cat", "n"]]
    np.testing.assert_allclose(pipeline.transform(query).n, expected.n.iloc[5:])
    if method == "standardize":
        assert actual.numeric_values(["n"])[5].item() > 100


@pytest.mark.parametrize("preserve_missing", [False, True])
def test_ordinal_support_decodes_mixed_tensor_once(monkeypatch, preserve_missing):
    from tabkit import TabTensor
    from tabkit.preprocessing.sklearn import TransformToNumerical

    frame = pd.DataFrame({"n": [1.0, np.nan, 3.0], "cat": ["A", "B", np.nan]})
    table = TabTensor.from_pandas(frame)
    seen = []
    read = TabTensor.host_array

    def counted(self, *args):
        seen.append(self.shape)
        return read(self, *args)

    monkeypatch.setattr(TabTensor, "host_array", counted)
    encoder = TransformToNumerical(preserve_missing=preserve_missing)
    support = encoder.fit_transform(table)
    assert seen == [table.shape]
    assert encoder.categorical_mask_.tolist() == [True, False]
    dense = TransformToNumerical(preserve_missing=preserve_missing)
    dense.fit(support)
    assert dense.categorical_mask_.tolist() == [False, False]
    assert support[0].tolist() == [0.0, 1.0]
    query = encoder.transform(TabTensor.from_pandas(pd.DataFrame({"n": [np.nan], "cat": ["C"]})))
    if preserve_missing:
        assert np.isnan(query).all()
    else:
        np.testing.assert_array_equal(query, [[-1.0, 2.0]])


def test_support_frequency_features_follow_sorted_codes_and_missing_bin():
    from tabkit import TabTensor
    from tabkit.preprocessing.columns import InputColumns

    support = pd.DataFrame({
        "c": pd.Categorical(["b", "b", "a", None, "b", "a"], categories=["b", "x", "a"])
    })
    query = pd.DataFrame({"c": ["a", "b", "x", None]})
    schema, _ = TabSchema.fit(support)
    for frame in (support, TabTensor.from_pandas(support)):
        columns = InputColumns(schema, frame, "cpu", count_min_cardinality=1)
        _, encoded = columns(TabTensor.from_pandas(query), "cpu")
        assert encoded[:, 1].tolist() == [0, 1, -1, -1]
        torch.testing.assert_close(encoded[:, 0], torch.tensor([2.0, 3.0, 1.0, 1.0]).log1p().double())


def test_rank_gaussian_ties_limits_and_missing_columns():
    context = torch.tensor([[0, 0, 2, 4, torch.nan], [torch.nan] * 5])
    values, ranks = rank_gaussian_knots(context, max_knots=3)
    query = torch.tensor([[-torch.inf, 1, torch.inf, torch.nan]]).expand(2, -1)
    actual = rank_gaussian(query, values, ranks)
    # Mid-ranks for 0, 2 and 4 are 1/4, 5/8 and 7/8 on the finite context.
    expected = torch.special.ndtri(torch.tensor([0.25, 0.4375, 0.875, torch.nan]))
    torch.testing.assert_close(actual[0], expected, equal_nan=True)
    assert actual[1].isnan().all()


def test_batched_rank_transform_matches_per_column_interpolation(monkeypatch):
    from tabkit.preprocessing import numerical
    from tabkit.preprocessing.transforms import NumericalTransform

    # Force both column batches during fit and row batches during prediction.
    monkeypatch.setattr(numerical, "_RANK_BATCH_CELLS", 64)
    x = torch.randn(
        23, 9, dtype=torch.float64, generator=torch.Generator().manual_seed(4)
    )
    x[:, 0] = torch.nan
    x[:, 1] = 2
    x[:, 2] = x[:, 2].round()
    x[::3, 3] = torch.nan
    query = x[::2] * 3
    current = NumericalTransform(x, "rank_gaussian")
    columns = []
    for support, values in zip(
        current.standardize(x).mT, current.standardize(query).mT, strict=True
    ):
        knots, probabilities = rank_gaussian_knots(support, max_knots=8192)
        columns.append(rank_gaussian(values, knots, probabilities))
    expected = numerical.sigma_clip(
        torch.stack(columns, dim=1), current.lower, current.upper
    )
    torch.testing.assert_close(current(query), expected, rtol=0, atol=0, equal_nan=True)
    assert current(query[:0]).shape == (0, x.size(1))


def test_numeric_gradients_at_zero_and_duplicate_knots():
    from tabkit.preprocessing.numerical import soft_clip
    from tabkit.preprocessing.power import yeo_johnson_transform
    from tabkit.preprocessing.transforms import NumericalTransform

    x = torch.tensor([[-0.3, 0., 0.5]], dtype=torch.float64, requires_grad=True)
    exponents = x.new_tensor([2., 1., 0.])
    for fn in (lambda z: soft_clip(z, 3), lambda z: yeo_johnson_transform(z, exponents)):
        assert torch.autograd.gradcheck(fn, (x,))
    support = torch.tensor([[0.], [0.], [1.], [2.], [2.]])
    query = torch.tensor([[0.], [0.5], [2.], [torch.nan]], requires_grad=True)
    for name in ("power", "robust", "rank_gaussian"):
        view = NumericalTransform(support, name)
        values = view(query)
        torch.testing.assert_close(values, view(query.detach()), equal_nan=True)
        grad, = torch.autograd.grad(values.nansum(), query)
        assert grad.isfinite().all() and grad[1] > 0 and grad[-1] == 0


def test_rank_interpolation_gradients_across_row_batches():
    from tabkit.preprocessing.numerical import apply_rank_gaussian

    x = torch.arange(48, dtype=torch.float32).reshape(12, 4)
    query = (x[:7] + 0.5).requires_grad_()
    grids = rank_gaussian_knots(x.mT, max_knots=12)
    expected = rank_gaussian(query.mT, *grids)
    actual = apply_rank_gaussian(query, *grids, row_batch_size=2)
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), query)[0],
        torch.autograd.grad(expected.sum(), query)[0],
    )


def test_seeded_member_views_keep_release_patterns_and_method_order():
    from random import Random
    from tabkit.preprocessing.ensemble import grouped_member_views

    transforms = ["power", "none"]
    for order in (dict.fromkeys, set):
        groups, features, labels = grouped_member_views(
            n_features=3,
            n_classes=2,
            feature_shuffle="latin",
            class_shuffle="shift",
            seed=4,
            rng=Random(4),
            transforms=transforms,
            count=5,
            preprocessing=None,
            method_order=order,
        )
        assert list(groups) == list(order(transforms))
        assert groups["power"] == [
            ([2, 1, 0], [1, 0]),
            ([1, 0, 2], [1, 0]),
            ([1, 0, 2], [0, 1]),
        ]
        assert groups["none"] == groups["power"][:2]
        for name, pairs in groups.items():
            assert list(zip(features[name], labels[name], strict=True)) == pairs


@pytest.mark.parametrize("threads", [2, 32])
def test_column_selection_preserves_values_layout_and_cast(monkeypatch, threads):
    from tabkit.preprocessing import column_ops, gather_columns

    monkeypatch.setattr(torch, "get_num_threads", lambda: threads)
    monkeypatch.setattr(column_ops, "_SERIAL_CELLS", 12)
    monkeypatch.setattr(column_ops, "_PARALLEL_BYTES", 96)
    x = np.asfortranarray(np.arange(60.0).reshape(10, 6))
    x[3, 1] = np.nan
    order = np.array([4, 1, 4, 2])[::-1]
    actual = gather_columns(x, order, np.float32)
    assert actual.dtype == np.float32 and actual.flags.c_contiguous
    np.testing.assert_array_equal(actual, x[:, order])
    out = np.full((10, 8), -1.0, dtype=np.float32)
    gather_columns(x, order, out=out[:, 1:7], columns=[3, 4, 1, 2])
    np.testing.assert_array_equal(out[:, [4, 5, 2, 3]], actual)
    assert (out[:, [0, 1, 6, 7]] == -1).all()
    x.flags.writeable = False
    selected = gather_columns(x, order, order="F")
    assert selected.flags.f_contiguous and not np.shares_memory(x, selected)
    np.testing.assert_array_equal(selected, x[:, order])
    assert gather_columns(x, []).shape == (len(x), 0)


def test_column_selection_keeps_tensor_device_and_duplicate_gradients():
    from tabkit.preprocessing import gather_columns

    x = torch.arange(12.0).reshape(3, 4).requires_grad_()
    selected = gather_columns(x, [3, 1, 3], torch.float64)
    torch.testing.assert_close(selected, x[:, [3, 1, 3]].double())
    selected.sum().backward()
    torch.testing.assert_close(x.grad, torch.tensor([[0., 1., 0., 2.]]).expand_as(x))
    with pytest.raises(ValueError, match="shape"):
        gather_columns(x, [0], out=torch.empty(3, 2))


def test_member_arrays_preserve_cell_ranks_labels_and_strides_across_blocks(
    monkeypatch,
):
    from tabkit.preprocessing import column_ops, ensemble

    monkeypatch.setattr(column_ops, "_SERIAL_CELLS", 6)
    monkeypatch.setattr(ensemble, "_PERMUTATION_BLOCK_BYTES", 24)
    features = np.arange(60, dtype=np.float32).reshape(10, 6)[::2]
    ranks = features.astype(np.float64) / 60
    labels = np.array([2, 0, 1, 2, 1])
    orders = ([3, 0, 3], [5, 1, 2])
    classes = ([2, 0, 1], [1, 2, 0])
    xs, ys, rs = ensemble.member_arrays(
        features, orders, targets=labels, class_orders=classes, ranks=ranks
    )
    for actual, source in ((xs, features), (rs, ranks)):
        reference = np.stack([source[:, order] for order in orders])
        np.testing.assert_array_equal(actual, reference)
        assert actual.strides == reference.strides
    np.testing.assert_array_equal(ys, [np.asarray(order)[labels] for order in classes])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_batched_yeo_johnson_matches_release_on_sparse_and_skewed_columns(dtype, monkeypatch):
    from tabkit.preprocessing.sklearn import BatchedYeoJohnson, PreprocessingPipeline

    rng = np.random.default_rng(12)
    x = np.column_stack((
        rng.normal(size=512), rng.lognormal(sigma=2, size=512),
        np.arange(512) % 97 == 0, np.ones(512), rng.integers(0, 7, size=512),
    )).astype(dtype)
    query = x[::17].copy()
    query[1, :2] = [-10, 100]
    monkeypatch.setattr(BatchedYeoJohnson, "_block_cells", 1024)
    reference = PreprocessingPipeline("power").fit(x)
    actual = PreprocessingPipeline("power", power_device="cpu").fit(x)
    np.testing.assert_allclose(
        actual.normalizer_.lambdas_, reference.normalizer_.lambdas_, atol=2e-5, rtol=2e-5
    )
    np.testing.assert_allclose(actual.X_transformed_, reference.X_transformed_, atol=2e-5)
    np.testing.assert_allclose(actual.transform(query), reference.transform(query), atol=2e-5)


@pytest.mark.parametrize("method", ["none", "robust", "power", "quantile", "quantile_rtdl"])
def test_tensor_replay_uses_fitted_statistics_and_tied_quantiles(method):
    from tabkit.preprocessing.sklearn import PreprocessingPipeline

    x = np.random.default_rng(7).normal(size=(1024, 3))
    x[:, 1] = np.arange(len(x)) % 3
    x[:, 2] = 1
    view = PreprocessingPipeline(method).fit(x)
    q = torch.tensor(
        [[0.2, 1, 1], [-0.3, 0, 1], [2.0, 2, 1]], requires_grad=True, dtype=torch.float64
    )
    result = view.transform_tensor(q)
    np.testing.assert_allclose(result.detach(), view.transform(q.detach().numpy()), atol=1e-6)
    grad, = torch.autograd.grad(result.sum(), q)
    assert grad.isfinite().all() and (grad[:, 0] > 0).all()


def test_shared_scaler_is_local_to_each_recipe_and_fit():
    from tabkit.models.inpriora.features.pipeline import FeaturePipeline
    from tabkit.preprocessing.sklearn import PreprocessingPipeline
    from tabkit.preprocessing.transforms import fit_array_views

    x = np.random.default_rng(17).normal(size=(48, 4))
    for factory in (PreprocessingPipeline, FeaturePipeline):
        # Fit power first to catch in-place changes to the shared input of the next view.
        views = fit_array_views(x, ("power", "none"), None, 0, release_pipeline=factory)
        scaler = views["none"].standard_scaler_
        assert views["power"].standard_scaler_ is scaler
        for name, view in views.items():
            alone = factory(name).fit(x)
            np.testing.assert_array_equal(view.X_transformed_, alone.X_transformed_)
            np.testing.assert_array_equal(view.transform(x[:3]), alone.transform(x[:3]))
        other = fit_array_views(x + 2, ("none",), None, 0, release_pipeline=factory)
        assert other["none"].standard_scaler_ is not scaler


@pytest.mark.parametrize("classification", [True, False])
def test_cross_view_batches_preserve_members_and_query_order(classification):
    from tabkit.preprocessing.grouped_views import EnsembleGenerator

    rng = np.random.default_rng(10)
    x = rng.standard_normal((30, 7))
    y = np.arange(len(x)) % 3 if classification else rng.normal(size=len(x))
    recipe = EnsembleGenerator(classification, 8, random_state=9).fit(x, y)
    for mode in ("train", "both", "test"):
        query = None if mode == "train" else x[:5]
        recipe.merge_views = False
        separate = list(recipe.batches(query, mode=mode, batch_size=8))
        assert [len(g[0]) for g in separate] == [4, 4]
        recipe.merge_views = True
        for limit, sizes in [(8, [8]), (3, [3, 3, 2])]:
            merged = list(recipe.batches(query, mode=mode, batch_size=limit))
            assert [len(g[0]) for g in merged] == sizes
            for field in (0, 3, 4):
                assert sum((g[field] for g in merged), ()) == sum((g[field] for g in separate), ())
            for field in (1, 2):
                if field == 2 and mode == "test":
                    assert all(g[field] is None for g in merged)
                else:
                    np.testing.assert_array_equal(
                        np.concatenate([g[field] for g in merged]),
                        np.concatenate([g[field] for g in separate]),
                    )


def test_kumo_reuses_fitted_views_and_restores_member_class_order():
    from tabkit import KumoConfig
    from tabkit.models.kumo.recipe import KumoRecipe
    from tabkit.preprocessing.ensemble import ordered_member_outputs

    recipe = KumoRecipe(np.arange(24.0).reshape(12, 2), np.arange(12) % 3, (),
                        KumoConfig(num_estimators=8, task="classification"), torch.device("cpu"))
    members = recipe.members
    assert members[0].numeric is members[4].numeric
    values = [torch.arange(3) + 10 * i for i in range(len(members))]
    reversed_members = list(reversed(members))
    aligned = ordered_member_outputs(
        reversed_members,
        ((pos, values[m.index]) for pos, m in enumerate(reversed_members)),
        lambda member, scores: member.align_scores(scores, 3),
    )
    for m, result in zip(members, aligned, strict=True):
        torch.testing.assert_close(result, values[m.index].roll(int(m.offset)))


@pytest.mark.parametrize("average_logits", [True, False])
def test_member_pooling_restores_missing_and_reordered_class_columns(average_logits):
    from tabkit import PostprocessingConfig
    from tabkit.postprocessing import pool_class_scores
    from tabkit.preprocessing import EnsembleMember

    first, second = (EnsembleMember(i, 0) for i in range(2))
    first.set_class_order(torch.tensor([2, 0]))
    second.set_class_order(torch.tensor([0, 2]))
    scores = torch.tensor([[1.0, 2.0], [2.0, -4.0]])
    aligned = second.align_scores(scores, 4, reference=first)
    logits = torch.stack([scores.flip(-1), aligned])
    post = PostprocessingConfig(temperature=2, average_logits=average_logits)
    probs = pool_class_scores(logits, post, reference=first, nclasses=4)
    torch.testing.assert_close(probs[:, [0, 2]], (scores / 2).softmax(-1))
    assert torch.count_nonzero(probs[:, [1, 3]]) == 0


def test_short_member_schedule_repeats_only_when_requested():
    from tabkit import PreprocessingConfig
    from tabkit.preprocessing.ensemble import member_views

    short = member_views([0], ["identity", "power"], 8, None)
    repeated = member_views(
        [0], ["identity", "power"], 8, PreprocessingConfig(repeat_short_ensemble=True)
    )
    assert repeated == short * 4 and len(repeated) == 8

"""TabPFN v2 generations, input processing, checkpoints and cache replay."""

import numpy as np
import pandas as pd
import pytest
import torch

import tabkit as tk


def test_safepower_keeps_years_distinct_in_fit_and_predict():
    from tabkit.models._tabpfn_shared.v2_preprocessing.steps.reshape_feature_distribution_step import (
        get_all_reshape_feature_distribution_preprocessors,
    )

    years = np.column_stack(
        [np.random.default_rng(seed).integers(1990, 2021, 100) for seed in range(50)]
    ).astype(float)
    transform = get_all_reshape_feature_distribution_preprocessors(len(years))[
        "safepower"
    ]
    values = transform.fit_transform(years)
    np.testing.assert_allclose(transform.transform(years[::3]), values[::3])
    np.testing.assert_allclose(values.std(0), 1.0)
    sort = np.argsort(years, axis=0)
    np.testing.assert_array_equal(
        np.diff(np.take_along_axis(values, sort, axis=0), axis=0) > 0,
        np.diff(np.take_along_axis(years, sort, axis=0), axis=0) > 0,
    )


@pytest.mark.parametrize(
    "config_name", ["TabPFNV2Config", "TabPFNV25Config", "TabPFNV26Config"]
)
def test_two_axis_block_replays_the_same_support(config_name, monkeypatch):
    config = getattr(tk, config_name)(nlayers=1)
    backbone = tk.AutoModel.from_config(config).eval()
    network = backbone.network
    norm = network.blocks[0].layernorm_mha1
    learned = config_name == "TabPFNV26Config"
    assert isinstance(norm, torch.nn.RMSNorm if learned else torch.nn.LayerNorm)
    assert ("blocks.0.layernorm_mha1.weight" in network.state_dict()) == learned
    x = torch.randn(12, 1, 7)
    y = (torch.arange(8) % 3).float()[:, None]
    with torch.inference_mode():
        # Untrained output projections start at zero. Exercise both attention paths.
        for layer in network.blocks[0].modules():
            if isinstance(layer, torch.nn.Linear) and not layer.weight.any():
                torch.nn.init.normal_(layer.weight, std=0.01)
        head = tk.AutoModelForTabClassification.from_config(config).eval()
        head.network = network
        result = head.forward_tables(
            x.transpose(0, 1),
            y.T,
            output_row_embeddings=True,
            output_hidden_states=True,
            output_feature_embeddings=True,
        )
        assert result.feature_axis == "groups"
        assert result.feature_embeddings.shape[:2] == (1, 4)
        assert (
            result.feature_embeddings.size(2)
            == (7 + config.features_per_group - 1) // config.features_per_group
        )
        torch.testing.assert_close(result.row_hidden_states[-1], result.row_embeddings)
        torch.testing.assert_close(
            result.row_embeddings,
            network(x, y, only_return_standard_out=False)["test_embeddings"].transpose(
                0, 1
            ),
        )
        joint, cache = network(x, y, return_kv_cache=True)
        cached = network(x[8:], None, kv_cache=cache, x_is_test_only=True)
        torch.testing.assert_close(cached, joint, atol=1e-5, rtol=1e-5)

        def unexpected_decoder(*args):
            pytest.fail("The embedding path must skip the output projection")

        monkeypatch.setattr(network.output_projection, "forward", unexpected_decoder)
        torch.testing.assert_close(backbone(x, y), result.row_embeddings.transpose(0, 1))


def test_v2_replay_stages_each_member_once_across_query_batches(monkeypatch):
    head = tk.AutoModelForTabClassification.from_config(
        tk.TabPFNV2Config(nlayers=1, num_estimators=3)
    ).eval()
    table = tk.TabTensor.from_tensor(
        torch.randn(38, 4, generator=torch.Generator().manual_seed(7))
    )
    with head.prepare_context(
        table[:32], np.arange(32) % 3, recipe="official", stream_from_cpu=True
    ) as ctx:
        query = table[32:]
        expected = np.concatenate(
            [ctx.predict(query[i : i + 2]).probabilities for i in range(0, 6, 2)]
        )
        (cache,) = ctx.staging_caches()
        replay = cache.iter_on
        visits = 0

        def count_groups(device):
            nonlocal visits
            for entry in replay(device):
                visits += 1
                yield entry

        monkeypatch.setattr(cache, "iter_on", count_groups)
        actual = ctx.predict(query, query_batch_size=2)
        assert visits == ctx.cache_info().transfer_groups == 3
        np.testing.assert_array_equal(actual.probabilities, expected)


@pytest.mark.parametrize("family", ["TabPFNV2Config", "TabPFNV25Config"])
def test_legacy_checkpoint_rejects_ambiguous_and_misshaped_weights(family):
    config = getattr(tk, family)(nlayers=1)
    network = tk.AutoModel.from_config(config).network
    state = network.state_dict()
    native = "blocks.0.per_sample_attention_between_features."
    legacy = "transformer_encoder.layers.0.self_attn_between_features."
    heads, width = config.nhead, config.emsize
    shape = (heads, width // heads, width)
    weights = [state.pop(native + k + "_projection.weight").reshape(shape) for k in ("q", "k", "v")]
    qkv = torch.stack(weights)
    out = state.pop(native + "out_projection.weight").T.reshape(shape)
    state[legacy + "_w_qkv"] = qkv
    state[legacy + "_w_out"] = out
    network.load_state_dict(state, strict=True)
    for key, invalid in (
        ("_w_qkv", torch.cat((qkv, qkv[:1]))),
        ("_w_qkv", qkv.reshape(3, 1, width, width)),
        ("_w_out", out.reshape(1, width, width)),
    ):
        with pytest.raises(RuntimeError, match="Invalid shape"):
            network.load_state_dict({**state, legacy + key: invalid}, strict=True)
    with pytest.raises(RuntimeError, match="Multiple checkpoint weights"):
        network.load_state_dict(
            {**state, native + "q_projection.weight": weights[0].flatten(0, 1)}, strict=True
        )


@pytest.mark.parametrize(
    "method, expected",
    [
        ("random", [[1, 3, 8, 9, 11, 13, 15], [1, 2, 4, 5, 6, 8, 10, 11, 12]]),
        ("balanced", [[0, 3, 4, 5, 8, 10, 11], [1, 2, 6, 7, 9, 12, 13, 14, 15]]),
    ],
)
def test_subsampled_member_features(method, expected):
    from tabkit.models.tabpfn_v2.processing_tabpfn_v2 import TabPFNV2Member
    from tabkit.models._tabpfn_shared.v2_preprocessing.datamodel import FeatureSchema
    from tabkit.models.tabpfn_v2_5.modeling_tabpfn_v2_5 import TabPFNV25Backbone

    # Index fixtures come from the pinned SDK's feature budget and pool samplers.
    cfg = TabPFNV25Backbone.release_recipe("classification")
    cfg["FEATURE_SUBSAMPLING_METHOD"] = method
    rng = np.random.default_rng(17)
    x = rng.normal(size=(64, 16))
    cats = [2, 6, 12]
    x[:, cats] = rng.integers(0, 4, size=(len(x), len(cats)))
    y = np.arange(len(x)) % 2
    members = [
        TabPFNV2Member(32, np.arange(16), None, None, {**view, "max_features_per_estimator": 10})
        for view in cfg["PREPROCESS_TRANSFORMS"]
    ]
    schema = FeatureSchema.from_only_categorical_indices(cats, x.shape[1])
    budgets = [m.prepare_input_feature_budget(x, schema, cfg, 0) for m in members]
    assert budgets == [7, 9]
    indices = TabPFNV2Member.subsample_columns(
        budgets, x, y, cats, "multiclass", cfg, np.random.default_rng(847)
    )
    for member, selected, oracle, final_width in zip(
        members, indices, expected, (9, 10), strict=True
    ):
        np.testing.assert_array_equal(selected, oracle)
        member.indices = selected
        member.fit(x, y, schema, config=cfg, shift=0, task="multiclass")
        tensor, _ = member.tensors(x[:3], "cpu", cfg)
        assert tensor.shape == (67, final_width)


def test_wide_regression_budget_excludes_constant_column():
    from tabkit.models._tabpfn_shared.official import official_estimator

    rng = np.random.default_rng(4217)
    frame = pd.DataFrame(rng.normal(size=(76, 736)))
    for column in (3, 135, 620):
        frame[column] = np.resize(["a", "b", "c", None], len(frame))
    frame[99] = 13.0
    head = tk.AutoModelForTabRegression.from_name(
        "TabPFNv2", interface="native", nlayers=1, emsize=32, nhead=4, num_buckets=64
    )
    out = head.forward_tables(torch.randn(2, 12, 7), torch.randn(2, 8), return_dict=True)
    assert out.kind == "bucket_logits" and out.metadata.levels is None
    assert out.metadata.borders.shape == (out.scores.size(-1) + 1,)
    torch.testing.assert_close(out.metadata.borders, head.context_borders)
    assert out.metadata.borders.data_ptr() != head.context_borders.data_ptr()
    model = official_estimator(
        head, [3, 135, 620], dict(device="cpu", random_state=4217,
                                   n_estimators=2, ignore_pretraining_limits=True)
    )
    model.fit(frame, rng.normal(size=len(frame)))
    # With the same constant and categorical modalities the SDK selects 247
    # inputs in both members. Counting the constant as numerical gives 246.
    assert [len(member.indices) for member in model.members] == [247, 247]


def test_soft_clip_preserves_ordinal_category_codes():
    from types import SimpleNamespace

    from tabkit.models._tabpfn_shared.official_recipe.numerics import TorchSoftClipOutliers
    from tabkit.models._tabpfn_shared.v2_preprocessing.datamodel import FeatureSchema
    from tabkit.models.tabpfn_v2.processing_tabpfn_v2 import TabPFNV2Member

    member = TabPFNV2Member(0, np.arange(2), None, None, {})
    member.pipeline = SimpleNamespace(
        final_feature_schema_=FeatureSchema.from_only_categorical_indices([1], 2)
    )
    member.clip = TorchSoftClipOutliers(n_sigma=2)
    train = torch.zeros((256, 2))
    train[-1] = 15
    clipped = member.clip.transform(train, member.fit_clip_bounds(train))
    torch.testing.assert_close(clipped[:, 1], train[:, 1])
    assert clipped[-1, 0] < train[-1, 0]


def test_public_classifier_options(tabpfn_classifier_checkpoint):
    from tabkit.nn.attention import record_attention_backends

    name, weights = tabpfn_classifier_checkpoint
    x = pd.DataFrame({"a": np.arange(32.0), "b": np.cos(np.arange(32))})
    y = np.arange(32) % 2

    def estimator(**options):
        return tk.AutoModelForTabClassification.from_name(
            name, weights=weights, device="cpu", n_estimators=1, **options
        )

    with record_attention_backends() as calls:
        probs = estimator(attention_backend="chunked_sdpa").fit(x, y).predict_proba(x.iloc[:2])
    assert any(backend == "chunked_sdpa" for _, backend in calls)
    expected = estimator().fit(x, y).predict_proba(x.iloc[:2])
    np.testing.assert_allclose(probs, expected, atol=2e-5, rtol=0)
    model = estimator(preprocessing=tk.PreprocessingConfig(transforms=("identity",))).fit(x, y)
    assert tuple(model.backend_.context._state.views) == ("identity",)
    probabilities = model.predict_proba(x.iloc[:2])
    assert probabilities.shape == (2, 2)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1, atol=1e-6)


def test_common_views_honor_permutations_and_share_fitted_state(monkeypatch):
    from tabkit import PreprocessingConfig, TabTensor
    from tabkit.models._tabpfn_shared.processing import TabPFNContext

    config = tk.TabPFNV2Config(
        nlayers=1, num_estimators=3, preprocessing=PreprocessingConfig(transforms=("identity",))
    ).with_member_settings(
        {"inference_config": {"FEATURE_SHIFT_METHOD": None, "CLASS_SHIFT_METHOD": "rotate"}}
    )
    x = pd.DataFrame({"a": [1.0, 2.0, 4.0], "b": ["x", "z", "y"]})
    monkeypatch.setattr(TabTensor, "to_pandas", lambda *_: pytest.fail("unexpected fallback"))
    state = TabPFNContext(
        tk.AutoModelForTabClassification.from_config(config),
        TabTensor.from_pandas(x), [0, 1, 2], None, cached=False,
    )
    assert tuple(state.views) == ("identity",)
    for i, member in enumerate(state.members):
        np.testing.assert_array_equal(member.columns, [0, 1])
        torch.testing.assert_close(member.class_indices, torch.arange(3).roll(i))


def test_tabpfn_backbone():
    model = tk.AutoModel.from_config(tk.TabPFNV2Config(nlayers=1))
    x = torch.randn(12, 1, 4)
    y = torch.arange(8).reshape(-1, 1) % 2
    assert model(x, y).shape == (4, 1, 192)

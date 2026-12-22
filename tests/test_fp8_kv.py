import pickle
from dataclasses import replace

import numpy as np
import pytest
import torch
from tiny_models import (
    small_icl_architecture,
    small_inpriora_architecture,
    small_kumo_architecture,
    small_lightpfn_architecture,
    small_seldon_architecture,
    small_tabfm_architecture,
)

import tabkit as tk
from tabkit.nn import attention
from tabkit.nn.kv_cache import FP8PerHeadTensor, KVCache, KVCacheEntry, record_kv_cache_formats


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_fp8_per_head_scale_floor(dtype):
    # Zero, tiny and ordinary heads in the same projection.
    x = torch.zeros(2, 8, 3, 4, dtype=dtype)
    x[..., 1, :] = 1e-13
    x[..., 2, :] = 2.0
    packed = FP8PerHeadTensor.pack(x)
    assert packed.scale.shape == (2, 1, 3, 1)
    assert packed.scale.square().min() >= torch.finfo(torch.float32).tiny
    assert packed.scale.dtype == torch.float32
    floor = (torch.tensor(1e-12, dtype=dtype) / 448).clamp_min(torch.finfo(dtype).tiny)
    assert (packed.scale[..., :2, :] == floor.float()).all()
    torch.testing.assert_close(packed.dense(dtype)[..., 0, :], x[..., 0, :])
    torch.testing.assert_close(
        packed.dense(dtype)[..., 2, :], x[..., 2, :], rtol=0.01, atol=0
    )


def test_fp8_external_scale_uses_the_query_dtype_grid():
    x = torch.tensor([0.0, 1.0], dtype=torch.float16).reshape(1, 1, 2, 1)
    for value in (0.0, 0.41357):
        scale = torch.full((1, 1, 1, 1), value)
        packed = FP8PerHeadTensor.pack(x, row_dim=-2, scale=scale)
        divisor = scale.half().clamp_min(torch.finfo(x.dtype).tiny)
        torch.testing.assert_close(packed.scale, divisor.float(), atol=0, rtol=0)
        assert torch.isfinite(packed.dense(x.dtype)).all()
        assert scale.item() == torch.tensor(value).item()


def test_packed_backend_can_select_dense_for_unsupported_shapes(monkeypatch):
    q = torch.randn(2, 3, 7, 8)
    packed = FP8PerHeadTensor.pack(torch.randn_like(q), row_dim=-2)
    checked = []

    def supports(q, k, v, **options):
        checked.append(type(k))
        return isinstance(k, torch.Tensor)

    monkeypatch.setattr(attention, "_BACKENDS", attention._BACKENDS.copy())
    tk.register_attention_backend(
        "dense_on_this_shape", attention.sdpa, supports=supports, accepts_fp8_kv=True
    )
    options = dict(site="kumo.icl.rows", chunk_size=32)
    actual = attention.attend_heads("dense_on_this_shape", q, packed, packed, **options)
    dense = packed.dense(q.dtype)
    expected = attention.attend_heads("sdpa", q, dense, dense, **options)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert checked == [FP8PerHeadTensor, torch.Tensor]


def test_fp8_cache_batch_assembly_preserves_values_and_scales():
    x = torch.randn(4, 2, 5, 8)
    reference = KVCache(
        {
            0: KVCacheEntry(
                FP8PerHeadTensor.pack(x, row_dim=-2),
                FP8PerHeadTensor.pack(-x, row_dim=-2),
            )
        }
    )
    cache = KVCache()
    cache.preallocate(reference[:1], (4,), dtype=torch.float16)
    for batch in (slice(0, 3), slice(3, 4)):
        cache[batch] = reference[batch]
    replay = KVCacheEntry.concat([cache[:2].kv[0], cache[2:].kv[0]]).to(
        "cpu", dtype=torch.float16
    )
    for name in ("key", "value"):
        actual, expected = getattr(replay, name), getattr(reference.kv[0], name)
        assert torch.equal(
            actual.data.view(torch.uint8), expected.data.view(torch.uint8)
        )
        torch.testing.assert_close(actual.scale, expected.scale, rtol=0, atol=0)


def small_configs():
    return [
        tk.KumoConfig(**small_kumo_architecture(num_icl_layers=2)),
        tk.TabFMConfig(**small_tabfm_architecture(num_embedding_repeats=1)),
        tk.TabICLV2Config(architecture=small_icl_architecture()),
    ]


def context_configs():
    from tabkit.models.tabsil_1_5.configuration_tabsil_1_5 import NetworkConfig

    return small_configs() + [
        tk.SeldonConfig(architecture=small_seldon_architecture()),
        tk.InprioraConfig(architecture=small_inpriora_architecture(icl_blocks=2)),
        tk.LatticeConfig(size="tiny", architecture=small_icl_architecture()),
        tk.TabICLConfig(architecture=small_icl_architecture()),
        tk.TabLDMConfig(architecture=small_icl_architecture()),
        tk.LightPFNConfig(network=small_lightpfn_architecture()),
        tk.TabSil15Config(network=vars(NetworkConfig.tiny()), num_estimators=1),
        tk.TabSwiftConfig(
            architecture={"embed_dim": 16, "icl_num_blocks": 2, "register_tokens": 2},
            num_estimators=1,
        ),
        tk.LightPFN2Config(
            network=dict(
                col_dim=16, col_blocks=1, row_blocks=1, icl_blocks=4, n_thinking=2,
                icl_n_latents=8, icl_hybrid_layers=(1,), icl_hedgehog_dim=8,
                row_refine=False, row_mode="self_attention", cat_adapter=False,
            ),
            num_estimators=1,
        ),
        tk.TabH2OConfig(
            network=dict(
                max_classes=4, num_quantiles=16, embed_dim=16, ff_factor=2,
                col_num_blocks=1, col_nhead=2, col_num_inds=4, col_feature_group_size=1,
                row_num_blocks=1, row_nhead=2, row_num_cls=2, icl_num_blocks=2, icl_nhead=2,
            ),
        ),
        tk.FTFMConfig(dim=16, num_heads=2, num_layers=2, num_estimators=2),
        tk.TabDPTConfig(),
        tk.TabDPTTurboConfig(),
        tk.TabDPTv13Config(),
    ]


@pytest.mark.parametrize(
    "config,group,site_suffix",
    [
        pytest.param(config, group, suffix, id=f"{config.model_type}-{group}")
        for config in context_configs()
        for group, suffix in [("row_embedding", "columns.inducing_points"), ("icl", "icl.rows")]
        if group in config.attention_groups
    ],
)
def test_group_controls_fit_storage_and_replay(config, group, site_suffix, monkeypatch):
    seen = set()

    def backend(q, k, v, **options):
        if isinstance(k, FP8PerHeadTensor):
            seen.add(options["site"])
            assert k.scale.shape == (*k.data.shape[:-2], 1, 1)
            k, v = k.dense(q.dtype), v.dense(q.dtype)
        return attention.sdpa(q, k, v, **options)

    monkeypatch.setattr(attention, "_BACKENDS", attention._BACKENDS.copy())
    tk.register_attention_backend("observe_fp8", backend, accepts_fp8_kv=True)
    selection = {group: "fp8_per_head"}
    cfg = replace(
        config, attention_backend={group: "observe_fp8"}, kv_cache_dtype=selection
    )
    head = tk.AutoModelForTabClassification.from_config(cfg).eval()
    x = np.random.default_rng(71).normal(size=(19, 3))
    expected = {f"{cfg.model_type}.{site_suffix}"}
    with head.prepare_context(x, np.arange(len(x)) % 3, stream_from_cpu=True) as ctx:
        assert seen == expected
        seen.clear()
        result = ctx.predict(x[:5]).probabilities
        assert seen == expected
        # The ordinary dense backend must see the same rounded KV on fit and replay.
        dense_cfg = replace(cfg, attention_backend={group: "sdpa"})
        dense = tk.AutoModelForTabClassification.from_config(dense_cfg).eval()
        dense.load_state_dict(head.state_dict())
        with dense.prepare_context(x, np.arange(len(x)) % 3) as dense_ctx:
            np.testing.assert_array_equal(
                result, dense_ctx.predict(x[:5]).probabilities
            )


def calibration_cases():
    for config in context_configs():
        name = config.model_type
        yield pytest.param(config, "fp8_per_head_centered", {}, id=f"{name}-centered")
        # Repr replay reconstructs keys from layer inputs. Kumo covers unquantized KV.
        if name in {"seldon", "tabicl", "tabldm", "inpriora", "lattice"}:
            yield pytest.param(config, "native", {"cache_mode": "repr"}, id=f"{name}-repr")
        elif name == "kumo":
            yield pytest.param(config, "native", {"cache_mode": "kv"}, id="kumo-kv")


@pytest.mark.parametrize("config,fmt,options", list(calibration_cases()))
def test_icl_query_calibration_survives_reload_and_different_query_batches(
    config, fmt, options, monkeypatch
):
    scales = []

    def inspect(q, k, v, *, query_scale, **options):
        assert query_scale is not None and query_scale.shape == (*q.shape[:2], 1, 1)
        scales.append(query_scale.clone())
        return attention.sdpa(q, k, v, **options)

    monkeypatch.setattr(attention, "_BACKENDS", attention._BACKENDS.copy())
    tk.register_attention_backend(
        "inspect_scale", inspect, fp8_query_scale=lambda *args, **kw: True
    )
    head = tk.AutoModelForTabClassification.from_config(
        replace(config, attention_backend={"icl": "inspect_scale"}, kv_cache_dtype=fmt)
    ).eval()
    x = np.random.default_rng(83).normal(size=(19, 3))
    with (
        record_kv_cache_formats() as observed,
        head.prepare_context(x, np.arange(len(x)) % 3, stream_from_cpu=True, **options) as ctx,
    ):
        if fmt != "native":
            assert (f"{config.model_type}.icl.rows", fmt) in observed
        assert scales
        scales.clear()
        result = ctx.predict(x[:3]).probabilities
        first = scales.copy()
        assert first
        scales.clear()
        with pickle.loads(pickle.dumps(ctx)) as restored:
            restored.predict(x[5:12] * 3)
            for original, replay in zip(first, scales, strict=True):
                torch.testing.assert_close(original, replay, rtol=0, atol=0)
            np.testing.assert_array_equal(restored.predict(x[:3]).probabilities, result)


def test_automatic_kv_format_follows_icl_backend_only_when_requested():
    backend = {"icl": "fp8"}
    assert tk.KumoConfig(attention_backend=backend).kv_cache_dtype == "native"
    assert tk.KumoConfig(attention_backend="sdpa", kv_cache_dtype="auto").kv_cache_dtype == "native"
    config = tk.KumoConfig(attention_backend=backend, kv_cache_dtype="auto")
    assert config.kv_cache_dtype == tk.attention_backend_info("fp8")["preferred_kv_format"]
    assert config.kv_cache_dtype == "fp8_per_head_centered"


@torch.inference_mode()
def test_fp8_compute_fallback_is_observable():
    from tabkit.models._tabpfn_shared.attention import scaled_dot_product_attention
    from tabkit.nn.kv_cache import fp8_head_scale

    q = torch.randn(2, 4, 17, 32)
    opts = dict(
        query_scale=fp8_head_scale(q, row_dim=-2), site="test.icl.rows", chunk_size=16
    )
    with attention.record_attention_backends() as seen:
        actual = attention.attend_heads("fp8", q, q, q, **opts)
    expected = attention.attend_heads("sdpa", q, q, q, **opts)
    assert seen == {("test.icl.rows", "sdpa")}
    assert seen.fallbacks == {("test.icl.rows", "fp8", "sdpa")}
    assert seen.fallback_reasons == {("test.icl.rows", "fp8", "sdpa", "requires_cuda")}
    summary = seen.summary()
    assert summary["fp8_coverage"] == 0
    assert summary["fp8_requested_flops"] == 4 * 2 * 4 * 17 * 17 * 32
    assert summary["attention_fallback_calls"] == summary["attention_calls"] == 1
    # TabPFN retains its native SDPA on rejection. Count the logical call once.
    rows = q.transpose(1, 2)
    dispatch = (attention.FP8Execution("support", 1), "test.icl.rows", 16)
    with tk.record_inference() as trace:
        scaled_dot_product_attention(rows, rows, rows, dispatch=dispatch)
    assert trace.attention.summary() == summary
    with tk.record_inference(strict=True), pytest.raises(RuntimeError, match="requires_cuda"):
        attention.attend_heads("fp8", q, q, q, **opts)
    torch.testing.assert_close(actual, expected)
    with pytest.raises(ValueError, match="unsupported"):
        tk.KumoConfig(attention_backend={"row_embedding": "fp8"})


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA FP8 kernel")
@torch.inference_mode()
@pytest.mark.parametrize("width", [48, 64, 96])
def test_fp8_compute_uses_support_scale_and_reads_strided_gqa_cache(width):
    from tabkit.nn.kv_cache import fp8_head_scale

    torch.manual_seed(196)
    q = torch.randn(2, 4, 53, width, device="cuda", dtype=torch.float16)
    if not attention.fp8_eligible(q, 191, 1):
        pytest.skip("device does not support this kernel")
    k, v = (
        torch.randn(2, 191, 2, width, device=q.device, dtype=q.dtype).transpose(1, 2)
        for _ in range(2)
    )
    scale = fp8_head_scale(q[:, :, :33], row_dim=-2)
    opts = dict(query_scale=scale, site="test.icl.rows", chunk_size=16)
    with attention.record_attention_backends() as seen:
        dense = attention.attend_heads("fp8", q, k, v, **opts)
        stored = [FP8PerHeadTensor.pack(t, row_dim=-2) for t in (k, v)]
        replay = attention.attend_heads("fp8", q[:, :, 33:], *stored, **opts)
    assert seen == {("test.icl.rows", "fp8")}
    assert seen.kv_reads == {("test.icl.rows", "fp8", "fp8_per_head", "packed")}
    torch.testing.assert_close(replay, dense[:, :, 33:], rtol=0, atol=0)
    ref = attention.attend_heads("sdpa", q, k, v, **opts)
    assert (dense - ref).float().norm() < 0.1 * ref.float().norm()


@pytest.mark.parametrize("fmt", ["int8_per_member", "fp8_per_member", "fp8_per_head"])
def test_shared_format_matches_tabpfn_and_registered_backend(fmt, monkeypatch):
    from tabkit.models._tabpfn_shared import cache as pfn_cache
    from tabkit.models._tabpfn_shared.attention import (
        scaled_dot_product_attention,
    )
    from tabkit.nn.kv_cache import pack_projection

    torch.manual_seed(41)
    # Distinct member and head ranges also exercise GQA replay of per-head scales.
    k, v = (torch.randn(2, 11, 2, 8) for _ in range(2))
    k[0, :, 0] *= 0.03
    q = torch.randn(2, 5, 4, 8)
    packed = pack_projection(k, fmt)
    options = pfn_cache.cache_precision_options(fmt, "cpu")
    entry = pfn_cache.KVCacheEntry(k, v).at_storage_dtype(
        options["kv_cache_dtype"], per_head=options["kv_cache_per_head"]
    )
    assert torch.equal(packed.data.view(torch.uint8), entry.key.view(torch.uint8))
    torch.testing.assert_close(packed.scale, entry.key_scale, rtol=0, atol=0)
    singles = [
        pfn_cache.KVCacheEntry(k[i : i + 1], v[i : i + 1]).quantize(
            packed.data.dtype, per_head=fmt == "fp8_per_head"
        )
        for i in range(2)
    ]
    joined = pfn_cache.QuantizedKVCacheEntry.concatenate(singles)
    torch.testing.assert_close(joined.key_scale, entry.key_scale)
    dense = entry.dequantize(q.dtype)
    expected = scaled_dot_product_attention(q, dense.key, dense.value)
    torch.testing.assert_close(
        scaled_dot_product_attention(q, None, None, quantized_kv=joined), expected
    )

    def read_packed(q, k, v, **opts):
        assert k.storage_format == v.storage_format == fmt
        return attention.sdpa(q, k.dense(q.dtype), v.dense(q.dtype), **opts)

    monkeypatch.setattr(attention, "_BACKENDS", attention._BACKENDS.copy())
    tk.register_attention_backend("read_packed", read_packed, kv_formats=(fmt,))
    result = attention.attend(
        "read_packed",
        q,
        packed,
        pack_projection(v, fmt),
        site="test.icl",
        chunk_size=16,
    )
    torch.testing.assert_close(result, expected)
    # A dense-only candidate may decline a shape. Its fallback still sees packed KV.
    tk.register_attention_backend(
        "declines_shape",
        attention.sdpa,
        supports=lambda *args, **kwargs: False,
        fallback="read_packed",
    )
    with attention.record_attention_backends() as calls:
        fallback = attention.attend(
            "declines_shape",
            q,
            packed,
            pack_projection(v, fmt),
            site="test.icl",
            chunk_size=16,
        )
    torch.testing.assert_close(fallback, expected)
    assert calls.fallbacks == {("test.icl", "declines_shape", "read_packed")}
    assert calls.kv_reads == {
        ("test.icl", "declines_shape", fmt, "dequantized_for_probe"),
        ("test.icl", "read_packed", fmt, "packed"),
    }
    for batch in (joined, singles[0].to("cpu")):
        size = batch.key.size(0)
        replay = scaled_dot_product_attention(
            q[:size],
            None,
            None,
            quantized_kv=batch,
            dispatch=("read_packed", "tabpfn_v3.icl.rows", 16),
        )
        torch.testing.assert_close(replay, expected[:size])


# Cover asymmetric storage in every family and the shared per-member codec
# with representatives of the three attention layouts.
@pytest.mark.parametrize(
    "config,fmt",
    [
        pytest.param(config, fmt, id=f"{config.model_type}-{fmt}")
        for fmt, configs in (
            ("int8_key_fp8_value", context_configs()),
            ("int8_per_member", small_configs()),
        )
        for config in configs
    ],
)
def test_member_quantized_cache_can_be_staged_and_reloaded(config, fmt):
    # Cover a partial final member group for the ICL-only implementations.
    sizes = {}
    if len(config.attention_groups) == 1 and hasattr(config, "estimator_batch_size"):
        sizes.update(num_estimators=3, estimator_batch_size=2)
    head = tk.AutoModelForTabClassification.from_config(
        replace(config, kv_cache_dtype=fmt, **sizes)
    ).eval()
    x = np.random.default_rng(11).normal(size=(23, 4))

    with (
        record_kv_cache_formats() as observed,
        head.prepare_context(x, np.arange(23) % 3, stream_from_cpu=True) as ctx,
    ):
        assert (f"{config.model_type}.icl.rows", fmt) in observed
        result = ctx.predict(x[:7]).probabilities
        with pickle.loads(pickle.dumps(ctx)) as restored:
            np.testing.assert_array_equal(restored.predict(x[:7]).probabilities, result)
            parts = [restored.predict(part).probabilities for part in (x[:3], x[3:7])]
            np.testing.assert_allclose(np.concatenate(parts), result, atol=2e-5, rtol=2e-5)


# An external codec with asymmetric dtypes and scale shapes. Its key scale
# indexes pairs of rows; it cannot be decoded by ordinary broadcasting.
class _BlockKey(tk.QuantizedProjection):
    storage_format = "test_block_k_channel_v"

    def dense(self, dtype):
        raise AssertionError("block keys require the pair codec")


class _ChannelValue(tk.QuantizedProjection):
    storage_format = _BlockKey.storage_format


@pytest.fixture
def mixed_codec(monkeypatch):
    from tabkit.nn import kv_cache

    def pack(k, v, *, row_dim):
        rows = k.size(row_dim)
        k = k.movedim(row_dim, -2)
        peaks = k.abs().amax(-1, keepdim=True)
        if rows % 2:
            peaks = torch.cat((peaks, peaks[..., -1:, :]), dim=-2)
        ks = (peaks.unflatten(-2, (-1, 2)).amax(-2) / 127).clamp_min(1e-6)
        keys = (
            (k / ks.repeat_interleave(2, dim=-2)[..., :rows, :]).round().to(torch.int8)
        )
        vs = (v.abs().amax(dim=row_dim, keepdim=True) / 448).clamp_min(1e-6)
        return (
            _BlockKey(keys.movedim(-2, row_dim), ks.movedim(-2, row_dim)),
            _ChannelValue((v / vs).clamp(-448, 448).to(torch.float8_e4m3fn), vs),
        )

    def unpack(k, v, *, dtype, row_dim):
        scales = k.scale.repeat_interleave(2, dim=row_dim).narrow(
            row_dim, 0, k.shape[row_dim]
        )
        return k.data.to(dtype) * scales.to(dtype), v.dense(dtype)

    def storage_bytes(rows, heads, dim, dtype):
        return 2 * rows * heads * dim + ((rows + 1) // 2 + dim) * heads * dtype.itemsize

    monkeypatch.setattr(kv_cache, "_KV_FORMATS", kv_cache._KV_FORMATS.copy())
    monkeypatch.setattr(attention, "_BACKENDS", attention._BACKENDS.copy())
    fmt = _BlockKey.storage_format
    tk.register_kv_cache_format(fmt, pack, unpack=unpack, storage_bytes=storage_bytes)
    return fmt


@pytest.mark.parametrize("config", small_configs(), ids=lambda c: c.model_type)
def test_registered_pair_codec_real_context_and_reload(config, mixed_codec):
    from tabkit.nn.kv_cache import unpack_kv

    fmt = mixed_codec
    site = f"{config.model_type}.icl.rows"
    assert fmt in tk.model_info(config.model_type)["native"]["kv_cache_dtypes"]

    def reader(q, k, v, **options):
        assert isinstance(k, _BlockKey) and isinstance(v, _ChannelValue)
        assert k.data.dtype == torch.int8 and v.data.dtype == torch.float8_e4m3fn
        assert "query_scale" not in options
        return attention.sdpa(q, *unpack_kv(k, v, dtype=q.dtype, row_dim=-2), **options)

    tk.register_attention_backend("test_reader", reader, kv_formats=fmt, preferred_kv_format=fmt)
    automatic = replace(config, attention_backend="test_reader", kv_cache_dtype="auto")
    assert automatic.kv_cache_dtype == fmt
    with pytest.raises(ValueError):
        tk.register_attention_backend("bad_codec", reader, preferred_kv_format=fmt)
    tk.register_attention_backend(
        "test_dynamic",
        reader,
        compute_precision="fp8",
        query_scale_source="dynamic",
        kv_formats=fmt,
        supports=lambda *a, **kw: "unsupported_shape",
        fallback="test_reader",
    )
    assert tk.attention_backend_info("test_dynamic") == dict(
        compute_precision="fp8",
        query_scale_source="dynamic",
        kv_formats=(fmt,),
        preferred_kv_format="native",
        fallback="test_reader",
    )
    tk.register_attention_backend(
        "test_support", reader, compute_precision="input", query_scale_source="support"
    )
    assert "test_support" in tk.attention_backends(include_fp8=False)
    assert "test_support" not in tk.attention_backends(include_support_scale=False)
    assert "test_dynamic" not in tk.attention_backends(include_fp8=False)
    head = tk.AutoModelForTabClassification.from_config(
        replace(config, kv_cache_dtype=fmt, attention_backend="test_dynamic")
    ).eval()
    x = np.random.default_rng(41).normal(size=(21, 3))
    y = np.arange(len(x)) % 3
    with (
        head.prepare_context(x, y, stream_from_cpu=True) as ctx,
        tk.record_inference() as trace,
    ):
        result = ctx.predict(x[:5]).probabilities
        with pickle.loads(pickle.dumps(ctx)) as restored:
            np.testing.assert_array_equal(restored.predict(x[:5]).probabilities, result)
    assert (site, "test_reader", fmt, "packed") in trace.attention.kv_reads
    assert (
        f"{site}:test_dynamic->test_reader=unsupported_shape"
        in trace.metrics()["attention_fallback_reasons"]
    )

    dense = tk.AutoModelForTabClassification.from_config(
        replace(config, kv_cache_dtype=fmt)
    ).eval()
    dense.load_state_dict(head.state_dict())
    with dense.prepare_context(x, y) as ctx, tk.record_inference() as trace:
        np.testing.assert_array_equal(ctx.predict(x[:5]).probabilities, result)
    assert f"{fmt}=dequantized" in trace.metrics()["attention_kv_reads"]


@pytest.mark.parametrize("version", ["tabpfn_v3", "tabpfn_v3_5"])
@torch.inference_mode()
def test_tabpfn_mixed_codec_survives_gqa_and_member_storage(version, mixed_codec):
    from importlib import import_module
    from tabkit.models._tabpfn_shared.cache import (
        TabPFNCache,
        cache_precision_options,
        context_cache_format,
        QuantizedKVCacheEntry,
    )
    from tabkit.models._tabpfn_shared.processing import _pack, _unpack
    from tabkit.models._tabpfn_shared.runtime import PerformanceOptions
    from tabkit.nn.kv_cache import kv_pair_bytes

    fmt = mixed_codec
    cfg = tk.AutoConfig.for_model(version, kv_cache_dtype=fmt)
    norm = dict(norm_factory=torch.nn.RMSNorm) if version == "tabpfn_v3_5" else {}
    layer = (
        import_module(f"tabkit.models.{version}.layers")
        .ICLAttention(32, 4, 8, num_kv_heads_test=1, **norm)
        .eval()
    )
    layer.configure_dispatch(cfg)
    options = PerformanceOptions(**cache_precision_options(fmt, "cpu"))
    x = torch.randn(2, 13, 32)
    expected, cache = layer(
        x, 9, return_kv=True, kv_cache_format=context_cache_format(options)
    )
    size = sum(t.nbytes for p in cache.projections() for t in p)
    assert size == 2 * kv_pair_bytes(fmt, 9, 1, 8, x.dtype)
    joined = QuantizedKVCacheEntry.concatenate([cache, cache]).to("cpu")
    tree = pickle.loads(pickle.dumps(_pack(TabPFNCache(kv={0: joined}))))
    restored = _unpack(tree, TabPFNCache).kv[0]
    assert (
        restored.key.dtype == torch.int8 and restored.value.dtype == torch.float8_e4m3fn
    )
    with tk.record_inference() as trace:
        actual, _ = layer(x[:, 9:].repeat(2, 1, 1), 0, cached_kv=restored)
    torch.testing.assert_close(actual, expected[:, 9:].repeat(2, 1, 1))
    assert (layer.cache_site, "sdpa", fmt, "dequantized") in trace.attention.kv_reads


@pytest.mark.parametrize("fmt", ["fp8_per_head_centered", "int8_key_fp8_value"])
def test_centered_cache_preserves_attention_offsets_and_size(fmt):
    from tabkit.nn.kv_cache import kv_pair_bytes, prepare_context_kv, unpack_kv

    torch.manual_seed(71)
    # Exact binary fractions make the softmax-invariant K shift exactly representable.
    k = torch.randint(-20, 20, (2, 65, 4, 8)).float()
    v = torch.randn_like(k)
    offsets = torch.arange(32).reshape(1, 1, 4, 8) * 64
    rounded, cached = prepare_context_kv((k, v), fmt, query_heads=2)
    shifted, _ = prepare_context_kv((k + offsets, v), fmt)
    for actual, expected in zip(rounded, shifted):
        torch.testing.assert_close(actual.scale, expected.scale, atol=2e-6, rtol=2e-6)
        assert torch.equal(
            actual.data.view(torch.uint8), expected.data.view(torch.uint8)
        )
    key, value = unpack_kv(*cached, row_dim=-3, dtype=k.dtype)
    torch.testing.assert_close(
        key, (k - k.mean(1, keepdim=True))[:, :, :2], atol=1, rtol=0.05
    )
    torch.testing.assert_close(value, v[:, :, :2], atol=0.015, rtol=0.07)
    assert sum(t.nbytes for p in cached for t in p) == 2 * kv_pair_bytes(
        fmt, 65, 2, 8, k.dtype
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA FP8 kernel")
@torch.inference_mode()
def test_fp8_query_policy_and_compiled_replay():
    from tabkit.nn.kv_cache import cache_projections, fp8_head_scale

    torch.manual_seed(73)
    q = torch.randn(1, 4, 17, 64, device="cuda", dtype=torch.float16)
    if not attention.fp8_eligible(q, 67, 64):
        pytest.skip("unsupported CUDA device")
    k, v = (torch.randn(1, 2, 67, 64, device=q.device, dtype=q.dtype) for _ in range(2))
    kv = cache_projections((k, v), "fp8_per_head_centered", row_dim=-2)
    support_scale = fp8_head_scale(q * 0.25, row_dim=-2)
    opts = dict(site="test.icl", chunk_size=32)
    auto = attention.FP8Execution("support_or_dynamic", 64)
    dynamic = attention.FP8Execution("dynamic", 64)

    def serve(q, k, v, scale):
        return attention.attend_heads(auto, q, k, v, query_scale=scale, **opts)

    with tk.record_inference() as trace:
        fixed = serve(q, *kv, support_scale)
        adaptive = serve(q, *kv, None)
        forced = attention.attend_heads(
            dynamic, q, *kv, query_scale=support_scale, **opts
        )
        torch.testing.assert_close(adaptive, forced, atol=0, rtol=0)
        assert not torch.equal(fixed, adaptive)
        attention.attend_heads(auto, q, k[:, :, :30], v[:, :, :30], **opts)
    # Three full contexts use FP8. Only the shorter call falls back.
    assert trace.metrics()["fp8_coverage"] == pytest.approx(3 * 67 / (3 * 67 + 30))
    assert trace.attention.query_scales == {
        ("test.icl", "support"),
        ("test.icl", "dynamic"),
    }
    assert (
        "test.icl",
        "fp8",
        "sdpa",
        "context_below_threshold",
    ) in trace.attention.fallback_reasons
    compiled = torch.compile(serve, fullgraph=True, dynamic=True)
    for query, scale in ((q, None), (q[:, :, :5], support_scale)):
        torch.testing.assert_close(
            compiled(query, *kv, scale), serve(query, *kv, scale), atol=0, rtol=0
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="compiled CUDA KV packing")
@torch.inference_mode()
def test_compiled_cache_and_support_scale_keep_eager_rounding():
    from tabkit.nn.kv_cache import cache_projections

    def build(k, v):
        results = [attention.support_query_scale(k, k.size(-3), row_dim=-3)]
        for fmt in ("fp8_per_head_centered", "int8_key_fp8_value"):
            for p in cache_projections((k, v), fmt):
                results.extend((p.data.view(torch.uint8), p.scale))
        return tuple(results)

    torch.manual_seed(819)
    compiled = torch.compile(build, fullgraph=True, dynamic=True)
    for n in (65, 143):
        k = torch.randn(2, n, 3, 32, device="cuda", dtype=torch.float16) + 6
        v = torch.randn_like(k)
        for a, b in zip(build(k, v), compiled(k, v), strict=True):
            assert torch.equal(a, b)

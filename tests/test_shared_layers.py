"""Numerical contracts shared by native model families."""

from importlib import import_module

import pytest
import torch
import torch.nn.functional as F

from tabkit import record_inference
from tabkit.nn import (
    LayerNorm, add_layer_norm, add_rms_norm, apply_rotary, folded_rms_norm, layer_norm,
    packed_swiglu, rms_norm, silu_mul,
)
from tabkit.nn._backends import fused_kernels, fused_kernels_enabled
from tabkit.nn.attention import attend_table, batched_sdpa, flash_attention_3_varlen
from tabkit.nn.readout import hierarchical_probabilities


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
def test_scaled_queries_preserve_gain_precision_and_gate_hooks():
    pytest.importorskip("triton")
    from tabkit.nn.query import try_scaled_query
    from tabkit.nn.rmsnorm import HAS_FUSED_RMS_NORM

    if not HAS_FUSED_RMS_NORM or torch.cuda.get_device_capability() < (8, 0):
        pytest.skip("requires fused ATen head reductions and NVIDIA compute capability 8.0+")
    torch.manual_seed(29)
    x = torch.randn(2, 17, 3, 32, device="cuda", dtype=torch.float16)
    scale = torch.rand(3, device=x.device)
    phase = torch.randn(17, 16, device=x.device)
    gate = torch.nn.Sequential(torch.nn.Linear(32, 64), torch.nn.GELU(), torch.nn.Linear(64, 32)).cuda()
    with torch.autocast("cuda"), record_inference() as trace:
        for fp32 in (False, True):
            for gated in (False, True):
                q = x.float() if fp32 else x
                tables = None
                if gated:
                    tables = phase.cos().to(q.dtype), phase.sin().to(q.dtype)
                    q = apply_rotary(q, tables)
                q = F.rms_norm(q.float(), (32,), eps=1e-6).to(q.dtype)
                length = scale.new_tensor(257).log()
                if fp32:
                    gain = scale[:, None] * length
                    expected = q * (gain * (1 + gate(q).float().tanh()) if gated else gain)
                else:
                    expected = q * length.half() * scale.half()[:, None]
                    if gated:
                        expected = expected * (1 + gate(q).tanh())
                actual = try_scaled_query(
                    x, scale, 257, backend="auto", rope=tables, gate=gate if gated else None, fp32=fp32,
                )
                torch.testing.assert_close(actual, expected.half(), rtol=3e-3, atol=2e-3)
        with gate[0].register_forward_hook(lambda *args: None):
            assert try_scaled_query(x, scale, 257, backend="auto", gate=gate) is None
    assert trace.operator_backends["gated_query"] == trace.operator_backends["scaled_query"] == {"triton"}


def test_last_icl_readout_averages_query_heads_without_repeating_cached_keys():
    from tabkit.modeling_outputs import capture_readout, record_attention_heads

    head = torch.nn.Module()
    head.layers = torch.nn.ModuleList([torch.nn.Identity(), torch.nn.Identity()])
    head.attention_readouts = {"last_icl": "layers.-1"}
    q, k = torch.randn(2, 3, 6, 8), torch.randn(2, 5, 2, 8)
    scores = q.transpose(1, 2) @ k.transpose(1, 2).repeat_interleave(3, dim=1).mT
    expected = (scores / 8**0.5).softmax(-1).mean(1)
    with capture_readout(head, (head,), "last_icl", 3, 5) as parts:
        for layer in head.layers:
            record_attention_heads(layer, q, k, backend="sdpa", rows_first=True)
        with pytest.raises(NotImplementedError, match="unquantized"):
            record_attention_heads(head.layers[-1], q, k, backend="fp8")
    assert len(parts) == 1
    torch.testing.assert_close(torch.from_numpy(parts[0]), expected)

    head.icl_prefix_tokens = 2
    with capture_readout(head, (head,), 0, 3, 3) as parts:
        for layer in head.layers:
            record_attention_heads(layer, q, k, backend="sdpa", rows_first=True, scale=1.0)
    assert len(parts) == 1
    torch.testing.assert_close(torch.from_numpy(parts[0]), scores[..., 2:].softmax(-1).mean(1))
    with pytest.raises(IndexError, match="ICL layer"), capture_readout(head, (head,), -3, 3, 3):
        pass


@pytest.fixture(params=["_tabicl_shared", "tababax"])
def column_stage(request):
    module = import_module(f"tabkit.models.{request.param}.layers.embedding")
    return module.ColEmbedding(
        embed_dim=8, num_blocks=2, nhead=2, dim_feedforward=16, num_inds=3,
        target_aware=True, max_classes=4, reserve_cls_tokens=0, affine=False,
        feature_group="same", feature_group_size=2, zero_init=False,
    )


def test_column_attention_replays_only_the_labeled_prefix(column_stage):
    from tabkit.nn.kv_cache import KVCache

    stage = column_stage.eval()
    x = torch.randn(2, 7, 3)
    y = torch.tensor([[0, 1, 2, 0], [1, 2, 0, 1]])
    cache = KVCache()
    # Compare different query shapes in FP32. CPU autocast otherwise rounds to BF16.
    config = {"device": "cpu", "use_amp": False}
    joint = stage(x, y, mgr_config=config)
    stage(x[:, :4], y, col_cache=cache, mgr_config=config)
    assert len(cache.kv) == 2
    assert all(entry.key.size(-2) == 3 for entry in cache.kv.values())
    for query in (slice(4, 5), slice(5, 7)):
        replay = stage(x[:, query], None, col_cache=cache, mgr_config=config)
        torch.testing.assert_close(replay, joint[:, query], atol=2e-6, rtol=1e-5)


def test_mixed_radix_column_views_preserve_input_gradients(column_stage):
    x = torch.randn(1, 8, 3, requires_grad=True)
    labels = torch.arange(6).unsqueeze(0)
    cells = column_stage(x, labels)
    (grad,) = torch.autograd.grad(cells[:, 6:].square().mean(), x)
    assert grad.isfinite().all()
    assert grad[:, :6].abs().sum() > 0


def test_quantile_decoder_loads_without_checkpoint_buffers():
    from tabkit.postprocessing import QuantileToDistribution

    with torch.device("meta"):
        decoder = QuantileToDistribution(3)
    decoder.load_state_dict({}, assign=True)
    distribution = decoder.to("cpu")(torch.tensor([[3.0, 1.0, 2.0]]))
    torch.testing.assert_close(
        distribution.icdf(torch.tensor([0.375, 0.5])), torch.tensor([[1.5, 2.0]])
    )


def test_hierarchical_readout_preserves_class_order_and_group_mass():
    # Two classes per call forces multiple levels with uneven groups.
    labels = torch.tensor([6, 0, 4, 4, 1, 2, 4, 5, 3, 3])
    rows = torch.arange(len(labels) + 2).float().view(-1, 1)

    def frequencies(joint, targets, width):
        assert width <= 2
        torch.testing.assert_close(joint[0, -2:], rows[-2:])
        counts = torch.bincount(targets[0], minlength=width)
        return (counts / counts.sum()).expand(1, 2, width)

    probabilities = hierarchical_probabilities(
        rows, labels, num_classes=7, max_classes=2, predict=frequencies
    )
    expected = torch.bincount(labels) / len(labels)
    torch.testing.assert_close(probabilities, expected.expand(2, -1))


def test_table_batch_sdpa_keeps_broadcast_keys_masks_and_complete_context():
    q = torch.randn(5, 2, 3, 8)
    k = torch.randn(1, 2, 7, 8)
    v = torch.randn(5, 2, 7, 8)
    for mask in (
        None,
        torch.randn(3, 7),
        torch.randn(1, 1, 3, 7),
        torch.randn(5, 1, 3, 7),
    ):
        expected = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        actual = batched_sdpa(q, k, v, mask, max_batch=2)
        torch.testing.assert_close(actual, expected)
        actual = attend_table(
            "sdpa", *(t.transpose(1, 2) for t in (q, k, v)),
            site="test.rows", chunk_size=2, batch_limit=2, mask=mask,
        )
        torch.testing.assert_close(actual, expected.transpose(1, 2))

    options = dict(scale=0.35, enable_gqa=True)
    expected = F.scaled_dot_product_attention(q, k[:, :1].expand(5, -1, -1, -1), v[:, :1], **options)
    actual = batched_sdpa(q, k[:, :1], v[:, :1], max_batch=2, **options)
    torch.testing.assert_close(actual, expected)


def test_packed_gate_up_tracks_weights_and_respects_hooks():
    from tabkit.nn.swiglu import PackedGateUp

    pack = PackedGateUp()
    gate, up = torch.nn.Linear(4, 8), torch.nn.Linear(4, 8)
    first = pack.weights(gate, up, torch.float32)
    assert pack.weights(gate, up, torch.float32) is first
    with torch.no_grad():
        up.bias.add_(1)
    second = pack.weights(gate, up, torch.float32)
    assert second is not first
    x = torch.randn(5, 4)
    torch.testing.assert_close(F.linear(x, *second), torch.cat((gate(x), up(x)), dim=-1))
    assert pack.weights(gate, up, torch.bfloat16)[0].dtype == torch.bfloat16
    with gate.register_forward_hook(lambda *args: None):
        assert pack.weights(gate, up, torch.float32) is None


@pytest.mark.parametrize("gate_first", [True, False])
def test_packed_swiglu_respects_projection_order(gate_first):
    gate, value = torch.randn(2, 3, 5)
    packed = torch.cat((gate, value) if gate_first else (value, gate), -1)
    expected = F.silu(gate) * value
    for backend in ("torch", "auto"):
        result = packed_swiglu(packed, gate_first=gate_first, backend=backend)
        torch.testing.assert_close(result, expected)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_flash_attention_preserves_table_boundaries_and_precision(dtype):
    q, k, v = (torch.randn(2, 3, rows, 8, dtype=dtype) for rows in (4, 7, 7))
    packed_dtype = torch.float16 if dtype == torch.float32 else dtype

    def kernel(q_flat, k_flat, v_flat, cu_q, cu_k, rows, context):
        assert (rows, context) == (4, 7)
        assert cu_q.dtype == cu_k.dtype == torch.int32
        assert cu_q.tolist() == [0, 4, 8]
        assert cu_k.tolist() == [0, 7, 14]
        for actual, original in zip((q_flat, k_flat, v_flat), (q, k, v), strict=True):
            assert actual.is_contiguous()
            expected = torch.cat([t.transpose(0, 1) for t in original]).to(packed_dtype)
            torch.testing.assert_close(actual, expected)
        return q_flat

    out = flash_attention_3_varlen(q, k, v, kernel=kernel)
    torch.testing.assert_close(out, q.to(packed_dtype).to(dtype))


def test_triton_summary_excludes_warmup_and_combines_specialized_kernels():
    from tabkit.diagnostics import inference_phase
    from tabkit.nn._backends import observe

    with record_inference() as trace:
        with inference_phase("warmup"):
            observe("swiglu", "triton")
        with inference_phase("fit"):
            observe("rotary", "triton")
        with inference_phase("validation"):
            observe("mamba3", "mamba_ssm")
            observe("gated_delta", "fla")
        with inference_phase("refit"):
            observe("rmsnorm", "triton")
            observe("mamba3", "mamba_ssm")
        with inference_phase("predict"):
            observe("rmsnorm", "triton")
            observe("lattice.attn_res", "triton")
            observe("rotary", "torch")
        observe("rmsnorm", "torch")
        observe("unscoped", "triton")

    assert trace.triton_ops == ("lattice.attn_res", "mamba3", "rmsnorm", "rotary", "unscoped")
    metrics = trace.metrics()
    assert metrics["triton_ops"] == ",".join(trace.triton_ops)
    assert metrics["fit_triton_ops"] == "mamba3,rmsnorm,rotary"
    assert metrics["infer_triton_ops"] == "lattice.attn_res,rmsnorm"
    assert metrics["rmsnorm_backends_used"] == "torch,triton"
    assert "lattice.attn_res_backends_used" not in metrics


def test_fused_operators_keep_eager_autograd_and_report_fallback():
    x = torch.randn(5, 11, requires_grad=True)
    w = torch.randn(11, requires_grad=True)
    with record_inference() as trace:
        y = layer_norm(x, (11,), w, backend="auto")
        result = silu_mul(y, x, backend="auto")
    expected = F.silu(F.layer_norm(x, (11,), w)) * x
    torch.testing.assert_close(result, expected)
    torch.testing.assert_close(
        torch.autograd.grad(result.sum(), (x, w)),
        torch.autograd.grad(expected.sum(), (x, w)),
    )
    metrics = trace.metrics()
    assert not trace.triton_ops and metrics["triton_ops"] == ""
    assert metrics["layernorm_backends_used"] == metrics["swiglu_backends_used"] == "torch"
    with pytest.raises(RuntimeError, match="Triton LayerNorm"):
        layer_norm(x, (11,), w, backend="triton")
    with pytest.raises(RuntimeError, match="Triton SwiGLU"):
        silu_mul(x, x, backend="triton")
    with pytest.raises(ValueError, match="equal-width"):
        packed_swiglu(x, gate_first=True)


def test_residual_norms_fall_back_for_gradients_and_broadcasts():
    norm = LayerNorm(13)
    norm.layernorm_backend = "auto"
    x = torch.randn(1, 13, requires_grad=True)
    delta = torch.randn(7, 13, requires_grad=True)
    summed, normalized = add_layer_norm(x, delta, norm)
    added, scaled = add_rms_norm(x, delta, norm.weight, backend="auto")
    torch.testing.assert_close(summed, x + delta)
    torch.testing.assert_close(added, summed)
    torch.testing.assert_close(normalized, norm(summed))
    torch.testing.assert_close(scaled, F.rms_norm(summed, (13,), norm.weight))
    (normalized + scaled).square().sum().backward()
    assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in (x, delta, norm.weight))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
def test_grid_norms_preserve_channels_and_private_residuals():
    pytest.importorskip("triton")
    if torch.version.cuda is None or torch.cuda.get_device_capability() < (8, 0):
        pytest.skip("requires NVIDIA compute capability 8.0+")
    from tabkit.nn.residual import try_add_autocast_rms_norm
    from tabkit.nn.rmsnorm import AutocastRMSNorm

    for width, dtype in ((64, torch.bfloat16), (128, torch.float16), (256, torch.float32)):
        ln = LayerNorm(width, device="cuda").eval()
        rms = AutocastRMSNorm(width, device="cuda").eval()
        ln.layernorm_backend = rms.rmsnorm_backend = "triton"
        with torch.autocast("cuda"):
            base = torch.randn(2, 37, 11, width, device="cuda", dtype=dtype)
            prefix = base[:, :, :2].clone()
            grid = base[:, :, 2:].transpose(1, 2)
            offset_view = torch.randn(2, 37, width + 1, device="cuda", dtype=dtype)[..., 1:]
            for view in (grid, grid[0], grid[:1].expand_as(grid), offset_view):
                normalized = ln(view)
                assert normalized.is_contiguous()
                assert torch.equal(normalized, ln(view.contiguous()))
            update = torch.randn(grid.shape, device="cuda", dtype=dtype)
            assert try_add_autocast_rms_norm(grid[:1].expand_as(grid), update, rms, inplace=True) is None
            expected = grid + update
            for left, right in ((update.clone(), grid), (grid, update)):
                summed, normalized = try_add_autocast_rms_norm(left, right, rms, inplace=True)
                assert summed is left and torch.equal(summed, expected)
                assert torch.equal(normalized, rms(expected.contiguous()))
            assert torch.equal(base[:, :, :2], prefix)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
def test_residual_norms_preserve_rounding_and_storage():
    pytest.importorskip("triton")
    if torch.version.cuda is None or torch.cuda.get_device_capability() < (8, 0):
        pytest.skip("requires NVIDIA compute capability 8.0+")
    from tabkit.nn.residual import add_folded_rms_norm_, try_add_autocast_rms_norm
    from tabkit.nn.rmsnorm import AutocastRMSNorm

    with torch.autocast("cuda"), record_inference() as trace:
        for width in (64, 128, 256, 1024):
            norm = LayerNorm(width, bias=width != 256, device="cuda")
            norm.layernorm_backend = "auto"
            rms = AutocastRMSNorm(width, device="cuda")
            rms.rmsnorm_backend = "auto"
            x = torch.randn(37, width, device="cuda")
            update = torch.randn_like(x, dtype=torch.float16)
            residual = x + update
            if width == 256:
                scratch = x.clone()
                summed, normalized = add_folded_rms_norm_(scratch, update, 1e-5, backend="auto")
                assert summed is scratch and torch.equal(summed, residual)
                reference = folded_rms_norm(residual, 1e-5, output_dtype=update.dtype, backend="triton")
                torch.testing.assert_close(normalized, reference, rtol=0, atol=0)
                plain = torch.nn.RMSNorm(width, eps=1e-5, device="cuda")
                summed, normalized = try_add_autocast_rms_norm(x, update, plain, inplace=False, backend="auto")
                assert torch.equal(summed, residual)
                torch.testing.assert_close(normalized, plain(residual).half())
            summed, value = add_rms_norm(x, update, rms.weight, backend="auto", inplace=True)
            assert summed is x and torch.equal(summed, residual)
            torch.testing.assert_close(value, rms_norm(residual, rms.weight, backend="auto"))
            half = x.half()
            expected = half + update
            summed, value = try_add_autocast_rms_norm(half, update, rms, inplace=False)
            assert torch.equal(summed, expected)
            torch.testing.assert_close(value, rms(expected))
            summed, value = add_layer_norm(half, update, norm)
            assert torch.equal(summed, expected)
            torch.testing.assert_close(value, norm(expected))
            # Fusing a projection's input cast must leave the residual in FP32.
            norm.eval()
            reference = norm(x).half()
            reference_sum = norm(x + update).half()
            norm.autocast_output = True
            summed, value = add_layer_norm(x, update, norm)
            assert summed.dtype == x.dtype and torch.equal(summed, x + update)
            assert value.dtype == torch.float16 and torch.equal(value, reference_sum)
            projected = norm(x)
            assert projected.dtype == torch.float16 and torch.equal(projected, reference)
    assert trace.operator_backends["add_rmsnorm"] == trace.operator_backends["add_layernorm"] == {"triton"}


def test_fused_kernels_are_scoped_to_the_current_model(monkeypatch):
    from tabkit.models.lightpfn_v2.layers import _triton_ops

    monkeypatch.setattr(_triton_ops, "HAS_TRITON", True)
    monkeypatch.delenv("LIGHTPFN_FUSE_DISABLE", raising=False)
    assert not fused_kernels_enabled()
    with fused_kernels("auto"):
        assert _triton_ops.triton_enabled()
        with pytest.raises(RuntimeError), fused_kernels("torch"):
            assert not _triton_ops.triton_enabled()
            raise RuntimeError("test scope cleanup")
        assert _triton_ops.triton_enabled()
    assert not fused_kernels_enabled()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
def test_shared_cuda_norm_and_gate_numerics():
    pytest.importorskip("triton")
    if torch.version.cuda is None or torch.cuda.get_device_capability() < (8, 0):
        pytest.skip("requires NVIDIA compute capability 8.0+")
    from tabkit.models.causilo_v1_5.nn.layers.feedforward import _bf16_gated_product

    x = torch.randn(37, 3, 128, device="cuda", dtype=torch.float16).transpose(0, 1)
    weight = torch.randn(128, device=x.device)
    out = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    gate, value = x.contiguous(), torch.randn_like(out)
    with record_inference() as trace:
        with torch.autocast("cuda"):
            actual = layer_norm(x, (128,), weight, backend="triton")
            torch.testing.assert_close(actual, F.layer_norm(x, (128,), weight))
        assert folded_rms_norm(x, 1e-6, out=out, backend="triton") is out
        torch.testing.assert_close(out, F.rms_norm(x.float(), (128,), None, 1e-6).half())
        # Preserve FP32 phase arithmetic for both head layouts and positions.
        for axis in (-2, -3):
            q = x.unsqueeze(0)
            phase = torch.randn(q.size(axis), 64, device=x.device)
            tables = phase.cos(), phase.sin()
            actual = apply_rotary(q, tables, sequence_dim=axis, backend="triton")
            expected = apply_rotary(q, tables, sequence_dim=axis)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0, check_stride=True)
        expected = F.silu(gate) * value
        assert torch.equal(silu_mul(gate, value, backend="triton"), expected)
        for first in (False, True):
            packed = torch.cat((gate, value) if first else (value, gate), -1)
            fused = packed_swiglu(packed, gate_first=first, backend="triton", round_silu=True)
            assert torch.equal(fused, expected)
        # The BF16 path must not round the product to FP16 before storing.
        value[0, 0, 0], gate[0, 0, 0] = 500., 500.
        expected = (F.silu(gate.float()) * value.float()).bfloat16()
        with fused_kernels("auto"):
            product = _bf16_gated_product(value, gate)
        assert product.data_ptr() == value.data_ptr() and torch.equal(product, expected)
    assert trace.operator_backends["rotary"] == {"torch", "triton"}
    assert all(trace.operator_backends[op] == {"triton"} for op in ("rmsnorm", "layernorm", "swiglu"))

    empty = torch.empty(2, 0, 128, device="cuda", dtype=torch.bfloat16)
    with record_inference() as trace:
        assert silu_mul(empty, empty, backend="triton").shape == empty.shape
        result = packed_swiglu(empty, gate_first=True, backend="triton")
        assert result.shape == (2, 0, 64)
    assert not trace.triton_ops


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
def test_shared_cuda_wide_norms_and_strided_rotary():
    pytest.importorskip("triton")
    if torch.version.cuda is None or torch.cuda.get_device_capability() < (8, 0):
        pytest.skip("requires NVIDIA compute capability 8.0+")
    from tabkit.nn.rmsnorm import rms_norm

    for width in (64, 1024):
        x = torch.randn(37, width, device="cuda", dtype=torch.bfloat16)
        weight = torch.randn(width, device=x.device)
        bias = torch.randn_like(weight)
        with torch.autocast("cuda", dtype=x.dtype):
            actual = layer_norm(x, (width,), weight, bias, backend="triton")
            torch.testing.assert_close(actual, F.layer_norm(x, (width,), weight, bias))
            actual = rms_norm(x, weight, 1e-6, backend="triton")
            torch.testing.assert_close(actual, F.rms_norm(x, (width,), weight, 1e-6))

    # LightPFN rotates features after the CLS prefix in a packed K/V projection.
    q = torch.randn(3, 11, 2, 4, 16, device="cuda", dtype=torch.float16)[:, :, 0].transpose(1, 2)[:, :, 2:]
    phase = torch.randn(q.size(-2), 8, device=q.device, dtype=q.dtype)
    tables = phase.cos(), phase.sin()
    actual = apply_rotary(q, tables, sequence_dim=-2, interleaved=True, backend="triton")
    expected = apply_rotary(q, tables, sequence_dim=-2, interleaved=True)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0, check_stride=True)


@pytest.mark.parametrize("bias", [False, True])
def test_shared_multihead_matches_pytorch_masks_cache_and_backward(bias):
    from tabkit.nn import TabMultiheadAttention
    from tabkit.nn.kv_cache import KVCacheEntry

    layer = TabMultiheadAttention(16, 2, dropout=0.3, bias=bias).eval()
    reference = torch.nn.MultiheadAttention(16, 2, bias=bias, batch_first=True)
    reference.load_state_dict(layer.state_dict(), strict=True)
    query = torch.randn(2, 3, 4, 16, requires_grad=True)
    support = torch.randn(2, 3, 7, 16, requires_grad=True)
    pad = torch.zeros(2, 3, 7, dtype=torch.bool)
    pad[1, :, -1] = True
    mask = torch.zeros(4, 7, dtype=torch.bool)
    mask[0, 2] = True
    expected = reference(
        query.flatten(0, 1),
        support.flatten(0, 1),
        support.flatten(0, 1),
        key_padding_mask=pad.flatten(0, 1),
        attn_mask=mask,
        need_weights=False,
    )[0].reshape_as(query)
    actual, key, value = layer(
        query, support, support, key_padding_mask=pad, attn_mask=mask, need_kv=True
    )
    torch.testing.assert_close(actual, expected)
    replay = layer(
        query,
        cached_kv=KVCacheEntry(key, value),
        key_padding_mask=pad,
        attn_mask=mask.expand(2, 3, 2, 4, 7),
    )
    torch.testing.assert_close(replay, expected)
    torch.testing.assert_close(
        torch.autograd.grad(replay.sum(), (query, support)),
        torch.autograd.grad(expected.sum(), (query, support)),
    )
    with pytest.raises(ValueError, match="attn_mask"):
        layer(query, support, support, attn_mask=mask.T)
    with pytest.raises(ValueError, match="key_padding_mask"):
        layer(query, support, support, key_padding_mask=pad[0])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.no_grad()
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_packed_key_normalization_preserves_values_and_hooks(dtype):
    pytest.importorskip("triton")
    from tabkit.models.kumo.layers import Block, Rotary
    from tabkit.models.seldon.attention import MultiheadAttention as SeldonAttention
    from tabkit.nn._backends import configure_operators
    from tabkit.nn.rmsnorm import HAS_FUSED_RMS_NORM

    if not HAS_FUSED_RMS_NORM or torch.cuda.get_device_capability() < (8, 0):
        pytest.skip("requires fused ATen head reductions and NVIDIA compute capability 8.0+")
    x = torch.randn(2, 3, 17, 128, device="cuda", dtype=dtype)
    kumo = Block(128, 4, rope=Rotary(32)).attn.cuda()
    seldon = SeldonAttention(128, 4, bias=False).cuda()
    with torch.autocast("cuda", dtype=dtype):
        for layer in (kumo, seldon):
            configure_operators(layer, rmsnorm_backend="auto")
            k, v = layer.key_value(x)
            assert k.untyped_storage().data_ptr() == v.untyped_storage().data_ptr()
            if layer is kumo:
                # Replacing the normalized keys through a hook must still work.
                with layer.key_transform.register_forward_hook(lambda m, args, out: -out):
                    negated, expected_v = layer.key_value(x)
                expected_k = -negated
            else:
                projection = F.linear(x, layer.in_proj_weight[128:])
                expected_k, expected_v = layer._key_value_heads(*projection.chunk(2, -1))
            torch.testing.assert_close(k, expected_k, rtol=0, atol=0)
            torch.testing.assert_close(v, expected_v, rtol=0, atol=0)


@pytest.mark.parametrize("family", ["kumo", "tabfm"])
def test_projected_attention_hook_controls_the_residual(family):
    block = import_module(f"tabkit.models.{family}.layers").Block(16, 2, site=f"{family}.icl.rows")
    # Kumo initializes the output projection to zero.
    torch.nn.init.normal_(block.attn.out_lin.weight)
    rows = torch.randn(2, 5, 16)
    kv = block.projections(rows[:, :3])
    query = rows[:, 3:]
    expected = query + block.mlp(query)
    assert not torch.allclose(block(query, kv), expected)
    with block.attn.register_forward_hook(lambda m, args, out: torch.zeros_like(out)):
        torch.testing.assert_close(block(query, kv), expected)
    torch.testing.assert_close(block(query, kv), block(rows, kv)[:, 3:])

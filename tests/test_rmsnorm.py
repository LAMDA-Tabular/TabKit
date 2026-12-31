import pytest
import torch
from torch.nn import functional as F

import tabkit as tk
from tabkit.nn import apply_rotary, rotary_rms_norm
from tabkit.nn.rmsnorm import record_rmsnorm_backends, rms_norm


def test_cpu_default_and_auto_preserve_gradients():
    x = torch.randn(3, 12, requires_grad=True)
    w = torch.rand(12, requires_grad=True)
    with record_rmsnorm_backends() as used:
        expected = F.rms_norm(x, (12,), w, 1e-6)
        for backend in ("torch", "auto"):
            actual = rms_norm(x, w, 1e-6, backend=backend)
            torch.testing.assert_close(actual, expected)
            torch.testing.assert_close(
                torch.autograd.grad(actual.sum(), (x, w)),
                torch.autograd.grad(expected.sum(), (x, w), retain_graph=True),
            )
        assert used == {"torch"}
    with pytest.raises(RuntimeError, match="Triton RMSNorm"):
        rms_norm(x, w, backend="triton")


@pytest.mark.parametrize("norm_first", [False, True])
def test_rotary_rms_norm_preserves_gradients_on_cpu(norm_first):
    x = torch.randn(2, 3, 7, 16, requires_grad=True)
    w = torch.randn(16, requires_grad=True)
    phase = torch.randn(7, 8, requires_grad=True)
    tables = phase.cos(), phase.sin()
    if norm_first:
        expected = apply_rotary(F.rms_norm(x, (16,), w, 1e-6), tables, sequence_dim=-2)
    else:
        expected = F.rms_norm(apply_rotary(x, tables, sequence_dim=-2), (16,), w, 1e-6)
    result = rotary_rms_norm(x, tables, w, 1e-6, sequence_dim=-2, backend="auto", norm_first=norm_first)
    torch.testing.assert_close(result, expected)
    inputs = x, w, phase
    torch.testing.assert_close(
        torch.autograd.grad(result.sum(), inputs, retain_graph=True),
        torch.autograd.grad(expected.sum(), inputs),
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
def test_strided_grids_match_dense_rmsnorm():
    pytest.importorskip("triton")
    if torch.version.cuda is None or torch.cuda.get_device_capability() < (8, 0):
        pytest.skip("requires NVIDIA compute capability 8.0+")
    x = torch.randn(3, 11, 9, 256, device="cuda")
    weight = torch.randn(256, device=x.device)
    for grid in (x[0, :, 1::2], x[:, :, 1:].transpose(1, 2), x[:1].expand(3, -1, -1, -1)):
        assert not grid.is_contiguous()
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            actual = rms_norm(grid, weight, 1e-5, backend="triton", output_dtype=dtype)
            reference = rms_norm(grid.contiguous(), weight, 1e-5, backend="triton", output_dtype=dtype)
            assert actual.is_contiguous()
            torch.testing.assert_close(actual, reference, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
def test_rotary_rms_norm_reads_packed_projections():
    pytest.importorskip("triton")
    if torch.version.cuda is None or torch.cuda.get_device_capability() < (8, 0):
        pytest.skip("requires supported NVIDIA hardware")
    from tabkit.nn.rmsnorm import HAS_FUSED_RMS_NORM

    for dtype in (torch.float16, torch.bfloat16, torch.float32):
        for axis, width, interleaved, fp32 in (
            (-3, 32, False, True), (-3, 64, False, False),
            (-2, 16, False, False), (-2, 128, True, False),
        ):
            if width != 16 and not HAS_FUSED_RMS_NORM:
                continue
            packed = torch.randn(2, 3, 17, 2, 5, width, device="cuda", dtype=dtype)
            key, value = packed.unbind(-3)
            original = value.clone()
            x = key if axis == -3 else key.transpose(-2, -3)
            phase = torch.randn(17, width // 2, device=x.device)
            if not fp32 and not interleaved:
                phase = phase.to(dtype)
            tables = phase.cos(), phase.sin()
            gain = torch.randn(width, device=x.device) if axis == -2 else None
            rotated = apply_rotary(
                x.float() if fp32 else x, tables, sequence_dim=axis, interleaved=interleaved,
            )
            expected = F.rms_norm(rotated.float(), (width,), gain, 1e-6)
            output_dtype = torch.float32 if fp32 else dtype
            with tk.record_inference() as trace:
                actual = rotary_rms_norm(
                    x, tables, gain, 1e-6, sequence_dim=axis, interleaved=interleaved,
                    fp32_rotation=fp32, output_dtype=output_dtype, backend="auto",
                )
            assert trace.operator_backends["rotary_rmsnorm"] == {"triton"}
            torch.testing.assert_close(actual, expected.to(output_dtype))
            direct = rms_norm(x, gain, 1e-6, backend="auto", output_dtype=dtype)
            torch.testing.assert_close(direct, F.rms_norm(x.float(), (width,), gain, 1e-6).to(dtype))
            if axis == -2 and not interleaved:
                expected = apply_rotary(
                    F.rms_norm(x.float(), (width,), gain, 1e-6).to(dtype), tables, sequence_dim=axis,
                )
                with tk.record_inference() as trace:
                    actual = rotary_rms_norm(
                        x, tables, gain, 1e-6, sequence_dim=axis, norm_first=True, backend="auto",
                    )
                assert trace.operator_backends["rmsnorm_rotary"] == {"triton"}
                torch.testing.assert_close(actual, expected)
            assert torch.equal(value, original)


def test_instance_backend_and_checkpoint(tmp_path, monkeypatch):
    from tabkit.nn import rmsnorm

    monkeypatch.setattr(rmsnorm, "_CUSTOM", rmsnorm._CUSTOM.copy())
    name = "test_rmsnorm"

    def custom(x, weight, eps, *, output_dtype, rope):
        assert output_dtype is None and rope is None
        return F.rms_norm(x, (x.size(-1),), weight, eps)

    tk.register_rmsnorm_backend(name, custom)
    cfg = tk.KumoConfig(
        cell_channels=32,
        icl_channels=64,
        num_embedding_layers=1,
        num_icl_layers=1,
        rmsnorm_backend=name,
    )
    model = tk.AutoModelForTabClassification.from_config(cfg).eval()
    model.save_pretrained(tmp_path)
    own = tk.AutoModelForTabClassification.from_pretrained(tmp_path)
    other = tk.AutoModelForTabClassification.from_pretrained(
        tmp_path, rmsnorm_backend="torch"
    )
    args = (
        torch.randn(2, 9, 4),
        torch.zeros(2, 7, dtype=torch.long),
        torch.zeros(2, 4, dtype=torch.bool),
    )
    with torch.no_grad(), record_rmsnorm_backends() as observed:
        result = own(*args)
        assert observed == {name}
        observed.clear()
        torch.testing.assert_close(other(*args), result)
        assert observed == {"torch"}
    with pytest.raises(ValueError, match="Unknown RMSNorm"):
        tk.KumoConfig(rmsnorm_backend="typo")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("rotary", [False, True])
def test_cuda_backend_precision_and_layout(dtype, rotary):
    pytest.importorskip("triton")
    if torch.version.cuda is None or torch.cuda.get_device_capability() < (8, 0):
        pytest.skip("requires supported NVIDIA hardware")
    x = torch.randn(2, 7, 2, 64, device="cuda", dtype=dtype)[..., ::2]
    w = torch.rand(64, device=x.device)[::2]
    phase = torch.randn(x.size(-3), 16, device=x.device)
    rope = (phase.cos().to(dtype), phase.sin().to(dtype)) if rotary else None
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        for output_dtype in (None, dtype, torch.float16):
            opts = dict(rope=rope, output_dtype=output_dtype)
            expected = rms_norm(x, w, 1e-6, **opts)
            with record_rmsnorm_backends() as used:
                result = rms_norm(x, w, 1e-6, backend="auto", **opts)
                assert used == {"triton"}
            torch.testing.assert_close(result, expected)
        empty = x[:, :0]
        expect_empty = rms_norm(empty, w)
        torch.testing.assert_close(rms_norm(empty, w, backend="triton"), expect_empty)
        with record_rmsnorm_backends() as used:
            rms_norm(x[..., :11], backend="auto")
            assert used == {"torch"}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_official_automatic_kernel_eligibility(monkeypatch):
    from tabkit.models.inpriora.layers import ops
    from tabkit.nn.rmsnorm import autocast_rms_norm
    from tabkit.nn import swiglu

    pytest.importorskip("triton")
    if torch.version.cuda is None or torch.cuda.get_device_capability() < (8, 0):
        pytest.skip("requires supported NVIDIA hardware")

    x = torch.randn(7, 64, device="cuda")
    half = x.half()
    monkeypatch.delenv("INPRIORA_DISABLE_TRITON", raising=False)
    with torch.inference_mode(), record_rmsnorm_backends() as seen:
        autocast_rms_norm(half, None, 1e-6, backend="auto")
        ops.rms_norm(x, backend="auto")
        assert seen == {"torch"}
        seen.clear()
        with torch.autocast("cuda", dtype=torch.float16):
            autocast_rms_norm(x, None, 1e-6, backend="auto")
        ops.rms_norm(half, backend="auto")
        assert seen == {"triton"}
        fused = swiglu.triton_swiglu(half, gate_first=False)
        assert fused is not None
        torch.testing.assert_close(ops.swiglu(half, backend="auto"), fused)
        monkeypatch.setenv("INPRIORA_DISABLE_TRITON", "1")
        seen.clear()
        ops.rms_norm(half, backend="auto")
        assert seen == {"torch"}
        monkeypatch.setattr(swiglu, "triton_swiglu", lambda *a, **kw: pytest.fail("disabled"))
        torch.testing.assert_close(ops.swiglu(half, backend="auto"), ops.swiglu(half))

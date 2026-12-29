"""Check block boundaries, state updates and the fitted class hierarchy."""

import weakref

import numpy as np
import pytest
import torch

import tabkit as tk
from tabkit.nn import gated_delta_rule, mamba3_siso
from tiny_models import small_config


@pytest.mark.parametrize("delta", [False, True], ids=["trapezoid", "delta"])
def test_block_scan_matches_recurrence(delta):
    rng = torch.Generator().manual_seed(493)
    rows = 257  # Five blocks, including one partial block and an odd reduction level.
    q, k, v = torch.randn(3, 2, 3, rows, 4, generator=rng).unbind()
    a, b, c = torch.rand(3, 2, 3, rows, 1, generator=rng).unbind()
    q_in, k_in, v_in = (t.transpose(1, 2) for t in (q, k, v))
    decay = -a.squeeze(-1).transpose(1, 2)
    if delta:
        actual = gated_delta_rule(q_in, k_in, v_in, decay, b.squeeze(-1).transpose(1, 2))
        q, k = (t / (t.square().sum(-1, keepdim=True) + 1e-6).sqrt() for t in (q, k))
        q = q / q.size(-1) ** 0.5
    else:
        bias = torch.randn(1, 4, generator=rng)
        actual = mamba3_siso(
            q_in[:, :, :1], k_in[:, :, :1], v_in, decay,
            (b + c).squeeze(-1).transpose(1, 2), (b / c).log().squeeze(-1).transpose(1, 2),
            q_bias=bias, k_bias=-bias,
        )
        q, k = q[:, :1] + bias, k[:, :1] - bias
    state = torch.zeros(2, 3, 4, 4)
    previous = torch.zeros_like(state)
    expected = []
    for i in range(rows):
        key = k[:, :, i:i+1]
        value = v[:, :, i:i+1]
        if not delta:
            state = state + c[:, :, i:i+1] * previous
        state = state * (-a[:, :, i:i+1]).exp()
        if delta:
            value = value - key @ state
        previous = key.transpose(-2, -1) @ value
        state = state + b[:, :, i:i+1] * previous
        expected.append(q[:, :, i:i+1] @ state)
    torch.testing.assert_close(actual.transpose(1, 2), torch.cat(expected, dim=2), atol=1e-5, rtol=1e-5)


def test_uncached_prediction_releases_fold_owner():
    head = tk.AutoModelForTabClassification.from_name(
        "FirePFN", interface="native", **small_config("FirePFN", "classification")
    ).eval()
    owner = weakref.ref(head)
    data = np.random.default_rng(1).normal(size=(28, 4))
    head.predict(tk.TabTask(data[:-4], np.arange(24) % 2, data[-4:]))
    del head
    # A subsequent fold borrows the network before cyclic garbage collection.
    assert owner() is None


def test_class_tree_preserves_labels_and_query_order():
    head = tk.AutoModelForTabClassification.from_name(
        "FirePFN", interface="native", **small_config("FirePFN", "classification")
    ).eval()
    data = np.random.default_rng(6).normal(size=(63, 7))
    x, q = data[:-7], data[-7:]
    y = np.arange(len(x)) % 14 + 42
    joint = head.predict(tk.TabTask(x, y, q))
    np.testing.assert_array_equal(joint.classes, np.arange(42, 56))
    np.testing.assert_allclose(joint.probabilities.sum(-1), 1.0, atol=1e-6)
    for content in ("repr", "kv"):
        ctx = head.prepare_context(x, y, cache_content=content, stream_from_cpu=True)
        out = ctx.predict(q, query_batch_size=3)
        np.testing.assert_allclose(out.probabilities, joint.probabilities, atol=2e-6)


def test_scan_policy_and_autograd_fallback():
    q = torch.randn(1, 7, 2, 4, requires_grad=True)
    dt = torch.rand(1, 7, 2)
    bias = torch.zeros(2, 4, requires_grad=True)
    with tk.record_inference() as trace:
        x = gated_delta_rule(q, q, q, -dt, dt, backend="auto")
        y = mamba3_siso(x, x, q, -dt, dt, dt, q_bias=bias, k_bias=bias, backend="auto")
    for grad in torch.autograd.grad(y.sum(), (q, bias)):
        assert torch.isfinite(grad).all() and grad.abs().sum() > 0
    for operator in ("mamba3", "gated_delta"):
        assert trace.operator_backends[operator] == {"torch"}
    with pytest.raises(RuntimeError, match="fla requires"):
        gated_delta_rule(q, q, q, -dt, dt, backend="fla")
    with pytest.raises(RuntimeError, match="mamba_ssm requires"):
        mamba3_siso(q, q, q, -dt, dt, dt, q_bias=bias, k_bias=bias, backend="mamba_ssm")


@pytest.mark.parametrize("op,provider,sm", [("gated_delta", "fla", 8), ("mamba3", "mamba_ssm", 9)])
@torch.inference_mode()
def test_scan_cuda_provider_matches_torch(op, provider, sm):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < sm:
        pytest.skip("Requires a supported CUDA GPU")
    pytest.importorskip(provider)
    rng = torch.Generator(device="cuda").manual_seed(92)
    q, k = torch.randn(2, 2, 131, 4, 64, device="cuda", generator=rng, dtype=torch.bfloat16).unbind()
    dt = torch.rand(2, 131, 4, device="cuda", generator=rng)
    if op == "mamba3":
        bias = torch.randn(1, 64, device="cuda", generator=rng)
        args = (q[:, :, :1], k[:, :, :1], q, -dt, dt, dt - 0.5)
        fn, kwargs = mamba3_siso, dict(q_bias=bias, k_bias=-bias)
    else:
        args = (q, k, torch.cat((k, q), -1), -dt, dt)
        fn, kwargs = gated_delta_rule, {}
    reference = fn(*args, **kwargs)
    with tk.record_inference() as trace:
        result = fn(*args, backend="auto", **kwargs)
    assert trace.operator_backends[op] == {provider}
    assert trace.metrics()[f"{op}_backends_used"] == provider
    assert result.dtype == reference.dtype
    error = (result.float() - reference.float()).norm() / reference.float().norm()
    assert error < 0.02

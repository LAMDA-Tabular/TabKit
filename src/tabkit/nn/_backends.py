"""Backend choices for shared operators and optional family-specific kernels."""

from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps

import torch
from torch.nn.modules import module as torch_module

from ..kernels.recurrence import SCAN_PROVIDERS
from ..kernels.triton import is_feature_grid
from ._attention_trace import current_phase

FUSION_BACKENDS = ("torch", "auto", "triton")
FUSION_OPTIONS = {
    "rmsnorm_backend": "RMSNorm",
    "layernorm_backend": "LayerNorm",
    "rotary_backend": "RoPE",
    "swiglu_backend": "SwiGLU",
    "gated_delta_backend": "Gated Delta Rule",
    "mamba3_backend": "Mamba-3 SISO",
    "fused_backend": "model-specific fused kernels",
}
_observed = ContextVar("operator_backends", default=None)


# A family may fuse several operations in a single kernel. Pass its policy
# through functional helpers without changing global state or checkpoint tensors.
_fused_enabled = ContextVar("model_fused_kernels", default=False)


def fused_kernels_enabled():
    return not torch.compiler.is_compiling() and _fused_enabled.get()


def has_forward_hooks(module):
    """A fused call must not skip an observed module's pre- or post-forward hooks."""
    return bool(
        module._forward_hooks or module._forward_pre_hooks
        or torch_module._global_forward_hooks or torch_module._global_forward_pre_hooks
    )


def can_inline_forward(module, cls):
    """Only bypass an unmodified, unobserved module in eager inference."""
    return (
        type(module) is cls and not module.training
        and not torch.is_grad_enabled() and not torch.compiler.is_compiling()
        and "forward" not in vars(module) and getattr(module, "_compiled_call_impl", None) is None
        and not has_forward_hooks(module)
    )


def aligned_residual(x, update, *, allow_grid=False):
    """Allow one transposed or sliced grid only for kernels with stride support."""
    if (
        not x.is_cuda or x.device != update.device or x.shape != update.shape
        or not x.ndim or not x.numel() or x.is_neg() or update.is_neg()
        or update.dtype not in (torch.float32, torch.float16, torch.bfloat16)
    ):
        return False
    if x.is_contiguous():
        return update.is_contiguous() or (allow_grid and is_feature_grid(update))
    return allow_grid and update.is_contiguous() and is_feature_grid(x)


@contextmanager
def fused_kernels(backend):
    token = _fused_enabled.set(backend == "auto")
    try:
        yield
    finally:
        _fused_enabled.reset(token)


def with_fused_kernels(method):
    """Use the owning network's kernel policy for one execution."""

    @wraps(method)
    def run(self, *args, **kwargs):
        with fused_kernels(self.fused_backend):
            return method(self, *args, **kwargs)

    return run


def operator_defaults(config, *, benchmark):
    """All supported operators share one policy, including on newly registered models."""
    backend = "auto" if benchmark else "torch"
    return {key: backend for key in FUSION_OPTIONS if hasattr(config, key)}


def operator_backends(option):
    provider = SCAN_PROVIDERS.get(option.removesuffix("_backend"))
    if provider is not None:
        return ("torch", "auto", provider.backend)
    if option == "fused_backend":
        # Composite fast paths always have shape-specific PyTorch fallbacks.
        return ("torch", "auto")
    if option == "rmsnorm_backend":
        from .rmsnorm import rmsnorm_backends

        return rmsnorm_backends()
    return FUSION_BACKENDS


def configure_operators(network, config=None, **overrides):
    """Apply declared operator choices to the matching modules of this network only."""
    settings = {key: getattr(config, key) for key in FUSION_OPTIONS if hasattr(config, key)}
    for key, backend in overrides.items():
        if key not in FUSION_OPTIONS or backend not in operator_backends(key):
            raise ValueError(f"Unknown operator choice {key}={backend!r}")
        settings[key] = backend
    for module in network.modules():
        for key, backend in settings.items():
            if hasattr(module, key):
                setattr(module, key, backend)


@contextmanager
def record_operator_backends(*, triton_by_phase=None):
    # A composite policy is not itself an observed operator.
    observed = {key.removesuffix("_backend"): set() for key in FUSION_OPTIONS if key != "fused_backend"}
    token = _observed.set((observed, triton_by_phase))
    try:
        yield observed
    finally:
        _observed.reset(token)


@contextmanager
def suspend_operator_recording():
    """Keep warmup and kernel self-checks out of the caller's operator summary."""
    token = _observed.set(None)
    try:
        yield
    finally:
        _observed.reset(token)


def observe(operator, backend):
    """Report a dispatched operation. Use family.name for specialized kernels."""
    if torch.compiler.is_compiling() or (active := _observed.get()) is None:
        return
    observed, triton_by_phase = active
    if operator not in observed:
        observed[operator] = set()
    observed[operator].add(backend)
    # Mamba-3 SISO calls Triton directly. FLA selects its own kernel at runtime.
    if triton_by_phase is not None and (
        backend == "triton" or (operator == "mamba3" and backend == "mamba_ssm")
    ):
        triton_by_phase[current_phase.get()].add(operator)

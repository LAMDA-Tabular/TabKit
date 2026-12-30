"""Low-level numerical kernels, loaded explicitly by their callers."""

from importlib.util import find_spec

from ....nn._backends import fused_kernels_enabled

_HAS_TRITON = find_spec("triton") is not None


def triton_enabled():
    return _HAS_TRITON and fused_kernels_enabled()

"""Warnings for fallback transforms and context subsampling.

Callers can turn every fallback into an error with ``strict_pipeline()``, or
select a specific warning using ``strict_pipeline(SvdFallbackWarning)``.
"""

from __future__ import annotations

import warnings
from contextlib import contextmanager


class DegradedPipelineWarning(UserWarning):
    """Nori gave the model less than the configured pipeline promised.

    The prediction is still returned. Subclasses say which fallback ran; catch
    this base class to mean "any loss of fidelity I did not ask for".

    Subclasses ``UserWarning`` so callers who already filter that keep matching.
    """


class SvdFallbackWarning(DegradedPipelineWarning):
    """The high-dimensional feature SVD failed and was worked around.

    A ``fit`` failure passes the raw (unprojected) columns through; a
    ``transform`` failure hands ``svd_all`` a single all-zero column — every
    feature dropped — or ``svd_binary`` only its non-binary keep-columns. See
    ``HighDimFeatureSelector``.
    """


class ContextSubsampledWarning(DegradedPipelineWarning):
    """Context rows were dropped so the request would fit the element budget.

    The declarative way to refuse this is ``memory_policy={"allow_subsample": False}``,
    which raises before any prediction is computed.
    """


class CacheQuantizedWarning(DegradedPipelineWarning):
    """The context key/value cache was quantized to int8 to keep it resident (or
    offloadable) under the configured memory budget.

    Measured cost is small (``|dR2| ~ 6e-6``), but it is a real, requested-then-
    silently-granted-anyway fidelity loss, not merely a slowdown -- unlike
    ``offload_to_host``, which moves bytes without changing them. The
    declarative way to refuse this is ``memory_policy={"allow_quantization": False}``,
    which keeps every rung bit-exact and offloads to host RAM sooner instead.
    """


@contextmanager
def strict_pipeline(*categories: type[Warning]):
    """Make degradation warnings fatal for the duration of the block.

    Args:
        *categories: which to escalate; defaults to
            :class:`DegradedPipelineWarning`, i.e. all of them. Pass a subclass
            to escalate just that fallback.

    The filter is restored on exit, so this is safe inside a library or a loop
    over many datasets — one strict prediction does not silence or harden the
    next one.
    """
    with warnings.catch_warnings():
        for category in categories or (DegradedPipelineWarning,):
            warnings.simplefilter("error", category)
        yield

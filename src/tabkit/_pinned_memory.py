"""Process-wide admission for fitted caches backed by CUDA pinned host memory."""

import logging
from contextlib import ExitStack, contextmanager
from threading import Lock

import torch

from ._cgroup_memory import host_memory_budget as _pin_budget

_logger = logging.getLogger(__name__)
_lock = Lock()
_pending_payload = 0


def _configure_pinned_allocator():
    """Limit rounding for large tensors without overriding user allocator options."""
    if torch.version.cuda is None or torch.__version__ < "2.13":
        return
    get_settings = getattr(torch._C, "_accelerator_getAllocatorSettings", None)
    set_settings = getattr(torch._C, "_accelerator_setAllocatorSettings", None)
    if get_settings is None or set_settings is None:
        return
    settings = get_settings()
    if "pinned_max_round_threshold_mb" in settings or "pinned_max_cached_size_mb" in settings:
        return
    # PyTorch 2.13 reuses a block from the same power-of-two bucket without
    # checking its size. Bypass caching for large, exact-size allocations
    # there so a later, larger request cannot receive an undersized block.
    option = (
        "pinned_max_cached_size_mb"
        if torch.__version__ < "2.14"
        else "pinned_max_round_threshold_mb"
    )
    try:
        set_settings(",".join(filter(None, (settings, f"{option}:1"))))
    except (ValueError, RuntimeError) as exc:
        # Some builds expose the setter before the option. A failed parse
        # can leave the rejected string in the process-wide settings.
        if option not in str(exc) or "unrecognized" not in str(exc).lower():
            raise
        set_settings(settings)


def pinning_fits(payload_bytes):
    """Estimate admission for a group. Only a reservation authorizes allocation."""
    pool = _host_pool_bytes()
    # Include idle pool blocks. New blocks may round up to the next power of two.
    return pool is not None and pool + 2 * (_pending_payload + payload_bytes) <= _pin_budget()


def _host_pool_bytes():
    stats = getattr(torch.cuda.memory, "host_memory_stats", None)
    return stats().get("allocated_bytes.current") if stats is not None else None


@contextmanager
def reserve_pinned_memory(payload_bytes, *, reclaim_on_pressure=False):
    """Reserve headroom until the allocator accounts for the new host tensors."""
    global _pending_payload
    with _lock:
        allowed = pinning_fits(payload_bytes)
        if reclaim_on_pressure and not allowed and _host_pool_bytes():
            # After refit, completed copies can still count as active until the
            # host allocator polls their events. Recheck once before reloading.
            release = getattr(torch.accelerator.memory, "empty_host_cache", None)
            if release is not None:
                release()
                allowed = pinning_fits(payload_bytes)
        if allowed:
            _configure_pinned_allocator()
            _pending_payload += payload_bytes
    try:
        yield allowed
    finally:
        if allowed:
            with _lock:
                _pending_payload -= payload_bytes


def try_pin(payload_bytes, allocate):
    """Try one group of host allocations. Never copy or synchronize in allocate."""
    with reserve_pinned_memory(payload_bytes) as allowed:
        if not allowed:
            return None
        try:
            return allocate()
        except (MemoryError, torch.OutOfMemoryError):
            pass
        except RuntimeError as error:
            message = str(error).lower()
            allocation_errors = (
                "out of memory",
                "can't allocate memory",
                "cannot allocate memory",
                "operation not permitted",
            )
            # CUDA can report cudaErrorInvalidValue for a pinned host allocation.
            # Keep this exception local to allocation, never to a device copy.
            if message.partition("\n")[0] == "cuda error: invalid argument":
                _logger.warning(
                    "CUDA declined pinned host allocation for %d bytes. Using pageable memory.",
                    payload_bytes,
                )
            elif not any(reason in message for reason in allocation_errors):
                raise
    return None


def try_pinned_copies(tensors):
    """Allocate a complete group before starting any transfers into it."""
    sources = tuple(tensors)
    targets = try_pin(
        sum(t.nbytes for t in sources),
        lambda: [torch.empty(t.shape, dtype=t.dtype, device="cpu", pin_memory=True) for t in sources],
    )
    if targets is None:
        return None
    devices = {t.device for t in sources if t.is_cuda}
    with ExitStack() as copies_in_flight:
        for device in devices:
            copies_in_flight.callback(torch.cuda.current_stream(device).synchronize)
        for dst, src in zip(targets, sources, strict=True):
            dst.copy_(src, non_blocking=src.is_cuda)
    return targets

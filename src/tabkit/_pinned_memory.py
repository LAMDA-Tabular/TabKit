"""Process-wide admission for fitted caches backed by CUDA pinned host memory."""

import logging
from contextlib import ExitStack, contextmanager, nullcontext
from contextvars import ContextVar
from threading import Lock

import torch

from ._cgroup_memory import host_memory_budget as _pin_budget

_logger = logging.getLogger(__name__)
_lock = Lock()
_pending_payload = 0
# A tensor loader can reserve an entire archive and try pinning each storage
# before it reconstructs the member caches.
pin_tensors_on_load = ContextVar("pin_tensors_on_load", default=False)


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


def _release_idle_blocks():
    release = getattr(torch.accelerator.memory, "empty_host_cache", None)
    if release is not None:
        release()


@contextmanager
def reserve_pinned_memory(payload_bytes, *, reclaim_on_pressure=False):
    """Reserve headroom until the allocator accounts for the new host tensors."""
    global _pending_payload
    with _lock:
        allowed = pinning_fits(payload_bytes)
        if reclaim_on_pressure and not allowed and _host_pool_bytes():
            # After refit, completed copies can still count as active until the
            # host allocator polls their events. Recheck once before reloading.
            _release_idle_blocks()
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


def _try_allocate(allocate):
    """Handle host allocation failures only. Copies and synchronization must propagate errors."""
    try:
        return allocate()
    except (MemoryError, torch.OutOfMemoryError):
        return None
    except RuntimeError as error:
        message = str(error).lower()
        allocation_errors = (
            "out of memory",
            "can't allocate memory",
            "cannot allocate memory",
            "operation not permitted",
        )
        if message.partition("\n")[0] != "cuda error: invalid argument" and not any(
            reason in message for reason in allocation_errors
        ):
            raise
    return None


def try_pin(payload_bytes, allocate):
    """Try one indivisible allocation under the shared host budget."""
    with reserve_pinned_memory(payload_bytes) as allowed:
        return _try_allocate(allocate) if allowed else None


def _pinned_buffers(specs, *, retry_only=False):
    """Admit a group once, then retry only failed allocations under the host budget."""
    def allocate(index):
        shape, dtype = specs[index]
        return _try_allocate(
            lambda: torch.empty(shape, dtype=dtype, device="cpu", pin_memory=True)
        )

    sizes = [shape.numel() * dtype.itemsize for shape, dtype in specs]
    if retry_only:
        # The archive loader already attempted these storages under a live reservation.
        targets = [None] * len(specs)
    else:
        with reserve_pinned_memory(sum(sizes)) as allowed:
            if not allowed:
                return None
            targets = [allocate(i) for i in range(len(specs))]

    missing = [i for i, dst in enumerate(targets) if dst is None]
    if missing:
        _release_idle_blocks()
        size = sum(sizes[i] for i in missing)
        reservation = nullcontext(True) if retry_only else reserve_pinned_memory(size)
        with reservation as allowed:
            if allowed:
                for i in missing:
                    targets[i] = allocate(i)
        remaining = sum(sizes[i] for i in missing if targets[i] is None)
        if remaining:
            _logger.warning("Keeping %d bytes of the member cache in pageable memory.", remaining)
    return targets


def allocate_cache_buffers(tensors, *, members=None):
    """Provide independent host buffers for caches whose writers schedule their own copies."""
    sources = tuple(tensors)
    specs = [
        (t.shape if members is None else torch.Size((members, *t.shape[1:])), t.dtype)
        for t in sources
    ]
    buffers = _pinned_buffers(specs)
    if buffers is None:
        return None
    return {
        id(t): dst if dst is not None else torch.empty(shape, dtype=dtype, device="cpu")
        for t, (shape, dtype), dst in zip(sources, specs, buffers, strict=True)
    }


def try_pinned_copies(tensors):
    """Keep successfully pinned tensors and leave failed CPU sources in place."""
    sources = tuple(tensors)
    targets = _pinned_buffers(
        [(t.shape, t.dtype) for t in sources],
        retry_only=pin_tensors_on_load.get() and all(t.is_cpu for t in sources),
    )
    if targets is None:
        return None
    devices = {t.device for t in sources if t.is_cuda}
    with ExitStack() as copies_in_flight:
        for device in devices:
            copies_in_flight.callback(torch.cuda.current_stream(device).synchronize)
        for i, (dst, src) in enumerate(zip(targets, sources, strict=True)):
            if dst is None:
                # A reloaded CPU tensor can stay in its existing storage.
                targets[i] = src.cpu()
            else:
                dst.copy_(src, non_blocking=src.is_cuda)
    return targets

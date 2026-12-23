"""Transfer large fitted K/V layers without changing attention batches."""

from contextlib import contextmanager

import torch

from ...._pinned_memory import pinning_fits, try_pin
from .memory import execution_budget

_MIN_LAYER_BYTES = 64 << 20


def _pinned_pair(pair):
    return try_pin(
        pair.nbytes,
        lambda: pair.map(lambda t: torch.empty_like(t, device="cpu", pin_memory=True)),
    )


@contextmanager
def host_cache_copies(device, payload_bytes):
    """Give this fitted cache its own host storage and finish every copy before returning it."""
    stream = None
    if device.type == "cuda" and payload_bytes >= _MIN_LAYER_BYTES and pinning_fits(payload_bytes):
        try:
            stream = torch.cuda.Stream(device=device)
        except torch.cuda.OutOfMemoryError:
            pass
    enabled = stream is not None

    def to_host(pair):
        nonlocal enabled
        if enabled:
            host = _pinned_pair(pair)
            if host is not None:
                stream.wait_stream(torch.cuda.current_stream(device))
                with torch.cuda.stream(stream):
                    for dst, src in zip(host.tensors, pair.tensors, strict=True):
                        src.record_stream(stream)
                        dst.copy_(src, non_blocking=True)
                return host
            enabled = False
        return pair.to("cpu")

    try:
        yield to_host
    finally:
        if stream is not None:
            stream.synchronize()


def streamable_layers(cache, rows, workload, device):
    """Keep native dense/tiling boundaries and the layouts of both projected heads."""
    if device.type != "cuda" or len(cache.layers) < 2:
        return False
    first = cache.layers[0]
    size = first.nbytes
    if first.tensors[0].device.type != "cpu" or size < _MIN_LAYER_BYTES:
        return False
    members = rows.shape[0]
    full_bytes = len(cache.layers) * size + members * workload.bytes_per_item(device) + workload.destination_bytes(members)
    if full_bytes > execution_budget(device):
        return False
    return all(
        value.device.type == "cpu" and value.shape == reference.shape
        and value.stride() == reference.stride() and value.dtype == reference.dtype
        for pair in cache.layers.values()
        for value, reference in zip(pair.tensors, first.tensors, strict=True)
    )

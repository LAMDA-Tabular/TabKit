# Adapted from LightPFN 2.0.1 (Apache-2.0); see lightpfn_2/NOTICE.
"""Shared inference-only fp16 views of the projections that inference autocast runs in float16.

Source parameters remain fp32 for retries. In-place mutation of fitted weights is unsupported;
device moves and replaced parameters invalidate the shared view on the next fit.
"""

import copy
import dataclasses
import logging
import os
import weakref
from contextlib import nullcontext
from dataclasses import dataclass
from threading import RLock

import torch

from ...frozen_weights import shared_checkpoint_storage
from ..lightpfn.device import kind
from .batching import cell_chunk_size
from .layers import fuse_enabled

# fp16 views of the projections, per source network: classifiers sharing one folded network (AutoGluon
# SharedWeights, one classifier per bagging fold) reuse the same view instead of rebuilding it at every fit
# (~9 ms on an RX 7900 XT, the whole fp16 fit overhead on small tables). The signature catches device moves and
# replaced parameters; in-place edits of the weights of a fitted network remain unsupported (see _inference_net).
_FP16_VIEWS = weakref.WeakKeyDictionary()
# Modules whose projections inference keeps in float32 (autocast disabled): never converted.
_FP32_MODULES = ("decoder", "reg")


def _iter_modules_fast(root, skip_attrs=()):
    """Iterative unique submodule walk without named_modules string formatting (~10x faster)."""
    skip_ids = set()
    for name in skip_attrs:
        sub = getattr(root, name, None)
        if isinstance(sub, torch.nn.Module):
            skip_ids.add(id(sub))
    seen = {id(root)}
    stack = [root]
    while stack:
        m = stack.pop()
        if id(m) in skip_ids:
            continue
        yield m
        for child in m._modules.values():
            if child is not None:
                cid = id(child)
                if cid not in seen:
                    seen.add(cid)
                    stack.append(child)


def _half_linears(net):
    """The projections an fp16 view stores in half precision: every nn.Linear that inference autocast runs in
    float16 (blocks, cell embedding, categorical adapter, attention scaling MLPs). Autocast would cast their
    float32 weights at every call, with the same rounding as one cast here; the retrieval decoder and the
    regression modules run in float32 and stay shared."""
    return [m for m in _iter_modules_fast(net, _FP32_MODULES) if isinstance(m, torch.nn.Linear)]


def _half_signature(net):
    sig = []
    for m in _iter_modules_fast(net, _FP32_MODULES):
        if isinstance(m, torch.nn.Linear):
            w = m.weight
            if w is not None:
                sig.append((w.data_ptr(), w.device, w.dtype, w.shape))
            b = m.bias
            if b is not None:
                sig.append((b.data_ptr(), b.device, b.dtype, b.shape))
    return tuple(sig)


def shared_fp16_view(net):
    """Return the cached view, sharing untouched modules and tensors with net."""
    signature = _half_signature(net)
    cached = _FP16_VIEWS.get(net)
    if cached is not None and cached[1] == signature:
        half = cached[0]
    else:
        # Copy only the converted projections and the modules that contain them, sharing every other module
        # and all weights/buffers. Extra storage is 2 bytes per converted parameter, not a second network.
        converted = {id(m) for m in _half_linears(net)}
        memo = {id(t): t for t in list(net.parameters()) + list(net.buffers())}
        for module in net.modules():
            if not any(id(m) in converted for m in module.modules()):
                memo[id(module)] = module
        half = copy.deepcopy(net, memo)
        with torch.inference_mode(False), torch.no_grad():
            for linear in _half_linears(half):
                linear.weight = torch.nn.Parameter(linear.weight.detach().half(), requires_grad=False)
                if linear.bias is not None:
                    linear.bias = torch.nn.Parameter(linear.bias.detach().half(), requires_grad=False)
        half.eval()  # inference-only view, whatever the source network's mode when it was built
        _FP16_VIEWS[net] = (half, signature)
    return half


# Inference copies of a user-supplied network, per source module, torch device and folding. Every fit used to
# deep-copy the source and fold the copy again (~30 ms for the 27.5M model on an RX 7900 XT, a third of a
# 1000-row fit); estimators built from the same source (AutoGluon SharedWeights, one estimator per fold) now
# share one copy. The signature covers every parameter and buffer of the source (storage, version counter,
# device, dtype, shape), so an in-place edit or a device move of the source builds a new copy. The shared
# copies are never moved in place: the estimators' to() copies them first (_owned_for_move).
_INFERENCE_NETS = weakref.WeakKeyDictionary()
# every shared copy ever handed out: it stays shared by its estimators after the cache entry is replaced
_SHARED = weakref.WeakSet()
_NET_LOCK = RLock()


@dataclass
class _InferencePair:
    source_signature: tuple
    networks: tuple
    signatures: tuple

    def pristine(self, index):
        net = self.networks[index]
        original = self.signatures[index]
        return original is not None and not net.training and _source_signature(net) == original


def _cache_owner(source):
    # The checkpoint loader restores private module trees over shared parameter storage.
    # Ordinary user models retain the release's per-module cache.
    first = next(source.parameters(), None)
    owner = None if first is None else shared_checkpoint_storage(first)
    return source if owner is None else owner


def execution_device(device):
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return device


def _source_signature(module):
    """None when a tensor has no version counter (created under torch.inference_mode): not cacheable."""
    seen_m = {id(module)}
    seen_t = set()
    sig = []
    stack = [module]
    while stack:
        m = stack.pop()
        for p in m._parameters.values():
            if p is not None:
                pid = id(p)
                if pid not in seen_t:
                    seen_t.add(pid)
                    if p.is_inference():
                        return None
                    sig.append((p.data_ptr(), p._version, p.device, p.dtype, p.shape))
        for b in m._buffers.values():
            if b is not None:
                bid = id(b)
                if bid not in seen_t:
                    seen_t.add(bid)
                    if b.is_inference():
                        return None
                    sig.append((b.data_ptr(), b._version, b.device, b.dtype, b.shape))
        for child in m._modules.values():
            if child is not None:
                cid = id(child)
                if cid not in seen_m:
                    seen_m.add(cid)
                    stack.append(child)
    return tuple(sig)


def shared_inference_nets(source, torch_device, fold, *, signature=None, restore_index=None):
    """(model, net) for a user-supplied torch module: model is an eval copy of source on torch_device, net is
    model.folded() when fold else model. Copies are cached per (source, device, fold) and reused while source
    is unchanged; LIGHTPFN_FUSE_DISABLE=netcache rebuilds them at every call (the previous behaviour)."""
    @torch.inference_mode(False)
    @torch.no_grad()
    def build():
        model = copy.deepcopy(source).to(torch_device).eval()
        return model, (model.folded() if fold else model)

    if "netcache" in os.environ.get("LIGHTPFN_FUSE_DISABLE", "").split(","):
        return build()
    device = execution_device(torch_device)
    key = (device, bool(fold))
    with _NET_LOCK:
        per_source = _INFERENCE_NETS.setdefault(_cache_owner(source), {})
        if signature is None:
            signature = _source_signature(source)
        if signature is None:
            per_source.pop(key, None)
            return build()
        cached = per_source.get(key)
        if (cached is not None and cached.source_signature == signature
                and (restore_index is None or cached.pristine(restore_index))):
            return cached.networks
        networks = build()
        _SHARED.update(networks)
        per_source[key] = _InferencePair(signature, networks, tuple(map(_source_signature, networks)))
        return networks


def _restore_execution_net(source, fold, index, fp16):
    device = next(source.parameters()).device
    net = shared_inference_nets(source, device, fold, restore_index=index)[index]
    if fp16 and device.type == "cuda":
        shared_fp16_view(net)
    return net


def inference_net_reductions(source, *, restore_fp16=True):
    """Save pristine same-device execution copies as recipes; pickle any edited copy in full."""
    device = next(source.parameters()).device
    signature = _source_signature(source)
    reductions = {}
    with _NET_LOCK:
        entries = _INFERENCE_NETS.get(_cache_owner(source), {})
        for (target, fold), pair in entries.items():
            if target != device or pair.source_signature != signature:
                continue
            for i, net in enumerate(pair.networks):
                if pair.pristine(i):
                    fp16 = restore_fp16 and net in _FP16_VIEWS
                    reductions[id(net)] = (_restore_execution_net, (source, fold, i, fp16))
    return reductions


def is_shared_inference_net(module):
    return isinstance(module, torch.nn.Module) and module in _SHARED


def source_state(model):
    """Return the estimator's backend key and the versioned signature for sharing execution weights."""
    if not isinstance(model, torch.nn.Module):
        return None, None
    signature = _source_signature(model)
    if signature is not None:
        return signature, signature
    # An inference tensor can detect storage replacement here, but cannot validate a shared copy.
    storage_key = tuple((t.data_ptr(), t.device, t.dtype, t.shape) for t in (*model.parameters(), *model.buffers()))
    return storage_key, None


def owned_for_move(module):
    """module itself, or a private copy when it is a cached shared network (never move it in place)."""
    return copy.deepcopy(module) if is_shared_inference_net(module) else module


def fast_fp16(device):
    """auto uses fp16 only where tensor cores / packed fp16 make it fast: NVIDIA compute capability 7.0+
    (and the P100, 6.0) or any ROCm GPU (gfx9+, all with packed fp16). Explicit precision="fp16" skips this."""
    if torch.version.hip is not None:
        return True
    major, minor = torch.cuda.get_device_capability(torch.device(device))
    return major >= 7 or (major, minor) == (6, 0)


def _floating_tensors(obj, path=()):
    if isinstance(obj, torch.Tensor) and obj.is_floating_point():
        yield path, obj
    elif dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        for f in dataclasses.fields(obj):
            yield from _floating_tensors(getattr(obj, f.name), path + (f.name,))
    elif isinstance(obj, dict):
        for key, value in obj.items():
            yield from _floating_tensors(value, path + (key,))
    elif isinstance(obj, (list, tuple)):
        for i, value in enumerate(obj):
            yield from _floating_tensors(value, path + (i,))


def context_isfinite(ctx):
    checks = []
    cpu_ok = True
    activations = {}
    for path, tensor in _floating_tensors(ctx):
        if tensor.dtype == torch.float8_e4m3fn:
            tensor = tensor.float()
        # These two metadata arrays deliberately use +inf for missing values/padding.
        # Neither is an activation produced by autocast.
        if path == ("stats", "sorted"):
            pos = torch.arange(tensor.shape[-1], device=tensor.device)
            cnt = ctx.stats["cnt"].to(tensor.device)
            step = max(1, (1 << 26) // max(1, tensor.shape[-1]))  # columns at a time: the masks of a big table add up
            for j in range(0, tensor.shape[-2], step):
                part = tensor[..., j : j + step, :]
                padding = pos >= cnt[..., j : j + step, None]
                ok = (torch.isfinite(part) | (padding & torch.isposinf(part))).all()
                if ok.device.type == "cpu":
                    cpu_ok = cpu_ok and bool(ok)
                else:
                    checks.append(ok)
            continue
        elif path == ("extra", "cat_table", "keys"):
            valid = torch.isfinite(tensor) | torch.isposinf(tensor)
        elif tensor.device.type == "cuda":
            if tensor.numel():
                activations.setdefault((tensor.device, tensor.dtype), []).append(tensor)
            continue
        else:
            valid = torch.isfinite(tensor)
        ok = valid.all()
        if ok.device.type == "cpu":
            cpu_ok = cpu_ok and bool(ok)
        else:
            checks.append(ok)
    if not cpu_ok:
        return False
    if activations:
        # The infinity norm is finite exactly when every activation is finite.
        # Multi-tensor reductions avoid three kernel launches per cache tensor;
        # float64 regression target units keep their dtype throughout the check.
        norms = [norm for group in activations.values() for norm in torch._foreach_norm(group, float("inf"))]
        checks.append(torch.isfinite(torch.stack(norms)).all())
    # Only the final boolean crosses to the host, once per estimator group.
    return bool(torch.stack(checks).all()) if checks else True


def resolve_device_was_auto(device):
    return device is None or str(device).strip().lower() == "auto"


class RegressionPrecisionMixin:
    """Keep full-precision regression weights available for non-finite retries."""

    def _chunk_cells(self):
        device = getattr(self, "fit_device_", None) or self.device
        return cell_chunk_size(self.chunk_cells, device, self.model)

    def _tensor_device(self):
        dev = getattr(self, "fit_device_", self.device)
        return torch.device("cpu" if dev is None or kind(str(dev).strip().lower()) in ("vulkan", "auto") else dev)

    def _autocast(self):
        if self.precision_ == "fp16":
            return torch.autocast("cuda", dtype=torch.float16)
        # Preserve the old CPU wrapper's disabled-autocast semantics even inside a caller's AMP scope.
        tdev = self._tensor_device().type
        return (torch.autocast(tdev, enabled=False)
                if torch.is_autocast_enabled(tdev) else nullcontext())

    def _inference_net(self):
        if kind(getattr(self, "fit_device_", self.device)) == "vulkan":
            return self._vk_net
        if self.precision_ != "fp16" or not fuse_enabled("halfw"):
            return self.model
        if not hasattr(self, "_fp16_net"):
            self._fp16_net = shared_fp16_view(self.model)
        return self._fp16_net

    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop("_fp16_net", None)
        state.pop("_vk_net", None)
        state.pop("_vk_key", None)
        return state

    def _precision_fallback(self, block):
        self.n_precision_fallbacks_ += 1
        logging.getLogger("lightpfn").debug("Non-finite fp16 %s; retrying in fp32", block)

"""Read-only checkpoint storage shared by independent inference heads in one process."""

from copy import deepcopy
from dataclasses import dataclass, replace
from functools import lru_cache
from hashlib import file_digest
from operator import getitem
from pathlib import Path
from threading import RLock
from weakref import WeakKeyDictionary, ref

import torch
from torch.utils.weak import WeakTensorKeyDictionary


def _stamp(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


@lru_cache(maxsize=64)
def _sha256(path, stamp):
    with path.open("rb") as stream:
        result = file_digest(stream, "sha256").hexdigest()
    if _stamp(path) != stamp:
        raise OSError(f"Checkpoint changed while reading {path}")
    return result


def _version(p):
    return (p.data_ptr(), p._version, p.dtype, p.device, p.shape, p.stride())


def _checkpoint_kwargs(options):
    return {
        key: dict(value) if key == "kv_cache_format" and isinstance(value, tuple) else value
        for key, value in options
    }


@lru_cache(maxsize=4)
@torch.inference_mode(False)
def _template(factory, name, path, stamps, device, attention_backend, checkpoint_options):
    if isinstance(attention_backend, tuple):
        attention_backend = dict(attention_backend)
    options = (
        {}
        if attention_backend == "native"
        else {"attention_backend": attention_backend}
    )
    head = factory.from_native_checkpoint(
        name, path, device=device, **options, **_checkpoint_kwargs(checkpoint_options)
    ).requires_grad_(False)
    return head, tuple(p._version for p in head.parameters())


_lock = RLock()
# Keep provenance outside torch modules so ordinary pickle and save_pretrained stay portable.
_sources = WeakTensorKeyDictionary()

# One reusable module tree per pristine backbone. A live fold owns its mutable
# workspaces exclusively. Dropping a checkpoint template also drops its slot.
_fold_networks = WeakKeyDictionary()


def shared_checkpoint_storage(parameter):
    """Stable cache key for private module trees backed by the same frozen checkpoint."""
    with _lock:
        source = _sources.get(parameter)
        if source is not None and source[0].share and source[2] == _version(parameter):
            return parameter.untyped_storage()
    return None


def validation_network(source, owner, variant=()):
    """Borrow a private execution tree until its fold owner goes out of scope."""
    with _lock:
        slot = _fold_networks.get(source)
        if slot is not None:
            previous_owner, previous_variant, network = slot
            # A caller may have moved or cast its private copy before dropping it.
            if (
                previous_owner() is None
                and previous_variant == variant
                and tuple(map(_version, network.parameters()))
                == tuple(map(_version, source.parameters()))
            ):
                _fold_networks[source] = (ref(owner), variant, network)
                return network
        memo = {
            id(p): torch.nn.Parameter(p.detach(), requires_grad=False)
            for p in source.parameters()
        }
        network = deepcopy(source, memo)
        _fold_networks[source] = (ref(owner), variant, network)
        return network


def _load(
    factory, name, paths, stamps, device, share, attention_backend="native", checkpoint_options=(), **options
):
    if not share:
        if attention_backend != "native":
            options["attention_backend"] = attention_backend
        with torch.inference_mode(False):
            head = factory.from_native_checkpoint(
                name, paths[0], device=device, **options, **_checkpoint_kwargs(checkpoint_options)
            ).requires_grad_(False)
    else:
        with _lock:
            backend_key = (
                tuple(sorted(attention_backend.items()))
                if isinstance(attention_backend, dict)
                else attention_backend
            )
            args = (factory, name, paths[0], stamps, device, backend_key, checkpoint_options)
            head, versions = _template(*args)
            # A caller may have written to a detached alias of cached storage.
            if versions != tuple(p._version for p in head.parameters()):
                _template.cache_clear()
                head, _ = _template(*args)
    if tuple(map(_stamp, paths)) != stamps:
        raise OSError(f"Checkpoint changed while loading {paths[0]}")
    return head


@dataclass(frozen=True)
class _Checkpoint:
    factory: type
    name: str
    paths: tuple[Path, ...]
    digests: tuple[str, ...]
    share: bool
    attention_backend: str | dict[str, str] = "native"
    checkpoint_options: tuple = ()

    def verify(self):
        stamps = tuple(map(_stamp, self.paths))
        for path, stamp, expected in zip(self.paths, stamps, self.digests, strict=True):
            if _sha256(path, stamp) != expected:
                raise ValueError(f"Checkpoint SHA-256 mismatch: {path}")
        return stamps

    def bind(self, parameters):
        with _lock:
            for name, parameter in parameters:
                _sources[parameter] = (self, name, _version(parameter))


def _restore_parameters(reference, device):
    if device.type == "cuda" and (device.index or 0) >= torch.cuda.device_count():
        device = torch.device("cpu")
    if device.type == "mps" and not torch.backends.mps.is_available():
        device = torch.device("cpu")
    head = _load(
        reference.factory,
        reference.name,
        reference.paths,
        reference.verify(),
        device,
        reference.share,
        reference.attention_backend,
        reference.checkpoint_options,
    )
    params = {
        name: torch.nn.Parameter(p.detach(), requires_grad=False)
        for name, p in head.named_parameters()
    }
    reference.bind(params.items())
    return params


@dataclass
class _ParameterTable:
    checkpoint: _Checkpoint
    device: torch.device

    def __reduce__(self):
        return _restore_parameters, (self.checkpoint, self.device)


def _private_frozen_parameter(source):
    return torch.nn.Parameter(source.detach(), requires_grad=False)


def frozen_alias_reductions(source, replicas):
    """Rebuild private wrappers over the owner's storage, leaving independent weights inline."""
    original = dict(source.named_parameters())
    reductions = {}
    for replica in replicas:
        if replica is source:
            continue
        for name, param in replica.named_parameters():
            owner = original.get(name)
            if owner is None or owner is param or type(param) is not torch.nn.Parameter:
                continue
            if (
                not param.requires_grad and not param.__dict__
                and param.device == owner.device and param.dtype == owner.dtype
                and param.is_set_to(owner)
                and param.is_conj() == owner.is_conj() and param.is_neg() == owner.is_neg()
                and not param.is_inference() and not owner.is_inference()
                and param._version == owner._version
            ):
                reductions[id(param)] = (_private_frozen_parameter, (owner,))
    return reductions


def checkpoint_reductions(head):
    """Pickle eligible frozen parameters by name, keeping all other fitted state inline."""
    if head.training or getattr(head, "_context_generation", 0):
        return None
    params = list(head.parameters())
    with _lock:
        sources = [_sources.get(p) for p in params]
    if not sources or any(source is None for source in sources):
        return None
    checkpoint = sources[0][0]
    table = _ParameterTable(checkpoint, params[0].device)
    reductions = {}
    for p, (source, name, version) in zip(params, sources, strict=True):
        if (
            source != checkpoint
            or p.requires_grad
            or version != _version(p)
            or p.device != table.device
        ):
            return None
        reductions[id(p)] = (getitem, (table, name))
    # A replaced or missing checkpoint can still be exported with embedded weights.
    try:
        checkpoint.verify()
    except (OSError, ValueError):
        return None
    derived = getattr(head, "checkpoint_execution_reductions", None)
    if derived is not None:
        reductions.update(derived())
    return reductions


class _BorrowedModuleMemo(dict):
    """Wrap a frozen parameter only if deepcopy reaches it through a private reference."""

    def __init__(self, template, borrowed):
        super().__init__((id(module), module) for module in borrowed)
        self.parameters = {id(p): p for p in template.parameters()}

    def get(self, key, default=None):
        parameter = self.parameters.pop(key, None)
        if parameter is not None:
            self[key] = torch.nn.Parameter(parameter.detach(), requires_grad=False)
        return super().get(key, default)


def frozen_checkpoint_head(
    factory,
    name,
    path,
    *,
    device,
    seed,
    num_estimators,
    member_batch_size=None,
    share=True,
    reference=False,
    checkpoint_sidecars=(),
    readonly_modules=(),
    validation_backends=None,
    attention_backend="native",
    checkpoint_options=(),
):
    """Share frozen storage with a private head config; optionally borrow read-only submodules."""
    if isinstance(attention_backend, dict):
        attention_backend = attention_backend.copy()
    checkpoint_options = tuple(
        (k, tuple(sorted(v.items())) if k == "kv_cache_format" and isinstance(v, dict) else v)
        for k, v in checkpoint_options
    )
    recipe = {"seed": seed, "num_estimators": num_estimators}
    if member_batch_size is not None:
        recipe["member_batch_size"] = member_batch_size
    # Preserve the snapshot filename and its neighboring architecture files across symlinks.
    path = Path(path).absolute()
    paths = (path, *(path.with_name(filename) for filename in checkpoint_sidecars))
    stamps = tuple(map(_stamp, paths))
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    template = _load(
        factory, name, paths, stamps, device, share, attention_backend, checkpoint_options, **recipe
    )
    if share:
        borrowed = [template.get_submodule(name) for name in readonly_modules]
        if validation_backends is not None:
            borrowed.append(template.network)
        if borrowed:
            memo = _BorrowedModuleMemo(template, borrowed)
        else:
            memo = {id(p): torch.nn.Parameter(p.detach(), requires_grad=False) for p in template.parameters()}
        head = deepcopy(template, memo)
        if validation_backends is not None:
            head.network = validation_network(template.network, head, validation_backends)
        head.config = replace(head.config, **recipe)
    else:
        head = template
    if reference:
        digests = tuple(
            _sha256(file, stamp) for file, stamp in zip(paths, stamps, strict=True)
        )
        _Checkpoint(factory, name, paths, digests, share, attention_backend, checkpoint_options).bind(
            head.named_parameters()
        )
    return head

"""Structured tensor outputs from single-member forwards and cached queries."""

import math
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace

import numpy as np
import torch
from torch import Tensor


@dataclass(frozen=True)
class OutputMetadata:
    """Regression coordinates for a score tensor or a pre-pooling member array.

    Grid data stays on the scoring device for tensor forwards. Member snapshots
    use independent host arrays. Point estimates have no grid.
    """

    target_space: str
    levels: Tensor | np.ndarray | None = None
    borders: Tensor | np.ndarray | None = None
    target_transforms: tuple[str, ...] = ()


def score_metadata(
    model, kind, scores, *, members=False, target_transforms=(), quantile_levels=None
):
    """Describe the coordinates at this stage, before any later target decoding."""
    if getattr(model, "task", None) != "regression":
        return None
    raw_kind = kind.removeprefix("standardized_")
    buckets = raw_kind in ("bucket_logits", "bucket_probabilities", "log_bucket_probabilities")
    space = "model"
    if members:
        if kind.startswith("standardized_") or buckets:
            space = "standardized"
        else:
            space = "transformed" if target_transforms else "original"
    levels = borders = None
    if raw_kind in ("quantiles", "mean_and_quantiles") or buckets:
        statistics = raw_kind == "mean_and_quantiles"
        width = scores.shape[-1] - int(statistics)
        if statistics and quantile_levels is None:
            raise ValueError("Decoded member statistics need explicit quantile levels")
        snapshot = not isinstance(scores, Tensor)
        device = "cpu" if snapshot else scores.device
        if buckets:
            axis = model.output_borders(device)
        elif quantile_levels is not None:
            axis = torch.as_tensor(quantile_levels)
        else:
            axis = model.output_levels(width, device)
        if axis is not None:
            if axis.ndim != 1 or axis.numel() != width + int(buckets):
                raise ValueError(f"{kind} grid does not match the score width {width}")
            # Metadata is caller-owned, never a view into a checkpoint buffer.
            axis = axis.detach().to(device=device, copy=True)
            if snapshot:
                axis = (
                    axis.double().numpy() if axis.dtype == torch.float64 else axis.float().numpy()
                )
            if buckets:
                borders = axis
            else:
                levels = axis
    return OutputMetadata(space, levels, borders, target_transforms)


@dataclass(frozen=True)
class TabModelOutput:
    """Task scores and optional representations from the same forward.

    Single-member scores retain the network's units. Cached tensor predictions
    contain aligned probabilities or original-scale means. Hidden layers map module names to all
    their tensor outputs in call order. Row, per-layer and feature embeddings
    follow query row order, omitting all support rows.
    """

    scores: Tensor
    kind: str
    row_embeddings: Tensor | None = None
    hidden_states: dict[str, tuple[Tensor, ...]] | None = None
    row_hidden_states: tuple[Tensor, ...] | None = None
    feature_embeddings: Tensor | None = None
    feature_axis: str | None = None
    metadata: OutputMetadata | None = None
    classes: np.ndarray | None = None

    member_scores: Tensor | None = None
    member_kind: str | None = None
    member_metadata: OutputMetadata | None = None
    member_logits: Tensor | None = None
    mean_logits: Tensor | None = None

    @property
    def probabilities(self):
        return self.scores if self.kind == "probabilities" else None

    @property
    def logits(self):
        """Raw head logits or the arithmetic mean of aligned fitted logits, before calibration."""
        return self.scores if self.kind in ("logits", "bucket_logits") else self.mean_logits

    @property
    def quantiles(self):
        return self.scores if self.kind == "quantiles" else None

    def _episode(self, index, classes):
        """Select batch-first results and keep the episode's original label order."""
        return replace(
            self,
            scores=self.scores[index],
            classes=np.asarray(classes) if classes else None,
            row_embeddings=None if self.row_embeddings is None else self.row_embeddings[index],
            row_hidden_states=(
                tuple(layer[index] for layer in self.row_hidden_states)
                if self.row_hidden_states else None
            ),
            feature_embeddings=None if self.feature_embeddings is None else self.feature_embeddings[index],
        )

    def _decode_episode(self, decoder, episode):
        """Give prediction hooks the support vocabulary and keep query labels for scoring."""
        output = self
        if episode.classes and output.classes is None:
            output = replace(output, classes=np.asarray(episode.classes))
        if episode.y_query is not None:
            episode = replace(episode, y_query=None)
        return decoder(output, episode)


def fitted_tensor_output(scores, classes):
    """Describe pooled predictions in fitted class order or decoded target units."""
    if classes is not None:
        return TabModelOutput(scores, "probabilities", classes=classes.copy())
    return TabModelOutput(scores, "mean", metadata=OutputMetadata("original"))


def align_fitted_classes(scores, encoded_classes, count, *, fill=0.0):
    """Reinsert classes absent from selected support rows, preserving leading axes."""
    indices = np.asarray(encoded_classes, dtype=np.intp)
    if indices.shape != (scores.shape[-1],) or not np.array_equal(indices, encoded_classes):
        raise ValueError("Expected one encoded label per class score")
    if np.array_equal(indices, np.arange(count)):
        return scores
    if (indices < 0).any() or (indices >= count).any() or len(np.unique(indices)) != len(indices):
        raise ValueError("Unexpected class labels in the fitted support")
    shape = (*scores.shape[:-1], count)
    if isinstance(scores, Tensor):
        columns = torch.as_tensor(indices, device=scores.device, dtype=torch.long)
        return scores.new_full(shape, fill).index_copy(-1, columns, scores)
    aligned = np.full(shape, fill, dtype=scores.dtype)
    aligned[..., indices] = scores
    return aligned


_active_trace = ContextVar("table_forward_trace", default=None)


@contextmanager
def _observe_layers(trace, scope=_active_trace):
    """Scope hooks to one forward and restore any outer trace on every exit."""
    with ExitStack() as stack:
        token = scope.set(trace)
        stack.callback(scope.reset, token)

        def observe(module, hook):
            stack.enter_context(module.register_forward_hook(hook))

        yield observe


@dataclass(frozen=True)
class FeatureSite:
    """Where a family exposes its per-feature or grouped token representation."""

    module: str
    columns_first: bool = False
    grouped: bool = False
    prefix_tokens: bool = False
    use_input: bool = False
    suffix_tokens: int = 0
    joint_rows: bool = False
    explicit: bool = False

    @property
    def axis(self):
        return "groups" if self.grouped else "columns"

    def layer(self, model):
        path = self.module.removesuffix(".-1")
        module = model.get_submodule(path)
        return module if path == self.module else module[-1]


def _primary(value):
    if isinstance(value, tuple):
        value = value[0]
    if not isinstance(value, Tensor):
        raise TypeError("Expected the layer to produce a tensor")
    return value


def _query_rows(value, batch, queries, *, batch_first=True):
    if not batch_first:
        value = value.transpose(0, 1)
    if value.ndim != 3 or value.size(0) != batch or value.size(1) < queries:
        raise ValueError("Expected batch-aligned query row states")
    return value[:, -queries:]


class _Capture:
    def __init__(self, x, y, names):
        self.batch, rows, self.columns = x.shape
        self.queries = rows - y.size(1)
        self.named = {name: [] for name in names}
        self.layers = {}
        self.rows = []
        self.features = []
        self.feature_tap = None
        self.feature_position = -y.size(1)
        self.select_rows = None

    def row_layer(self, module, args, result):
        if _active_trace.get() is self:
            state = _query_rows(
                self.select_rows(_primary(result)), self.batch, self.queries
            )
            if self.layers[module] is not None:
                raise ValueError("Repeated ICL layer has no unique query state")
            # Some backends update the row workspace in place in the next layer.
            self.layers[module] = state.clone()

    def feature_layer(self, site):
        def hook(module, args, result):
            if _active_trace.get() is not self:
                return
            value = _primary(args if site.use_input else result)
            if site.columns_first:
                value = value.transpose(1, 2)
            if site.prefix_tokens:
                value = value[:, :, -self.columns :]
            if site.suffix_tokens:
                value = value[:, :, :-site.suffix_tokens]
            if (
                value.ndim != 4
                or value.size(0) != self.batch
                or (not site.grouped and value.size(2) != self.columns)
            ):
                raise ValueError(
                    "Expected feature states [batch, rows, columns, width]"
                )
            # A model can encode support and queries separately, or in row chunks.
            # Copy only the requested query rows before workspaces are reused.
            if site.joint_rows:
                # Some PFN blocks prepend extra context rows before the real table.
                value = value[:, -(self.queries - self.feature_position) :]
            start = max(0, -self.feature_position)
            self.feature_position += value.size(1)
            if start < value.size(1):
                self.features.append(value[:, start:].clone())

        return hook

    def named_layer(self, name, index=None):
        def hook(module, args, result):
            if _active_trace.get() is not self:
                return
            value = result if index is None else args[index]
            if not isinstance(value, Tensor):
                raise TypeError(f"Expected a tensor at {name or 'the embedding layer'}")
            if name is None:
                self.rows.append(value)
            else:
                self.named[name].append(value)

        return hook


def record_query_features(module, cells):
    """Capture reassembled cells when a row encoder runs its submodules in chunks."""
    trace = _active_trace.get()
    if trace is not None and trace.feature_tap is not None:
        owner, hook = trace.feature_tap
        if owner is module:
            hook(module, (), cells)


def record_query_layer(layer, state):
    """Called for blocks that advance query rows without invoking Module.forward."""
    capture = _active_trace.get()
    if capture is not None and layer in capture.layers:
        capture.row_layer(layer, (), state)


class _FittedRows:
    """Collect one selected layer in forward order for a single query batch."""

    feature_tap = None

    def __init__(self, head, rows, return_members, tensor):
        self.tensor = tensor
        self.head, self.rows = head, rows
        self.layers = set()
        self.count = 0
        self.parts = [] if return_members else None
        self.total = None

    def row_layer(self, module, args, result):
        if _active_trace.get() is not self:
            return
        state = self.head._icl_rows(_primary(result))
        self._append(state)

    def embedding(self, module, args, result):
        if _active_trace.get() is not self:
            return
        index = self.head.row_embedding_site[1]
        state = _primary(result if index is None else args[index])
        if state.ndim == 3 and not self.head.row_embeddings_batch_first:
            state = state.transpose(0, 1)
        if (
            state.ndim == 2 and not self.head.serial_table_layers
            and state.size(0) > self.rows and state.size(0) % self.rows == 0
        ):
            # A chunked readout can flatten the member and query axes.
            state = state.reshape(-1, self.rows, state.size(-1))
        self._append(state)

    def _append(self, state):
        if state.ndim == 2:
            state = state.unsqueeze(0)
        if state.ndim != 3 or state.shape[1] < self.rows:
            raise NotImplementedError("This execution path has no aligned query row axis")
        self.count += len(state)
        if self.tensor:
            self.parts.append(state[:, -self.rows:].clone())
            return
        query = state[:, -self.rows:].detach()
        if self.parts is not None:
            # A model may reuse its row workspace immediately after the hook.
            self.parts.append(query.to("cpu", torch.float32, copy=True).numpy())
            return
        # Reduce in member order so regrouping does not change the summation.
        if self.total is None:
            self.total = np.zeros(query.shape[1:], dtype=np.float32)
        for member in query.to("cpu", torch.float32).numpy():
            self.total += member

    def result(self, expected):
        if not self.count:
            raise NotImplementedError("The requested embedding layer was not run by this fitted recipe")
        if expected is not None and self.count != expected:
            raise NotImplementedError("The fitted recipe has no single aligned member axis")
        if self.tensor:
            return torch.cat(self.parts).float().mean(0)
        if self.parts is None:
            return self.total / self.count
        return np.concatenate(self.parts) if len(self.parts) > 1 else self.parts[0]


def collecting_fitted_rows():
    """Whether this request only needs the primary members' representations."""
    return isinstance(_active_trace.get(), _FittedRows)


_support_capture = ContextVar("support_capture", default=None)


@contextmanager
def capture_support_rows(head, layer, rows):
    """Capture one block during prefill, including on private copies of the network."""
    if type(layer) is not int:
        raise TypeError("support_layer must be an integer ICL layer index")
    blocks = head.get_submodule(head.icl_layer_path)
    if not -len(blocks) <= layer < len(blocks):
        raise IndexError(f"Invalid support_layer {layer} for {len(blocks)} ICL layers")
    trace = _FittedRows(head, rows, return_members=True, tensor=False)
    token = _support_capture.set((layer % len(blocks), trace))
    try:
        yield trace
    finally:
        _support_capture.reset(token)


def capturing_support(layer):
    current = _support_capture.get()
    return current is not None and current[0] == layer


def record_support_layer(layer, rows):
    """Accept labeled rows in member order, excluding any special tokens."""
    current = _support_capture.get()
    if current is not None and current[0] == layer:
        trace = current[1]
        if rows.size(-2) != trace.rows:
            raise NotImplementedError("The requested layer does not preserve the support row axis")
        trace._append(rows)


@dataclass
class _AttentionTrace:
    rows: int
    support: int
    prefix: int = 0
    suffix: int = 0
    sites: set = field(default_factory=set)
    parts: list = field(default_factory=list)

    def append(self, weights):
        if weights.ndim != 3 or weights.shape[1:] != (self.rows, self.support):
            raise NotImplementedError("This readout does not preserve the fitted row order")
        self.parts.append(weights.detach().float().cpu().numpy())


_active_readout = ContextVar("table_attention_readout", default=None)


@contextmanager
def replaying_support():
    """Exclude recomputed support rows from query-only observations."""
    rows = _active_trace.set(None)
    readout = _active_readout.set(None)
    try:
        yield
    finally:
        _active_readout.reset(readout)
        _active_trace.reset(rows)


def collecting_readout(module=None):
    trace = _active_readout.get()
    return trace is not None and (module is None or module in trace.sites)


def record_attention_heads(module, q, k, *, backend, mask=None, rows_first=False, scale=None):
    """Observe the selected layer after all query scaling and positional transforms."""
    if torch.compiler.is_compiling():
        return
    trace = _active_readout.get()
    if trace is None or module not in trace.sites:
        return
    if backend not in ("sdpa", "native", "chunked_sdpa") or not isinstance(k, Tensor):
        raise NotImplementedError("Attention readout requires unquantized SDPA queries and keys")
    if mask is not None:
        raise NotImplementedError("Masked attention has no unmasked support readout")
    if rows_first:
        q, k = q.transpose(-2, -3), k.transpose(-2, -3)
    if trace.prefix or trace.suffix:
        # Normalize over actual support rows, excluding learned registers.
        k = k[..., trace.prefix:k.size(-2) - trace.suffix, :]
    # A KV head can serve several adjacent query heads. Bound the temporary
    # score tensor even when fitting a large support set.
    q = q.unflatten(-3, (k.size(-3), -1))
    elements_per_row = math.prod(q.shape[:-2]) * k.size(-2)
    step = max(1, (1 << 22) // max(elements_per_row, 1))
    parts = []
    with torch.autocast(q.device.type, enabled=False):
        keys = k.float()
        scale = q.size(-1) ** -0.5 if scale is None else scale
        for rows in q.split(step, dim=-2):
            scores = torch.einsum("...hgmd,...hnd->...hgmn", rows.float(), keys)
            mass = (scores * scale).softmax(-1).mean((-4, -3))
            parts.append(mass.reshape(-1, *mass.shape[-2:]))
    trace.append(torch.cat(parts, dim=1))


def _serving_layers(head, networks, path, *, index=None, child=""):
    """Resolve one observation site on each serving copy, including negative ICL indices."""
    for network in dict.fromkeys(networks):
        module = network.get_submodule(path if network is head else path.removeprefix("network."))
        if index is not None:
            if not -len(module) <= index < len(module):
                raise IndexError(f"Invalid ICL layer {index} for {len(module)} layers")
            module = module[index].get_submodule(child)
        yield module


@contextmanager
def capture_readout(head, networks, layer, rows, support):
    """Observe an explicitly declared attention site on each serving copy."""
    if isinstance(layer, bool) or not isinstance(layer, (str, int)):
        raise TypeError("Select a named readout or an integer ICL layer")
    index = layer if isinstance(layer, int) else None
    key = "last_icl" if index is not None else layer
    path = getattr(head, "attention_readouts", {}).get(key)
    if path is None or (index is not None and ".-1" not in path):
        raise NotImplementedError(f"{type(head).__name__} has no {layer!r} attention readout")
    prefix = getattr(head, "icl_prefix_tokens", 0) if key == "last_icl" else 0
    suffix = getattr(head, "icl_suffix_tokens", 0) if key == "last_icl" else 0
    trace = _AttentionTrace(rows, support, prefix, suffix)

    def capture(module, args, result):
        if _active_readout.get() is trace:
            trace.append(module.attention_weights(*args[:2]))

    root, last, leaf = path.partition(".-1")
    if last and index is None:
        index = -1
    with _observe_layers(trace, _active_readout) as observe:
        for module in _serving_layers(head, networks, root, index=index, child=leaf.lstrip(".")):
            if hasattr(module, "attention_weights"):
                observe(module, capture)
            else:
                trace.sites.add(module)
        yield trace.parts


@contextmanager
def capture_fitted_rows(head, networks, layer, rows, *, return_members, tensor=False):
    """Observe only this request, including private execution copies of the network."""
    if layer is not None and type(layer) is not int:
        raise TypeError("layer must be an integer ICL layer index or None")
    site = head.row_embedding_site if layer is None else head.icl_layer_path
    if site is None:
        raise NotImplementedError(f"{type(head).__name__} does not expose the requested embeddings")
    trace = _FittedRows(head, rows, return_members or tensor, tensor)

    # A forward may create temporary serving copies. A function keeps the same
    # request-local observer when PyTorch copies a module's hooks.
    def capture(module, args, result):
        if layer is None:
            trace.embedding(module, args, result)
        else:
            trace.row_layer(module, args, result)

    path = site[0] if layer is None else site
    with _observe_layers(trace) as observe:
        for module in _serving_layers(head, networks, path, index=layer, child=head.icl_row_path):
            if layer is not None:
                trace.layers.add(module)
                if head.explicit_query_layers:
                    continue
            observe(module, capture)
        yield trace


def _serial_table_hook(trace, hook, input_index):
    """Collect the query rows of serial forwards before invoking a batch-first hook."""
    pieces = []

    def collect(layer, args, result):
        if _active_trace.get() is not trace:
            return
        value = _primary(result if input_index is None else args[input_index])
        pieces.append(value[-trace.queries:].clone())
        if len(pieces) != trace.batch:
            return
        batch = torch.stack(pieces)
        pieces.clear()
        if input_index is None:
            hook(layer, args, batch)
        else:
            inputs = list(args)
            inputs[input_index] = batch
            hook(layer, inputs, result)

    return collect


@contextmanager
def capture_layers(model, x, y, *, embeddings, layers, features, hidden):
    if isinstance(layers, str):
        layers = (layers,)
    trace = _Capture(x, y, layers)
    with _observe_layers(trace) as observe:
        def observe_table(module, hook, *, input_index=None):
            if model.serial_table_layers:
                hook = _serial_table_hook(trace, hook, input_index)
            observe(module, hook)

        if embeddings:
            if model.row_embedding_site is None:
                raise ValueError(
                    f"{type(model).__name__} has no declared query embedding layer"
                )
            path, index = model.row_embedding_site
            observe_table(model.get_submodule(path), trace.named_layer(None, index), input_index=index)
        if features:
            site = model.feature_embedding_site
            if site is None:
                raise ValueError("This model does not expose feature embeddings")
            layer, hook = site.layer(model), trace.feature_layer(site)
            if site.explicit:
                trace.feature_tap = (layer, hook)
            else:
                if model.serial_table_layers:
                    trace.feature_position = 0
                observe_table(layer, hook, input_index=0 if site.use_input else None)
        if hidden:
            if model.icl_layer_path is None:
                raise ValueError("This model does not expose ICL hidden states")
            blocks = model.get_submodule(model.icl_layer_path)
            trace.layers = dict.fromkeys(
                block.get_submodule(model.icl_row_path) for block in blocks
            )
            trace.select_rows = model._icl_rows
            if not model.explicit_query_layers:
                for layer in trace.layers:
                    observe_table(layer, trace.row_layer)
        for name in trace.named:
            if not name:
                raise ValueError("Specify a named tensor layer")
            observe(model.get_submodule(name), trace.named_layer(name))
        yield trace
        if embeddings and len(trace.rows) != 1:
            raise ValueError(
                "No unique query-aligned embedding for this execution path"
            )
        if features and trace.feature_position != trace.queries:
            raise ValueError("Feature layer did not cover the full table exactly once")
        if hidden and (
            not trace.layers or any(v is None for v in trace.layers.values())
        ):
            raise ValueError("Not every ICL layer exposed its query state")
        if any(not values for values in trace.named.values()):
            raise ValueError(
                f"Layers not executed: {[k for k, v in trace.named.items() if not v]}"
            )


def table_output(model, scores, trace):
    task = getattr(model, "task", None)
    kind = (
        "backbone"
        if task is None
        else model.classification_output
        if task == "classification"
        else model.regression_output
    )
    metadata = score_metadata(model, kind, scores)
    if trace is None:
        return TabModelOutput(scores, kind, metadata=metadata)
    rows = None
    if trace.rows:
        rows = _query_rows(
            trace.rows[0],
            trace.batch,
            trace.queries,
            batch_first=model.row_embeddings_batch_first,
        )
    features = None
    if trace.features:
        from torch import cat

        features = (
            trace.features[0]
            if len(trace.features) == 1
            else cat(trace.features, dim=1)
        )
    return TabModelOutput(
        scores=scores,
        kind=kind,
        metadata=metadata,
        row_embeddings=rows,
        hidden_states={k: tuple(v) for k, v in trace.named.items()} or None,
        row_hidden_states=tuple(trace.layers.values()) or None,
        feature_embeddings=features,
        feature_axis=model.feature_embedding_site.axis if features is not None else None,
    )

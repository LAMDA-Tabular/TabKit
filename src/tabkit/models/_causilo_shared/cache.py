"""Prediction-layer state shared by the two Causilo architectures."""

from dataclasses import dataclass

from torch import Tensor
from torch.utils._pytree import register_dataclass

from ..._projection import project_once
from ...nn.kv_cache import QuantizedProjection, map_projection, projection_input


class LayerState:
    """Slice, reshape and transfer a layer without materializing its projections."""

    @property
    def nbytes(self):
        return sum(t.nbytes for t in self.tensors)

    @property
    def context_rows(self):
        return self.tensors[0].shape[-2]

    def map(self, fn):
        return type(self)(*(fn(t) for t in self.tensors))

    def reshape_batch(self, leading):
        def reshape(t):
            # A scale always ends in [heads, 1, 1], even alongside layer inputs.
            dims = 3 if t is self.query_scale else self.trailing_dims
            return t.reshape(*leading, *t.shape[-dims:])

        return self.map(reshape)

    def __getitem__(self, indices):
        return self.map(lambda t: t[indices])

    def to(self, device):
        return self.map(lambda t: t.to(device))


@dataclass(frozen=True)
class KVPair(LayerState):
    """Projected keys and values shaped (*batch, heads, rows, head_width)."""

    key: Tensor | QuantizedProjection
    value: Tensor | QuantizedProjection
    query_scale: Tensor | None = None
    trailing_dims = 3

    @property
    def tensors(self):
        if isinstance(self.key, QuantizedProjection):
            pair = (*self.key, *self.value)
        else:
            pair = (self.key, self.value)
        return pair if self.query_scale is None else (*pair, self.query_scale)

    def map(self, fn):
        return KVPair(
            map_projection(fn, self.key), map_projection(fn, self.value),
            None if self.query_scale is None else fn(self.query_scale),
        )

    def flattened(self):
        def flatten(tensor):
            return tensor.reshape(-1, *tensor.shape[-3:])
        return map_projection(flatten, self.key), map_projection(flatten, self.value)

    def packed(self, attention):
        if attention.pack_heads is None:
            return self
        return KVPair(*attention.pack_heads((self.key, self.value)), self.query_scale)

    def projections(self, layer):
        return self


@dataclass(frozen=True)
class LayerInput(LayerState):
    """Normalized prediction rows shaped (*batch, rows, width)."""

    rows: Tensor
    query_scale: Tensor | None = None
    trailing_dims = 2

    @property
    def tensors(self):
        return (self.rows,) if self.query_scale is None else (self.rows, self.query_scale)

    def projections(self, layer):
        def project(rows):
            pair = layer.attention.prepare_context(rows)
            return pair.key, pair.value

        return KVPair(*project_once(layer, self.rows, project), self.query_scale)


register_dataclass(KVPair)
register_dataclass(LayerInput)


def prediction_scale(attention, support, *, context_rows=None, projected=None):
    """Calibrate on a support tile using the length gain of the entire context."""
    if attention.calibrate_heads is None:
        return None
    count = support.size(-2) if context_rows is None else context_rows

    def project():
        q = attention.prepare_query(support) if projected is None else projected
        scaled = attention.scaling(q.reshape(-1, *q.shape[-3:]), count)
        return scaled.reshape(q.shape)

    _, scale = attention.calibrate_heads(
        support, count, project=project, calibration_rows=support.size(-2),
        head_dim=attention.width // attention.heads,
    )
    return scale


def prediction_inputs(layers, rows, weights):
    """Advance support rows once, omitting the last layer's unused outputs."""
    for index, layer in enumerate(layers):
        normalized = layer.attention_norm(rows)
        state = LayerInput(projection_input(normalized), prediction_scale(layer.attention, normalized))
        del normalized
        yield state
        if index + 1 < len(layers):
            rows = layer.query(rows, state.projections(layer), weights=weights)

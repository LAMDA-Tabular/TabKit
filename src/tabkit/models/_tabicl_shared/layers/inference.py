"""Use TabICL's device selection policy with the shared encoder runner."""

from ....stage_batching import StageRunner
from .devices import resolve_torch_device


class InferenceManager(StageRunner):
    resolve_device = staticmethod(resolve_torch_device)

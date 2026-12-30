"""Generation-specific bindings for the shared LightPFN loader."""

from .._lightpfn_shared.weights import LightPFNWeights
from .configuration_lightpfn_v2 import LightPFNV2Architecture
from .layers.network import LightPFN

weights = LightPFNWeights(__package__, LightPFNV2Architecture, LightPFN)

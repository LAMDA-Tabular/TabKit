"""Generation-specific bindings for the shared LightPFN loader."""

from .._lightpfn_shared.weights import LightPFNWeights
from .configuration_lightpfn_2 import LightPFN2Architecture
from .layers.network import LightPFN

weights = LightPFNWeights(__package__, LightPFN2Architecture, LightPFN)

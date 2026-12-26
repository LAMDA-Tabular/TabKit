"""RefineICL-2 uses the Kumo Medium encoder with a wider ICL stack."""

from dataclasses import dataclass

from ..kumo.configuration_kumo import KumoConfig


@dataclass(frozen=True, kw_only=True)
class RefineICLV2Config(KumoConfig):
    model_type = "refineicl_v2"
    size: str = "medium"
    icl_channels: int = 1024
    num_task_registers = 8
    exchange_readouts = True

    def __post_init__(self):
        super().__post_init__()
        if self.size != "medium" or self.readout != "concat":
            raise ValueError("RefineICL-2 requires the medium encoder with concatenated readouts")

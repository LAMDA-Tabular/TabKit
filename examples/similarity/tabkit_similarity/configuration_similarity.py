"""Architecture fields are saved alongside the trained weights."""

from dataclasses import dataclass

import tabkit as tk


@dataclass(frozen=True, kw_only=True)
class SimilarityConfig(tk.NumericalICLConfig):
    model_type = "similarity"
    cell_dim: int = 8

    def __post_init__(self):
        super().__post_init__()
        if self.cell_dim < 1:
            raise ValueError("cell_dim must be positive")

# Adapted from LightPFN (Apache-2.0). See ../lightpfn/NOTICE and ../lightpfn_v2/NOTICE.
"""LightPFN feed-forward layers shared by both generations."""

from torch import nn
from torch.nn import functional as F

from ...compilation import compile_region


class MLP(nn.Module):
    """Two-layer GELU feed-forward block; the output projection starts at zero so every residual
    block starts as the identity (as in TabPFN-3)."""

    def __init__(self, dim, hidden):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden, bias=False)
        self.fc2 = nn.Linear(hidden, dim, bias=False)
        nn.init.zeros_(self.fc2.weight)

    @compile_region
    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))

# Copyright (c) 2025, Soda team @ Inria. BSD-3-Clause. See models/tabicl_v2/LICENSE-TabICL.txt.
"""Common label and masked feature projections."""

import math
from functools import lru_cache

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@lru_cache(maxsize=32)
def _group_columns(width, size, device, stream_id):
    # Same circular order as the original stack, shared by values, ranks and masks.
    # Build an ordinary index tensor so a subsequent grad-enabled call can reuse it.
    with torch.inference_mode(False):
        columns = torch.arange(width, dtype=torch.long, device=device)
        offsets = columns.new_tensor([2**i for i in range(size)])
        return ((columns[:, None] + offsets) % width).flatten()


def group_features(x: Tensor, mode: str | bool, size: int) -> Tensor:
    """Return (tables, rows, groups, slots) for values, ranks or categorical masks."""
    if not mode:
        return x.unsqueeze(-1)
    batch, rows, width = x.shape
    if mode is True or mode == "same":
        stream = torch.cuda.current_stream(x.device).cuda_stream if x.is_cuda else None
        indices = _group_columns(width, size, x.device, stream)
        return x.index_select(-1, indices).reshape(batch, rows, width, size)
    padding = -width % size
    if padding:
        x = F.pad(x, (0, padding))
    return x.reshape(batch, rows, -1, size)


def mixed_radix_digits(
    y: Tensor, num_classes: int, max_classes: int
) -> list[tuple[Tensor, int]]:
    """Split large label spaces into balanced digits and their class counts."""
    if num_classes <= max_classes:
        return [(y, num_classes)]
    if max_classes < 2:
        raise ValueError("Mixed-radix labels require at least two classes per digit")
    digits = math.ceil(math.log(num_classes) / math.log(max_classes))
    base = min(math.ceil(num_classes ** (1.0 / digits)), max_classes)
    bases = [base] * digits
    for i in range(digits):
        if math.prod(bases) >= num_classes:
            break
        bases[i] += 1
    labels = y.long()
    return [
        ((labels // math.prod(bases[i + 1 :])) % radix, radix)
        for i, radix in enumerate(bases)
    ]


class ScaledBiasLinear(nn.Linear):
    """Project an already pooled group with the bias of the original per-slot sum."""

    def __init__(self, in_features, out_features, *, bias_scale):
        super().__init__(in_features, out_features)
        self.bias_scale = bias_scale

    def forward(self, x):
        return F.linear(x, self.weight, self.bias * self.bias_scale)


class InputDtypeLinear(nn.Linear):
    """Use the input's precision for an affine projection without changing stored parameters."""

    def forward(self, x):
        bias = None if self.bias is None else self.bias.to(x)
        return F.linear(x, self.weight.to(x), bias)


class OneHotAndLinear(nn.Linear):
    """Project class indices using a one-hot input and checkpoint linear weights."""

    def __init__(self, num_classes: int, embed_dim: int):
        super().__init__(num_classes, embed_dim)
        self.num_classes = num_classes
        self.embed_dim = embed_dim

    def forward(self, src: Tensor) -> Tensor:
        one_hot = F.one_hot(src.long(), self.num_classes).float()
        return F.linear(one_hot, self.weight, self.bias)


class SkippableLinear(nn.Linear):
    """Linear layer that handles inputs where all values equal ``skip_value``."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        skip_value: float = -100.0,
    ):
        super().__init__(in_features, out_features, bias)
        self.skip_value = skip_value

    def _project(self, src: Tensor) -> Tensor:
        return F.linear(src, self.weight, self.bias)

    def forward(self, src: Tensor) -> Tensor:
        """Forward pass that handles inputs flagged with ``skip_value``."""

        out = self._project(src)
        skip_mask = (src == self.skip_value).all(dim=-1)
        if skip_mask.any():
            out[skip_mask] = self.skip_value

        return out


class ColumnInputLinear(SkippableLinear):
    """Project padded columns shaped [..., rows, features] with SDM's inference rounding."""

    def _project(self, src: Tensor) -> Tensor:
        if torch.is_grad_enabled() or src.ndim < 2:
            return super()._project(src)

        # A one-column tail can turn a transposed input into a contiguous one.
        # Keep the row matrix intact and round its product before adding bias
        # so that the layout cannot switch F.linear to a fused bias addition.
        columns = src.contiguous().view(math.prod(src.shape[:-2]), *src.shape[-2:])
        out = torch.bmm(columns, self.weight.mT.expand(columns.size(0), -1, -1))
        if self.bias is not None:
            out.add_(self.bias.to(out.dtype))
        return out.view(*src.shape[:-1], self.out_features)

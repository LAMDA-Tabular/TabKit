"""Tensor replay of the fitted TabSil member transforms."""

import pandas as pd
import torch

from ...preprocessing.columns import ordinal_matrix
from ...preprocessing.power import yeo_johnson_transform
from ...preprocessing.sklearn import normal_ranks_tensor
from .features import ROBUST_BOUND


def encode_query(table, categorical, encoder):
    levels = encoder.categories_ if categorical else ()
    vocabs = {table.columns[i]: pd.Index(v) for i, v in zip(categorical, levels, strict=True)}
    x = ordinal_matrix(table, vocabs, dtype=torch.float64, label_transform=str)
    return x.masked_fill(~x.isfinite(), torch.nan)


def _logical_shift(x, n):
    return (x >> n) & ((1 << (64 - n)) - 1)


def _mix(x):
    # Signed int64 representations of the SplitMix64 constants in features.py.
    x = x - 7046029254386353131
    x = (x ^ _logical_shift(x, 30)) * -4658895280553007687
    x = (x ^ _logical_shift(x, 27)) * -7723592293110705685
    return x ^ _logical_shift(x, 31)


def identifiers(x, members):
    """Hash canonical float64 bits. IDs are fixed discrete inputs to the gradient."""
    bits = (x.detach() + 0.).contiguous().view(torch.int64)
    bits = bits.masked_fill(x.isnan(), 0x7FF8000000000000)
    h = bits.new_zeros(len(x))
    for col in bits.T:
        h = _mix(h ^ col)
    seed = bits.new_tensor([member.seed + 3 for member in members])
    h = _mix(h[None, :] ^ _mix(seed[:, None]))
    u = (_logical_shift(h, 12).double() + 0.5) * 2.0**-52
    v = (_logical_shift(_mix(h), 12).double() + 0.5) * 2.0**-52
    return ((-2 * u.log()).sqrt() * (2 * torch.pi * v).cos()).unsqueeze(-1)


def _numeric(x, transform):
    missing = x.isnan()
    z = (x.masked_fill(missing, 0) - x.new_tensor(transform.mean)) / x.new_tensor(transform.std)
    z = z.clamp(-100, 100)
    if transform.kind == "power":
        z = z.clamp(*(x.new_tensor(b) for b in transform.bounds))
        y = yeo_johnson_transform(z, x.new_tensor(transform.lambdas))
        y = (y - x.new_tensor(transform.y_mean)) / x.new_tensor(transform.y_std)
    elif transform.kind == "robust":
        r = (z - x.new_tensor(transform.median)) / x.new_tensor(transform.iqr)
        y = r * (1 + (r / ROBUST_BOUND).square()).rsqrt()
    else:
        y = normal_ranks_tensor(z, transform.fitted)
    return y.masked_fill(missing, torch.nan)


def transform_query(x, identifier, processor):
    x = x.clamp(x.new_tensor(processor.lower), x.new_tensor(processor.upper))
    if processor.numeric is not None:
        ix = processor.numeric_ix
        x[:, ix] = _numeric(x[:, ix], processor.numeric)
    x[:, processor.empty_ix] = torch.nan
    keep = [i for i in range(x.shape[1]) if i not in processor.one_hot_sizes]
    parts = [x[:, keep]]
    for i, n in processor.one_hot_sizes.items():
        codes = x[:, i, None]
        block = (codes == torch.arange(n, device=x.device)).to(x)
        block = block.masked_fill(~((codes >= 0) & (codes < n)), torch.nan)
        parts.append(block[:, 1:] if n == 2 else block)
    for i, counts in processor.count_maps.items():
        codes = x[:, i, None]
        valid = (codes >= 0) & (codes < len(counts))
        values = x.new_tensor(counts)[codes.masked_fill(~valid, 0).long()]
        parts.append(values.masked_fill(~valid, torch.nan))
    return torch.cat([*parts, identifier], dim=1)[:, processor.order]

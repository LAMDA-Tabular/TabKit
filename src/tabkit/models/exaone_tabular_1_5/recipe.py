"""Fit EXAONE 1.5 feature transforms and balanced ensemble groups on support rows."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

from ...selection import stratified_indices
from . import transforms
from .codes import draw_table


def categorical_columns(frame):
    """Infer categorical columns including low-cardinality numbers on larger tables."""
    return tuple(
        name for name, col in frame.items()
        if not pd.api.types.is_numeric_dtype(col) or pd.api.types.is_bool_dtype(col)
        or (len(frame) >= 151 and 2 <= col.nunique() <= 3)
    )


def _selection(labels, classification, limit, members, seed):
    if len(labels) <= limit:
        return slice(None), None
    rng = np.random.Generator(np.random.SFC64(np.random.SeedSequence([seed, 0x5E1EC7])))

    def draw(y, size):
        if classification:
            return np.sort(stratified_indices(y, size, rng, require_all=True))
        return np.sort(rng.choice(len(y), size, replace=False, shuffle=False))

    pool = draw(labels, 2 * limit) if len(labels) > 2 * limit else slice(None)
    return pool, np.stack([draw(labels[pool], limit) for _ in range(members)])


class FeatureMap:
    """Category counts, standardization, three numerical views and soft outlier clipping."""

    def __init__(self, frame, categorical):
        self.numeric = [name for name in frame if name not in categorical]
        self.categories = {}
        self.counts = {}
        for name in categorical:
            # Use only observed categories, including for pandas categoricals.
            codes, values = pd.factorize(frame[name].astype(object), sort=True)
            self.categories[name] = values
            if len(values) > 50:
                counts = np.bincount(codes + 1, minlength=len(values) + 1)
                self.counts[name] = np.log1p(counts.astype(np.float32))

    def _columns(self, frame, device):
        numeric = frame[self.numeric].to_numpy(dtype=np.float64, na_value=np.nan)
        codes = {k: v.get_indexer(frame[k]) for k, v in self.categories.items()}
        counts = [v[codes[k] + 1] for k, v in self.counts.items()]
        values = np.column_stack([numeric, *counts, *codes.values()])
        return torch.as_tensor(np.ascontiguousarray(values.T), dtype=torch.float64, device=device)

    def apply(self, frame, device, *, fit=False):
        raw = self._columns(frame, device)
        if fit:
            keep = ~((raw == raw[:, :1]).all(1) | raw.isnan().all(1))
            if not keep.any():
                keep[0] = True
            self.keep = keep.cpu()
            self.numeric_count = int(self.keep[:len(self.numeric)].sum())
            self.is_category = (torch.arange(len(raw)) >= len(self.numeric) + len(self.counts))[self.keep]
        x = raw[self.keep.to(device)]
        if fit:
            self.std = tuple(v.cpu() for v in transforms.standardize_fit(x))
        transforms.standardize_apply_(x, *(v.to(device) for v in self.std))
        if fit:
            finite = x.isfinite()
            count = finite.sum(-1)
            ordered = transforms.sorted_with_sentinel(x, ~finite)
            self.robust = tuple(v.cpu() for v in transforms.robust_fit(ordered, count))
            self.power = tuple(v.cpu() for v in transforms.power_fit(x, finite, finite.double(), count))
        views = x.new_empty((3, *x.shape))
        views[0].copy_(x)
        transforms.power_apply(x, *(v.to(device) for v in self.power), out=views[1])
        transforms.robust_apply(x, *(v.to(device) for v in self.robust), out=views[2])
        if fit:
            self.bounds = tuple(v.cpu() for v in transforms.sigma_fit(views, finite, count))
        transforms.sigma_apply_(views, *(v.to(device) for v in self.bounds))
        return views.float()


@dataclass
class Member:
    view: int
    order: torch.Tensor
    signs: torch.Tensor
    flags: torch.Tensor
    offset: int
    scale: float
    codes: torch.Tensor | None

    def features(self, views):
        return views[self.view].index_select(0, self.order.to(views.device)).T * self.signs.to(views.device)


def _draw_signs(members, width, generator, dtype):
    def draw():
        return torch.empty(width, device=generator.device, dtype=dtype).bernoulli_(0.5, generator=generator)

    return 1 - 2 * torch.stack([draw() for _ in range(members)]).cpu().float()


class Ensemble:
    """A statistical group shares a pool and averages logits before softmax."""

    def __init__(self, frame, categorical, labels, classes, config, count, seed, device):
        pool, self.positions = _selection(labels, classes, config.max_context, count, seed)
        frame, labels = frame.iloc[pool], labels[pool]
        self.transform = FeatureMap(frame, categorical)
        self.support = self.transform.apply(frame, device, fit=True).cpu()
        generator = torch.Generator(device=device).manual_seed(seed)
        width = self.support.shape[1]
        scales = torch.ones(count)
        self.center = 0.0
        if classes:
            shifts = [torch.randperm(classes, generator=generator, device=device)
                      for _ in range((count + classes - 1) // classes)]
            offsets = torch.cat(shifts)[:count].tolist()
            self.target = torch.as_tensor(labels, dtype=torch.long)
        else:
            offsets = [0] * count
            self.center = float(labels.mean())
            deviation = float(labels.std()) or 1.0
            self.target = torch.as_tensor((labels - self.center) / deviation, dtype=torch.float32)
            scales = _draw_signs(count, 1, generator, torch.float32).flatten() * deviation
        signs = torch.ones(count, width)
        numeric = self.transform.numeric_count
        if self.transform.numeric:
            signs[:, :numeric] = _draw_signs(count, numeric, generator, torch.float64)
        base, shift = [torch.randperm(width, generator=generator, device=device).cpu() for _ in range(2)]
        self.members = []
        # A standard 16-member group has 4 Power, 4 Identity and 8 Robust views.
        for i in range(count):
            option = (1, 0, 2, 2)[(4 * i) // count] if count > 1 else 2
            order = base[(i - shift) % width][:config.max_features]
            codes = draw_table(classes, device, generator) if classes > 10 else None
            self.members.append(Member(
                option, order, signs[i, order], self.transform.is_category[order], offsets[i],
                float(scales[i]), None if codes is None else codes.cpu(),
            ))

    def inputs(self, indices, classes, device):
        features, labels, flags = [], [], []
        for i, word in indices:
            member = self.members[i]
            values, y = self.support, self.target
            if self.positions is not None:
                rows = self.positions[i]
                values, y = values[:, :, rows], y[rows]
            if classes:
                y = (y - member.offset) % classes
                if member.codes is not None:
                    y = member.codes[word, y]
            elif member.scale < 0:
                y = -y
            features.append(member.features(values))
            labels.append(y)
            flags.append(member.flags)
        return tuple(torch.stack(parts).to(device) for parts in (features, labels, flags))

    def release(self):
        self.support = self.target = self.positions = None

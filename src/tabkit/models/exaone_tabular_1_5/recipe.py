"""Fit EXAONE 1.5 feature transforms and balanced ensemble groups on support rows."""

from dataclasses import dataclass

import numpy as np
import torch

from ...preprocessing.columns import InputColumns
from ...preprocessing.context import record_member_rows
from ...selection import _take_rows, stratified_indices
from . import transforms
from .codes import draw_table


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

    def __init__(self, frame, schema):
        self.columns = InputColumns(schema, frame, "cpu")

    def _columns(self, frame, device):
        numeric, categorical = self.columns(frame, device, numeric_dtype=torch.float64)
        return torch.cat((numeric, categorical), dim=1).T.contiguous()

    def apply(self, frame, device, *, fit=False):
        raw = self._columns(frame, device)
        if fit:
            keep = ~((raw == raw[:, :1]).all(1) | raw.isnan().all(1))
            if not keep.any():
                keep[0] = True
            self.keep = keep.cpu()
            numeric = len(self.columns.numeric)
            self.numeric_count = int(self.keep[:numeric].sum())
            first_category = numeric + len(self.columns.count_indices)
            self.is_category = (torch.arange(len(raw)) >= first_category)[self.keep]
        x = raw[self.keep.to(device)]
        if fit:
            self.std = tuple(v.cpu() for v in transforms.standardize_fit(x))
        if x.requires_grad and not fit:
            return transforms.query_views(x, self.std, self.power, self.robust, self.bounds)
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

    def __init__(self, frame, schema, labels, classes, config, views, seed, device, positions=None):
        count = len(views)
        if config.context_sampling == "native" and positions is None:
            pool, positions = _selection(labels, classes, config.max_context, count, seed)
            record_member_rows(positions, pool=pool)
            if not isinstance(pool, slice):
                frame, labels = _take_rows(frame, pool, family=True), labels[pool]
        self.positions = positions
        self.transform = FeatureMap(frame, schema)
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
        if self.transform.columns.numeric:
            signs[:, :numeric] = _draw_signs(count, numeric, generator, torch.float64)
        base, shift = [torch.randperm(width, generator=generator, device=device).cpu() for _ in range(2)]
        self.members = []
        for i, option in enumerate(views):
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

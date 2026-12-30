"""Train-only member transforms for the two Lattice 1.1 checkpoints."""

from __future__ import annotations

import numpy as np
import torch

from ...preprocessing.ensemble import class_shift_offsets, column_permutations, draw_signs
from ..lattice.official_recipe.lattice_preprocessing.ensemble import LatticeEncoder
from ..lattice.official_recipe.lattice_preprocessing.numerical import LatticeNumericView
from ..lattice.official_recipe.lattice_preprocessing.support_mean import support_mean
from .configuration_lattice_v1_1 import NATIVE_CLASSES

MEMBERS = 8


class _RegressionView(LatticeNumericView):
    """Keep the support standardization without classification's sigma clipping."""

    def fit_standardized(self, support):
        self.keep_, self.mean_, self.scale_, z = support
        return z

    def transform_standardized(self, z):
        return z


class Ensemble:
    def __init__(self, config, categorical_indices, device):
        self.classification = config.task == "classification"
        self.device = device
        self.seed = config.seed
        self.max_features = config.max_features
        self.encoder = LatticeEncoder(
            categorical_indices=categorical_indices,
            onehot_width=0,
            max_onehot_card=0,
            count_card=50 if self.classification else np.inf,
            max_missing_indicators=0,
        )

    def _codes(self, x, generator):
        # Include dropped categorical columns in the RNG order used during evaluation.
        columns = np.flatnonzero(self.encoder.category_route_)
        levels = {j: int(x[:, j].max()) + 1 for j in columns}
        latin = {}
        if self.classification:
            for _ in range(MEMBERS):
                for j, n in levels.items():
                    if n >= 2:
                        latin.setdefault(j, []).append(
                            torch.randperm(n, device=self.device, generator=generator)
                        )
        rng = np.random.default_rng(self.seed + 291)
        tables, raw, dest, shifts = [], [], [], []
        offset = 0
        for col, n in levels.items():
            if col not in self.positions or n < (1 if self.classification else 3):
                continue
            permutations = (
                torch.stack(latin[col]).cpu().numpy()
                if col in latin
                else np.stack([rng.permutation(n) for _ in range(MEMBERS)])
            )
            table = np.column_stack((np.full(MEMBERS, -1.0), permutations))
            seen = table[:, x[:, col].astype(np.int64) + 1]
            if self.classification:
                lo, hi = seen.min(1, keepdims=True), seen.max(1, keepdims=True)
                table = 2 * (table - lo) / np.maximum(1.0, hi - lo) - 1
            else:
                table = (table - seen.mean(1, keepdims=True)) / (
                    seen.std(1, keepdims=True) + 1.0e-6
                )
            raw.append(col)
            dest.append(self.positions[col])
            shifts.append(offset + 1)
            tables.append(table)
            offset += n + 1
        self.lookup = None
        if tables:
            self.lookup = tuple(
                torch.as_tensor(v, device=self.device)
                for v in (raw, dest, shifts, np.concatenate(tables, axis=1))
            )

    def _paired_features(self, numeric, limit):
        # Each pair shares a numeric view and missing-value policy. Always draw
        # the full schedule so smaller ensembles are exact prefixes.
        rng = np.random.default_rng(self.seed)
        first = np.array([0, 1, 4, 5])
        width = len(numeric)
        base = rng.permutation(width)
        cols = np.empty((MEMBERS, width), dtype=np.int64)
        cols[first] = rng.permuted(np.tile(base, (len(first), 1)), axis=1)
        cols[first + 2] = cols[first, ::-1]
        signs = np.ones((MEMBERS, width))
        direction = rng.choice([-1.0, 1.0], size=(len(first), int(numeric.sum())))
        signs[np.ix_(first, numeric)] = direction
        signs[np.ix_(first + 2, numeric)] = -direction
        return (
            torch.as_tensor(cols[:, :limit], device=self.device),
            torch.as_tensor(signs, device=self.device),
        )

    def _class_permutations(self, k):
        if k > NATIVE_CLASSES:
            # Match the publisher's independent stream for hierarchical labels.
            rng = np.random.default_rng([self.seed, 748831])
            return np.stack([rng.permutation(k) for _ in range(MEMBERS)])
        rng = np.random.default_rng(self.seed)
        rows = []
        while len(rows) < MEMBERS:
            a, b, c = (rng.permutation(k) for _ in range(3))
            rows.extend(c[(a[None, :] + b[:, None]) % k])
        return np.stack(rows[:MEMBERS])

    def _random_features(self, features, numeric, generator, limit):
        # Draw in the original order, including the dropped categorical columns.
        width = len(numeric)
        device = generator.device
        like = torch.empty(0, device=device, dtype=torch.float64)
        signs = like.new_ones((MEMBERS, width))
        shape = (1, int(numeric.sum()))
        draws = [draw_signs(shape, like=like, generator=generator) for _ in range(MEMBERS)]
        signs[:, torch.as_tensor(numeric, device=device)] = torch.cat(draws)
        self._codes(features, generator)
        orders = column_permutations(
            [width] * MEMBERS, method="latin", device=device, generator=generator
        )
        return torch.stack(orders)[:, :limit], signs

    def _plan(self, features, y, mask, numeric):
        device = self.device if self.classification else torch.device("cpu")
        generator = torch.Generator(device=device).manual_seed(self.seed)
        k = len(np.unique(y)) if self.classification else 0
        self.diversify = self.seed != 0 and 2 < k <= NATIVE_CLASSES**2
        limit = self.max_features
        if self.diversify and k <= NATIVE_CLASSES:
            self._codes(features, generator)
            cols, signs = self._paired_features(numeric, limit)
        else:
            cols, signs = self._random_features(features, numeric, generator, limit)
        self.indices = cols.to(self.device)
        self.signs = signs.to(self.device).gather(1, self.indices)
        self.mask = torch.as_tensor(mask, dtype=torch.bool, device=self.device)[self.indices]
        if self.classification:
            if self.diversify:
                self.labels = torch.as_tensor(self._class_permutations(k), device=device)
            else:
                offsets = class_shift_offsets(k, MEMBERS, device=device, generator=generator)
                self.labels = (torch.arange(k, device=device) - offsets[:, None]) % k
            return self.labels[:, torch.as_tensor(y, dtype=torch.long, device=device)]
        like = torch.empty(0, device=device, dtype=torch.float32)
        signs = draw_signs((MEMBERS,), like=like, generator=generator)
        self.labels = signs.to(self.device)
        return torch.as_tensor(
            signs.numpy()[:, None] * y, device=self.device, dtype=torch.float32
        )

    def _blocks(self, x, *, fit):
        route = self.encoder.category_route_
        numeric = x[:, ~route]
        blocks = numeric, numeric.sign() * numeric.abs().pow(1 / 3), x[:, route]
        for view, block in zip(self.views, blocks, strict=True):
            if fit:
                yield view.fit_standardized(view.fit_standardization(block))
            else:
                # A serialized LatticeNumericView restores its statistics on CPU.
                if view.device_ != x.device:
                    view.to(x.device)
                yield view.transform_standardized(view.standardize(block))

    def fit_transform(self, X, y):
        encoded = self.encoder.fit_transform(X)
        x = torch.as_tensor(encoded, device=self.device, dtype=torch.float64)
        route = self.encoder.category_route_
        view = LatticeNumericView if self.classification else _RegressionView
        self.views = [view("none", x.device) for _ in range(3)]
        blocks = list(self._blocks(x, fit=True))
        kept = np.concatenate(
            [
                np.flatnonzero(~route)[self.views[0].keep_],
                np.flatnonzero(route)[self.views[2].keep_],
            ]
        )
        self.positions = {col: i for i, col in enumerate(kept)}
        mask = route[kept] if len(kept) else np.array([False])
        targets = self._plan(
            encoded, y, mask, ~mask if len(kept) else np.array([False])
        )
        return self._assemble(x, blocks, fit=True), targets

    def transform(self, frame):
        encoded = self.encoder.transform(frame)
        x = torch.as_tensor(encoded, device=self.device, dtype=torch.float64)
        return self._assemble(x, list(self._blocks(x, fit=False)), fit=False)

    def _assemble(self, x, blocks, *, fit):
        values = [torch.cat((v, blocks[2]), dim=1) for v in blocks[:2]]
        if not self.positions:
            values = [x.new_zeros((len(x), 1))] * 2
        if fit:
            self.fill = [support_mean(v, use_cpu=False) for v in values]
        filled = [
            torch.where(v.isfinite(), v, mean) for v, mean in zip(values, self.fill)
        ]
        if self.lookup is not None:
            raw, dest, shifts, table = self.lookup
            idx = x.index_select(1, raw).long() + shifts
            codes = table.index_select(1, idx.flatten()).view(MEMBERS, len(x), -1)
        out = x.new_empty((MEMBERS, len(x), self.indices.size(1)), dtype=torch.float32)
        for i in range(MEMBERS):
            block = (values if self.classification and i < 4 else filled)[i % 2]
            if self.lookup is not None:
                block = block.index_copy(1, dest, codes[i])
            torch.mul(block.index_select(1, self.indices[i]), self.signs[i], out=out[i])
        return out

    def to(self, device):
        self.device = device
        for v in self.views:
            v.to(device)
        for name in ("indices", "mask", "labels", "signs"):
            setattr(self, name, getattr(self, name).to(device))
        self.fill = [t.to(device) for t in self.fill]
        if self.lookup is not None:
            self.lookup = tuple(t.to(device) for t in self.lookup)

# Copyright 2026 Aiden-Jeon. Apache-2.0, see NOTICE for third-party attribution.
# Adapted for TabKit inference and native context management.
"""Balanced feature subsets, fitted numeric transforms and deterministic row identifiers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import OrdinalEncoder, PowerTransformer, QuantileTransformer

from ...tab_tensor import TabTensor

OUTLIER_SIGMA = 12.0
MAX_ONE_HOT_CATEGORIES = 20
MEMBER_KINDS = ("standard", "power", "robust", "quantile")
ROBUST_BOUND = 3.0
POWER_BOUND = 100.0


def _category_strings(table, indices):
    """Preserve the release's string conversion and missing markers per column."""
    if isinstance(table, TabTensor):
        columns = (table.series(table.columns[i]) for i in indices)
        return np.column_stack([col.astype(str).where(col.notna()) for col in columns])
    cats = table.iloc[:, indices]
    return cats.astype(str).where(cats.notna()).to_numpy()


def to_numeric(
    X: Any, categorical: list[int] | None
) -> tuple[np.ndarray, list[int], Any]:
    if isinstance(X, np.ndarray) and not categorical and X.dtype.kind in "iuf":
        return apply_encoder(X, [], None), [], None
    cat = set(categorical or [])
    if isinstance(X, TabTensor):
        df = X
        declared = set(df.category_columns)
        cat.update(i for i, name in enumerate(df.columns) if name in declared)
    else:
        df = pd.DataFrame(X).reset_index(drop=True)
        cat.update(
            i for i, dtype in enumerate(df.dtypes) if not pd.api.types.is_numeric_dtype(dtype)
        )
    cat_ix = sorted(cat)
    encoder = None
    if cat_ix:
        encoder = OrdinalEncoder(
            handle_unknown="use_encoded_value", unknown_value=np.nan
        )
        encoder.fit(_category_strings(df, cat_ix))
    return (apply_encoder(df, cat_ix, encoder), cat_ix, encoder)


def apply_encoder(
    df: pd.DataFrame | np.ndarray | TabTensor, cat_ix: list[int], encoder: Any
) -> np.ndarray:
    if isinstance(df, np.ndarray) and not cat_ix and df.dtype.kind in "iuf":
        values = np.asarray(df, dtype=np.float64)
        return np.where(np.isfinite(values), values, np.nan)
    if not isinstance(df, TabTensor):
        df = pd.DataFrame(df).reset_index(drop=True)
    out = np.empty(df.shape, dtype=np.float64)
    num_ix = [i for i in range(df.shape[1]) if i not in cat_ix]
    if num_ix:
        out[:, num_ix] = (
            df.host_array(df.columns[i] for i in num_ix)
            if isinstance(df, TabTensor)
            else df.iloc[:, num_ix].apply(pd.to_numeric, errors="coerce").to_numpy(float)
        )
        out[:, num_ix] = np.where(np.isfinite(out[:, num_ix]), out[:, num_ix], np.nan)
    if cat_ix:
        out[:, cat_ix] = encoder.transform(_category_strings(df, cat_ix))
    return out


def balanced_feature_subsets(
    n_features: int, max_features: int | None, n_members: int, rng: np.random.Generator
) -> list[np.ndarray | None]:
    if max_features is None or n_features <= max_features:
        return [None] * n_members
    order = rng.permutation(n_features)
    pool: list[int] = []
    out: list[np.ndarray | None] = []
    for _ in range(n_members):
        slots: list[int] = []
        while len(slots) < max_features:
            if not pool:
                taken = set(slots)
                pool = [i for i in range(n_features) if i not in taken]
                rng.shuffle(pool)
            take = min(max_features - len(slots), len(pool))
            slots += pool[:take]
            pool = pool[take:]
        out.append(np.sort(order[np.array(slots)]))
    return out


def select_features(
    X: np.ndarray, cat_ix: list[int], features: np.ndarray | None
) -> tuple[np.ndarray, list[int]]:
    if features is None:
        return (X, cat_ix)
    cat = set(cat_ix)
    return (X[:, features], [j for j, i in enumerate(features) if int(i) in cat])


def _one_hot_width(n: int) -> int:
    return 1 if n == 2 else n


def _splitmix64(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.uint64)
    with np.errstate(over="ignore"):
        x = x + np.uint64(11400714819323198485)
        x = (x ^ x >> np.uint64(30)) * np.uint64(13787848793156543929)
        x = (x ^ x >> np.uint64(27)) * np.uint64(10723151780598845931)
        return x ^ x >> np.uint64(31)


def _unit_interval(h: np.ndarray) -> np.ndarray:
    return ((h >> np.uint64(12)).astype(np.float64) + 0.5) * 2.0 ** (-52)


def row_hashes(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    h = np.zeros(X.shape[0], dtype=np.uint64)
    for j in range(X.shape[1]):
        col = X[:, j] + 0.0
        col[np.isnan(col)] = np.nan
        h = _splitmix64(h ^ col.view(np.uint64))
    return h


def row_identifier(hashes: np.ndarray, seed: int) -> np.ndarray:
    h = _splitmix64(np.asarray(hashes, dtype=np.uint64) ^ _splitmix64(np.uint64(seed)))
    u1, u2 = (_unit_interval(h), _unit_interval(_splitmix64(h)))
    return (np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * np.pi * u2))[:, None]


def one_hot_sizes(
    n_categories: dict[int, int], n_features: int, max_width: int
) -> dict[int, int]:
    sizes = {i: n for i, n in n_categories.items() if n <= MAX_ONE_HOT_CATEGORIES}
    width = n_features + sum((_one_hot_width(n) - 1 for n in sizes.values()))
    wide = [i for i in sizes if _one_hot_width(sizes[i]) > 1]
    for i in sorted(wide, key=lambda i: -sizes[i]):
        if width <= max_width:
            break
        width -= _one_hot_width(sizes.pop(i)) - 1
    return sizes


def _known_codes(codes: np.ndarray, n: int) -> np.ndarray:
    return np.isfinite(codes) & (codes >= 0) & (codes < n)


@dataclass
class Member:
    class_permutation: np.ndarray | None
    target_power: bool
    seed: int
    one_hot: bool = True
    outlier_sigma: float = OUTLIER_SIGMA
    kind: str = "standard"


def _yeo_johnson(z: np.ndarray, lambdas: np.ndarray) -> np.ndarray:
    lam = np.broadcast_to(lambdas, z.shape)
    with np.errstate(all="ignore"):
        pos = np.where(
            np.abs(lam) < 1e-12,
            np.log1p(z),
            (np.power(z + 1.0, lam) - 1.0) / np.where(lam == 0, 1, lam),
        )
        two = 2.0 - lam
        neg = np.where(
            np.abs(two) < 1e-12,
            -np.log1p(-z),
            -(np.power(1.0 - z, two) - 1.0) / np.where(two == 0, 1, two),
        )
    return np.where(z >= 0, pos, np.where(np.isnan(z), np.nan, neg))


class _NumericTransform:
    def __init__(self, kind: str, X: np.ndarray, seed: int) -> None:
        self.kind = kind
        self.mean = (
            np.nan_to_num(np.nanmean(X, axis=0)) if X.shape[0] else np.zeros(X.shape[1])
        )
        std = np.nan_to_num(np.nanstd(X, axis=0)) if X.shape[0] else np.ones(X.shape[1])
        self.std = np.where(std > 1e-12, std, 1.0)
        z = self._standardize(X)
        self.fitted = None
        if kind == "power":
            fit = PowerTransformer(method="yeo-johnson", standardize=False).fit(z)
            self._fit_power(z, np.asarray(fit.lambdas_, dtype=np.float64))
        elif kind == "quantile":
            n = int(np.isfinite(z).sum(0).max(initial=1))
            self.fitted = QuantileTransformer(
                n_quantiles=max(2, min(1000, n)),
                output_distribution="normal",
                subsample=10**9,
                random_state=seed % 2**32,
            ).fit(z)
        elif kind == "robust":
            lo, self.median, hi = np.nanpercentile(z, [25, 50, 75], axis=0)
            iqr = np.nan_to_num(hi - lo)
            self.median = np.nan_to_num(self.median)
            self.iqr = np.where(iqr > 1e-12, iqr, 1.0)

    def _standardize(self, X: np.ndarray) -> np.ndarray:
        return np.clip((X - self.mean) / self.std, -100.0, 100.0)

    def _fit_power(self, z: np.ndarray, lambdas: np.ndarray) -> None:
        self.lambdas = lambdas
        self.bounds = (np.full(z.shape[1], -100.0), np.full(z.shape[1], 100.0))
        y = _yeo_johnson(z, lambdas)
        y = np.where(np.isfinite(y), y, np.nan)
        with np.errstate(all="ignore"):
            self.y_mean = np.nan_to_num(np.nanmean(y, axis=0))
            y_std = np.nan_to_num(np.nanstd(y, axis=0))
        self.y_std = np.where(y_std > 1e-12, y_std, 1.0)
        self.bounds = self._power_bounds()

    def _power(self, z: np.ndarray) -> np.ndarray:
        z = np.clip(z, *self.bounds)
        return (_yeo_johnson(z, self.lambdas) - self.y_mean) / self.y_std

    def _power_bounds(self, steps: int = 64) -> tuple[np.ndarray, np.ndarray]:

        def ok(v: np.ndarray) -> np.ndarray:
            with np.errstate(all="ignore"):
                y = (
                    _yeo_johnson(v[None, :], self.lambdas)[0] - self.y_mean
                ) / self.y_std
            return np.isfinite(y) & (np.abs(y) <= POWER_BOUND)

        out = []
        for far in (-100.0, 100.0):
            good = np.zeros(len(self.lambdas))
            bad = np.full_like(good, far)
            done = ok(bad)
            good = np.where(done, bad, good)
            for _ in range(0 if done.all() else steps):
                mid = (good + bad) / 2
                fine = ok(mid) | done
                good, bad = (np.where(fine, mid, good), np.where(fine, bad, mid))
            out.append(good)
        return (out[0], out[1])

    def __call__(self, X: np.ndarray) -> np.ndarray:
        if self.kind == "standard" or X.shape[1] == 0:
            return X
        z = self._standardize(X)
        if self.kind == "robust":
            r = (z - self.median) / self.iqr
            return r / np.sqrt(1.0 + np.square(r / ROBUST_BOUND))
        if self.kind == "power":
            return self._power(z)
        with np.errstate(all="ignore"):
            return np.asarray(self.fitted.transform(z), dtype=np.float64)


class MemberPreprocessor:
    def __init__(
        self, member: Member, cat_ix: list[int], max_one_hot_width: int
    ) -> None:
        self.member = member
        self.cat_ix = cat_ix
        self.max_one_hot_width = max_one_hot_width

    def fit(self, X: np.ndarray) -> MemberPreprocessor:
        rng = np.random.default_rng(self.member.seed)
        member = self.member
        if member.kind not in MEMBER_KINDS:
            raise ValueError(f"the member kind is one of {MEMBER_KINDS}: {member.kind}")
        sigma = self.member.outlier_sigma
        mean, std = (np.nanmean(X, axis=0), np.nanstd(X, axis=0))
        self.lower, self.upper = (mean - sigma * std, mean + sigma * std)
        self.lower[self.cat_ix], self.upper[self.cat_ix] = (-np.inf, np.inf)
        X = self._clip(X)
        n_categories = {
            i: int(np.nanmax(X[:, i])) + 1 if np.isfinite(X[:, i]).any() else 1
            for i in self.cat_ix
        }
        self.one_hot_sizes = (
            one_hot_sizes(n_categories, X.shape[1], self.max_one_hot_width)
            if self.member.one_hot
            else {}
        )
        self.empty_ix = [
            i
            for i in range(X.shape[1])
            if i not in self.cat_ix and (not np.isfinite(X[:, i]).any())
        ]
        self._fit_options(X, n_categories)
        width = self._base(X).shape[1] + len(self.count_maps)
        self.order = rng.permutation(width + 1)
        return self

    def _fit_options(self, X: np.ndarray, n_categories: dict[int, int]) -> None:
        member = self.member
        cat = set(self.cat_ix)
        self.numeric_ix = [
            i for i in range(X.shape[1]) if i not in cat and i not in self.empty_ix
        ]
        self.numeric = None
        if member.kind != "standard" and self.numeric_ix:
            self.numeric = _NumericTransform(
                member.kind, X[:, self.numeric_ix], member.seed + 5
            )
        many = [
            i
            for i in self.cat_ix
            if i not in self.one_hot_sizes and n_categories[i] > MAX_ONE_HOT_CATEGORIES
        ]
        self.count_maps = {}
        for i in many:
            codes = X[:, i][np.isfinite(X[:, i])].astype(int)
            counts = np.bincount(codes, minlength=n_categories[i]).astype(np.float64)
            self.count_maps[i] = np.log1p(counts)

    @staticmethod
    def _lookup(codes: np.ndarray, table: np.ndarray) -> np.ndarray:
        known = _known_codes(codes, len(table))
        out = np.full(len(codes), np.nan)
        out[known] = table[codes[known].astype(int)]
        return out

    def _features(self, X: np.ndarray) -> np.ndarray:
        counts = [self._lookup(X[:, i], t) for i, t in self.count_maps.items()]
        if self.numeric is not None:
            X = X.copy()
            X[:, self.numeric_ix] = self.numeric(X[:, self.numeric_ix])
        base = self._base(X)
        return (
            np.concatenate([base, np.stack(counts, axis=1)], axis=1) if counts else base
        )

    def _clip(self, X: np.ndarray) -> np.ndarray:
        return np.clip(X, self.lower, self.upper)

    def _base(self, X: np.ndarray) -> np.ndarray:
        out = X.copy()
        out[:, self.empty_ix] = np.nan
        if not self.one_hot_sizes:
            return out
        keep = [j for j in range(out.shape[1]) if j not in self.one_hot_sizes]
        blocks = [self._one_hot(X[:, i], n) for i, n in self.one_hot_sizes.items()]
        return np.concatenate([out[:, keep], *blocks], axis=1)

    @staticmethod
    def _one_hot(codes: np.ndarray, n: int) -> np.ndarray:
        known = _known_codes(codes, n)
        block = np.full((len(codes), n), np.nan)
        block[known] = 0.0
        block[np.flatnonzero(known), codes[known].astype(int)] = 1.0
        return block[:, 1:] if n == 2 else block

    def transform(self, X: np.ndarray, identifier: np.ndarray) -> np.ndarray:
        base = self._features(self._clip(X))
        return np.concatenate([base, identifier], axis=1)[:, self.order]

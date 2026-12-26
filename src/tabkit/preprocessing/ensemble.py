# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
# Python index shuffling and recipe grouping adapted from TabICL (Soda team @
# Inria, BSD-3-Clause) and Inpriora (Ant Group, Apache-2.0). See the notices
# distributed in models/tabicl_v2 and models/inpriora. Cyclic-shift recipes
# follow the implementations credited in models/tabswift and models/orionmsp.
"""Member-wise permutations and ensemble views for fitted recipes."""

import random
from collections import OrderedDict
from functools import lru_cache
from itertools import cycle, groupby, islice, permutations, product
from operator import itemgetter

import numpy as np
import torch

from .column_ops import gather_columns


def infer_random_state(
    random_state: int | np.integer | np.random.RandomState | np.random.Generator | None,
) -> tuple[int, np.random.Generator]:
    """Pair a transform seed with a generator, consuming one draw from a supplied RNG."""
    upper = np.iinfo(np.int32).max
    if isinstance(random_state, (int, np.integer)):
        return int(random_state), np.random.default_rng(random_state)
    if isinstance(random_state, np.random.RandomState):
        seed = int(random_state.randint(upper))
        return seed, np.random.default_rng(seed)
    if random_state is None or isinstance(random_state, np.random.Generator):
        rng = np.random.default_rng(random_state)
        return int(rng.integers(upper)), rng
    raise ValueError(f"Invalid random_state {random_state}")


class EnsembleMember(torch.nn.Module):
    """Original member index, fitted input view, and mapping of local class columns.

    The view identifies the shared input before member-specific transforms.
    Cyclic families store an offset. A general permutation or observed subset
    stores the global labels in local column order. Regression needs neither.
    """

    def __init__(self, index, view_id):
        super().__init__()
        self.index = index
        self.view_id = view_id

    def shift_targets(self, targets, nclasses):
        """Encode class labels for a member with a cyclic class offset."""
        return (targets - self.offset) % nclasses

    def set_class_order(self, labels):
        """Fit both column mappings once for recipes that supply observed labels."""
        canonical = labels.argsort()
        self.register_buffer("class_order", labels)
        self.register_buffer("class_indices", canonical)
        self.register_buffer("class_ranks", canonical.argsort())

    def _canonical_indices(self, nclasses, device):
        indices = getattr(self, "class_indices", None)
        if indices is not None:
            return indices.to(device)
        order = getattr(self, "class_order", None)
        if order is not None:
            return order.argsort().to(device)
        return (torch.arange(nclasses, device=device) - self.offset) % nclasses

    def align_scores(self, scores, nclasses, reference=None):
        """Gather columns in sorted label order or in a member's order on the same labels."""
        if reference is not None and hasattr(self, "offset") and hasattr(reference, "offset"):
            # Cyclic ensembles can compose offsets directly, including on GPU.
            delta = reference.offset - self.offset
            indices = (torch.arange(nclasses, device=scores.device) + delta) % nclasses
        else:
            indices = self._canonical_indices(nclasses, scores.device)
            if reference is not None:
                # Ranks also cover Seldon members sharing a sparse subset of labels.
                ranks = getattr(reference, "class_ranks", None)
                if ranks is None:
                    ranks = reference._canonical_indices(nclasses, scores.device).argsort()
                indices = indices.index_select(0, ranks.to(scores.device))
        return scores.index_select(-1, indices)

    def restore_scores(self, scores, nclasses):
        """Restore global class columns, filling labels missing from support with zero."""
        order = getattr(self, "class_order", None)
        if order is None:
            return self.align_scores(scores, nclasses)
        result = scores.new_zeros(*scores.shape[:-1], nclasses)
        return result.index_copy_(-1, order.to(scores.device), scores)


class EncodedMember(EnsembleMember):
    """An ensemble member with numerical and encoded categorical feature blocks."""

    def features(self, numeric, categorical):
        """Transform encoded blocks, flip numeric features and apply the fitted order."""
        values = torch.cat(
            (self.numeric(numeric) * self.sign, self.categorical(categorical)), -1
        )
        return gather_columns(values, self.order, torch.float32)


def ordered_member_outputs(members, predictions, transform=None):
    """Restore the recipe order after group execution, before ensemble reduction."""
    outputs = [None] * len(members)
    for position, value in predictions:
        member = members[position]
        index = getattr(member, "index", position) if isinstance(member, EnsembleMember) else position
        if not 0 <= index < len(outputs):
            raise ValueError(f"Invalid ensemble member index {index}")
        if outputs[index] is not None:
            raise ValueError(f"Duplicate ensemble member {index}")
        outputs[index] = value if transform is None else transform(member, value)
    if any(value is None for value in outputs):
        raise ValueError("Missing ensemble member prediction")
    return outputs


def draw_signs(shape, *, like, generator, probability=0.5):
    return (
        like.new_empty(shape)
        .bernoulli_(probability, generator=generator)
        .mul_(-2)
        .add_(1)
    )


def class_shift_offsets(n_classes, count, *, device, generator):
    """Draw complete permutations of the class offsets until all members are assigned."""
    draws = (count + n_classes - 1) // n_classes
    return torch.cat(
        [
            torch.randperm(n_classes, device=device, generator=generator)
            for _ in range(draws)
        ]
    )[:count]


def column_permutations(widths, *, method, device, generator):
    """Draw one column order per member, allowing different fitted feature counts."""
    if method == "none":
        return [torch.arange(n, device=device) for n in widths]
    if method == "random":
        return [
            torch.randperm(n, device=device, generator=generator)
            if n > 1
            else torch.arange(n, device=device)
            for n in widths
        ]
    if method != "latin":
        raise ValueError(f"Unknown column shuffle method: {method!r}")
    width = max(widths, default=0)
    base = torch.randperm(width, device=device, generator=generator)
    rows = torch.randperm(width, device=device, generator=generator)
    orders = []
    for i, n in enumerate(widths):
        if n <= 1:
            orders.append(torch.arange(n, device=device))
        else:
            ranks = base if n == width else base[base < n]
            offsets = rows if n == width else rows[rows < n]
            orders.append(ranks[(i - offsets) % n])
    return orders


def fit_feature_orders(members, masks, *, method, max_features, generator):
    """Fit matching column orders and categorical masks after member-specific encoding."""
    orders = column_permutations(
        [len(mask) for mask in masks], method=method, device=generator.device, generator=generator
    )
    for member, mask, order in zip(members, masks, orders, strict=True):
        order = order[:max_features]
        member.register_buffer("order", order)
        member.register_buffer("categorical_mask", mask[order])


def member_ranges(members, limit, *, group_key=None, balanced=False):
    """Batch consecutive, compatible ensemble members without changing recipe order.

    A balanced run distributes the remainder across its first groups (TabICL).
    Otherwise each group fills to the limit before the next one starts.
    """
    if limit is not None and limit < 1:
        raise ValueError("member batch size must be positive")
    runs = (
        (len(members),)
        if group_key is None
        else (sum(1 for _ in run) for _, run in groupby(members, group_key))
    )
    start = 0
    for count in runs:
        if not count:
            continue
        width = limit or count
        groups = (count + width - 1) // width
        small, extra = divmod(count, groups)
        for i in range(groups):
            size = small + (i < extra) if balanced else min(width, count - i * width)
            yield range(start, start + size)
            start += size


def member_views(patterns, transforms, count, preprocessing):
    """Select a bounded sequence; the common benchmark can repeat views on narrow tables."""
    candidates = product(patterns, transforms)
    if preprocessing is not None and preprocessing.repeat_short_ensemble:
        candidates = cycle(candidates)
    return list(islice(candidates, count))


class IndexShuffler:
    """Index patterns for recipes that draw from a Python random generator."""

    def __init__(
        self, n_elements, method="latin", max_elements_for_latin=4000, random_state=None
    ):
        self.n_elements = n_elements
        self.method = method
        self.max_elements_for_latin = max_elements_for_latin
        self.random_state = random_state
        self.rng_ = random.Random(random_state)

    def shuffle(self, n_estimators):
        n = self.n_elements
        indices = list(range(n))
        method = self.method
        if method == "latin" and n > self.max_elements_for_latin:
            method = "random"
        if n_estimators == 1 or method == "none":
            return [indices]
        if method == "shift":
            return [indices[-i:] + indices[:-i] for i in range(n)]
        if method == "random":
            if n <= 5:
                choices = list(permutations(indices))
                return [
                    list(p)
                    for p in self.rng_.sample(choices, min(n_estimators, len(choices)))
                ]
            return [self.rng_.sample(indices, n) for _ in range(n_estimators)]
        if method != "latin":
            raise ValueError(f"Unknown shuffle method: {method!r}")
        return self._latin_squares()

    def _latin_squares(self):
        # Match the original draws: choose each symbol except the last, then
        # shuffle rows and columns separately. Emit the transposed square.
        remaining = list(range(self.n_elements))
        symbols = []
        while len(remaining) > 1:
            symbols.append(remaining.pop(self.rng_.randrange(len(remaining))))
        base = np.asarray(symbols + remaining, dtype=np.intp)
        rows = list(range(len(base)))
        columns = rows.copy()
        self.rng_.shuffle(rows)
        self.rng_.shuffle(columns)
        rows = np.asarray(rows, dtype=np.intp)
        return [base[(column - rows) % len(base)].tolist() for column in columns]


def _group_patterns(
    features, classes, transforms, count, *, rng, method_order, preprocessing=None
):
    patterns = list(product(features, classes))
    rng.shuffle(patterns)
    views = member_views(patterns, transforms, count, preprocessing)
    groups = OrderedDict((name, []) for name in method_order(name for _, name in views))
    for pattern, name in views:
        groups[name].append(pattern)
    return groups


def shifted_member_groups(
    feature_orders, n_targets, transforms, count, *, class_shift, seed
):
    """Group feature permutations and cyclic label offsets in release reduction order."""
    rng = random.Random(seed)
    offsets = (
        rng.sample(range(n_targets), n_targets) if class_shift and count > 1 else [0]
    )
    # The published recipes visit transforms in Python set iteration order.
    return _group_patterns(
        feature_orders, offsets, transforms, count, rng=rng, method_order=set
    )


def grouped_member_views(
    *,
    n_features,
    n_classes,
    feature_shuffle,
    class_shuffle,
    seed,
    rng,
    transforms,
    count,
    preprocessing,
    method_order=dict.fromkeys,
):
    """Draw feature/label pairs and group views in the recipe's reduction order."""
    features = IndexShuffler(n_features, feature_shuffle, random_state=seed).shuffle(
        count
    )
    classes = [None]
    if n_classes is not None:
        classes = IndexShuffler(n_classes, class_shuffle, random_state=seed).shuffle(
            count
        )
    groups = _group_patterns(
        features,
        classes,
        transforms,
        count,
        rng=rng,
        method_order=method_order,
        preprocessing=preprocessing,
    )
    feature_orders = OrderedDict(
        (name, [x for x, _ in group]) for name, group in groups.items()
    )
    class_orders = OrderedDict(
        (name, [y for _, y in group]) for name, group in groups.items()
    )
    return groups, feature_orders, class_orders


def member_feature_counts(recipe):
    """Widths after filtering, expansion and any per-view column selection."""
    plans = getattr(recipe, "ensemble_configs_", None)
    if plans is None:
        return None
    return tuple(len(order) for group in plans.values() for order, _ in group)


_PERMUTATION_BLOCK_BYTES = 8 << 20


def _permuted_tables(tables, orders):
    if isinstance(tables[0], torch.Tensor):
        return torch.stack([
            gather_columns(table, order) for table, order in zip(tables, orders, strict=True)
        ])
    # Advanced indexing previously produced column-major member views. Preserve
    # those strides for downstream torch kernels, with one bounded gather temporary.
    width = len(orders[0])
    shape = tables[0].shape
    out = np.empty((len(orders), width, shape[0]), dtype=np.result_type(*tables)).swapaxes(1, 2)
    for member, (values, order) in enumerate(zip(tables, orders, strict=True)):
        if values.shape != shape:
            raise ValueError("Member views must have equal shapes")
        if len(order) != width:
            raise ValueError("Member feature orders must have equal lengths")
        gather_columns(values, order, out=out[member])
    return out


def member_arrays(
    features, feature_orders, *, targets=None, class_orders=None, ranks=None
):
    """Gather from one shared table or a tuple of per-member views, in recipe order."""
    feature_orders = tuple(feature_orders)
    if not feature_orders:
        raise ValueError("Expected at least one member")
    tables = features if isinstance(features, tuple) else (features,) * len(feature_orders)
    columns = np.arange(tables[0].shape[1])
    feature_orders = tuple(columns[..., order] for order in feature_orders)
    xs = _permuted_tables(tables, feature_orders)
    ys = None
    if targets is not None:
        if class_orders is None:
            ys = np.broadcast_to(
                targets, (len(feature_orders), *np.shape(targets))
            ).copy()
        else:
            indices = np.asarray(targets, dtype=np.intp)
            orders = [np.asarray(order) for order in class_orders]
            ys = np.empty((len(orders), *indices.shape), dtype=np.result_type(*orders))
            block_rows = max(1, _PERMUTATION_BLOCK_BYTES // ys.dtype.itemsize)
            for out, order in zip(ys, orders, strict=True):
                for start in range(0, len(indices), block_rows):
                    block = slice(start, start + block_rows)
                    out[block] = order[indices[block]]
    rs = None if ranks is None else _permuted_tables((ranks,) * len(feature_orders), feature_orders)
    return xs, ys, rs


def support_query_rows(support, query):
    """Join a fitted view and its query, reusing the sole input for prefill or replay."""
    if support is None:
        return query
    if query is None:
        return support
    if isinstance(query, torch.Tensor):
        return torch.cat((torch.as_tensor(support).to(query), query))
    return np.concatenate((support, query))


def fitted_rows(processor, query, *, query_only):
    """Apply a fitted view for prefill, joint forward or differentiable replay."""
    support = None if query_only else processor.X_transformed_
    if query is None:
        return support
    transform = processor.transform_tensor if isinstance(query, torch.Tensor) else processor.transform
    return support_query_rows(support, transform(query))


def grouped_batches(
    groups, processors, query, targets, batch_size, *, query_only=False,
    merge_views=False, keep=None, shift_classes=None,
):
    """Build the same bounded groups for prefill, joint forward and cached replay.

    Each fitted transform is evaluated once per request. Only consecutive views
    share a batch, and only when the family allows it. A group carries either
    explicit class permutations or cyclic offsets.
    """
    @lru_cache(maxsize=1)
    def view(method):
        rows = fitted_rows(processors[method], query, query_only=query_only)
        return rows if keep is None else rows[:, keep]

    configs = [
        (method, order, pattern)
        for method, group in groups.items()
        for order, pattern in group
    ]
    key = None if merge_views else itemgetter(0)
    new_index = None if keep is None else np.cumsum(keep) - 1
    for indices in member_ranges(configs, batch_size, group_key=key, balanced=True):
        methods, orders, patterns = zip(*(configs[i] for i in indices), strict=True)
        if keep is not None:
            orders = tuple([new_index[i] for i in order if keep[i]] for order in orders)
        class_orders = patterns if patterns[0] is not None else None
        if shift_classes is not None:
            class_orders = None
            if shift_classes:
                labels = np.arange(shift_classes)
                class_orders = [(labels + shift) % shift_classes for shift in patterns]
        xs, ys, _ = member_arrays(
            tuple(view(method) for method in methods), orders,
            targets=targets, class_orders=class_orders,
        )
        yield tuple(indices), xs, ys, orders, patterns


def shifted_member_batches(
    groups, processors, query, targets, batch_size, *, n_classes, query_only=False
):
    """Cyclic models also need support targets when querying their cached rows."""
    batches = grouped_batches(
        groups, processors, query, targets, batch_size,
        query_only=query_only, shift_classes=n_classes or 0,
    )
    for _, xs, ys, orders, shifts in batches:
        yield xs, ys, orders, shifts

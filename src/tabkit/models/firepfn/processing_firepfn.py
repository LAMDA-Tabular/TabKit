"""FirePFN's fitted column selection, cyclic ensembles and target transforms."""

import itertools
import random
import warnings
from dataclasses import replace

import numpy as np
import pandas as pd
import torch
from torch import nn

from ...context import ManagedCache
from ...modeling_outputs import collecting_readout
from ...preprocessing.ensemble import EnsembleMember
from ...task import ClassificationPrediction, TabSchema, context_labels, regression_targets
from .._member_icl import MemberwiseKVContext


def _target_encode(column, labels):
    """Exclude dates and repeated identifiers from high-cardinality target encoding."""
    if column.nunique() <= 500:
        return False
    sample = column.dropna().astype(str)
    sample = sample.sample(min(len(sample), 200), random_state=0)
    sample = sample[~sample.str.fullmatch(r"[+-]?\d+(\.\d+)?")]
    if len(sample) >= 10 and pd.to_datetime(sample, format="mixed", errors="coerce").notna().mean() >= 0.95:
        return False
    codes, levels = pd.factorize(column, use_na_sentinel=False)
    if len(column) < 2 * len(levels):
        return True
    counts = np.bincount(codes * 2 + labels, minlength=2 * len(levels)).reshape(-1, 2)
    repeated = counts[counts.sum(1) >= 2]
    purity = repeated.max(1).sum() / repeated.sum()
    majority = np.bincount(labels).max() / len(labels)
    return purity < majority + 0.8 * (1 - majority)


def _select(values, labels, limit, seed):
    if values.shape[1] <= limit:
        return np.arange(values.shape[1])
    if labels is None:
        return np.sort(np.random.RandomState(seed).choice(values.shape[1], limit, replace=False))
    from sklearn.feature_selection import f_classif
    from sklearn.model_selection import train_test_split

    if len(values) > 20_000:
        indices = np.arange(len(values))
        try:
            indices, _ = train_test_split(indices, train_size=20_000, stratify=labels, random_state=seed)
        except ValueError:
            indices = np.random.RandomState(seed).choice(indices, 20_000, replace=False)
        indices.sort()
        values, labels = values[indices], labels[indices]
    x = values.astype(np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        x = np.where(np.isnan(x), np.nan_to_num(np.nanmean(x, axis=0)), x)
        scores, _ = f_classif(x, labels)
    return np.sort(np.argsort(-np.nan_to_num(scores, nan=-np.inf), kind="stable")[:limit])


class FireFeatures:
    """All statistics are fitted on support rows, before member-specific rotations."""

    def _encode(self, frame, *, fit=False, labels=None):
        def categories(columns):
            data = frame[columns].astype(object)
            return data.where(data.notna(), np.nan).to_numpy()

        columns = frame.drop(columns=self.target_columns)
        if self.ordinal_columns:
            data = categories(self.ordinal_columns)
            codes = self.ordinal.fit_transform(data) if fit else self.ordinal.transform(data)
            for name, values in zip(self.ordinal_columns, codes.T, strict=True):
                columns[name] = values
        x = columns.to_numpy(dtype=np.float32, na_value=np.nan)
        if self.target_columns:
            data = categories(self.target_columns)
            values = self.target.fit_transform(data, labels) if fit else self.target.transform(data)
            x = np.column_stack((x, values.astype(np.float32)))
        return np.where(np.isfinite(x), x, np.nan)

    def fit(self, x, categorical, labels, config):
        from sklearn.preprocessing import OrdinalEncoder, TargetEncoder

        self.schema, frame = TabSchema.fit(x, categorical)
        self.target_columns = []
        if labels is not None and labels.max() == 1:
            self.target_columns = [c for c in self.schema.categorical if _target_encode(frame[c], labels)]
        self.ordinal_columns = [c for c in self.schema.categorical if c not in self.target_columns]
        self.ordinal = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        self.target = TargetEncoder(target_type="binary", random_state=config.seed)
        values = self._encode(frame, fit=True, labels=labels)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            self.indices = _select(values, labels, config.max_features, config.seed)
            values = values[:, self.indices]
            self.mean, self.scale = np.nanmean(values, 0), np.nanstd(values, 0) + 1e-6
            z = np.clip((values - self.mean) / self.scale, -100, 100)
            keep = ~np.isnan(z).all(0) & ((np.nanstd(z, 0) > 0) | np.isnan(z).any(0))
            if not keep.any():
                keep[0] = True
            self.indices, self.mean, self.scale = self.indices[keep], self.mean[keep], self.scale[keep]
            z = z[:, keep]
            valid = np.abs(z - np.nanmean(z, 0)) <= 4 * np.nanstd(z, 0)
        count = valid.sum(0).clip(min=1)
        center = np.where(valid, z, 0).sum(0) / count
        spread = np.sqrt(np.where(valid, (z - center) ** 2, 0).sum(0) / count)
        self.lower, self.upper = center - 4 * spread, center + 4 * spread
        self.factor = z.shape[1] / config.max_features
        return self._clip(z)

    def _clip(self, z):
        z = np.maximum(self.lower - np.log1p(np.abs(z)), z)
        z = np.minimum(self.upper + np.log1p(np.abs(z)), z)
        return z.astype(np.float32) / self.factor

    def transform(self, x):
        values = self._encode(self.schema.align(x))[:, self.indices]
        return self._clip(np.clip((values - self.mean) / self.scale, -100, 100))


def _rotations(width, classes, rows, count, seed):
    generator = torch.Generator().manual_seed(seed)
    f, c, r = [torch.randperm(n, generator=generator)[:count].tolist() for n in (width, classes, rows)]
    # Preserve the release's feature, class and row RNG order before shuffling the product.
    choices = list(itertools.product(c, f, r))
    random.Random(seed).shuffle(choices)
    return itertools.islice(itertools.cycle(choices), count)


class FireRecipe(nn.Module):
    def __init__(self, encoder, x, y, classes, config, device):
        super().__init__()
        self.encoder, self.classes, self.post = encoder, classes, config.output_policy
        self.members = nn.ModuleList()
        count, seed = config.num_estimators, config.seed
        rows, width = x.shape
        if classes is None:
            lo, hi = y.min(), y.max()
            self.bounds = max(0, 2 * lo - hi), 2 * hi - lo
            second = "log" if lo > 0 and pd.Series(y).skew() >= 2 else "flip"
            shifts = [0, *np.random.default_rng(seed).permutation(np.arange(1, width))]
            transforms = ((0, shifts[(i // 2) % width], 0) for i in range(count))
            targets = []
        else:
            transforms = _rotations(width, len(classes), rows, count, seed)
        for i, (cs, fs, rs) in enumerate(transforms):
            member = EnsembleMember(i, 0)
            member.register_buffer("order", torch.arange(width, device=device).roll(-int(fs)))
            member.register_buffer("categorical_mask", torch.zeros(width, dtype=torch.bool, device=device))
            member.row_shift, member.offset = rs, -cs
            if classes is None:
                member.transform = second if i % 2 else "identity"
                t = np.log(y) if member.transform == "log" else -y if member.transform == "flip" else y
                member.center, member.scale = t.mean(), max(t.std(), 1e-6)
                targets.append((t - member.center) / member.scale)
            self.members.append(member)
        if classes is None:
            y = np.asarray(targets, dtype=np.float32)
        self.inputs = torch.as_tensor(x, device=device), torch.as_tensor(y, device=device)

    def take_context(self):
        inputs = self.inputs
        del self.inputs
        return inputs

    def query(self, x, *, tensor=False):
        return (torch.as_tensor(self.encoder.transform(x), device=self.members[0].order.device),)

    def scores(self, member, output):
        if self.classes is not None:
            return member.align_scores(output.float(), len(self.classes))
        q = output.double() * member.scale + member.center
        if member.transform == "flip":
            return -q.flip(-1)
        if member.transform == "log":
            return q.clamp(-700, 700).exp().clamp(*self.bounds)
        return q


class FireContext(MemberwiseKVContext):
    regression_score_width = 999

    def _score_group(self, group, inputs, target, state):
        if state is not None and collecting_readout() and self.recipe.classes is not None:
            state = dict(state, readout_shifts=[self.recipe.members[i].row_shift for i in group])
        return super()._score_group(group, inputs, target, state)

    def _transform_members(self, members, inputs):
        return [inputs[0].index_select(-1, member.order) for member in members]

    def _member_inputs(self, group, inputs, target):
        features = self._features(group, inputs)
        if target is None:
            return torch.stack(features), None, None
        if self.recipe.classes is None:
            return torch.stack(features), target[group.start:group.stop], None
        labels = []
        for i, index in enumerate(group):
            member = self.recipe.members[index]
            y = member.shift_targets(target, len(self.recipe.classes))
            labels.append(y.roll(-member.row_shift))
            if member.row_shift:
                support, query = features[i][:len(y)], features[i][len(y):]
                features[i] = torch.cat((support.roll(-member.row_shift, 0), query))
        return torch.stack(features), torch.stack(labels), None

    def _decode(self, scores, levels):
        prediction = super()._decode(scores, levels)
        if self.recipe.classes is not None:
            return prediction
        # Trapezoidal integration at ranks .001 ... .999, with constant tails.
        mean = (scores.sum(-1) + 0.5 * (scores[:, 0] + scores[:, -1])) / 1000
        return replace(prediction, mean=mean.cpu().numpy())


class ClassTree(ManagedCache):
    """Split large class vocabularies into contiguous groups of at most ten children."""

    def __init__(self, root, children, classes):
        self.root, self.children, self.classes = root, children, classes
        self.cache_content = root.cache_content
        self.max_query_group_size = root.max_query_group_size

    @classmethod
    def build(cls, x, y, classes, capacity, make_node):
        # Keep recursion out of make_node. A self-referencing closure would
        # retain its fold's head and block reuse of the validation network.
        if len(classes) <= capacity:
            return make_node(x, y, classes)
        k = min(capacity, (len(classes) + capacity - 1) // capacity)
        groups = np.array_split(np.arange(len(classes)), k)
        parent_labels = np.searchsorted([g[-1] for g in groups], y)
        parent = make_node(x, parent_labels, np.arange(k))
        children = []
        for i, group in enumerate(groups):
            rows = parent_labels == i
            children.append(cls.build(x[rows], y[rows] - group[0], classes[group], capacity, make_node))
        return cls(parent, children, classes)

    def staging_caches(self):
        return tuple(c for node in (self.root, *self.children) for c in node.staging_caches())

    def cache_blocks(self):
        for node in (self.root, *self.children):
            yield from node.cache_blocks()

    def move_cache(self, device):
        for node in (self.root, *self.children):
            node.move_cache(device)

    def _predict(self, method, x, options):
        p = getattr(self.root, method)(x, **options).probabilities
        parts = [
            p[:, i : i + 1] * getattr(child, method)(x, **options).probabilities
            for i, child in enumerate(self.children)
        ]
        return ClassificationPrediction(np.column_stack(parts), self.classes.copy())

    def predict(self, x, **options):
        return self._predict("predict", x, options)

    def predict_once(self, x, **options):
        return self._predict("predict_once", x, options)


def prepare(head, x, y, categorical, stream_from_cpu, cache_content):
    config = head.config
    encoder = FireFeatures()
    if head.task == "classification":
        classes, labels = np.unique(context_labels(y, len(x)), return_inverse=True)
        features = encoder.fit(x, categorical, labels, config)
    else:
        classes, labels = None, regression_targets(y, len(x))
        features = encoder.fit(x, categorical, None, config)

    def make_node(x, y, classes):
        recipe = FireRecipe(encoder, x, y, classes, config, next(head.parameters()).device)
        ctx = FireContext(
            head.network, recipe, config.member_batch_size, stream_from_cpu=stream_from_cpu,
            cache_traversal=config.cache_traversal, query_batch_size=config.query_batch_size,
        )
        ctx.cache_content = cache_content
        if cache_content:
            ctx.fit()
        return ctx

    if classes is None:
        return make_node(features, labels, None)
    return ClassTree.build(features, labels, classes, head.class_capacity, make_node)

"""TabSil member recipes, support preparation, staged replay and pooling."""

import numpy as np
import torch

from ...context import CacheBlock, MemberBatchContext
from ...modeling_outputs import fitted_tensor_output
from ...tab_tensor import TabTensor
from ...postprocessing import (
    align_class_logits,
    bar_statistics,
    classification_probabilities,
    mean_members,
)
from ...preprocessing.context import member_context_indices
from ...preprocessing.ensemble import member_ranges
from ...processing_config import PostprocessingConfig
from ...task import (
    DEFAULT_QUANTILES,
    ClassificationPrediction,
    RegressionPrediction,
    TabSchema,
    quantile_levels,
)
from .configuration_tabsil_1_5 import MAX_CLASSES
from .features import (
    Member,
    MemberPreprocessor,
    apply_encoder,
    balanced_feature_subsets,
    row_hashes,
    row_identifier,
    select_features,
    to_numeric,
)
from .regression import RegressionTargets
from .tensor_query import encode_query, identifiers, transform_query


def _members(cfg, classes):
    rng = np.random.default_rng(cfg.seed)
    for i in range(cfg.num_estimators):
        permutation = None if classes is None else rng.permutation(len(classes))
        # Pair adjacent input transforms with and without a target transform.
        kind = i % 2 + 2 * (i // 4) if classes is None else i
        yield Member(
            class_permutation=permutation,
            target_power=classes is None and i // 2 % 2 == 1,
            seed=int(rng.integers(0, 2**31 - 1)),
            kind=cfg.member_kinds[kind % len(cfg.member_kinds)],
        )


class TabSilTable(MemberBatchContext):
    def __init__(self, head, x, y, categorical_columns, cache, stream_from_cpu):
        cfg = head.config
        self.head = head
        self.policy = cfg.postprocessing or PostprocessingConfig(
            **cfg.output_defaults()
        )
        self.schema, frame = TabSchema.fit_array(x, categorical_columns, preserve_mixed=True)
        values, self.categorical, self.encoder = to_numeric(
            frame, [self.schema.columns.index(name) for name in self.schema.categorical]
        )
        self.classes = None
        if cfg.task == "classification":
            self.classes, y = np.unique(np.asarray(y), return_inverse=True)
            if len(self.classes) > MAX_CLASSES:
                raise ValueError(f"TabSil supports at most {MAX_CLASSES} classes")
        self.members = list(_members(cfg, self.classes))
        if self.classes is None:
            self.regression = RegressionTargets(
                y,
                head.borders.detach().cpu(),
                any(m.target_power for m in self.members),
            )
        self.columns = balanced_feature_subsets(
            values.shape[1],
            cfg.max_features_per_member,
            len(self.members),
            np.random.default_rng([m.seed for m in self.members]),
        )
        features, targets = [], []
        self.transforms = []
        samples = member_context_indices(
            len(values), len(self.members), max_context=cfg.max_context, seed=cfg.seed,
            labels=y if self.classes is not None else None,
        )
        for i, (member, cols) in enumerate(zip(self.members, self.columns, strict=True)):
            rows = slice(None) if samples is None else samples[i]
            x_train, cat = select_features(values[rows], self.categorical, cols)
            processor = MemberPreprocessor(
                member, cat, head.network.config.max_features
            ).fit(x_train)
            self.transforms.append(processor)
            ids = np.random.default_rng(member.seed + 2).standard_normal(
                (len(x_train), 1)
            )
            features.append(processor.transform(x_train, ids).astype(np.float32))
            targets.append(
                self.regression.targets[member.target_power][rows]
                if self.classes is None
                else member.class_permutation[y[rows]]
            )
        self.n_classes = None if self.classes is None else len(self.classes)
        self.member_features = tuple(x.shape[1] for x in features)
        self.groups = [
            tuple(group)
            for group in member_ranges(
                features, cfg.estimator_batch_size, group_key=lambda x: x.shape[1]
            )
        ]
        self.max_query_group_size = max(map(len, self.groups))

        def support(group):
            return (
                np.stack([features[i] for i in group]),
                np.stack([targets[i] for i in group]).astype(np.float32),
            )

        def encode(group):
            xg, yg = support(group)
            return head(
                self._tensor(xg), self._tensor(yg), n_classes=self.n_classes, store=True
            )

        self.support = []
        if cache:
            self.fit_groups(self.groups, encode, stream_from_cpu=stream_from_cpu)
        else:
            self.support = [support(group) for group in self.groups]
        if stream_from_cpu:
            self.move_cache(head.device)
        if self.classes is None:
            self.regression.targets.clear()

    def _tensor(self, array):
        return torch.as_tensor(array, dtype=torch.float32, device=self.head.device)

    def cache_blocks(self):
        for members, tree in self.resident_groups(self.groups):
            yield CacheBlock("kv", tree, members)

    def _query(self, values, hashes, i):
        subset, _ = select_features(values, self.categorical, self.columns[i])
        if isinstance(values, torch.Tensor):
            return transform_query(subset, hashes[i], self.transforms[i])
        return self.transforms[i].transform(
            subset, row_identifier(hashes, self.members[i].seed + 3)
        )

    def _window(self, values, batch_size, levels):
        tensor = isinstance(values, torch.Tensor)
        hashes = identifiers(values, self.members) if tensor else row_hashes(values)
        stack = torch.stack if tensor else np.stack

        def prepare(indexed_group, cache):
            group_index, group = indexed_group
            x = self._tensor(stack([self._query(values, hashes, i) for i in group]))
            if cache is None:
                sx, sy = map(self._tensor, self.support[group_index])

            def decode(rows):
                query = x[:, rows]
                if cache is None:
                    # The release concatenates the permuted NumPy features in
                    # column-major order. Preserve its reduction order over rows.
                    joint = torch.cat([sx.mT, query.mT], dim=-1).mT
                    logits = self.head(joint, sy, n_classes=self.n_classes)
                else:
                    logits = self.head(query, cache=cache)
                # Regression projection uses FP32 even with an autocast network.
                if self.classes is None:
                    with torch.autocast(self.head.device.type, enabled=False):
                        logits = torch.stack(
                            [
                                self.regression.decode(
                                    raw,
                                    self.head.borders,
                                    self.members[i].target_power,
                                    bool(levels),
                                )
                                for i, raw in zip(group, logits, strict=True)
                            ]
                        )
                return logits.float()

            return decode

        outputs = list(self.predict_groups(
            enumerate(self.groups), prepare, rows=len(values), batch_rows=batch_size,
            device=self.head.device, cpu_dtype=torch.float32, row_axis=1,
        ))
        scores = outputs[0] if len(outputs) == 1 else torch.cat(outputs)
        if self.classes is not None:
            aligned = align_class_logits(
                scores, [m.class_permutation for m in self.members]
            )
            return classification_probabilities(aligned, self.policy)
        means = mean_members(
            scores[:, :, 0],
            self.policy.trim_fraction,
            reducer=self.policy.member_reducer,
            kind="standardized_mean",
        )
        if not levels:
            return means[:, None]
        probs = scores[:, :, 1:].mean(0)
        quantiles = bar_statistics(
            probs.clamp_min(1e-12).log(), self.head.borders, levels
        )[:, 1:]
        return torch.cat([means[:, None], quantiles], dim=1)

    def predict_tensor(self, x):
        values = encode_query(self.schema.tensor_query(x), self.categorical, self.encoder)
        scores = self._window(values, len(values), ())
        if self.classes is None:
            scores = scores[:, 0] * self.regression.std + self.regression.mean
        return fitted_tensor_output(scores, self.classes)

    @torch.inference_mode()
    def predict(self, x, *, levels=DEFAULT_QUANTILES, query_batch_size=None):
        frame = self.schema.align(x, preserve_tensor=True)
        classification = self.classes is not None
        levels = () if classification or levels is None else quantile_levels(levels)
        if not len(frame):
            if classification:
                return ClassificationPrediction(
                    np.empty((0, self.n_classes)), self.classes.copy()
                )
            return RegressionPrediction(np.empty(0), np.empty((0, len(levels))), levels)
        if isinstance(frame, TabTensor) and frame.supports_numeric_encoding:
            values = encode_query(frame, self.categorical, self.encoder)
        else:
            values = apply_encoder(frame, self.categorical, self.encoder)
        cfg = self.head.config
        size = cfg.query_batch_size if query_batch_size is None else query_batch_size
        if size is None:
            size = len(values)
        width = self.n_classes or (len(self.head.borders) if levels else 1)
        row_bytes = 4 * len(self.members) * width + 8 * values.shape[1]
        with self.replay_windows(
            len(values),
            size,
            bytes_per_row=row_bytes,
            device=self.head.device,
            member_first=cfg.cache_traversal == "member_first",
        ) as windows:
            parts = [
                self._window(values[w.span], w.batch_rows, levels) for w in windows
            ]
        output = parts[0] if len(parts) == 1 else torch.cat(parts)
        array = output.cpu().numpy()
        if classification:
            return ClassificationPrediction(array, self.classes.copy())
        array = array * self.regression.std + self.regression.mean
        return RegressionPrediction(array[:, 0], array[:, 1:], levels)

    def predict_point(self, x):
        return self.predict_point_batched(x, query_batch_size=None)

    def predict_point_batched(self, x, *, query_batch_size):
        result = self.predict(x, levels=None, query_batch_size=query_batch_size)
        return result.labels if self.classes is not None else result.mean

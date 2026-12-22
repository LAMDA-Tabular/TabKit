# SPDX-FileCopyrightText: Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0
"""Google TabFM's default fitted table recipe, using the library's native task head."""

import random

import numpy as np
import pandas as pd
import torch
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from ...batching import forward_query_batches
from ...callbacks import observe_members
from ...context import CacheBlock, MemberBatchContext
from ...postprocessing import mean_array_members, numpy_classification_probabilities, numpy_softmax
from ...prepared_query import PreparedQuery
from ...preprocessing.column_ops import gather_columns
from ...preprocessing.columns import column_series
from ...preprocessing.ensemble import IndexShuffler
from ...preprocessing.sklearn import OrdinalFrameEncoder, PreprocessingPipeline
from ...preprocessing.transforms import fit_array_views
from ...tab_tensor import TabTensor
from ...task import (
    ClassificationPrediction,
    RegressionPrediction,
    TabSchema,
    context_labels,
)
from .official_forward import release_embeddings


def _is_date(series):
    if pd.api.types.is_datetime64_any_dtype(series):
        return True
    if not (
        pd.api.types.is_object_dtype(series) or isinstance(series.dtype, pd.StringDtype)
    ):
        return False
    try:
        pd.to_numeric(series)
    except (ValueError, TypeError):
        sample = series.sample(500, random_state=0) if len(series) > 500 else series
        return (
            pd.to_datetime(sample, errors="coerce", format="mixed").notna().mean()
            >= 0.2
        )
    return False


class GoogleTableEncoder:
    """Encounter-order categoricals, mean-imputed numbers and expanded dates."""

    def __init__(self, frame):
        self.schema, frame = TabSchema.fit_array(frame, preserve_mixed=True)
        self.numbers, self.vocabs, self.dates = [], {}, {}
        if isinstance(frame, np.ndarray):
            self.numbers = list(self.schema.columns)
            self.imputer = SimpleImputer().fit(frame)
            return
        for col in frame.columns:
            series = column_series(frame, col)
            if _is_date(series):
                self.dates[col] = pd.to_datetime(
                    series, utc=True, errors="coerce", format="mixed"
                ).mean()
            elif pd.api.types.is_numeric_dtype(series):
                self.numbers.append(col)
            else:
                freq = series.value_counts()
                self.vocabs[col] = pd.Index(
                    [
                        v
                        for v in series.dropna().unique()
                        if str(v) != "nan" and freq[v] >= 2
                    ]
                )
        if self.numbers:
            self.imputer = SimpleImputer().fit(self._numbers(frame))

    def _numbers(self, frame):
        # TabSchema has already aligned the names. The query may use a different container.
        if isinstance(frame, np.ndarray):
            return frame
        if isinstance(frame, TabTensor):
            return frame.host_array(self.numbers)
        return frame[self.numbers].set_axis(range(len(self.numbers)), axis=1)

    def transform(self, frame):
        frame = self.schema.align_array(frame, preserve_mixed=True)
        if isinstance(frame, np.ndarray):
            return self.imputer.transform(frame)
        parts = [
            vocab.get_indexer(column_series(frame, col))[:, None]
            for col, vocab in self.vocabs.items()
        ]
        if self.numbers:
            parts.append(self.imputer.transform(self._numbers(frame)))
        for col, fill in self.dates.items():
            series = pd.to_datetime(
                column_series(frame, col), utc=True, errors="coerce", format="mixed"
            ).fillna(fill)
            parts.append(
                np.column_stack(
                    (
                        pd.to_numeric(series),
                        series.dt.year,
                        series.dt.month,
                        series.dt.day,
                        series.dt.dayofweek,
                    )
                )
            )
        return np.column_stack(parts)


def _members(width, classes, count, seed, rows, limit, methods=("none", "power"), shuffle="random"):
    rng = random.Random(seed)
    if width <= 500 or shuffle != "random":
        orders = IndexShuffler(width, shuffle, random_state=seed).shuffle(count) if width else [[]]
        orders = [orders[i % len(orders)][:500] for i in range(count)]
    else:
        orders = [rng.sample(rng.sample(range(width), 500), 500) for _ in range(count)]
    shifts = rng.sample(range(classes), classes) if classes > 1 and count > 1 else [0]
    members = [
        (
            cols,
            shifts[i % len(shifts)],
            rng.sample(range(rows), limit) if limit < rows else slice(None),
        )
        for i, cols in enumerate(orders)
    ]
    rng.shuffle(members)
    # The release assigns methods after shuffling, then evaluates members in method order.
    return [
        (method, *member)
        for start, method in enumerate(methods)
        for member in members[start::len(methods)]
    ]


class GoogleTabFMSupport(MemberBatchContext):
    def __init__(self, head, x, y, categorical_columns):
        self.head = head
        self.cache = None
        cfg = head.config
        policy = cfg.preprocessing
        if policy is not None and policy.input_encoding == "ordinal":
            schema, frame = TabSchema.fit_array(x, categorical_columns, preserve_mixed=True)
            self.encoder, values = OrdinalFrameEncoder.fit_transform(frame, schema)
            categories = len(schema.categorical)
        else:
            self.encoder = GoogleTableEncoder(x)
            categories = len(self.encoder.vocabs)
            values = self._encode(x)
        self.keep = (
            (values != values[:1]).any(0)
            if len(x) > 1
            else np.ones(values.shape[1], bool)
        )
        self.mask = (np.arange(values.shape[1]) < categories)[self.keep]
        values = values[:, self.keep]
        self.classes = None
        if head.task == "classification":
            self.classes, self.target = np.unique(
                context_labels(y, len(x)), return_inverse=True
            )
        else:
            self.target_scaler = StandardScaler()
            self.target = self.target_scaler.fit_transform(
                np.asarray(y).reshape(-1, 1)
            ).ravel()
        device = next(head.parameters()).device
        limit = len(x)
        if device.type == "cuda":
            budget = int(
                0.7 * torch.cuda.get_device_properties(device).total_memory / 4700
            )
            limit = min(limit, max(5000, budget // max(1, x.shape[1])))
        self.members = _members(
            values.shape[1],
            0 if self.classes is None else len(self.classes),
            cfg.num_estimators,
            cfg.seed,
            len(x),
            limit,
            policy.transforms if policy else cfg.view_methods or ("none", "power"),
            cfg.feature_shuffle,
        )
        methods = [m[0] for m in self.members]
        self.member_features = tuple(len(m[1]) for m in self.members)
        self.views = fit_array_views(
            values, methods, policy, cfg.seed,
            release_pipeline=lambda method: PreprocessingPipeline(
                method, outlier_threshold=cfg.clip_sigma, random_state=cfg.seed
            ),
        ) if values.shape[1] else dict.fromkeys(methods)

    def _encode(self, x):
        if isinstance(self.encoder, OrdinalFrameEncoder):
            return self.encoder.transform_array(x)
        return self.encoder.transform(x)

    def _features(self, values):
        device = next(self.head.parameters()).device
        return torch.as_tensor(np.ascontiguousarray(values), device=device, dtype=torch.float32)[None]

    def _support_inputs(self, member):
        method, order, shift, rows = member
        view = self.views[method]
        train = view.X_transformed_ if view is not None else np.empty((len(self.target), 0))
        labels = self.target[rows]
        if self.classes is not None:
            labels = (labels + shift) % len(self.classes)
        device = next(self.head.parameters()).device
        return (gather_columns(train[rows], order), torch.as_tensor(labels, device=device)[None],
                torch.as_tensor(self.mask[order], device=device)[None])

    @torch.inference_mode()
    def build_cache(self, stream_from_cpu, mode):
        self.cache_mode = mode

        def encode(member):
            train, y, mask = self._support_inputs(member)
            state = {}
            with torch.autocast(y.device.type, enabled=False):
                release_embeddings(self.head.network, self._features(train), y, mask, store=state, cache_mode=mode)
            return state

        self.fit_groups(self.members, encode, stream_from_cpu=stream_from_cpu)
        for view in self.views.values():
            if view is not None:
                view.X_transformed_ = None

    def cache_blocks(self):
        if self.cache is not None:
            for i, tree in enumerate(self.cache.resident_batches()):
                yield CacheBlock("google_member", tree, (i,))

    def _query_views(self, x):
        query = self._encode(x)[:, self.keep]
        return {
            method: view.transform(query) if view is not None else query
            for method, view in self.views.items()
        }

    def prepare_members(self, query):
        if isinstance(query, TabTensor) and query.requires_grad:
            raise NotImplementedError("Google TabFM feature transforms require host arrays")
        views = self._query_views(query)
        for method, order, _, _ in self.members:
            values = self._features(gather_columns(views[method], order))[0]
            yield values, order, torch.as_tensor(self.mask[order], device=values.device)

    @property
    def uses_query_windows(self):
        return self.cache is not None and self.head.config.cache_traversal == "member_first"

    @torch.inference_mode()
    def predict(self, x):
        width = len(self.classes) if self.classes is not None else 1
        return self.map_query_windows(
            x, self._predict_window, device=next(self.head.parameters()).device,
            bytes_per_row=8 * (len(self.keep) * (1 + len(self.views)) + len(self.members) * width),
        )

    def _predict_window(self, x):
        if not len(x):
            if self.classes is not None:
                return ClassificationPrediction(
                    np.empty((0, len(self.classes))), self.classes.copy()
                )
            return RegressionPrediction(np.empty(0), np.empty((0, 0)), ())
        prepared = isinstance(x, PreparedQuery)
        query_views = None if prepared else self._query_views(x)
        outputs = []
        param = next(self.head.parameters())
        for i, (member, state) in enumerate(self.replay_groups(self.members, device=param.device)):
            method, order, shift, _ = member
            query = x.values[i] if prepared else gather_columns(query_views[method], order)
            with torch.autocast(param.device.type, enabled=False):
                if state is None:
                    train, y, mask = self._support_inputs(member)
                    result = self.head(self._features(np.concatenate((train, query))), y, mask)
                else:
                    mask = torch.as_tensor(self.mask[order], device=param.device)[None]
                    net = self.head.network
                    values = query[None] if prepared else self._features(query)

                    def decode(batch):
                        return net.icl_block.head(
                            release_embeddings(net, batch, None, mask, cache=state, cache_mode=self.cache_mode)
                        )

                    result = forward_query_batches(values, decode)
            result = result[0].float().cpu().numpy()
            if self.classes is not None:
                result = np.roll(result[:, : len(self.classes)], -shift, axis=-1)
            outputs.append(result)
        post = self.head.config.postprocessing
        if self.classes is not None:
            if post is None:
                observe_members(outputs, "logits")
            probs = (numpy_softmax(np.mean(outputs, axis=0), 0.9) if post is None
                     else numpy_classification_probabilities(outputs, post))
            return ClassificationPrediction(probs, self.classes.copy())
        if post is not None and (post.trim_fraction or post.member_reducer):
            mean = mean_array_members(
                outputs, post.trim_fraction, reducer=post.member_reducer, kind="standardized_mean"
            )
        else:
            observe_members(outputs, "standardized_mean")
            mean = np.mean(outputs, axis=0)
        points = self.target_scaler.inverse_transform(mean).ravel()
        return RegressionPrediction(points, np.empty((len(points), 0)), ())

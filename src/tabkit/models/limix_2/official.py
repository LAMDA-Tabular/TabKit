"""Published single-device no-retrieval recipe for LimiX-2. See NOTICE."""

import random

import numpy as np
import pandas as pd
import torch
from scipy.sparse.linalg import ArpackError
from sklearn.decomposition import TruncatedSVD

from ...batching import forward_in_chunks
from ...context import CacheBlock, PreparedContext
from ...inference.threads import bounded_jobs
from ...member_cache import MemberBatchCache, iter_member_batches
from ...postprocessing import bar_statistics, classification_probabilities, mean_members
from ...task import (
    ClassificationPrediction,
    TabSchema,
    context_labels,
    regression_targets,
)
from .._numerical_support import HostTabSupport, ManyClassSupport
from .official_recipe.inputs import NumericInputs
from .official_recipe.transforms import (
    CategoricalFeatureEncoder,
    FeatureShuffler,
    FilterValidFeatures,
    FingerprintFeatureEncoder,
    PolynomialInteractionGenerator,
    RebalanceFeatureDistribution,
)


class _SVDWithRetry(TruncatedSVD):
    """TabArena's randomized retry for almost singular support folds."""

    def fit_transform(self, X, y=None):
        try:
            return super().fit_transform(X, y)
        except ArpackError:
            self.algorithm = "randomized"
            return super().fit_transform(X, y)


class _DistributionWithSVDRetry(RebalanceFeatureDistribution):
    def _set(self, *args, **kwargs):
        worker, categorical = super()._set(*args, **kwargs)
        replacements = {
            key: _SVDWithRetry(**value.get_params())
            for key, value in worker.get_params(deep=True).items()
            if isinstance(value, TruncatedSVD) and value.algorithm == "arpack"
        }
        worker.set_params(**replacements)
        return worker, categorical


def _cuda_resource_error(error, device):
    return device.type == "cuda" and (
        isinstance(error, torch.OutOfMemoryError)
        or "invalid configuration argument" in str(error).lower()
        or "out of memory" in str(error).lower()
    )


class _Pipeline(NumericInputs):
    min_seq_len_for_category_infer = 100
    min_unique_num_for_numerical_infer = 4
    feature_encoder_mode = "train_unknown_nan"

    def __init__(self, head, *, preprocess_num_jobs=None, capped=False):
        self.head = head
        self.device = head.position.weight.device
        self.jobs = bounded_jobs(
            torch.get_num_threads()
            if preprocess_num_jobs is None
            else preprocess_num_jobs
        )
        self.max_query = 4096 if capped else None
        config = head.config
        self.members = config.member_recipe()["pipelines"]
        if len(self.members) != config.num_estimators:
            raise ValueError("LimiX-2 provides 32 released members per task")
        self.datetime_preprocessing_enabled = tuple(
            m["DatetimePreprocessing"]["enabled"] for m in self.members
        )
        rng = np.random.default_rng(config.seed)
        offset = rng.integers(0, 1000)
        count = len(self.members)
        self.shifts = rng.choice(
            np.arange(offset, offset + count), size=count, replace=False
        )
        rng = random.Random(config.seed)
        self.seeds = [rng.randint(0, 10000) for _ in range(count * 10)]

    def _steps(self, index):
        member = self.members[index]
        steps = []
        if "PolynomialInteractionGenerator" in member:
            steps.append(
                PolynomialInteractionGenerator(
                    **member["PolynomialInteractionGenerator"]
                )
            )
        steps.append(FilterValidFeatures())
        rebalance = dict(member["RebalanceFeatureDistribution"])
        steps.append(
            _DistributionWithSVDRetry(
                **rebalance, enable_parallel=self.jobs != 1, num_jobs=self.jobs
            )
        )
        steps.append(CategoricalFeatureEncoder(**member["CategoricalFeatureEncoder"]))
        if member.get("FingerprintFeatureEncoder"):
            steps.append(FingerprintFeatureEncoder())
        order = FeatureShuffler(**member["FeatureShuffler"])
        order.offset = self.shifts[index]
        steps.append(order)
        return steps

    def _class_permutations(self, count):
        rng = np.random.default_rng(self.head.config.seed)
        n = len(self.members)
        candidates = np.unique(rng.random((n * 3, count)).argsort(axis=1), axis=0)
        repeats, extra = divmod(n, len(candidates))
        return np.concatenate(
            (
                np.repeat(candidates, repeats, axis=0),
                candidates[rng.choice(len(candidates), size=extra)],
            )
        )

    @torch.inference_mode()
    def _forward(self, x, labels, *, kv=None):
        n = len(labels)
        query = len(x) - n
        batch = min(query, self.max_query or query)
        y = None if kv is not None else torch.as_tensor(labels, dtype=torch.float32, device=self.device)[None]

        def forward(part):
            rows = x[n + part.start : n + part.stop]
            if kv is None:
                rows = np.concatenate((x[:n], rows))
            with torch.autocast(self.device.type, enabled=self.device.type == "cuda"):
                features = torch.as_tensor(rows, dtype=torch.float32, device=self.device)[None]
                scores = self.head(features, y) if kv is None else self.head.decode_query(features, kv)
                return scores[0].cpu()

        return forward_in_chunks(
            forward, rows=query, batch_size=batch, device=self.device,
            retry_if=lambda error: _cuda_resource_error(error, self.device),
        )

    def predict(self, support, labels, query, *, build=None, cache=None):
        if build is not None:
            self.member_features = []
        cls = self.head.task == "classification"
        if cls:
            frame = pd.concat((support, query), ignore_index=True)
            permutations = self._class_permutations(len(np.unique(labels)))
        else:
            frame = self.convert_x_dtypes(np.concatenate((support, query)))
            labels = np.asarray(labels, dtype=np.float64)
            center = labels.mean()
            scale = (labels.std(ddof=1) if len(labels) > 1 else 0) or 1.0
            labels = (labels - center) / scale
        inputs = self._member_numeric_inputs(
            frame,
            train_size=len(labels),
            cast_float32=cls,
            task_type=self.head.task.capitalize(),
        )
        outputs = []
        groups = iter_member_batches(inputs, cache=cache, device=self.device)
        for index, ((values, categorical), kv) in enumerate(groups):
            target = permutations[index][labels] if cls else labels
            x, cats = values.copy(), categorical.copy()
            for pos, step in enumerate(self._steps(index)):
                x, cats = step.fit_transform(
                    x, cats, self.seeds[index * 10 + pos], y=target
                )
            if build is not None:
                # Only the release preprocessing needs a query placeholder.
                with torch.autocast(self.device.type, enabled=self.device.type == "cuda"):
                    features = torch.as_tensor(x[:len(target)], dtype=torch.float32, device=self.device)
                    y = torch.as_tensor(target, dtype=torch.float32, device=self.device)
                    build.append(self.head.encode_support(features[None], y[None]))
                self.member_features.append(x.shape[1])
                continue
            logits = self._forward(x, target, kv=kv)
            if cls:
                logits = logits[:, permutations[index]].float()
                outputs.append((logits / 0.9).softmax(-1) if self.head.config.postprocessing is None else logits)
            else:
                # The released decoder differences adjacent cumulative masses on the shared grid.
                probs = logits.softmax(-1)
                cdf = (probs.cumsum(-1) - probs).float() + probs.float()
                cdf[:, -1] = 1
                outputs.append(
                    torch.nn.functional.pad(cdf, (1, 0)).diff().clamp_min(0)
                )
        if build is not None:
            return
        policy = self.head.config.postprocessing
        if cls and policy is not None:
            probs = classification_probabilities(torch.stack(outputs), policy)
        else:
            trim = policy.trim_fraction if policy is not None else 0.0
            reducer = policy.member_reducer if policy else None
            probs = mean_members(torch.stack(outputs), trim, reducer=reducer,
                                 kind="probabilities" if cls else "bucket_probabilities")
            if trim or reducer:
                probs = probs / probs.sum(-1, keepdim=True).clamp_min(torch.finfo(probs.dtype).tiny)
        if cls:
            probs = probs.numpy()
            return probs / probs.sum(axis=1, keepdims=True)
        means = bar_statistics(probs.log(), self.head.borders.cpu(), ())[:, 0]
        return means.numpy().astype(np.float64) * scale + center


class _OfficialSupport(HostTabSupport):
    def __init__(self, head, x, y, categorical_columns, **options):
        self.cache = None
        self.schema, frame = TabSchema.fit(x, categorical_columns)
        self.frame = frame.copy()
        self.classes = None
        self.many_class = None
        self.task = head.task.capitalize()
        if head.task == "classification":
            self.classes, self.labels = np.unique(
                context_labels(y, len(frame)), return_inverse=True
            )
        else:
            self.labels = regression_targets(y, len(frame)).copy()
        capped = self.frame.size > 10_000_000
        if capped:
            # Use the same F-score, stratification and budget rules as the TabArena wrapper.
            from .official_recipe.inputs import (
                stratified_row_subsample,
                univariate_top_columns,
            )

            cls = self.classes is not None
            cols = univariate_top_columns(
                self.frame, self.labels, 500, classification=cls
            )
            self.frame = self.frame.loc[:, cols]
            count = min(30_000, len(frame), 10_000_000 // len(cols))
            keep = stratified_row_subsample(
                self.labels, count, classification=cls, seed=head.config.seed
            )
            self.frame, self.labels = self.frame.iloc[keep], self.labels[keep]
            options["capped"] = True
        self.columns = self.frame.columns
        if self.classes is not None and len(self.classes) > head.config.max_classes:
            cats = tuple(c for c in self.schema.categorical if c in self.columns)
            self.many_class = ManyClassSupport(
                head,
                self.frame,
                self.labels,
                self.classes,
                TabSchema.fit(self.frame, cats)[0],
                _OfficialSupport,
                options,
            )
            self.frame = self.labels = None
        else:
            self.pipeline = _Pipeline(head, **options)

    def build_cache(self, stream_from_cpu):
        if self.many_class is not None:
            return "support"
        cache = MemberBatchCache(stream_from_cpu=stream_from_cpu)
        try:
            with torch.autocast(self.pipeline.device.type, enabled=False):
                self.pipeline.predict(self.frame, self.labels, self.frame.iloc[:1], build=cache)
        except RuntimeError as error:
            if not _cuda_resource_error(error, self.pipeline.device):
                raise
            # Retry without persistent projections, keeping the same members and features.
            return "support"
        self.cache = cache
        self.member_features = tuple(self.pipeline.member_features)
        return "kv"

    def cache_blocks(self):
        if self.cache is not None:
            for i, tree in enumerate(self.cache.resident_batches()):
                yield CacheBlock("member_kv", tree, (i,))

    def move_cache(self, device):
        if self.many_class is None:
            self.pipeline.device = torch.device(device)
        if self.cache is not None:
            self.cache = self.cache.moved(device)

    def predict(self, x):
        frame = self.schema.align(x)
        if not len(frame):
            return (
                np.empty(0)
                if self.classes is None
                else ClassificationPrediction(
                    np.empty((0, len(self.classes))), self.classes.copy()
                )
            )
        frame = frame.loc[:, self.columns]
        if self.many_class is not None:
            return self.many_class.predict(frame)
        with torch.autocast(self.pipeline.device.type, enabled=False):
            value = self.pipeline.predict(self.frame, self.labels, frame, cache=self.cache)
        if isinstance(value, torch.Tensor):
            value = value.detach().float().cpu().numpy()
        if self.classes is None:
            return np.asarray(value).reshape(-1)
        return ClassificationPrediction(
            np.asarray(value).reshape(len(frame), -1), self.classes.copy()
        )

    predict_point = predict

    def move_with_owner(self, device):
        if self.many_class is None:
            self.pipeline.device = torch.device(device)


def prepare_official(head, x, y, categorical_columns, **options):
    state = _OfficialSupport(head, x, y, categorical_columns, **options)
    return PreparedContext(state, kind="support", rows=len(x), owner=head)

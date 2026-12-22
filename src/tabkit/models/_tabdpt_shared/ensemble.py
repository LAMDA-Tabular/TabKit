"""Bridge fitted tables to the released TabDPT ensemble predictors."""

from copy import copy

import numpy as np
import torch

from ...callbacks import observe_members
from ...context import CacheBlock, MemberBatchContext
from ...member_cache import MemberBatchCache
from ...postprocessing import (
    classification_probabilities,
    mean_array_members,
    mean_members,
    normalize_probabilities,
)
from .._released_table import _ReleasedContext
from .table import fit_categories, frame_matrix
from .utils import generate_random_permutation


def ensemble_probabilities(estimator, x, count, seed, temperature, permute_classes, **options):
    """Share class alignment and pooling across all TabDPT retrieval implementations."""
    policy = getattr(estimator, "member_policy", None)
    reducer = policy.member_reducer if policy else None
    if count == 1:
        if policy is not None:
            logits = estimator.predict_proba(x, seed=seed, return_logits=True, **options)
            # The task head can have more output slots than fitted labels.
            scores = torch.as_tensor(logits)[None, ..., :estimator.num_classes]
            return classification_probabilities(scores, policy).numpy()
        probs = estimator.predict_proba(x, temperature=temperature, seed=seed, **options)
        observe_members(probs[None], "probabilities")
        return probs

    def aligned():
        width = estimator.num_classes
        for member_seed in estimator._get_ensemble_iterator(count, seed):
            member_seed = int(member_seed)
            perm = (
                generate_random_permutation(width, member_seed)
                if permute_classes
                else torch.arange(width)
            )
            logits = estimator.predict_proba(
                x, seed=member_seed, return_logits=True, class_perm=perm, **options
            )
            yield logits[..., np.argsort(perm)]

    if policy and (reducer is not None or not policy.average_logits):
        groups = (torch.as_tensor(scores)[None] for scores in aligned())
        return classification_probabilities(groups, policy).numpy()
    # Match the released host accumulation order and torch softmax.
    logits = mean_array_members(aligned(), kind="logits")
    return normalize_probabilities(torch.as_tensor(logits / temperature).softmax(-1).numpy())


def ensemble_regression(estimator, x, count, seed, *, return_logits=False, **options):
    """Keep per-member neighbor selection and target decoding in the release estimator."""
    policy = getattr(estimator, "member_policy", None)
    center = scale = None

    def predictions():
        nonlocal center, scale
        seeds = (seed,) if count == 1 else estimator._get_ensemble_iterator(count, seed)
        for member_seed in seeds:
            member_seed = None if member_seed is None else int(member_seed)
            if return_logits:
                logits, center, scale = estimator._predict(
                    x, seed=member_seed, return_logits=True, **options
                )
                yield logits
            else:
                yield estimator._predict(x, seed=member_seed, **options)

    trim = policy.trim_fraction if policy else 0.0
    reducer = policy.member_reducer if policy else None
    if return_logits:
        logits = mean_members(
            (z.unsqueeze(0) for z in predictions()), trim, reducer=reducer, kind="bucket_logits"
        )
        return logits, center, scale
    return mean_array_members(predictions(), trim, reducer=reducer, kind="mean")


class FittedTabDPTRecipe:
    def fit(self, frame, labels):
        self.categories_ = fit_categories(frame)
        # Match TabArena's LabelEncoderFeatureGenerator for missing and unseen values.
        self.missing_category_code_ = -1
        self.estimator.fit(X=self.encode(frame), y=np.asarray(labels))
        classes = getattr(self.estimator, "num_classes", None)
        self.classes_ = None if classes is None else np.arange(classes)
        return self

    def encode(self, frame):
        # A previously fitted recipe still needs the encoding used by its imputer.
        missing_code = getattr(self, "missing_category_code_", np.nan)
        return frame_matrix(frame, self.categories_, missing_category_code=missing_code)

    def move_with_owner(self, device):
        self.estimator.to(str(device))


class StackedTabDPTRecipe(FittedTabDPTRecipe):
    def __init__(self, estimator, config, network, **options):
        device = options.pop("device", str(next(network.parameters()).device))
        self.predict_options = dict(
            n_ensembles=int(options.pop("n_estimators", config.num_estimators)),
            seed=int(options.pop("random_state", config.seed)),
            context_size=options.pop("context_size", config.context_size),
            batch_size=options.pop("inf_batch_size", options.pop("batch_size", None)),
        )
        self.temperature = float(options.pop("temperature", config.temperature))
        self.permute_classes = bool(options.pop("permute_classes", True))
        self.estimator = estimator(
            normalizer=options.pop("normalizer", "standard"),
            missing_indicators=options.pop("missing_indicators", False),
            clip_sigma=config.clip_sigma,
            feature_reduction=options.pop("feature_reduction", "pca"),
            context_reduction=options.pop("context_reduction", config.context_reduction),
            faiss_metric=options.pop("faiss_metric", "l2"),
            device=str(device),
            use_flash=options.pop("use_flash", False),
            compile=False,
            model=network,
            verbose=False,
        )
        self.estimator.member_policy = config.postprocessing

    def __setstate__(self, state):
        self.__dict__.update(state)
        if "flash_enabled" in state:
            self.estimator.use_flash = self.__dict__.pop("flash_enabled")

    def predict_proba(self, frame):
        return self.estimator.ensemble_predict_proba(
            self.encode(frame), temperature=self.temperature,
            permute_classes=self.permute_classes, **self.predict_options,
        )

    def predict(self, frame):
        return self.estimator.predict(self.encode(frame), **self.predict_options)

class MemberExecution:
    """One release prediction iterates members in order, possibly with many query chunks."""

    def __init__(self, cache, device, building, widths=None):
        self.widths = widths
        self.cache = cache
        self.states = None if building else iter(cache.iter_on(device))
        self.current = None

    def select(self):
        self.current = None

    def forward(self, network, *args, **kwargs):
        if self.states is None:
            if self.current is not None:
                raise ValueError("Several support sets encountered in one TabDPT member")
            state = {}
            result = network(*args, **kwargs, store=state)
            if self.widths is not None:
                x = args[0] if args else kwargs["x_src"]
                self.widths.append(x.shape[-1])
            self.cache.append(state)
            self.current = True
            return result
        if self.current is None:
            self.current = next(self.states)
        return network(*args, **kwargs, kv=self.current)


def member_seeds(seeds, execution):
    for seed in seeds:
        if execution is not None:
            execution.select()
        yield seed


class TabDPTReleaseCache(_ReleasedContext, MemberBatchContext):
    def __init__(self, model, sample, stream_from_cpu):
        super().__init__(model)
        self.member_features = []
        self.cache = MemberBatchCache(stream_from_cpu=stream_from_cpu)
        # Enter the release's own permutations and target transforms with one query.
        # The network captures only its training prefix.
        self._scoped(building=True).predict(sample)

    def _scoped(self, *, building=False):
        table = copy(self.model)
        table.backend_ = copy(table.backend_)
        est = table.backend_.estimator = copy(table.backend_.estimator)
        if building:
            # The synthetic cache-building query must not invoke user reducers.
            est.member_policy = None
        est.member_execution = MemberExecution(
            self.cache, est.device, building, self.member_features if building else None
        )
        return _ReleasedContext(table)

    def predict(self, x, **options):
        return self._scoped().predict(x, **options)

    def predict_point(self, x):
        return self._scoped().predict_point(x)

    def cache_blocks(self):
        for i, tree in enumerate(self.cache.resident_batches()):
            yield CacheBlock("member_kv", tree, (i,))

    def move_with_owner(self, device):
        super().move_with_owner(device)
        self.move_cache(device)

    def move_offloaded_with_owner(self, device):
        super().move_with_owner(device)

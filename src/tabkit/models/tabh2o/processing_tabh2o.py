"""TabH2O common ensemble with reusable column summaries and row-attention K/V."""

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

from ...context import CacheBlock
from ...member_cache import MemberBatchCache, iter_member_batches
from ...task import RegressionPrediction
from .._numerical_support import CachedNumericalSupport
from ...preprocessing.column_ops import gather_columns
from ...tab_tensor import TabTensor
from .ensemble import TabH2O, _autocast, _flip
from .layers.model import TabH2OReplay
from .features import (
    NormalizedView,
    _nan_for_na,
    ensemble,
    fit_encoder,
    informative,
)


class TabH2OTable:
    def __init__(self, network, options, *, recipe=None):
        self.api = TabH2O(network, recipe=recipe)
        self.options = options

    @property
    def member_cache(self):
        return self.api.cache

    @member_cache.setter
    def member_cache(self, value):
        self.api.cache = value

    def fit(self, frame, targets):
        self.frame = frame if isinstance(frame, TabTensor) else frame.copy()
        self.targets = targets.copy()
        return self

    def predict_proba(self, query):
        result = self.api.classify(self.frame, self.targets, query, **self.options)
        self.classes_ = result.classes
        return result.probabilities

    def predict(self, query):
        return self.api.regress(self.frame, self.targets, query, **self.options).mean

    def predict_distribution(self, query, levels):
        result = self.api.regress(
            self.frame, self.targets, query, **{**self.options, "quantile_levels": levels}
        )
        return RegressionPrediction(result.mean, result.quantiles, tuple(result.quantile_levels))


class TabH2OLayers:
    amp = None
    cache_content = "kv"

    def _replay(self):
        return TabH2OReplay(self.head.network, self.class_count, self.cache_content, self.amp)

    def encode_group(self, support, labels):
        return self._replay().encode_support(support, labels)

    def decode_group(self, support, labels, query, layers):
        return self._replay().decode_query(query, layers)


class TabH2OSupport(TabH2OLayers, CachedNumericalSupport):
    query_needs_support = False

    def can_cache_support(self, support):
        return True

    @property
    def class_count(self):
        return None if self.classes is None else len(self.classes)

    def _member_forward(self, x, y):
        return self.head.network(
            x.float(), y.float(), n_classes=self.class_count, amp=x.is_cuda
        )

    def cache_blocks(self):
        if self.cache is not None:
            for group, tree in self.resident_groups(self._groups()):
                for name, layers in tree.items():
                    for index, kv in enumerate(layers):
                        yield CacheBlock(name, kv, tuple(group), index)

class CachedTabH2O(TabH2OLayers, TabH2O):
    """Use the released ensemble, including per-member sign and label reversals."""

    @torch.inference_mode()
    def __init__(self, head, backend, stream_from_cpu, mode):
        self.cache_content = mode
        super().__init__(head.network, recipe=head.config)
        self.head = head
        frame, target = backend.frame, np.asarray(backend.targets)
        self.encoder = fit_encoder(frame)
        train = self.encoder.transform(_nan_for_na(frame))
        self.keep = informative(train)
        train = train[:, self.keep]
        if not train.shape[1]:
            raise ValueError("Training table contains no informative features")
        self.class_count = None
        if head.task == "classification":
            classes, target = np.unique(target, return_inverse=True)
            self.class_count = len(classes)
        else:
            target = StandardScaler().fit_transform(target.astype(np.float32)[:, None]).ravel()
        self.members = ensemble(
            train.shape[1],
            backend.options["n_estimators"],
            backend.options["random_state"],
            self.methods,
        )
        self.member_features = tuple(len(m.order) for m in self.members)
        self.views = {norm: NormalizedView(train, norm) for norm in dict.fromkeys(m.norm for m in self.members)}
        self.amp = _autocast(self.device, *frame.shape)
        def encode(m):
            support = self._features(self.views[m.norm].train, m)
            labels = _flip(target, self.class_count) if m.flipped else target
            y = torch.as_tensor(labels, dtype=torch.float32, device=self.device)[None]
            return self.encode_group(support, y)

        self.cache = MemberBatchCache(stream_from_cpu=stream_from_cpu)
        self.cache.build(self.members, encode)
        for view in self.views.values():
            view.train = None

    def _features(self, values, member):
        x = gather_columns(values, member.order, np.float32, order="F")
        x *= member.signs
        return torch.as_tensor(x, device=self.device)[None]

    @torch.inference_mode()
    def _run(self, X_train, X_test, y, n_classes, n_estimators, random_state):
        test = self.encoder.transform(_nan_for_na(X_test))[:, self.keep]
        views = {norm: view.transform(test) for norm, view in self.views.items()}
        for member, layers in iter_member_batches(
            self.members, cache=self.cache, device=self.device
        ):
            query = self._features(views[member.norm], member)
            yield member, self.decode_group(None, None, query, layers)[0].cpu().numpy()

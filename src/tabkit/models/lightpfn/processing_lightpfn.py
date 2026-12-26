"""Keep LightPFN's released table behavior, including TabArena output coding."""

import numpy as np
import pandas as pd
import torch

from ...context import CacheBlock, MemberBatchContext
from ...task import ClassificationPrediction, RegressionPrediction, TabSchema
from .._lightpfn_shared.batching import LightPFNQueryMixin
from .._lightpfn_shared.classification import configure_class_pooling
from .._lightpfn_shared.device import resolve_device
from .._lightpfn_shared.tensor_query import encode_query, predict_members
from .._numerical_support import ManyClassSupport
from .ensemble.classification import LightPFNClassifier
from .ensemble.regression import LightPFNRegressor


class Regressor(LightPFNRegressor):
    def move_with_owner(self, device):
        self.to(device)

    def predict_distribution(self, frame, levels):
        return RegressionPrediction(
            self.predict(frame), self.predict_quantiles(frame, quantiles=levels), levels
        )


class _CodedPrediction:
    def __init__(self, head, frame, labels, categorical, *, member_batch_limit=None, **options):
        self.dtypes = frame.dtypes
        self.estimator = LightPFNClassifier(model=head.network, **options)
        configure_class_pooling(self.estimator, head.config.postprocessing)
        self.estimator.member_batch_limit = member_batch_limit
        self.estimator.fit(frame, labels)

    def predict(self, frame):
        frame = frame.copy()
        for column, dtype in self.dtypes.items():
            if isinstance(dtype, pd.CategoricalDtype):
                # The TabArena wrapper restores each code row's training dtype.
                frame[column] = frame[column].where(frame[column].isin(dtype.categories))
        probabilities = self.estimator.predict_proba(frame.astype(self.dtypes))
        return ClassificationPrediction(probabilities, self.estimator.classes_)


class Classifier:
    """Use the TabArena output codebook for tables with more than ten classes."""

    def __init__(self, head, options, member_batch_limit):
        self.head, self.options = head, options
        self.member_batch_limit = member_batch_limit

    def fit(self, frame, labels):
        self.classes_, codes = np.unique(labels, return_inverse=True)
        self.coded = len(self.classes_) > self.head.config.max_classes
        if self.coded:
            schema, frame = TabSchema.fit(frame)
            self.estimator = ManyClassSupport(
                self.head, frame, codes, self.classes_, schema, _CodedPrediction,
                {**self.options, "member_batch_limit": self.member_batch_limit},
                seed=self.options["random_state"],
            )
        else:
            self.estimator = LightPFNClassifier(model=self.head.network, **self.options)
            configure_class_pooling(self.estimator, self.head.config.postprocessing)
            self.estimator.member_batch_limit = self.member_batch_limit
            self.estimator.fit(frame, labels)
        return self

    def predict_proba(self, frame):
        if self.coded:
            return self.estimator.predict(frame).probabilities
        return self.estimator.predict_proba(frame)

    def move_with_owner(self, device):
        if self.coded:
            # Codebook members are created at prediction time from the fitted host table.
            self.estimator.options["device"] = str(device)
        else:
            self.estimator.to(device)


class LightPFNMemberCache(LightPFNQueryMixin, MemberBatchContext):
    """Stage one fitted estimator's column and ICL tensors for the duration of its query."""

    device_queries = True

    def __init__(self, head, fitted, *, stream_from_cpu):
        self.head, self.fitted = head, fitted
        backend = fitted.model.backend_
        self.classification = head.task == "classification"
        self.engine = backend.estimator if self.classification else backend.regressor_
        if self.classification:
            self.orders = [order for order, _ in self.engine.members_]
            self.member_features = tuple(
                len(row) for order in self.orders for row in np.atleast_2d(order)
            )
            self.max_query_group_size = max((len(np.atleast_2d(o)) for o in self.orders), default=None)
            self.fit_groups(self.engine.members_, lambda member: [vars(member[1])], stream_from_cpu=stream_from_cpu)
            self.engine.members_ = []
        else:
            self.max_query_group_size = self.engine._members
            self.member_features = (len(self.engine.cat_),) * self.engine._members
            self.fit_groups(
                (self.engine.ctx_,), lambda ctx: [vars(ctx)], stream_from_cpu=stream_from_cpu
            )
            del self.engine.ctx_

    def embedding_networks(self):
        return self.fitted.embedding_networks()

    def cache_blocks(self):
        start = 0
        orders = iter(self.orders) if self.classification else None
        for tree in self.cache.resident_batches():
            if self.classification:
                size = sum(len(np.atleast_2d(next(orders))) for _ in tree)
            else:
                size = self.engine._members
            yield CacheBlock("kv", tree, tuple(range(start, start + size)))
            start += size

    def move_cache(self, device):
        self.fitted.move_with_owner(device)
        super().move_cache(device)

    def _predict_tensor(self, frame):
        from .layers.network import Context

        values = encode_query(self.fitted.model.schema_.tensor_query(frame), self.engine)

        def groups():
            orders = iter(self.orders) if self.classification else None
            for tree in self.cache.iter_on(values.device):
                for data in tree:
                    if self.classification:
                        cols = torch.as_tensor(np.atleast_2d(next(orders)), device=values.device)
                        yield Context(**data), values[:, cols].transpose(0, 1).contiguous(), None
                    else:
                        second = self.engine.second_
                        modes = ("id", second) if second else ("id",)
                        query = values.expand(len(modes), -1, -1).contiguous()
                        yield Context(**data), query, modes

        return predict_members(self.engine, groups(), self.fitted.model.classes_)

    def _run(self, frame, point, options):
        from .layers.network import Context

        device = next(self.head.parameters()).device
        batches = self.cache.iter_on(device)
        try:
            if self.classification:
                contexts = (Context(**data) for tree in batches for data in tree)
                self.engine.members_ = zip(self.orders, contexts, strict=True)
            else:
                self.engine.ctx_ = Context(**next(batches)[0])
            return (self.fitted.predict_point(frame) if point
                    else self.fitted.predict(frame, **options))
        finally:
            batches.close()
            if self.classification:
                self.engine.members_ = []
            else:
                self.engine.__dict__.pop("ctx_", None)


def build_ensemble(head, options):
    """Bind the configured member transforms and task decoder to the network."""
    options["device"] = resolve_device(options["device"])
    limit = options.pop("member_batch_size", head.config.member_batch_size)
    if limit == "auto":
        limit = None
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError("member_batch_size must be a positive integer or 'auto'")
    if head.config.task == "classification":
        return Classifier(head, options, limit)
    if limit is not None and limit < options["n_estimators"]:
        raise ValueError(
            "LightPFN regression encodes its target transforms in one member group"
        )
    backend = Regressor(model=head.network, **options)
    backend.member_policy = head.config.postprocessing
    return backend


def cache_members(head, state, *, stream_from_cpu):
    """Wrap reusable member state in the shared cache lifecycle."""
    if head.task == "classification" and state.model.backend_.coded:
        return None
    return LightPFNMemberCache(head, state, stream_from_cpu=stream_from_cpu)

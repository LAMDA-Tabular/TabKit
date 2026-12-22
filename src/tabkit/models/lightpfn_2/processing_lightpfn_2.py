"""Stream the encoded release groups while preserving their view and class plans."""

import numpy as np
import torch

from ...context import CacheBlock, ManagedCache
from ...modeling_outputs import _observe_layers, fitted_tensor_output
from ...task import RegressionPrediction
from .._lightpfn_shared.batching import LightPFNQueryMixin
from .._lightpfn_shared.classification import configure_class_pooling
from .._lightpfn_shared.precision import execution_device
from .._lightpfn_shared.tensor_query import encode_query, predict_members
from .ensemble.regression import LightPFNRegressor
from .ensemble.classification import LightPFNClassifier
from .member_groups import CachedMembers


class FittedGroups(LightPFNQueryMixin, ManagedCache):
    @property
    def device_queries(self):
        # Keep the release's batched auxiliary binary and hierarchical heads.
        return self.max_query_group_size is not None

    def embedding_networks(self):
        return self.fitted.embedding_networks()

    def __init__(self, fitted, *, stream_from_cpu):
        self.fitted = fitted
        self.backend = fitted.model.backend_
        if hasattr(self.backend, "regressor_"):
            engines = [self.backend.regressor_]
        else:
            engines = self.backend._hier_estimators() or [self.backend]
        self.groups = []
        # The auxiliary multiclass heads build their own query-time batches.
        for engine in engines:
            members = CachedMembers(engine.members_, stream_from_cpu)
            self.groups.append(members)
            engine.members_ = members
            engine.__dict__.pop("ctx_", None)
            engine._host_memo = {}
        if getattr(self.backend, "hier_", None) is None and getattr(engines[0], "decomp_", None) is None:
            self.max_query_group_size = max(map(self._group_size, self.groups[0].plans), default=None)
        self.member_features = tuple(
            plan[0].shape[-1] for group in self.groups for plan in group.plans
            for _ in range(self._group_size(plan))
        )

    @staticmethod
    def _group_size(plan):
        features = plan[0]
        return features.shape[0] if features.ndim > 1 else 1

    def staging_caches(self):
        return (members.cache for members in self.groups)

    def cache_blocks(self):
        start = 0
        for members in self.groups:
            for plan, tree in members.resident_groups(members.plans):
                end = start + self._group_size(plan)
                yield CacheBlock("kv", tree, tuple(range(start, end)))
                start = end

    def move_cache(self, device):
        moved = [m.cache.moved(device) for m in self.groups]
        for members, cache in zip(self.groups, moved, strict=True):
            members.cache = cache

    def move_offloaded_with_owner(self, device):
        self.backend.move_with_owner(device)

    def move_with_owner(self, device):
        self.move_offloaded_with_owner(device)
        self.move_cache(device)

    def _predict_tensor(self, frame):
        engine = getattr(self.backend, "regressor_", self.backend)
        if getattr(engine, "hier_", None) is not None:
            raise NotImplementedError(
                "LightPFN-2 tensor queries support at most 10 classes"
            )
        values = encode_query(self.fitted.model.schema_.tensor_query(frame), engine)
        views = engine._group_views_list()
        transformed = engine._view_obj().transform_gpu(values) if any(v.any() for v in views) else None
        permutations = engine._cat_perm_obj()

        def groups():
            members = engine.members_.on(values.device)
            for group, flags, section in zip(members, views, engine._group_slices_list(), strict=True):
                feats, *modes, ctx = group
                columns = torch.as_tensor(np.atleast_2d(feats), device=values.device)
                query = torch.stack([
                    permutations.transform_gpu(
                        transformed if apply else values, section.start + i
                    )[:, cols]
                    for i, (apply, cols) in enumerate(zip(flags, columns, strict=True))
                ])
                yield ctx, query, modes[0] if modes else None

        output = predict_members(engine, groups(), self.fitted.model.classes_)
        if getattr(engine, "decomp_", None) is None:
            return output

        from .ensemble.multiclass import decompose_tensor

        # Only primary members have a common embedding and logit axis.
        with _observe_layers(None):
            scores = decompose_tensor(engine, values, output.scores)
        return fitted_tensor_output(scores, output.classes)


class _MoveReleaseNetwork:
    def move_with_owner(self, device):
        device = execution_device(device)
        current = torch.device(self.device_)
        if current.type == device.type and execution_device(current) == device:
            return
        engine = getattr(self, "regressor_", self)
        nodes = self._hier_estimators() if hasattr(self, "_hier_estimators") else []
        if device.type == "cpu":
            for node in [engine, *nodes]:
                node._cuda_precision = node.precision_
        self.to(str(device))
        if device.type == "cuda":
            for node in [engine, *nodes]:
                node.precision_ = node.__dict__.pop("_cuda_precision", node.precision_)


class Classifier(_MoveReleaseNetwork, LightPFNClassifier):
    pass


class Regressor(_MoveReleaseNetwork, LightPFNRegressor):
    def predict_distribution(self, frame, levels):
        return RegressionPrediction(self.predict(frame), self.predict_quantiles(frame, levels), levels)


def build_ensemble(head, options):
    """Bind the configured member transforms and task decoder to the network."""
    options.setdefault("n_threads", None)
    cls = Classifier if head.config.task == "classification" else Regressor
    backend = cls(model=head.network, **options)
    if head.task == "classification":
        configure_class_pooling(backend, head.config.postprocessing)
    else:
        backend.member_policy = head.config.postprocessing
    backend.member_batch_limit = head.config.estimator_batch_size
    return backend


def cache_members(head, state, *, stream_from_cpu):
    """Wrap reusable member state in the shared cache lifecycle."""
    return FittedGroups(state, stream_from_cpu=stream_from_cpu)

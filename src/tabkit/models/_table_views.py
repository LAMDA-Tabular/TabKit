"""Shared numerical members for families exposing fitted table estimators."""

from copy import copy
from dataclasses import replace
from functools import wraps
from inspect import Parameter, signature
from itertools import chain

import numpy as np
import torch

from ..callbacks import inner_member, observe_members, observing_members, requesting_logits
from ..context import CacheBlock, ManagedCache, PreparedContext
from ..modeling_outputs import fitted_tensor_output
from ..postprocessing import classification_probabilities, mean_array_members, mean_members
from ..preprocessing import OrdinalFrameEncoder, member_context_indices
from ..preprocessing.columns import query_frame
from ..preprocessing.context import explicit_member_rows
from ..preprocessing.transforms import fit_member_views, fit_numerical
from ..processing_config import PreprocessingConfig
from ..selection import _take_rows, select_shared_context
from ..tab_tensor import TabTensor
from ..task import (
    ClassificationPrediction,
    RegressionPrediction,
    TabSchema,
    context_labels,
    predict_point,
    regression_targets,
)


class TabViewEnsemble(ManagedCache):
    """Fit one native member per support-fitted numeric view, preserving named categories."""

    # Each fitted table below executes just one member at a time.
    max_query_group_size = 1

    def __init__(self, prepare, head, x, y, categorical_columns, options):
        config = head.config
        pre = config.preprocessing or PreprocessingConfig(transforms=("identity",))
        self.post = config.output_policy
        self.schema, frame = TabSchema.fit(
            x, categorical_columns, preserve_tensor=True
        )
        self.encoder, frame = OrdinalFrameEncoder.fit_optional(frame, self.schema, pre)
        categories = self.schema.categorical if self.encoder is None else ()
        numeric = (
            (name for name, kind in frame.types.items() if kind == "numerical")
            if isinstance(frame, TabTensor)
            else frame.select_dtypes(include=[np.number, "bool"]).columns
        )
        self.columns = [name for name in numeric if name not in categories]
        self.members = []
        values = self._numeric(frame)
        view_ids, self.views = fit_member_views(
            pre, config.num_estimators,
            lambda name: fit_numerical(values, name, pre, seed=config.seed) if self.columns else None,
            share_custom=True,
        )
        transformed = {k: self._frame(frame, values, view) for k, view in self.views.items()}
        # Each view below runs as a single-member head. Plan a balanced draw
        # here so that the permutation continues across views.
        samples = None
        limit = options.get("max_context", getattr(config, "max_context", None))
        strategy = getattr(config, "context_sampling", None)
        if explicit_member_rows() or (strategy == "balanced_permutation" and limit and len(frame) > limit):
            labels = None
            if config.task == "classification":
                y = context_labels(y, len(frame))
                labels = np.unique(y, return_inverse=True)[1]
            else:
                y = regression_targets(y, len(frame))
            samples = member_context_indices(
                len(frame), config.num_estimators, max_context=limit, seed=config.seed,
                labels=labels, strategy=strategy,
            )
        kinds = set()
        for index, view_id in enumerate(view_ids):
            # Every estimator gets its own settings. The frozen network is shared.
            member = copy(head)
            member.config = replace(
                config,
                num_estimators=1,
                seed=config.seed + index,
                preprocessing=None,
                postprocessing=None,
            )
            inputs = transformed[view_id]
            target = y
            if samples is not None:
                inputs = _take_rows(inputs, samples[index], family=True)
                target = y[samples[index]]
            fitted = prepare(
                member,
                self._member_input(inputs),
                target,
                categorical_columns=categories,
                **options,
            )
            kinds.add(fitted.kind)
            self.members.append((view_id, fitted._state))
        self.kind = kinds.pop() if len(kinds) == 1 else "mixed"

    @staticmethod
    def _member_input(frame):
        return frame if isinstance(frame, TabTensor) else frame.copy(deep=False)

    def _numeric(self, frame):
        if isinstance(frame, TabTensor):
            return frame.numeric_values(self.columns, dtype=torch.float64)
        return torch.from_numpy(frame[self.columns].to_numpy(dtype=np.float64, na_value=np.nan))

    def _frame(self, frame, values, view):
        if view is None:
            return frame
        transformed = view(values)
        if isinstance(frame, TabTensor):
            return frame.with_numeric_columns(dict(zip(self.columns, transformed.unbind(1), strict=True)))
        transformed = transformed.detach().cpu().numpy()
        result = frame.copy(deep=False)
        for index, name in enumerate(self.columns):
            result[name] = transformed[:, index]
        return result

    def move_cache(self, device):
        for _, member in self.members:
            member.move_with_owner(device)

    def embedding_networks(self):
        # View-specific estimators can share a backbone or own execution copies.
        return tuple(
            network
            for _, member in self.members
            if hasattr(member, "embedding_networks")
            for network in member.embedding_networks()
        )

    def staging_caches(self):
        caches = []
        for _, member in self.members:
            staged = member.staging_caches() if isinstance(member, ManagedCache) else None
            if staged is None:
                return None
            caches.extend(staged)
        return tuple(caches)

    def cache_blocks(self):
        for index, (_, member) in enumerate(self.members):
            if isinstance(member, ManagedCache):
                for block in member.cache_blocks():
                    yield CacheBlock(
                        block.component, block.value, (index,), block.layer, block.name
                    )

    def _outputs(self, x, *, point=False, tensor=False, **options):
        frame = query_frame(x, self.schema, self.encoder, tensor=tensor)
        values = self._numeric(frame)
        # Different members can use the same fitted view. Keep transformed
        # queries only for the lifetime of this request.
        transformed = {}
        for method, member in self.members:
            if method not in transformed:
                transformed[method] = self._frame(frame, values, self.views[method])
            query = self._member_input(transformed[method])
            with inner_member():
                if tensor:
                    if not hasattr(member, "predict_tensor"):
                        raise NotImplementedError("This member does not support tensor queries")
                    result = member.predict_tensor(query)
                else:
                    result = predict_point(member, query) if point else member.predict(query, **options)
            yield result

    def _reduce(self, members, *, kind="mean"):
        return mean_array_members(
            members, self.post.trim_fraction, reducer=self.post.member_reducer, kind=kind
        )

    def predict_point(self, x):
        return self._reduce(self._outputs(x, point=True))

    def predict_tensor(self, x):
        return self._predict(x, tensor=True)

    def predict(self, x, **options):
        return self._predict(x, tensor=False, **options)

    def _predict(self, x, *, tensor, **options):
        if requesting_logits():
            raise NotImplementedError("These separate table views expose normalized scores only")
        outputs = self._outputs(x, tensor=tensor, **options)
        first = next(outputs)
        results = chain((first,), outputs)
        if tensor and first.classes is None:
            scores = mean_members(
                (r.scores.unsqueeze(0) for r in results),
                self.post.trim_fraction, reducer=self.post.member_reducer, kind="mean",
            )
            return fitted_tensor_output(scores, None)
        if tensor or isinstance(first, ClassificationPrediction):

            def logits():
                for result in results:
                    if not np.array_equal(result.classes, first.classes):
                        raise ValueError("Member class order differs from fitted labels")
                    # Single-member normalized log scores differ from logits by a row constant.
                    p = result.scores if tensor else torch.as_tensor(result.probabilities)
                    yield p.clamp_min(torch.finfo(p.dtype).tiny).log().unsqueeze(0)

            probs = classification_probabilities(logits(), self.post)
            if tensor:
                return fitted_tensor_output(probs, first.classes)
            return ClassificationPrediction(probs.numpy(), first.classes.copy())
        if isinstance(first, RegressionPrediction):
            # Decode each member once. Means and quantile grids are aggregated separately.
            results = list(results)
            if observing_members():
                # Both statistics describe the same rows. Report a single aligned window.
                stats = [np.column_stack((r.mean, r.quantiles)) for r in results]
                observe_members(stats, "mean_and_quantiles", quantile_levels=first.levels)
            return RegressionPrediction(
                self._reduce((r.mean for r in results), kind=None),
                self._reduce((r.quantiles for r in results), kind=None),
                first.levels,
            )
        return self._reduce(results)


def with_table_views(prepare):
    parameters = signature(prepare)
    _, x_name, y_name, *_ = parameters.parameters
    extra = next(
        (p.name for p in parameters.parameters.values() if p.kind is Parameter.VAR_KEYWORD),
        None,
    )

    @wraps(prepare)
    def wrapped(head, *args, **kwargs):
        # Bare task heads bypass fit-time table selection. Select once before
        # splitting the network into single-member heads with different seeds.
        if getattr(head.config, "context_sampling", None) == "shared":
            call = parameters.bind(head, *args, **kwargs)
            x, y, _ = select_shared_context(
                call.arguments[x_name], call.arguments[y_name],
                size=head.config.max_context, task=head.config.task, seed=head.config.seed,
            )
            call.arguments[x_name], call.arguments[y_name] = x, y
            args, kwargs = call.args[1:], call.kwargs
        # Wrapping a release in one estimator per view changes its feature
        # permutations and member groups. Output-only options must never do so.
        if head.config.preprocessing is None:
            return prepare(head, *args, **kwargs)
        bound = parameters.bind(head, *args, **kwargs).arguments
        x, y = bound.pop(x_name), bound.pop(y_name)
        del bound[next(iter(parameters.parameters))]
        categorical = bound.pop("categorical_columns", None)
        if extra is not None:
            bound.update(bound.pop(extra, {}))
        state = TabViewEnsemble(prepare, head, x, y, categorical, bound)
        return PreparedContext(state, kind=state.kind, rows=len(x), owner=head)

    wrapped.normalized_views = True
    return wrapped

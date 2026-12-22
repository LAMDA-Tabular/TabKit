# Adapted from Neuralk-AI neuralk-oss 0.3.0 and NVIDIA SDM 0.2.1 (Apache-2.0).
"""Fit a native ensemble recipe and stream Seldon context states by member group."""

from contextlib import contextmanager, nullcontext
from dataclasses import replace

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from ...context import CacheBlock
from ...prepared_query import PreparedQuery
from .._member_icl import MemberRecipeContext
from ...task import (
    DEFAULT_QUANTILES,
    ClassificationPrediction,
    RegressionPrediction,
    quantile_levels,
)
from .inference import member_batch
from .recipe import SeldonRecipe
from .tensor_runner import SeldonRunner


@contextmanager
def inference(device, config, *, fitting=False, tensor=False):
    backends = [
        SDPBackend.FLASH_ATTENTION,
        SDPBackend.EFFICIENT_ATTENTION,
        SDPBackend.MATH,
    ]
    # Query gradients need ordinary frozen buffers. Inference tensors created
    # at fit time cannot be saved by autograd during a later backward pass.
    guard = torch.no_grad() if fitting else torch.inference_mode()
    with (
        nullcontext() if tensor else guard,
        torch.autocast(
            device.type,
            dtype=torch.float16,
            enabled=config.amp and device.type == "cuda",
        ),
        nullcontext() if config.cudnn_attention else sdpa_kernel(backends),
    ):
        yield


class SeldonContext(MemberRecipeContext):
    def __init__(
        self,
        owner,
        x,
        y,
        categorical,
        stream_from_cpu,
        recipe=None,
        *,
        cache_context=True,
        project_kv=False,
        max_cache_gb="config",
    ):
        self.config = config = owner.config
        self.kind = "kv" if project_kv else "repr"
        budget_config = config if max_cache_gb == "config" else replace(config, max_cache_gb=max_cache_gb)
        self.runner = SeldonRunner(owner.network, budget_config)
        if recipe is None:
            recipe = SeldonRecipe(
                **config.recipe,
                preprocessing=config.preprocessing,
                postprocessing=config.postprocessing,
            )
        elif config.preprocessing is not None or config.postprocessing is not None:
            raise ValueError(
                "A custom Seldon recipe already owns preprocessing and postprocessing"
            )
        if not callable(getattr(recipe, "fit", None)):
            raise TypeError(
                "Pass a Seldon recipe settings dict to the estimator or use a native SeldonRecipe with fit()"
            )
        with inference(self.device, config, fitting=cache_context):
            with torch.autocast(self.device.type, enabled=False):
                fitted = recipe.fit(
                    x, y, categorical, config, self.device, owner.network.max_classes
                )
                support = fitted.take_support()
            self.classes = fitted.classes
            limit = config.estimator_batch_size
            if limit == "auto":
                limit = member_batch(
                    len(support[0][0]),
                    fitted.input_width,
                    config.num_estimators,
                )
            super().__init__(
                fitted, limit, stream_from_cpu=stream_from_cpu,
                group_key=lambda m: (len(m.order), m.class_set),
            )
            if cache_context:

                def encode(group):
                    group = slice(group.start, group.stop)
                    mask, book = self._group_tensors(group)
                    return self.runner.prepare(
                        support[group], mask, book, cache=True, project_kv=project_kv
                    )

                self.fit_groups(self.groups, encode, stream_from_cpu=stream_from_cpu)
                stored = ["encoded" in group for group in self.cache.resident_batches()]
                if not all(stored):
                    self.kind = "mixed" if any(stored) else "support"
            else:
                self.support = support

    @property
    def device(self):
        return next(self.runner.model.parameters()).device

    def _group_tensors(self, group):
        members = self.recipe.members[group]
        mask = torch.stack([m.categorical_mask for m in members])
        book = None
        if members[0].codebook is not None:
            book = torch.stack([m.codebook for m in members], dim=1)
        return mask, book

    def _query_inputs(self, query, *, tensor=False):
        if isinstance(query, PreparedQuery):
            return query
        return self.recipe.query(query, self.device, tensor=tensor)

    def _transform_members(self, members, inputs):
        with torch.autocast(self.device.type, enabled=False):
            return [m.features(*inputs[m.view_id]) for m in members]

    def _window_scores(self, group, inputs, state):
        x = torch.stack(self._features(group, inputs))
        group = slice(group.start, group.stop)
        mask, book = self._group_tensors(group)
        if state is None:
            state = self.runner.prepare(self.support[group], mask, book, cache=False)
        members = self.recipe.members[group]
        classes = len(members[0].class_order) if self.classes is not None else None
        return list(self.runner.predict(x, mask, book, state, classes))

    def _output(self, query):
        outputs = self._member_outputs(
            lambda group, state: self._window_scores(group, query, state),
            cache=self.cache, parameter=next(self.runner.model.parameters()),
        )
        return self._pool(outputs)

    def _pool(self, outputs):
        with torch.autocast(self.device.type, enabled=False):
            return self.recipe.aggregate(outputs)

    def _aggregate(self, outputs, levels):
        return self._decode(self._pool(outputs), levels)

    def _predict_batch(self, inputs, levels):
        return self._decode(self._output(inputs), levels)

    def _tensor_scores(self, x_query):
        with inference(self.device, self.config, tensor=True):
            return self._output(self._query_inputs(x_query, tensor=True))

    def predict(self, x_query, *, levels=DEFAULT_QUANTILES, query_batch_size=None):
        if not len(x_query):
            self.recipe.schema.align(x_query)
            if self.classes is not None:
                return ClassificationPrediction(
                    np.empty((0, len(self.classes)), dtype=np.float32),
                    self.classes.copy(),
                )
            levels = quantile_levels(levels)
            return RegressionPrediction(
                np.empty(0, dtype=np.float32), np.empty((0, len(levels))), levels
            )
        size = self.config.query_batch_size if query_batch_size is None else query_batch_size
        if size is not None and (type(size) is not int or size < 1):
            raise ValueError("query_batch_size must be a positive integer")
        if self.classes is None:
            levels = quantile_levels(levels)
            size = min(size or 32768, 32768)
        with inference(self.device, self.config):
            if size is None or len(x_query) <= size:
                return self._predict_batch(self._query_inputs(x_query), levels)
            return self._predict_member_windows(
                x_query, size, levels, next(self.runner.model.parameters()),
                traversal=self.config.cache_traversal if self.cache is not None else "query_first",
                regression_width=self.runner.model.num_quantiles,
                input_views=len(self.recipe.columns),
            )

    def _group_blocks(self, members, state):
        yield CacheBlock("raw" if "raw" in state else self.kind, state, members)

"""Release table transforms and aggregation with library-managed context storage."""

from dataclasses import replace
from numbers import Integral, Real

import pandas as pd
from torch.utils._pytree import register_dataclass

from ...member_cache import MemberBatchCache
from ...nn._backends import with_fused_kernels
from ...tab_tensor import TabTensor
from ...preprocessing.columns import column_series
from .._causilo_shared.modeling import CausiloTable
from .execution.cache import ContextCache
from .execution.direct import EnsembleRunner, predict_chunks
from .execution.fit import SampledFitState, prepare_state
from .execution.prediction import predict_context
from .nn.cache import BlockCache

for container in (ContextCache, BlockCache):
    register_dataclass(container)


class _QueryGroups:
    """Each iteration stages at most two groups, on the caller's compute stream."""

    def __init__(self, cache, device):
        self.cache = cache
        self.device = device

    def __iter__(self):
        return self.cache.iter_on(self.device)

    def __len__(self):
        return len(self.cache.batches)


def _integer_code(value):
    if isinstance(value, bool):
        return None
    if isinstance(value, Integral) or (
        isinstance(value, Real) and float(value).is_integer()
    ):
        return int(value)
    return None


def _label(value):
    code = _integer_code(value)
    return f"c{code:019d}" if code is not None else f"s{value}"


class CausiloV15Context(CausiloTable):
    @property
    def device_queries(self):
        return bool(self.groups) and self.state.dataset.codec is None

    @property
    def fused_backend(self):
        return self.head.config.fused_backend

    @property
    def supports_query_windows(self):
        return bool(self.groups)

    @property
    def uses_query_windows(self):
        return self.supports_query_windows and self.head.config.cache_traversal == "member_first"

    @property
    def model(self):
        return self.head.network

    @property
    def task(self):
        return self.head.config.task

    def make_runner(self, dataset):
        return EnsembleRunner(
            self.model, self.head.device, dataset.frequencies,
            member_batch_limit=self.head.config.member_batch_size,
        )

    def _frame(self, frame):
        if self.label_columns:
            if isinstance(frame, TabTensor):
                return frame.map_categories(self.label_columns, _label)
            frame = frame.copy(deep=False)
            for c in self.label_columns:
                if isinstance(frame[c].dtype, pd.CategoricalDtype):
                    frame[c] = frame[c].cat.rename_categories(_label)
        return frame

    @with_fused_kernels
    def fit(
        self,
        frame,
        y,
        cache,
        stream_from_cpu,
        *,
        retain_preprocessing=True,
        max_context=None,
        nominal_category_labels=False,
    ):
        self.label_columns = ()
        if nominal_category_labels:
            columns = self.schema.categorical
            self.label_columns = tuple(
                name for name in columns
                if len(levels := column_series(frame, name).astype("category").cat.categories)
                and all(_integer_code(v) is not None for v in levels)
            )
        config = self.head.config
        state = prepare_state(
            self,
            self._frame(frame),
            y,
            n_estimators=config.num_estimators,
            retain_preprocessing=retain_preprocessing,
            random_state=config.seed,
            sample_count=None,
            max_context=max_context,
        )
        if self.task == "classification":
            self.classes = state.dataset.target_preprocessor.encoder_.classes_

        def store(part):
            if cache:
                dataset = part.dataset
                runner = self.make_runner(dataset)
                training = dataset.training_table()
                count = dataset.code_rows or len(dataset.ensemble.feature_signs)
                step = 1 if dataset.code_rows else runner.member_capacity(*dataset.training.shape)
                groups = MemberBatchCache(stream_from_cpu=stream_from_cpu)
                indices = []
                def prefill(section):
                    groups.append(runner._prefill(dataset, training, section, cache_content=self.kind))
                    return section

                with runner._inference(building_cache=True):
                    for section in predict_chunks(
                        prefill, rows=count, batch_size=step, device=self.head.device,
                    ):
                        # One ECOC row includes the whole ensemble, even in a sampled fit.
                        width = (len(dataset.ensemble.feature_signs) if dataset.code_rows
                                 else section.stop - section.start)
                        self.max_query_group_size = max(self.max_query_group_size or 0, width)
                        if isinstance(state, SampledFitState):
                            indices.append((len(self.groups),))
                        elif dataset.code_rows:
                            indices.append(
                                tuple(range(len(dataset.ensemble.feature_signs)))
                            )
                        else:
                            indices.append(tuple(range(section.start, section.stop)))
                self.groups.append(groups)
                self.member_ids.append(indices)
            return part

        self.state = self._map_members(state, store)
        parts = state.members if isinstance(state, SampledFitState) else (state,)
        self.member_features = tuple(
            len(signs) for part in parts for signs in part.dataset.ensemble.feature_signs
        )

    @staticmethod
    def _map_members(state, apply):
        if isinstance(state, SampledFitState):
            return replace(
                state, members=tuple(apply(member) for member in state.members)
            )
        return apply(state)

    def predict_tensor(self, x):
        from .tensor_query import predict_tensor

        if not self.groups:
            raise ValueError("Causilo tensor queries require a cached fit")
        frame = self.schema.tensor_query(x).with_categorical_columns(self.schema.categorical)
        return predict_tensor(self, self._frame(frame))

    @with_fused_kernels
    def output(self, x, output_type, levels):
        groups = iter(self.groups)

        def bind(part):
            cache = (
                _QueryGroups(next(groups), self.head.device) if self.groups else None
            )
            return replace(part, runner=self.make_runner(part.dataset), caches=cache)

        state = self._map_members(self.state, bind)
        return predict_context(
            self, state, self._frame(x), output_type=output_type, levels=levels
        )

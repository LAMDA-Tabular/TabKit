"""Causilo 1.0 release ensemble and group-wise cache staging."""

from dataclasses import replace

import numpy as np
import torch
from torch.utils._pytree import register_dataclass

from .._causilo_shared.modeling import CausiloTable
from .._causilo_shared.tensor_query import classify, encode_columns, normalize, regression_means, restore
from ...modeling_outputs import fitted_tensor_output
from ...member_cache import MemberBatchCache, iter_member_batches
from ...preprocessing.ensemble import member_ranges
from .data.dataset import PreparedDataset
from .._causilo_shared.ecoc import ECOCCodec
from .execution.batched import BatchItem, batched_predictions, pack_cache
from .execution.runner import ModelCache, ModelRunner
from .nn.cache import BlockCache
from .outputs import (
    classification_probabilities,
    reduce_regression_output,
    regression_predictions,
    select_regression_output,
)

for container in (ModelCache, BlockCache):
    register_dataclass(container)


class CausiloContext(CausiloTable):
    @property
    def device_queries(self):
        return bool(self.groups) and self.codec is None

    def fit(self, frame, y, cache, stream_from_cpu, *, retain_preprocessing=True):
        head, config = self.head, self.head.config
        capacity = head.network.config.outputs
        dataset = PreparedDataset.prepare(
            frame,
            y,
            task=config.task,
            n_estimators=config.num_estimators, member_transforms=config.member_transforms,
            retain_preprocessing=retain_preprocessing,
            random_state=config.seed,
            class_permutation_size=capacity,
        )
        self.datasets = (dataset,)
        self.codec = None
        if config.task == "classification":
            self.classes = dataset.target_encoder.classes_
            if len(self.classes) > capacity:
                self.codec = ECOCCodec(len(self.classes), capacity, config.seed)
                self.datasets = tuple(
                    replace(dataset, targets=row)
                    for row in self.codec.encode(dataset.targets)
                )
        self.member_features = tuple(len(m.feature_order) for m in dataset.members)
        if cache:
            runner = ModelRunner(head.network)

            def tensor(array):
                return torch.as_tensor(
                    np.ascontiguousarray(array), device=head.device, dtype=torch.float32
                )[None]

            def encode(data, member):
                return runner.build_cache(
                    tensor(data.training_table(member.normalization)[:, member.feature_order]),
                    tensor(data.targets_for(member)),
                    cache_content=self.kind,
                )

            for data in self.datasets:
                groups = MemberBatchCache(stream_from_cpu=stream_from_cpu)
                members = data.members_by_normalization()
                indices = tuple(member_ranges(members, config.member_batch_size))
                groups.build(indices, lambda batch: tuple(encode(data, members[i]) for i in batch))
                self.groups.append(groups)
                self.member_ids.append(indices)

    @property
    def max_query_group_size(self):
        return max((len(group) for groups in self.member_ids for group in groups), default=None)

    def predict_tensor(self, x):
        x = self.schema.tensor_query(x)
        if not self.groups:
            raise ValueError("Causilo tensor queries require a cached fit")
        if self.codec is not None:
            raise NotImplementedError("Causilo tensor queries require a native class head")
        dataset = self.datasets[0]
        enc = dataset.encoder
        device = self.head.device
        values = encode_columns(
            x, enc.continuous, enc.categories, enc.encoder, device
        )[:, enc.retained]
        views = {name: normalize(values, transform)
                 for name, transform in dataset.normalizers.items()}
        runner = ModelRunner(self.head.network)
        members = dataset.members_by_normalization()
        predictions = []
        for indices, states in iter_member_batches(
            self.member_ids[0], cache=self.groups[0], device=device
        ):
            query = torch.stack([
                views[members[i].normalization][:, members[i].feature_order] for i in indices
            ])
            if len(indices) > 1:
                size = self.head.network.config.group_size
                query = torch.nn.functional.pad(query, (0, -query.shape[-1] % size))
                cache = pack_cache(states, query.shape[-1] // size, len(dataset.features))
            else:
                cache = states[0]
            results = runner.predict_cached(query, cache)
            for i, result in zip(indices, results, strict=True):
                member = members[i]
                if member.class_order is not None:
                    predictions.append(result[:, member.class_order])
                else:
                    predictions.append(reduce_regression_output(result, "mean"))
        outputs = torch.stack(predictions)
        policy = self.head.config.postprocessing
        if self.head.task == "classification":
            return classify(outputs, self.classes, policy)
        means = restore(outputs, dataset.target_encoder)
        return fitted_tensor_output(regression_means(means, policy), None)

    def output(self, x, output_type, levels):
        views = self.datasets[0].query_tables(x)

        def execute(code, data):
            members = data.members_by_normalization()

            batches = (
                self.member_ids[code] if self.groups else
                member_ranges(members, self.head.config.member_batch_size)
            )
            cache = self.groups[code] if self.groups else None
            results = []
            for indices, states in iter_member_batches(
                batches, cache=cache, device=self.head.device
            ):
                if states is None:
                    states = (None,) * len(indices)
                items = [
                    BatchItem(
                        key=(code, i),
                        fitted=data,
                        member=members[i],
                        transformed=views,
                        cache=state,
                        output_type=output_type,
                    )
                    for i, state in zip(indices, states, strict=True)
                ]
                results.extend(
                    (item.member, value)
                    for item, value in batched_predictions(
                        self.head.network, items, self.head.device
                    )
                )
            if self.head.config.task == "classification":
                return classification_probabilities(results, self.head.config.postprocessing)
            grid = regression_predictions(
                (value for _, value in results), data.target_encoder, self.head.config.postprocessing
            )
            return select_regression_output(grid, output_type, levels)

        outputs = (execute(code, data) for code, data in enumerate(self.datasets))
        return (
            self.codec.decode_rows(outputs) if self.codec is not None else next(outputs)
        )

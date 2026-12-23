# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Fitted, context-only table transforms for the Kumo-Tabular v1.0.1 weights.

Adapted from NVIDIA structured-data-models (Apache-2.0). The order of draws
on the device generator is part of the checkpoint's ensemble recipe.
"""

from dataclasses import dataclass

import torch
from torch import nn

from ...preprocessing.columns import InputColumns, query_frame, varying_columns
from ...preprocessing.context import member_context_indices
from ...preprocessing.ecoc import draw_codebook
# Keep the original Member import path for fitted v1 tables.
from ...preprocessing.ensemble import EncodedMember as Member
from ...preprocessing.ensemble import class_shift_offsets, draw_signs, fit_feature_orders
from ...preprocessing.sklearn import OrdinalFrameEncoder
from ...preprocessing.targets import StandardizedTarget, support_targets
from ...preprocessing.transforms import NumericalViews, fit_numerical
from ...processing_config import PostprocessingConfig, PreprocessingConfig
from ...task import TabSchema
from .configuration_kumo import REGRESSION_OUTPUT


_CLASSIFICATION = PostprocessingConfig()
_REGRESSION = PostprocessingConfig(**REGRESSION_OUTPUT)


@dataclass
class SampledSupport:
    """Only held until the support forward. Query rows always follow the full support."""

    labels: torch.Tensor
    indices: tuple[torch.Tensor, ...]

    def for_member(self, index, inputs):
        rows = self.indices[index]

        def select(values):
            history = values.index_select(0, rows)
            if len(values) == len(self.labels):
                return history
            return torch.cat((history, values[len(self.labels):]))

        return tuple(map(select, inputs)), self.labels.index_select(0, rows)


class KumoRecipe(nn.Module):
    def __init__(self, x, y, categorical_columns, config, device):
        super().__init__()
        preprocessing = config.preprocessing or PreprocessingConfig()
        schema, frame = TabSchema.fit(
            x,
            categorical_columns,
            preserve_tensor=True,
        )
        self.input_encoder, frame = OrdinalFrameEncoder.fit_optional(
            frame, schema, preprocessing
        )
        if self.input_encoder is not None:
            schema, frame = TabSchema.fit(frame, (), preserve_tensor=True)
        self.columns = InputColumns(schema, frame, device)
        numeric, categorical = self.columns(frame, device)
        generator = torch.Generator(device=device).manual_seed(config.seed)
        size = config.num_estimators
        # Target transforms draw first, followed by feature flips and Latin permutations.
        self.classes, target = support_targets(y, len(frame), config.task, device)
        # Kumo aligns members to the full vocabulary, even when a random
        # permutation omits a rare class. Keep the upstream draw order intact.
        labels = None
        if (
            self.classes is not None and len(frame) > config.max_context
            and config.context_sampling == "independent"
        ):
            labels = target.cpu().numpy()
        samples = member_context_indices(
            len(frame), size, max_context=config.max_context, seed=config.seed,
            labels=labels, strategy=config.context_sampling,
        )
        if samples is not None:
            samples = tuple(torch.as_tensor(rows, device=device) for rows in samples)
        if config.task == "classification":
            nclass = len(self.classes)
            offsets = class_shift_offsets(nclass, size, device=device, generator=generator)
        else:
            if samples is None:
                self.target = StandardizedTarget(target)
                target = self.target(target)
            offsets = [
                draw_signs(1, like=target, generator=generator) for _ in range(size)
            ]

        self.register_buffer("numeric_index", varying_columns(numeric))
        self.register_buffer("categorical_index", varying_columns(categorical))
        numeric = numeric.index_select(-1, self.numeric_index)
        categorical = categorical.index_select(-1, self.categorical_index)
        # Generated count columns use numerical Fourier features.
        is_cat = torch.cat(
            (
                torch.zeros(numeric.size(1), device=device, dtype=torch.bool),
                self.categorical_index >= len(self.columns.count_indices),
            )
        )
        self.members = nn.ModuleList()
        self.postprocessing = config.postprocessing
        if samples is None:
            numbers = NumericalViews(preprocessing, size, seed=config.seed).fit(numeric)
            categories = NumericalViews(preprocessing, size, seed=config.seed).fit(categorical)
        for i in range(size):
            if samples is None:
                member = Member(i, numbers.view_ids[i])
                member.numeric = numbers.for_member(i)
                member.categorical = categories.for_member(i)
            else:
                # Share the table schema and column codes. Fit numerical statistics
                # and regression scaling on this member's own rows only.
                member = Member(i, i)
                transform = preprocessing.for_member(i)
                for name, values in (("numeric", numeric), ("categorical", categorical)):
                    selected = values.index_select(0, samples[i])
                    setattr(member, name, fit_numerical(selected, transform, preprocessing, seed=config.seed))
                if self.classes is None:
                    member.target = StandardizedTarget(target.index_select(0, samples[i]))
            member.register_buffer(
                "sign", draw_signs(numeric.size(1), like=numeric, generator=generator)
            )
            member.register_buffer("offset", offsets[i])
            self.members.append(member)
        fit_feature_orders(
            self.members, [is_cat] * size, method=config.feature_shuffle,
            max_features=config.max_features, generator=generator,
        )
        for member in self.members:
            codebook = None
            if self.classes is not None and nclass > 10:
                codebook = draw_codebook(nclass, device, generator)
            member.register_buffer("codebook", codebook)
        if samples is not None:
            target = SampledSupport(target, samples)
        self._context_inputs = numeric, categorical, target

    def take_context(self):
        inputs = self._context_inputs
        del self._context_inputs
        return inputs

    @property
    def post(self):
        return self.postprocessing or (_REGRESSION if self.classes is None else _CLASSIFICATION)

    def query(self, x, *, tensor=False):
        frame = query_frame(x, self.columns.schema, self.input_encoder, tensor=tensor)
        num, cat = self.columns(frame, self.numeric_index.device)
        return num.index_select(-1, self.numeric_index), cat.index_select(
            -1, self.categorical_index
        )

    def targets(self, member, y):
        if self.classes is None:
            return (member.target(y) if hasattr(member, "target") else y) * member.offset
        return member.shift_targets(y, len(self.classes))

    def scores(self, member, output):
        if self.classes is None:
            scaler = member.target if hasattr(member, "target") else self.target
            original = scaler.inverse_transform(output * member.offset)
            return original.sort(dim=-1).values
        n = len(self.classes)
        if member.codebook is not None:
            mapping = member.codebook[:, None, :]
            scores = output.log_softmax(-1).gather(
                -1, mapping.expand(-1, output.size(-2), -1)
            )
            active = mapping != 9
            output = scores.masked_fill(~active, 0).sum(0) / active.sum(0)
        # SDM stacks class columns in the first member's order for the reduction.
        return member.align_scores(output, n, reference=self.members[0])

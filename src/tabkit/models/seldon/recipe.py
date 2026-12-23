# Copyright (c) 2026 Neuralk-AI and NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Seldon ensemble views fitted on the labelled context and reused for queries."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch import nn

from ...postprocessing import pool_member_scores
from ...preprocessing.columns import InputColumns, query_frame, varying_columns
from ...preprocessing.context import member_context_indices
from ...preprocessing.ecoc import draw_codebook
from ...preprocessing.ensemble import EncodedMember, draw_signs, fit_feature_orders
from ...preprocessing.numerical import DEFAULT_NUMERICAL_TRANSFORMS
from ...preprocessing.sklearn import OrdinalFrameEncoder
from ...preprocessing.targets import StandardizedTarget
from ...preprocessing.transforms import NumericalTransform, fit_numerical
from ...processing_config import PostprocessingConfig, PreprocessingConfig
from ...tab_tensor import TabTensor
from ...task import TabSchema, context_labels, regression_targets
from .inference import categorical_columns


@dataclass(kw_only=True)
class SeldonRecipe:
    """Settings for the released ensemble. Override numerical_view for a custom fitted transform."""

    max_features: int = 500
    standardize_eps: float = 1e-6
    clip_value: float = 100.0
    rank_gaussian_knots: int = 8192
    clip_sigma: float = 4.0
    category_count_min_cardinality: int = 50
    transforms: tuple[str, ...] = DEFAULT_NUMERICAL_TRANSFORMS
    half_shuffle: bool = False
    flip_sign: bool = True
    feature_shuffle: str | None = "latin"
    class_shift: bool = True
    average_logits: bool = True
    softmax_temperature: float = 1.0
    trim_fraction: float = 0.2
    preprocessing: PreprocessingConfig | None = None
    postprocessing: PostprocessingConfig | None = None

    seed: int | None = None

    def __post_init__(self):
        if self.max_features <= 0:
            raise ValueError("max_features must be positive")
        if not self.transforms or set(self.transforms) - set(
            DEFAULT_NUMERICAL_TRANSFORMS
        ):
            raise ValueError(
                f"Unknown Seldon numerical transforms: {self.transforms!r}"
            )

    def output_defaults(self):
        return {
            "temperature": self.softmax_temperature,
            "average_logits": self.average_logits,
            "trim_fraction": self.trim_fraction,
        }

    def numerical_view(self, x, member, seed):
        if self.preprocessing is not None:
            return fit_numerical(
                x,
                self.preprocessing.for_member(member),
                self.preprocessing,
                seed=seed if self.seed is None else self.seed,
            )
        return NumericalTransform(
            x,
            self.transforms[member % len(self.transforms)],
            outlier_threshold=self.clip_sigma,
            standardize_eps=self.standardize_eps,
            clip_value=self.clip_value,
            rank_gaussian_knots=self.rank_gaussian_knots,
        )

    def fit(self, x, y, categorical, config, device, max_classes):
        return FittedRecipe(self, x, y, categorical, config, device, max_classes)


def _signed_features(frame):
    # The released input format first converts unsigned pandas columns to signed
    # integers, including wrapping UInt64 values before fitting vocabularies.
    unsigned = {
        col: "Int64" if isinstance(dt, pd.api.extensions.ExtensionDtype) else "int64"
        for col, dt in frame.dtypes.items()
        if pd.api.types.is_unsigned_integer_dtype(dt)
    }
    return frame.astype(unsigned) if unsigned else frame


class Member(EncodedMember):
    def __setstate__(self, state):
        super().__setstate__(state)
        if "input_id" in self.__dict__:
            self.view_id = self.__dict__.pop("input_id")
        # Fitted v1 tables predate the shared encoded member.
        if "numerical" in self._modules:
            self.numeric = self._modules.pop("numerical")
        if "mask" in self._buffers:
            self.register_buffer("categorical_mask", self._buffers.pop("mask"))

    def shuffle_codes(self, x):
        if not self.permutations:
            return x
        codes = x[:, -len(self.permutations) :].long()
        # Slot zero retains the missing/unseen code; count columns keep their values.
        shuffled = [
            getattr(self, name)[col + 1]
            for name, col in zip(self.permutations, codes.T, strict=True)
        ]
        return torch.cat(
            (x[:, : x.size(1) - len(shuffled)], torch.stack(shuffled, -1)), -1
        )

    def features(self, numeric, categorical):
        return super().features(
            numeric.index_select(-1, self.num_index),
            self.shuffle_codes(categorical).index_select(-1, self.cat_index),
        )


class FittedRecipe(nn.Module):
    def __init__(self, settings, x, y, categorical, config, device, max_classes):
        super().__init__()
        column_schema, frame = self._feature_schema(
            x, categorical, settings.preprocessing
        )
        count = config.num_estimators
        generator = torch.Generator(device=device).manual_seed(config.seed)
        labels = None
        if len(frame) > config.max_context_size and config.task == "classification":
            _, labels = np.unique(context_labels(y, len(frame)), return_inverse=True)
        indices = member_context_indices(
            len(frame), count, max_context=config.max_context_size, seed=config.seed,
            labels=labels, strategy=config.context_sampling,
        ) or (slice(None),)

        self.columns = nn.ModuleList()
        inputs = []
        for idx in indices:
            sample = getattr(frame, "iloc", frame)[idx]
            columns = InputColumns(
                column_schema,
                sample,
                device,
                count_min_cardinality=settings.category_count_min_cardinality,
            )
            self.columns.append(columns)
            inputs.append(columns(sample, device))
        self.members = nn.ModuleList(Member(i, 0 if len(indices) == 1 else i) for i in range(count))
        self.post = settings.postprocessing or PostprocessingConfig(**settings.output_defaults())
        # All target draws precede feature draws on the same device generator.
        targets = self._fit_targets(
            y, len(frame), config, indices, settings.class_shift, device, generator
        )
        self._fit_features(inputs, settings, config, device, generator, max_classes)
        self._support = inputs, targets

    def _fit_targets(
        self, y, row_count, config, indices, class_shift, device, generator
    ):
        self.classes = self.bounds = None
        if config.task == "classification":
            self.classes, target = np.unique(
                context_labels(y, row_count), return_inverse=True
            )
        else:
            target = regression_targets(y, row_count)
            if config.clip_margin is not None:
                low, high, m = target.min(), target.max(), config.clip_margin
                self.bounds = ((1 + m) * low - m * high, (1 + m) * high - m * low)

        targets, offsets = [], {}
        for i, member in enumerate(self.members):
            labels = torch.as_tensor(target[indices[member.view_id]], device=device)
            if self.classes is not None:
                values, codes = labels.unique(sorted=True, return_inverse=True)
                n = len(values)
                if class_shift and n > 1:
                    if n not in offsets or not len(offsets[n]):
                        offsets[n] = torch.randperm(
                            n, generator=generator, device=device
                        )
                    shift, offsets[n] = offsets[n][0], offsets[n][1:]
                    codes = (codes - shift) % n
                    values = values[(torch.arange(n, device=device) + shift) % n]
                member.set_class_order(values)
                member.class_set = tuple(sorted(values.tolist()))
                targets.append(codes)
            else:
                member.class_set = None
                labels = labels.float()
                sign = draw_signs(1, like=labels, generator=generator)
                member.target = StandardizedTarget(labels, sign=sign)
                targets.append(member.target(labels))

        return targets

    def _fit_features(self, inputs, settings, config, device, generator, max_classes):
        for i, member in enumerate(self.members):
            numeric = inputs[member.view_id][0]
            member.register_buffer("num_index", varying_columns(numeric))
            kept = numeric.index_select(-1, member.num_index)
            member.numeric = settings.numerical_view(kept, i, config.seed)
            sign = (
                draw_signs(kept.size(1), like=kept, generator=generator)
                if settings.flip_sign
                else kept.new_ones(kept.size(1))
            )
            member.register_buffer("sign", sign)

        masks = []
        for i, member in enumerate(self.members):
            columns = self.columns[member.view_id]
            cat = inputs[member.view_id][1]
            member.permutations = []
            if settings.half_shuffle and i >= (len(self.members) + 1) // 2:
                for j, vocab in enumerate(columns.vocabs.values()):
                    perm = (
                        torch.randperm(len(vocab), generator=generator, device=device)
                        if len(vocab) > 1
                        else torch.arange(len(vocab), device=device)
                    )
                    name = f"category_order_{j}"
                    member.register_buffer(
                        name, torch.cat((perm.new_tensor([-1]), perm))
                    )
                    member.permutations.append(name)
            cat = member.shuffle_codes(cat)
            member.register_buffer("cat_index", varying_columns(cat))
            member.categorical = settings.numerical_view(
                cat.index_select(-1, member.cat_index), i, config.seed
            )
            masks.append(
                torch.cat(
                    (
                        torch.zeros_like(member.num_index, dtype=torch.bool),
                        member.cat_index >= len(columns.count_indices),
                    )
                )
            )

        fit_feature_orders(
            self.members, masks, method=settings.feature_shuffle or "none",
            max_features=settings.max_features, generator=generator,
        )
        for member in self.members:
            book = None
            if self.classes is not None and len(member.class_set) > max_classes:
                book = draw_codebook(
                    len(member.class_set), device, generator, max_classes=max_classes
                )
            member.register_buffer("codebook", book)

    def _feature_schema(self, x, categorical, preprocessing):
        schema, frame = TabSchema.fit(
            x,
            categorical,
            preserve_tensor=True,
        )
        self.schema = schema
        self.input_encoder, frame = OrdinalFrameEncoder.fit_optional(
            frame, schema, preprocessing
        )
        self.input_width = frame.shape[1]
        if self.input_encoder is not None:
            selected = ()
            if isinstance(frame, TabTensor):
                self.feature_names = frame.columns
                return TabSchema(frame.columns, True, selected), frame
        else:
            selected = (
                categorical_columns(frame)
                if categorical is None
                else schema.categorical
            )
            if isinstance(frame, TabTensor):
                self.feature_names = schema.columns
                return TabSchema(schema.columns, schema.named, selected), frame
            # The released head consumes only numeric and categorical blocks.
            datetimes = [
                col
                for col, dt in frame.dtypes.items()
                if pd.api.types.is_datetime64_any_dtype(dt)
                or isinstance(dt, pd.PeriodDtype)
            ]
            frame = frame.drop(columns=[c for c in datetimes if c not in selected])
            selected = tuple(c for c in selected if c in frame)
        frame = _signed_features(frame)
        column_schema, frame = TabSchema.fit(frame, selected)
        self.feature_names = column_schema.columns
        return column_schema, frame

    def take_support(self):
        inputs, targets = self._support
        del self._support
        return [
            (member.features(*inputs[member.view_id]), y)
            for member, y in zip(self.members, targets, strict=True)
        ]

    def query(self, x, device, *, tensor=False):
        frame = query_frame(x, self.schema, self.input_encoder, tensor=tensor)
        if isinstance(frame, TabTensor):
            frame = frame.select_columns(self.feature_names)
        else:
            frame = _signed_features(frame.loc[:, list(self.feature_names)])
        return [col(frame, device) for col in self.columns]

    def scores(self, member, output):
        if self.classes is None:
            return member.target.inverse_transform(output).sort(-1).values
        first = self.members[0]
        if member.class_set != first.class_set:
            raise ValueError(
                "Seldon ensemble members must observe the same target classes to pool their scores"
            )
        return member.align_scores(output, len(self.classes), reference=first)

    def aggregate(self, outputs):
        scores = [self.scores(m, out) for m, out in zip(self.members, outputs, strict=True)]
        pooled = pool_member_scores(
            torch.stack(scores), self.post, classes=self.classes, reference=self.members[0]
        )
        return pooled if self.bounds is None else pooled.clamp(*self.bounds)

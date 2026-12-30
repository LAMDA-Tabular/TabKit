"""Prepare Causilo 1.5 contexts and their execution runners."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from ....preprocessing.context import explicit_member_rows, member_context_indices, validate_context_limit
from ....tab_tensor import TabTensor
from ..data.dataset import PreparedDataset, prepare_inputs, take_rows
from ..data.encoding import fit_sampling_columns
from ..data.ensemble import regression_trim
from ..nn.model_config import NATIVE_CLASSES
from .direct import EnsembleRunner


if TYPE_CHECKING:
    from ..processing_causilo_v1_5 import CausiloV15Context as Engine
    from .cache import ContextCache


@dataclass(frozen=True)
class FitState:
    """Prepared context, execution runner, and reusable caches."""

    dataset: PreparedDataset
    runner: EnsembleRunner | None
    # Native caches follow ensemble order. ECOC stores one entry per code row.
    caches: tuple[ContextCache, ...] | None


@dataclass(frozen=True)
class SampledFitState:
    """One prepared context and cache per independently sampled member."""

    members: tuple[FitState, ...]
    trim_count: int
    target_limits: tuple[float, float] | None

    @property
    def dataset(self) -> PreparedDataset:
        # All members have the same input schema and fitted class order.
        return self.members[0].dataset


ContextState = FitState | SampledFitState


def prepare_state(
    engine: Engine, table, targets, *, n_estimators, retain_preprocessing,
    random_state, sample_count, max_context,
) -> ContextState:
    """Fit preprocessing before loading the selected checkpoint and building caches."""
    limit = validate_context_limit(max_context)
    classification = engine.task == "classification"
    table, labels, frequencies = prepare_inputs(table, targets, sample_count, classification)
    policy = engine.head.config.postprocessing
    trim_fraction = policy.trim_fraction if policy is not None and not classification else None
    options = {
        "task": engine.task,
        "view_cycle": engine.head.config.member_view_indices,
        "trim_fraction": trim_fraction,
        "n_estimators": n_estimators,
        "random_state": random_state,
        "retain_preprocessing": retain_preprocessing,
    }
    if not explicit_member_rows() and (limit is None or len(labels) <= limit):
        dataset = PreparedDataset.from_inputs(table, labels, frequencies, **options)
        return FitState(dataset, None, None)

    fit_seed = random_state
    if fit_seed is None:
        fit_seed = int(np.random.SeedSequence().generate_state(1, dtype=np.uint64)[0])
    encoded_labels = None
    member_count = n_estimators
    if classification:
        classes, encoded_labels = np.unique(labels, return_inverse=True)
        if limit is not None and limit < len(classes):
            raise ValueError("max_context must be at least the number of observed classes.")
        if len(classes) > NATIVE_CLASSES:
            member_count = 1
    else:
        labels = labels.astype(np.float64, copy=False)
        if not np.isfinite(labels).all():
            raise ValueError("Targets must be finite")
    if not isinstance(table, (pd.DataFrame, TabTensor)):
        table = np.asarray(table)
    feature_layout = fit_sampling_columns(table, frequencies)
    trim_count = 0 if classification else regression_trim(member_count, trim_fraction)
    lower, upper = np.inf, -np.inf
    datasets = []
    samples = member_context_indices(
        len(labels), member_count, max_context=limit, seed=fit_seed,
        labels=encoded_labels, strategy=engine.head.config.context_sampling,
    )
    for index, rows in enumerate(samples):
        sampled_labels = labels[rows]
        if trim_count:
            lower = min(lower, float(sampled_labels.min()))
            upper = max(upper, float(sampled_labels.max()))
        counts = None if frequencies is None else frequencies[rows]
        if counts is not None and (counts == 1).all():
            counts = None
        datasets.append(PreparedDataset.from_inputs(
            take_rows(table, rows), sampled_labels, counts,
            **(options | {"random_state": fit_seed}),
            member_index=index if member_count > 1 else None, feature_layout=feature_layout,
        ))

    if member_count == 1:
        dataset = datasets[0]
        return FitState(dataset, None, None)
    members = tuple(FitState(dataset, None, None) for dataset in datasets)
    return SampledFitState(members, trim_count, (lower, upper) if trim_count else None)

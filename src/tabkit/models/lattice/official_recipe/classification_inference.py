"""Aggregate Lattice-style classification members on the execution device."""

from __future__ import annotations

import warnings

import numpy as np
import torch

from ....batching import batch_capacity, predict_chunks, query_window_budget
from ....callbacks import observe_members, requesting_logits, retain_logits
from ....postprocessing import (
    align_class_logits,
    decode_class_mean,
    mean_members,
    normalize_member_probabilities,
)
from .adaptive_batching import predict


def aggregate_scores(outputs, shuffles, *, average_logits, temperature, reducer=None):
    """Align member probabilities or logits and reduce on the execution device."""
    aligned = align_class_logits(outputs, shuffles)
    if not average_logits and requesting_logits():
        retain_logits(aligned)
        aligned = (aligned.float() / temperature).softmax(-1)
    observe_members(aligned, "logits" if average_logits else "probabilities")
    if reducer is None:
        pooled = aligned.mean(dim=0, dtype=torch.float32)
    else:
        pooled = mean_members(aligned.float(), reducer=reducer, kind=None)
        if not average_logits:
            pooled = normalize_member_probabilities(pooled)
    return decode_class_mean(
        pooled,
        average_logits=average_logits,
        temperature=temperature,
    )


@torch.inference_mode()
def _predict_chunk(estimator, X):
    cached = estimator.model_kv_cache_ is not None
    data = estimator._ensemble_data(X, mode="test" if cached else "both")
    for key, values in data:
        outputs = predict(
            estimator,
            values[0],
            y=None if cached else values[1],
            shuffles=None
            if cached
            else estimator.ensemble_generator_.feature_shuffles_[key],
            masks=estimator._ensemble_cat_masks(key),
            cache=estimator.model_kv_cache_[key] if cached else None,
        )
        scores = aggregate_scores(
            outputs,
            estimator.ensemble_generator_.class_shuffles_[key],
            average_logits=estimator.average_logits,
            reducer=estimator.member_reducer,
            temperature=estimator.softmax_temperature_,
        )
        return scores.cpu().numpy()
    raise RuntimeError("Lattice ensemble is empty")


def predict_lattice(estimator, X):
    rows = len(X)
    if estimator.device_.type == "cuda":
        # Bound member outputs plus transformed feature views. Internal forward
        # batching separately reserves memory for activations and cache staging.
        bytes_per_row = (
            estimator.n_estimators * estimator.n_classes_ * 4 * 4
            + min(2 * X.shape[1], 500) * (estimator.n_estimators + 8) * 8
        )
        rows = batch_capacity(
            rows, bytes_per_row, query_window_budget(estimator.device_)
        )
    results = list(
        predict_chunks(
            lambda part: _predict_chunk(estimator, X[part]),
            rows=len(X),
            batch_size=rows,
            device=estimator.device_,
            on_retry=lambda size: warnings.warn(
                f"Lattice probability aggregation OOM: query_rows={size}",
                RuntimeWarning,
            ),
        )
    )
    return results[0] if len(results) == 1 else np.concatenate(results, axis=0)

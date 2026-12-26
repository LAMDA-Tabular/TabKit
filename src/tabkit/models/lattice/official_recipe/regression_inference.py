"""Device-side quantile reduction for Lattice-style regression ensembles."""

from __future__ import annotations

import warnings

import numpy as np
import torch

from ....batching import (
    batch_capacity,
    predict_chunks,
    query_window_budget,
    request_batch_rows,
)
from ....postprocessing import mean_members
from .adaptive_batching import predict


def aggregate_quantiles(
    quantiles, signs, scale, mean, *, trim_fraction=0.2, reducer=None
):
    """Invert each member's target transform, then sort and trim like SDM."""
    quantiles = quantiles.float()
    quantiles = (
        quantiles * torch.as_tensor(signs, device=quantiles.device)[:, None, None]
    )
    quantiles = quantiles * float(scale) + float(mean)
    quantiles = quantiles.sort(dim=-1).values
    return mean_members(quantiles, trim_fraction, reducer=reducer, kind="quantiles")


def quantile_outputs(model, quantiles, levels):
    """Compute the point estimate and only decode quantiles on request."""
    results = {"mean": quantiles.mean(dim=-1).float().cpu().numpy()}
    if levels is not None:
        dist = model.quantile_dist(quantiles)
        results["quantiles"] = (
            dist.icdf(quantiles.new_tensor(levels)).float().cpu().numpy()
        )
    return results


@torch.inference_mode()
def _predict_chunk(estimator, X, levels):
    cached = estimator.model_kv_cache_ is not None
    data = estimator._ensemble_data(X, mode="test" if cached else "both")
    for key, values in data:
        quantiles = predict(
            estimator,
            values[0],
            y=None if cached else values[1],
            masks=estimator._ensemble_cat_masks(key),
            cache=estimator.model_kv_cache_[key] if cached else None,
        )
        size = request_batch_rows() or quantiles.shape[1]
        parts = []
        for start in range(0, quantiles.shape[1], size):
            reduced = aggregate_quantiles(
                quantiles[:, start : start + size],
                estimator.ensemble_generator_.target_signs_,
                estimator.y_scaler_.scale_[0],
                estimator.y_scaler_.mean_[0],
                trim_fraction=estimator.trim_fraction,
                reducer=estimator.member_reducer,
            )
            parts.append(quantile_outputs(estimator.model_, reduced, levels))
        if len(parts) == 1:
            return parts[0]
        return {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}
    raise RuntimeError("Lattice ensemble is empty")


def predict_lattice(estimator, X, *, levels=None):
    rows = len(X)
    if estimator.device_.type == "cuda":
        # Reserve space for all members plus sorting/concatenation temporaries.
        bytes_per_row = estimator.n_estimators * estimator.model_.num_quantiles * 4 * 8
        rows = batch_capacity(
            rows, bytes_per_row, query_window_budget(estimator.device_)
        )
    parts = list(
        predict_chunks(
            lambda part: _predict_chunk(estimator, X[part], levels),
            rows=len(X),
            batch_size=rows,
            device=estimator.device_,
            on_retry=lambda size: warnings.warn(
                f"Lattice quantile aggregation OOM: query_rows={size}", RuntimeWarning
            ),
        )
    )
    result = (
        parts[0]
        if len(parts) == 1
        else {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}
    )
    return result["mean"] if levels is None else result

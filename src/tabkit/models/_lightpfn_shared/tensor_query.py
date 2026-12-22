"""Replay fitted LightPFN members with gradients through continuous query columns."""

import torch

from ...batching import forward_query_batches
from ...modeling_outputs import fitted_tensor_output
from ...postprocessing import classification_probabilities, mean_members
from ...preprocessing.columns import ordinal_matrix
from ...processing_config import PostprocessingConfig
from .regression import TAUS


def encode_query(frame, engine):
    """Align category IDs and high-offset numbers before the float32 projection."""
    columns = frame.columns
    vocab = {columns[i]: levels for i, levels in engine.categories_.items()}
    origins = getattr(engine, "column_origins_", {})
    if any(kind != "offset" for kind, _ in origins.values()):
        raise NotImplementedError("Encode dates before requesting tensor predictions")
    offsets = {columns[i]: origin for i, (_, origin) in origins.items()}
    values = ordinal_matrix(frame, vocab, dtype=torch.float32, offsets=offsets)
    values = values.to(engine._tensor_device())
    if hasattr(engine, "column_origins_"):
        values = values.masked_fill(torch.isinf(values), torch.nan)
    cols = getattr(engine, "_active_cols_", None)
    return values if cols is None else values[:, cols]


def _original_quantiles(grid, modes, limits):
    lo, hi = limits
    for value, mode in zip(grid, modes, strict=True):
        if mode in ("flip", "nlog"):
            value = -value.flip(-1)
        if mode in ("log", "nlog"):
            value = value.clamp(-700, 700).exp().clamp(max(lo - (hi - lo), 0), hi + (hi - lo))
        yield value


def predict_members(engine, groups, classes):
    """Pool aligned logits or integrate the fitted target views in original units."""
    net = engine._inference_net()
    predict = net.predict_logits if classes is not None else net.predict_quantiles
    predictions = []
    for ctx, query, modes in groups:
        with engine._autocast():
            values = forward_query_batches(query, lambda rows: predict(ctx, rows, engine._chunk_cells()))
            if classes is not None:
                predictions.append(values.float())
            else:
                predictions.extend(_original_quantiles(values, modes, engine.y_range_))
    policy = getattr(engine, "member_policy", None)
    if classes is not None:
        policy = policy or PostprocessingConfig(
            average_logits=engine._average_logits(), temperature=engine.temperature
        )
        scores = classification_probabilities(torch.cat(predictions), policy)
    else:
        policy = policy or PostprocessingConfig()
        grid = mean_members(
            torch.stack(predictions), policy.trim_fraction, reducer=policy.member_reducer,
            kind="quantiles", quantile_levels=TAUS,
        ).sort(dim=-1).values
        if getattr(engine, "_clip_zero_", False):
            grid = grid.clamp_min(0)
        scores = (grid[:, 0] + torch.trapezoid(grid, dim=-1) + grid[:, -1]) * 0.001
    return fitted_tensor_output(scores, classes)

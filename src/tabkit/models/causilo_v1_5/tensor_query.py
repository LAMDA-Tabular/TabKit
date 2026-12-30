"""Differentiable replay of Causilo 1.5's fitted column and target views."""

import torch

from ...batching import QueryWindow, query_windows, request_batch_rows
from ...modeling_outputs import fitted_tensor_output
from ...postprocessing import mean_members
from .._causilo_shared.tensor_query import classify, compress, encode_columns, normalize, restore
from .execution.fit import SampledFitState
from .execution.outputs import MEAN_LEVELS, _MEAN_MASS, _MEAN_WEIGHTS
from .execution.quantiles import regression_stats


def _block_views(block, values):
    if block.center is not None:
        missing = values.isnan()
        safe = values.masked_fill(missing, 0)
        center = values.new_tensor(block.center)
        scale = values.new_tensor(block.scale)
        z = (safe - center) / scale
        for j, offset in block.extreme_offsets:
            z[:, j] = (safe[:, j] * .5 - center[j] * .5) / (scale[j] * .5) - offset
        if block.bounds[0] is not None:
            yield compress(z, *block.bounds[0]).masked_fill(missing, torch.nan).float()
        if block.robust_center is not None:
            z = (z - z.new_tensor(block.robust_center)) / z.new_tensor(block.robust_scale)
            robust = z / torch.hypot(torch.ones_like(z), z / 3)
            yield compress(robust, *block.bounds[1]).masked_fill(missing, torch.nan).float()
    if block.rank_normalizer is not None:
        yield normalize(values, block.rank_normalizer)


def _views(dataset, table, device):
    encoder = dataset.encoder
    x = encode_columns(
        table, encoder.numerical_columns, encoder.categorical_columns, encoder.categorical, device
    )
    ordered = x[:, dataset.columns.order]
    for start, stop in dataset.columns.ties:
        ordered[:, start:stop] = ordered[:, start:stop].sort(dim=1).values
    blocks = dataset.normalizer.blocks
    parts = ordered.split([block.width for block in blocks], dim=1)
    views = [tuple(_block_views(block, part)) for block, part in zip(blocks, parts, strict=True)]
    return [torch.cat(group, dim=1) for group in zip(*views, strict=True)]


def _predict_groups(context, dataset, cache, table):
    if dataset.codec is not None:
        raise NotImplementedError("Causilo tensor queries require a native class head")
    device = context.head.device
    runner = context.make_runner(dataset)
    views = _views(dataset, table, device)
    plan = dataset.ensemble
    start = 0
    for group in cache.iter_on(device):
        stop = start + group.context_shape[0]
        signs = views[0].new_tensor(plan.feature_signs[start:stop])
        batches = QueryWindow(0, len(table), request_batch_rows() or len(table))
        results = []
        for batch in batches:
            rows = torch.stack([views[i][batch] for i in plan.feature_views[start:stop]])
            results.append(runner.predict_tensor(rows * signs[:, None], group))
        result = torch.cat(results, dim=1) if len(results) > 1 else results[0]
        if plan.class_permutations is not None:
            order = torch.as_tensor(plan.class_permutations[start:stop], device=device, dtype=torch.long)
            result = result.gather(-1, order[:, None, :].expand(-1, result.size(1), -1))
        yield result
        start = stop


def predict_tensor(context, table):
    batch = request_batch_rows()
    if not batch or len(table) <= batch:
        return _window(context, table)
    # Bound the scratch space for the member logits or full quantile grids.
    width = context.model.prediction.head.output.out_features
    windows = query_windows(
        len(table), batch, bytes_per_row=4 * (width * len(context.member_features) + 8 * table.shape[1]),
        device=context.head.device,
    )
    scores = torch.cat([_window(context, table[w.span]).scores for w in windows])
    return fitted_tensor_output(scores, getattr(context, "classes", None))


def _window(context, table):
    state = context.state
    sampled = isinstance(state, SampledFitState)
    parts = state.members if sampled else (state,)
    trim = state.trim_count if sampled else state.dataset.ensemble.trim_count
    limits = state.target_limits if sampled else state.dataset.target_limits
    policy = context.head.config.postprocessing
    outputs = []
    for part, cache in zip(parts, context.groups, strict=True):
        dataset = part.dataset
        raw = torch.cat(list(_predict_groups(context, dataset, cache, table)))
        if context.task == "classification":
            outputs.append(raw)
            continue
        signs = raw.new_tensor(dataset.ensemble.target_signs)[:, None]
        if limits is None:
            values = regression_stats(raw, "mean", None) * signs
        else:
            values = regression_stats(raw, "quantiles", MEAN_LEVELS.tolist())
            values = torch.where(signs[..., None] < 0, -values.flip(-1), values)
        scaler = dataset.target_preprocessor.encoder_
        outputs.append(restore(values, scaler) if sampled else values.double())
    members = torch.cat(outputs)
    if context.task == "classification":
        return classify(members, context.classes, policy)
    kind = "quantiles" if limits is not None else "mean"
    combined = mean_members(
        members, trim / len(members), reducer=policy.member_reducer if policy else None,
        kind=kind if sampled else "standardized_" + kind,
        quantile_levels=MEAN_LEVELS if limits is not None else None,
    )
    if not sampled:
        combined = restore(combined, state.dataset.target_preprocessor.encoder_)
    if limits is not None:
        lower = combined[:, 0].clamp_max(float(limits[0]))
        upper = combined[:, -1].clamp_min(float(limits[1]))
        combined = (combined @ combined.new_tensor(_MEAN_WEIGHTS)
                    + (lower * _MEAN_MASS[0] + upper * _MEAN_MASS[-1]) * .5)
    return fitted_tensor_output(combined, None)

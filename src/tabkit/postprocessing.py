# Copyright (c) 2025, Soda team @ Inria. BSD-3-Clause. See models/tabicl_v2/LICENSE-TabICL.txt.
"""Ensemble reduction and quantile-grid decoding shared by tabular models."""

from dataclasses import replace

import numpy as np
import torch
from torch import nn

from .callbacks import observe_members, observing_members, requesting_logits, retain_logits


_MEMBER_REDUCERS = {}
_OUTPUT_TRANSFORMS = {}


def _check_registration(registry, name, function):
    if not isinstance(name, str) or not name.strip() or name.strip() != name:
        raise ValueError("A registered name must be a nonempty, stripped string")
    if not callable(function):
        raise TypeError(f"{name!r} must be callable")
    if name in registry:
        raise ValueError(f"{name!r} is already registered")


def register_member_reducer(name, function):
    """Register a function taking aligned torch tensors [members, rows, ...] to [rows, ...]."""
    _check_registration(_MEMBER_REDUCERS, name, function)
    _MEMBER_REDUCERS[name] = function


def member_reducers():
    """Return the names of registered member reducers. None keeps the built-in pooling."""
    return tuple(sorted(_MEMBER_REDUCERS))


def register_output_transform(name, function, *, tensor_input=False):
    """Register a row-wise function(values, *, kind).

    With tensor_input=True the same Torch function runs on ordinary predictions
    and differentiable queries. Otherwise it receives a NumPy array.
    """
    _check_registration(_OUTPUT_TRANSFORMS, name, function)
    if not isinstance(tensor_input, bool):
        raise TypeError("tensor_input must be a boolean")
    _OUTPUT_TRANSFORMS[name] = (function, tensor_input)


def output_transforms():
    return tuple(sorted(_OUTPUT_TRANSFORMS))


def _lookup(registry, name, option):
    if not isinstance(name, str) or name not in registry:
        raise ValueError(
            f"Unknown {option} {name!r}. Register it before loading this configuration."
        )
    return registry[name]


def validate_output_transform(name):
    """Validate a serializable transform name at each public configuration entry."""
    if name is not None:
        for step in name if isinstance(name, (tuple, list)) else (name,):
            _lookup(_OUTPUT_TRANSFORMS, step, "output_transform")


def tensor_output_steps(names):
    """Check whether a configured chain accepts differentiable predictions."""
    return all(_lookup(_OUTPUT_TRANSFORMS, step, "output_transform")[1] for step in names)


def transform_prediction(prediction, name):
    """Transform decoded table outputs once, preserving class and quantile metadata."""
    from .modeling_outputs import TabModelOutput
    from .processors import checked_tensor_result
    from .task import ClassificationPrediction, RegressionPrediction

    if isinstance(name, (tuple, list)):
        for step in name:
            prediction = transform_prediction(prediction, step)
        return prediction
    transform, tensor_input = _lookup(_OUTPUT_TRANSFORMS, name, "output_transform")

    def apply_tensor(values, kind):
        if not tensor_input:
            raise NotImplementedError(f"output_transform {name!r} needs tensor_input=True for predict_tensor")
        label = f"output_transform {name!r}"
        result = checked_tensor_result(values, transform(values.clone(), kind=kind), label)
        if kind == "probabilities":
            sums = result.sum(-1)
            if (result < 0).any() or not torch.allclose(sums, torch.ones_like(sums), atol=1e-6):
                raise ValueError(f"{label} must return normalized probabilities")
        return result

    if isinstance(prediction, TabModelOutput):
        return replace(prediction, scores=apply_tensor(prediction.scores, prediction.kind))

    def apply(values, kind):
        values = np.asarray(values)
        if len(values) == 0:
            return values
        if tensor_input:
            with torch.no_grad():
                result = apply_tensor(torch.as_tensor(values), kind)
                return (result.float() if result.dtype == torch.bfloat16 else result).numpy()
        result = np.asarray(transform(values.copy(), kind=kind))
        if result.shape != values.shape or not np.issubdtype(result.dtype, np.floating):
            raise ValueError(
                f"output_transform {name!r} must return floating {kind} of shape {values.shape}"
            )
        if not np.isfinite(result).all():
            raise ValueError(f"output_transform {name!r} returned non-finite {kind}")
        if kind == "probabilities" and (
            (result < 0).any() or not np.allclose(result.sum(-1), 1, atol=1e-6)
        ):
            raise ValueError(
                f"output_transform {name!r} must return normalized probabilities"
            )
        return result

    if isinstance(prediction, ClassificationPrediction):
        return ClassificationPrediction(
            apply(prediction.probabilities, "probabilities"), prediction.classes
        )
    if isinstance(prediction, RegressionPrediction):
        return RegressionPrediction(
            apply(prediction.mean, "mean"),
            apply(prediction.quantiles, "quantiles"),
            prediction.levels,
        )
    return apply(prediction, "mean")


def _reduce_members(values, reducer):
    function = _lookup(_MEMBER_REDUCERS, reducer, "member_reducer")
    if not isinstance(values, torch.Tensor):
        groups = list(values)
        if not groups:
            raise ValueError("At least one ensemble member is required")
        values = torch.cat(groups)
    if not len(values):
        raise ValueError("At least one ensemble member is required")
    result = function(values)
    if (
        not isinstance(result, torch.Tensor)
        or result.shape != values.shape[1:]
        or result.dtype != values.dtype
        or result.device != values.device
    ):
        raise ValueError(
            f"member_reducer {reducer!r} must remove only the member axis "
            "and preserve dtype and device"
        )
    if not torch.isfinite(result).all():
        raise ValueError(f"member_reducer {reducer!r} returned non-finite values")
    return result


class QuantileToDistribution(nn.Module):
    def __init__(self, num_quantiles, tails="exponential"):
        super().__init__()
        self.tails = tails
        # Meta-initialized models cannot restore a non-persistent grid from the checkpoint.
        levels = torch.linspace(0, 1, num_quantiles + 2, device="cpu")[1:-1]
        self.register_buffer("levels", levels, persistent=False)

    def forward(self, output):
        return QuantileDistribution(
            output.sort(-1).values,
            self.levels.to(output),
            getattr(self, "tails", "exponential"),
        )


class QuantileDistribution:
    def __init__(self, quantiles, levels, tails="exponential"):
        self.quantiles = quantiles
        self.levels = levels
        self.tails = tails

    @staticmethod
    def _tail_scale(values, log_levels):
        centered = log_levels - log_levels.mean()
        cov = ((values - values.mean(-1, keepdim=True)) * centered).mean(
            -1, keepdim=True
        )
        return (cov / centered.square().mean().clamp_min(1e-6)).abs().clamp(0.01, 100)

    def icdf(self, alpha):
        q, levels = self.quantiles, self.levels
        if self.tails == "error" and ((alpha < levels[0]) | (alpha > levels[-1])).any():
            raise ValueError("Requested quantile level lies outside the model grid")
        if len(levels) == 1:
            return (
                q[..., 0] if alpha.ndim == 0 else q.expand(*q.shape[:-1], alpha.numel())
            )
        index = (torch.searchsorted(levels, alpha, right=True) - 1).clamp(
            0, len(levels) - 2
        )
        weight = (
            (alpha - levels[index])
            / (levels[index + 1] - levels[index]).clamp_min(1e-6)
        ).clamp(0, 1)
        result = q[..., index] + weight * (q[..., index + 1] - q[..., index])
        if self.tails != "exponential":
            return result
        k = max(1, min(20, len(levels) // 4))
        log_left = levels[:k].clamp_min(1e-6).log()
        log_right = (1 - levels[-k:]).clamp_min(1e-6).log()
        left = self._tail_scale(q[..., :k], log_left)
        right = -self._tail_scale(q[..., -k:], log_right)
        lo = left * alpha.clamp_min(1e-6).log() + (q[..., :1] - left * log_left[0])
        hi = right * (1 - alpha).clamp_min(1e-6).log() + (
            q[..., -1:] - right * log_right[-1]
        )
        if alpha.ndim == 0:
            lo, hi = lo.squeeze(-1), hi.squeeze(-1)
        return torch.where(
            alpha < levels[0], lo, torch.where(alpha > levels[-1], hi, result)
        )


def mean_members(
    values, trim_fraction=0.0, *, reducer=None, kind="regression", align=None, quantile_levels=None
):
    """Reduce the member axis of a tensor or iterable of tensor groups."""
    if kind and observing_members():
        if isinstance(values, torch.Tensor):
            observe_members(values, kind, align=align, quantile_levels=quantile_levels)
        else:
            values = list(values)
            if values:
                observe_members(
                    torch.cat(values), kind, align=align, quantile_levels=quantile_levels
                )
    if reducer is not None:
        return _reduce_members(values, reducer)
    if not isinstance(values, torch.Tensor):
        if trim_fraction:
            values = torch.cat(list(values))
        else:
            total = None
            count = 0
            for group in values:
                group_sum = group.sum(0)
                total = group_sum if total is None else total.add_(group_sum)
                count += len(group)
            if not count:
                raise ValueError("At least one ensemble member is required")
            return total.div_(count)
    cut = int(len(values) * trim_fraction)
    if cut:
        values = values.sort(dim=0).values[cut:-cut]
    return values.mean(0)


def mean_array_members(
    members, trim_fraction=0.0, *, reducer=None, kind="regression", quantile_levels=None
):
    """Pool aligned NumPy predictions in member order at their original precision."""
    if trim_fraction or reducer is not None:
        return mean_members(
            torch.from_numpy(np.stack(list(members))),
            trim_fraction,
            reducer=reducer,
            kind=kind,
            quantile_levels=quantile_levels,
        ).numpy()
    if kind and observing_members():
        members = list(members)
        observe_members(members, kind, quantile_levels=quantile_levels)
    iterator = iter(members)
    first = next(iterator, None)
    if first is None:
        raise ValueError("At least one ensemble member is required")
    total = first.copy()
    count = 1
    for count, member in enumerate(iterator, start=2):
        total += member
    total /= count
    return total


def numpy_softmax(logits, temperature=1.0, *, axis=-1):
    scaled = logits / temperature
    exp = np.exp(scaled - scaled.max(axis=axis, keepdims=True))
    exp /= exp.sum(axis=axis, keepdims=True)
    return exp


def numpy_classification_probabilities(logits, policy):
    """Pool aligned [member, row, class] logits on the host, in their original dtype."""
    if policy.member_reducer is not None:
        return classification_probabilities(
            torch.as_tensor(np.asarray(logits)), policy
        ).numpy()
    if policy.average_logits:
        observe_members(logits, "logits")
        return numpy_softmax(np.mean(logits, axis=0), policy.temperature)
    retain_logits(logits)
    probs = numpy_softmax(np.asarray(logits), policy.temperature)
    observe_members(probs, "probabilities")
    return np.mean(probs, axis=0)


def mean_aligned_class_scores(groups, *, reducer=None, average_logits=True):
    """Stream NumPy members in recipe order, preserving the output dtype."""
    aligned = (
        scores if order is None else scores[..., order]
        for orders, batch in groups
        for order, scores in zip(orders, batch, strict=True)
    )
    return mean_array_members(
        aligned, reducer=reducer, kind="logits" if average_logits else "probabilities"
    )


def mean_inverse_transformed_members(groups, scaler):
    """Undo the fitted scalar transform before averaging each requested statistic."""
    outputs = {}
    for name, batches in groups.items():
        values = np.concatenate(batches, axis=0)
        restored = scaler.inverse_transform(values.reshape(-1, 1))
        outputs[name] = restored.reshape(values.shape).mean(axis=0)
    return next(iter(outputs.values())) if len(outputs) == 1 else outputs


def align_class_logits(logits, class_orders):
    """Restore each member's class positions before pooling [members, rows, classes]."""
    if not isinstance(class_orders, torch.Tensor):
        if any(order is None for order in class_orders):
            identity = np.arange(logits.size(-1))
            class_orders = [
                identity if order is None else order for order in class_orders
            ]
        class_orders = np.asarray(class_orders)
    orders = torch.as_tensor(class_orders, device=logits.device, dtype=torch.long)
    if orders.ndim != 2 or orders.size(0) != logits.size(0):
        raise ValueError("Expected one class order per ensemble member")
    return logits.gather(-1, orders[:, None].expand(-1, logits.size(1), -1))


def normalize_probabilities(values):
    """Renormalize after pooling, clipping or casting, on the original device."""
    if isinstance(values, torch.Tensor):
        return values / values.sum(dim=-1, keepdim=True)
    return values / values.sum(axis=-1, keepdims=True)


def decode_class_mean(mean, *, average_logits, temperature, return_logits=False):
    """Decode an aligned mean of logits or of already normalized member probabilities."""
    tensor = isinstance(mean, torch.Tensor)
    if average_logits:
        if return_logits:
            return mean
        mean = (
            (mean / temperature).softmax(-1)
            if tensor
            else numpy_softmax(mean, temperature)
        )
    probs = normalize_probabilities(mean)
    if not return_logits:
        return probs
    if tensor:
        return probs.clamp_min(torch.finfo(probs.dtype).tiny).log()
    return np.log(np.clip(probs, np.finfo(probs.dtype).tiny, None))


def pool_member_scores(scores, config, *, classes, reference=None):
    """Reduce aligned member scores after undoing each member's target transform.

    Classification uses global class columns unless a reference member is
    provided. Regression members predict either a scalar or a quantile grid.
    """
    if classes is not None:
        if reference is None:
            return classification_probabilities(scores, config)
        return pool_class_scores(scores, config, reference=reference, nclasses=len(classes))
    return mean_members(
        scores, config.trim_fraction, reducer=config.member_reducer,
        kind="mean" if scores.ndim == 2 else "quantiles",
    )


def pool_class_scores(logits, config, *, reference, nclasses):
    """Pool logits in the reference member's order, exposing global class columns."""
    def restore(values):
        return reference.restore_scores(values, nclasses)

    return restore(classification_probabilities(logits, config, align=restore))


def classification_probabilities(logits, config, *, align=None):
    """Pool aligned [members, rows, classes] logits, optionally streamed in groups."""

    if not config.average_logits and requesting_logits():
        if not isinstance(logits, torch.Tensor):
            logits = torch.cat(list(logits))
        retain_logits(logits, align)

    def softmax(x):
        return (x if config.temperature == 1 else x / config.temperature).softmax(-1)

    if config.average_logits:
        return softmax(
            mean_members(
                logits, reducer=config.member_reducer, kind="logits", align=align
            )
        )
    groups = (
        softmax(logits)
        if isinstance(logits, torch.Tensor)
        else (softmax(g) for g in logits)
    )
    pooled = mean_members(
        groups, reducer=config.member_reducer, kind="probabilities", align=align
    )
    if config.member_reducer is not None:
        return normalize_member_probabilities(pooled)
    return pooled


def repool_logits(
    logits, classes, processing, *, temperature, average_logits, member_reducer, group_size=None,
):
    """Decode saved member logits using the fitted recipe and class order."""
    from .modeling_outputs import align_fitted_classes
    from .processing_config import PostprocessingConfig
    from .task import ClassificationPrediction

    scores = np.asarray(logits)
    if (
        scores.ndim not in (2, 3) or scores.shape[-1] != len(classes)
        or not scores.size or scores.dtype.kind not in "fiu"
    ):
        raise ValueError("Expected nonempty logits [members, rows, classes] or [rows, classes]")
    if scores.ndim == 2:
        scores = scores[None]
    if np.isnan(scores).any() or np.isposinf(scores).any() or np.isneginf(scores).all(-1).any():
        raise ValueError("Logits require finite scores or -inf for absent classes")
    defaults = processing["output"]
    policy = PostprocessingConfig(
        temperature=defaults["temperature"] if temperature is None else temperature,
        average_logits=defaults["average_logits"] if average_logits is None else average_logits,
        member_reducer=defaults["member_reducer"] if member_reducer is None else member_reducer,
    )
    # Missing fitted classes are represented by -inf in every member.
    keep = ~np.isneginf(scores).all((0, 1))
    if not keep.all():
        scores = scores[..., keep]
    values = torch.from_numpy(np.ascontiguousarray(scores, dtype=np.float64))
    with torch.no_grad():
        if group_size is None or len(values) <= group_size:
            probabilities = classification_probabilities(values, policy).numpy()
        else:
            if len(values) % group_size:
                raise ValueError("Logits must cover complete ensemble groups")
            groups = [classification_probabilities(group, policy) for group in values.split(group_size)]
            probabilities = torch.stack(groups).mean(0).numpy()
    if not np.isfinite(probabilities).all():
        raise ValueError("No common finite class scores for this reduction")
    result = ClassificationPrediction(probabilities, classes[keep])
    result = transform_prediction(result, processing["output_steps"])
    return align_fitted_classes(result.probabilities, np.flatnonzero(keep), len(keep))


def normalize_member_probabilities(scores):
    """Allow nonnegative relative class mass from a custom reducer."""
    if isinstance(scores, torch.Tensor):
        invalid = (scores < 0).any() or (scores.sum(-1) <= 0).any()
    else:
        invalid = (scores < 0).any() or (scores.sum(axis=-1) <= 0).any()
    if invalid:
        raise ValueError(
            "member_reducer must return nonnegative probabilities with positive row sums"
        )
    return normalize_probabilities(scores)


def quantile_statistics(dist, output_type, alphas):
    raw_quantiles = dist.quantiles  # dist ensures that quantiles are monotonic

    output_type = [output_type] if isinstance(output_type, str) else output_type
    results = {}

    if "mean" in output_type:
        results["mean"] = raw_quantiles.mean(dim=-1)
    if "variance" in output_type:
        results["variance"] = raw_quantiles.var(dim=-1)
    if "median" in output_type:
        results["median"] = dist.icdf(
            alpha=torch.tensor(
                0.5, device=raw_quantiles.device, dtype=raw_quantiles.dtype
            )
        )
    if "quantiles" in output_type:
        if alphas is None:
            alphas = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
        results["quantiles"] = dist.icdf(
            alpha=torch.tensor(
                alphas, device=raw_quantiles.device, dtype=raw_quantiles.dtype
            )
        )
    if "raw_quantiles" in output_type:
        results["raw_quantiles"] = raw_quantiles

    if len(output_type) == 1:
        return results[output_type[0]]

    return results


def bar_statistics(logits, borders, levels):
    """Mean and inverse CDF of the piecewise-uniform bars with half-normal tails."""
    borders = borders.float()
    widths = borders.diff()
    probs = logits.float().softmax(-1)
    centers = (borders[1:] + borders[:-1]) / 2
    half_normal = torch.distributions.HalfNormal(borders.new_tensor(1.0))
    scale = widths[[0, -1]] / half_normal.icdf(borders.new_tensor(0.5))
    centers[0] = borders[1] - scale[0] * half_normal.mean
    centers[-1] = borders[-2] + scale[1] * half_normal.mean
    mean = (probs * centers).sum(-1)
    if len(levels) == 0:
        return mean.unsqueeze(-1)
    cdf = probs.cumsum(-1)
    previous = torch.nn.functional.pad(cdf[..., :-1], (1, 0))
    q = borders.new_tensor(levels).expand(*mean.shape, -1).contiguous()
    idx = torch.searchsorted(cdf.contiguous(), q).clamp_max(len(widths) - 1)
    fraction = (
        (q - previous.gather(-1, idx))
        / probs.gather(-1, idx).clamp_min(torch.finfo(probs.dtype).tiny)
    ).clamp(0, 1)
    values = borders[idx] + fraction * widths[idx]
    values = torch.where(
        idx == 0, borders[1] - scale[0] * half_normal.icdf(1 - fraction), values
    )
    values = torch.where(
        idx == len(widths) - 1,
        borders[-2] + scale[1] * half_normal.icdf(fraction),
        values,
    )
    return torch.cat((mean.unsqueeze(-1), values), -1)

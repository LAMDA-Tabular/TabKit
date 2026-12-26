# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Fit a reusable numerical view on a two-dimensional context tensor."""

from dataclasses import replace

import numpy as np
import torch
from torch import nn

from .numerical import (
    DEFAULT_NUMERICAL_TRANSFORMS,
    apply_rank_gaussian,
    fit_rank_gaussian,
    robust_scaling,
    scale_values,
    sigma_bounds,
    sigma_clip,
    soft_clip,
    standardization,
)
from .power import apply_power, fit_transform_power

_SKLEARN_NAMES = {"identity": "none", "rank_gaussian": "quantile"}
_TORCH_NAMES = {value: key for key, value in _SKLEARN_NAMES.items()}


class NumericalTransform(nn.Module):
    def __init__(
        self,
        x,
        variant,
        *,
        outlier_threshold=4.0,
        standardize_eps=1e-6,
        clip_value=100.0,
        rank_gaussian_knots=8192,
    ):
        super().__init__()
        self.variant = variant
        self.clip_value = clip_value
        self.width = x.size(-1)
        if not self.width:
            return
        mean, scale = standardization(x, eps=standardize_eps, keepdim=False)
        self.register_buffer("mean", mean)
        self.register_buffer("scale", scale)
        z = self.standardize(x)
        name = self.variant
        if name == "power":
            (power, mean, scale), z = fit_transform_power(z)
            self.register_buffer("power", power)
            self.register_buffer("power_mean", mean.squeeze(-2))
            self.register_buffer("power_scale", scale.squeeze(-2))
        elif name == "robust":
            median, scale = robust_scaling(z)
            self.register_buffer("median", median.squeeze(-2))
            self.register_buffer("iqr", scale.squeeze(-2))
        elif name == "rank_gaussian":
            values, probabilities = fit_rank_gaussian(z, max_knots=rank_gaussian_knots)
            self.register_buffer("rank_values", values)
            self.register_buffer("rank_probabilities", probabilities)
        if name != "power":
            z = self.transform_variant(z)
        lower, upper = sigma_bounds(z, outlier_threshold)
        self.register_buffer("lower", lower.squeeze(-2))
        self.register_buffer("upper", upper.squeeze(-2))

    def standardize(self, x):
        z = scale_values(x, self.mean.to(x.device), self.scale.to(x.device))
        return z.clamp(-self.clip_value, self.clip_value)

    def transform_variant(self, z):
        name = self.variant
        if name == "power":
            return apply_power(
                z, self.power.to(z.device), self.power_mean.to(z.device), self.power_scale.to(z.device)
            )
        if name == "robust":
            median, iqr = self.median.to(z.device), self.iqr.to(z.device)
            return soft_clip(scale_values(z, median, iqr), 3.0)
        if name == "rank_gaussian":
            return apply_rank_gaussian(z, self.rank_values.to(z.device), self.rank_probabilities.to(z.device))
        return z

    def forward(self, x):
        if not self.width:
            return x
        # Do not send missing positions through a nonlinear backward pass.
        missing = x.isnan() if x.requires_grad and torch.is_grad_enabled() else None
        if missing is not None:
            x = x.masked_fill(missing, 0)
        z = self.transform_variant(self.standardize(x))
        z = sigma_clip(z, self.lower.to(z.device), self.upper.to(z.device))
        return z.masked_fill(missing, torch.nan) if missing is not None else z


class SklearnNumericalTransform(nn.Module):
    """CPU sklearn fit with context-mean imputation for nonfinite tensor entries."""

    def __init__(self, x, method, threshold, seed):
        super().__init__()
        from .sklearn import PreprocessingPipeline

        self.width = x.size(-1)
        if not self.width:
            return
        a = x.detach().cpu().double().numpy()
        valid = np.isfinite(a)
        self.fill = np.where(valid, a, 0).sum(0) / valid.sum(0).clip(min=1)
        name = _SKLEARN_NAMES.get(method, method)
        self.pipeline = PreprocessingPipeline(name, threshold, seed).fit(
            np.where(valid, a, self.fill)
        )
        self.pipeline.X_transformed_ = None

    def forward(self, x):
        if not self.width or not x.size(0):
            return x
        if x.device.type != "cpu" or (torch.is_grad_enabled() and x.requires_grad):
            values = x.double()
            filled = torch.where(values.isfinite(), values, values.new_tensor(self.fill))
            return self.pipeline.transform_tensor(filled).to(x)
        a = x.detach().cpu().double().numpy()
        out = self.pipeline.transform(np.where(np.isfinite(a), a, self.fill))
        return torch.as_tensor(out, device=x.device, dtype=x.dtype)


_CUSTOM_TRANSFORMS = {}


def numerical_transforms():
    return (*DEFAULT_NUMERICAL_TRANSFORMS, *_CUSTOM_TRANSFORMS)


def register_numerical_transform(name, factory):
    """Register factory(context, *, config, seed) returning a fitted torch module."""
    if not isinstance(name, str) or not name or not callable(factory):
        raise ValueError(
            "A numerical transform needs a nonempty name and callable factory"
        )
    if name in numerical_transforms():
        raise ValueError(f"Numerical transform {name!r} is already registered")
    _CUSTOM_TRANSFORMS[name] = factory


def fit_numerical(context, method, config, *, seed=0):
    """The same fitted transform can process context and any number of query batches."""
    if context.ndim != 2 or not context.is_floating_point():
        raise ValueError("Expected a floating [rows, features] context")
    if method not in config.transforms:
        raise ValueError(f"{method!r} is not an enabled transform")
    if method in _CUSTOM_TRANSFORMS:
        view = _CUSTOM_TRANSFORMS[method](context, config=config, seed=seed)
        if not isinstance(view, nn.Module):
            raise TypeError(
                "A numerical transform factory must return a fitted torch module"
            )
        return view
    if config.backend == "sklearn":
        return SklearnNumericalTransform(
            context, method, config.outlier_threshold, seed
        )
    return NumericalTransform(
        context, method, outlier_threshold=config.outlier_threshold
    )


def fit_member_views(config, num_members, fit, *, share_custom):
    """Select one fitted view per member of a single support block."""
    if num_members < 1:
        raise ValueError("At least one member is required")
    keys, views = [], {}
    for i in range(num_members):
        name = config.for_member(i)
        key = name if share_custom or name in DEFAULT_NUMERICAL_TRANSFORMS else (name, i)
        if key not in views:
            views[key] = fit(name)
        keys.append(key)
    return tuple(keys), views


def transform_member_views(views, values, view_ids):
    """Compute each requested view once and restore the requested member order."""
    indices = tuple(view_ids)
    result = {key: views[key](values) for key in dict.fromkeys(indices)}
    return tuple(result[key] for key in indices)


class NumericalViews(nn.Module):
    """Support-fitted numerical processor for a cycle of ensemble members.

    Fit one instance per distinct support block. Repeated built-in views share
    fitted statistics and one transform per call. A custom factory may carry
    member state, so each member gets a separate instance unless share_custom
    is enabled for a recipe with one fitted view per transform name.
    """

    def __init__(self, config, num_members: int, *, seed: int = 0, share_custom: bool = False):
        super().__init__()
        self.config = config
        self.num_members = num_members
        self.seed = seed
        self.share_custom = share_custom

    def fit(self, values: torch.Tensor):
        keys, views = fit_member_views(
            self.config, self.num_members,
            lambda name: fit_numerical(values, name, self.config, seed=self.seed),
            share_custom=self.share_custom,
        )
        self.views = nn.ModuleList(views.values())
        slots = {key: i for i, key in enumerate(views)}
        self.view_ids = tuple(slots[key] for key in keys)
        return self

    def for_member(self, index: int) -> nn.Module:
        """Return a fitted transform for use in a family's own feature pipeline."""
        return self.views[self.view_ids[index]]

    def forward(self, values: torch.Tensor, *, members=None) -> tuple[torch.Tensor, ...]:
        """Apply only requested views, in member order. Treat shared results as read-only."""
        if members is None:
            members = range(self.num_members)
        return transform_member_views(self.views, values, (self.view_ids[i] for i in members))

    def transform(self, values: torch.Tensor, *, members=None) -> tuple[torch.Tensor, ...]:
        return self(values, members=members)


class ArrayNumericalView:
    """Apply a fitted numerical view to arrays or device-backed table batches."""

    def __init__(self, context, method, config, seed):
        tensor_input = isinstance(context, torch.Tensor)
        if tensor_input:
            device = (
                context.device if config.backend == "torch" and method in DEFAULT_NUMERICAL_TRANSFORMS
                else "cpu"
            )
            context = context.detach().to(device=device, dtype=torch.float64).contiguous()
        else:
            context = torch.as_tensor(np.ascontiguousarray(context), dtype=torch.float64)
        self.transformer = fit_numerical(context, method, config, seed=seed)
        features = self.transformer(context)
        self.X_transformed_ = features if tensor_input else features.numpy()

    def transform_tensor(self, query):
        # Replay built-in views on the query device, including sklearn statistics
        # fitted on the host. Custom views retain their host execution contract.
        if isinstance(self.transformer, (NumericalTransform, SklearnNumericalTransform)):
            return self.transformer(query.double())
        return self.transformer(query.to(device="cpu", dtype=torch.float64)).to(query.device)

    def transform(self, query):
        if isinstance(query, torch.Tensor):
            return self.transform_tensor(query)
        tensor = torch.as_tensor(np.ascontiguousarray(query), dtype=torch.float64)
        return self.transformer(tensor).numpy()


def resolve_array_transforms(methods, preprocessing, outlier_threshold):
    """Resolve sklearn release names and the corresponding configurable torch views."""
    threshold = outlier_threshold
    if threshold is None:
        threshold = 4.0 if preprocessing is None else preprocessing.outlier_threshold
    if isinstance(methods, str):
        methods = (methods,)
    if preprocessing is not None and preprocessing.backend == "torch":
        methods = tuple(_TORCH_NAMES.get(name, name) for name in methods)
        return (
            methods,
            threshold,
            replace(preprocessing, transforms=methods, outlier_threshold=threshold),
        )
    return tuple(_SKLEARN_NAMES.get(name, name) for name in methods), threshold, None


def fit_array_views(context, methods, preprocessing, seed, *, release_pipeline=None):
    """Fit one transform per distinct method on support rows, in recipe order."""
    from .sklearn import StandardizedArrayView

    views = {}
    standardized = {}
    for method in dict.fromkeys(methods):
        if preprocessing is not None:
            views[method] = ArrayNumericalView(context, method, preprocessing, seed)
            continue
        if release_pipeline is None:
            raise ValueError("Provide preprocessing or a family transform factory")
        view = release_pipeline(method)
        if isinstance(view, StandardizedArrayView):
            # Local to this fit. Never retain standardized support rows in the estimator.
            key = type(view)
            if key not in standardized:
                standardized[key] = view.standardize_support(context)
            view.fit_standardized(standardized[key])
        else:
            view.fit(context)
        views[method] = view
    return views

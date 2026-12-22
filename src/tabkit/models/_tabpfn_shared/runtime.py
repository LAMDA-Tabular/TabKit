# Adapted from Prior Labs TabPFN e1a3550 for TabKit. See LICENSE and NOTICE.
"""Execution settings and input standardisation used by the TabPFN networks."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Concatenate, ParamSpec

import torch
from torch.nn import functional as F


@dataclass(frozen=True)
class PerformanceOptions:
    save_peak_memory_factor: int | None = None
    force_recompute_layer: bool = False
    use_chunkwise_inference: bool = True
    enable_torch_compile: bool = False
    kv_cache_dtype: torch.dtype | None = None
    kv_cache_follows_attention_grid: bool = False
    store_icl_repr: bool = False
    kv_cache_on_host: bool | None = None
    kv_cache_per_head: bool = False
    # Explicit per-member formats round the context too. Release formats pack after attention.
    quantize_context: bool = False
    kv_cache_format: str | None = None


class TabPFNCacheMixin:
    """Native row-first cache operations shared by TabPFN-2 and TabPFN-3 generations."""

    def encode_support(self, support, labels, task_type=None, *, performance_options=None):
        _, state = self(
            support, labels, task_type, return_kv_cache=True, performance_options=performance_options
        )
        return state

    def decode_query(self, query, state, *, labels=None, task_type=None, performance_options=None):
        return self(
            query, labels, task_type, kv_cache=state, x_is_test_only=True,
            performance_options=performance_options,
        )


@dataclass(frozen=True)
class EstimatorBatchBudget:
    rows: int
    cells: int

    def row_limit(self, columns):
        """Maximum aggregate rows for members sharing a forward at this width."""
        return min(self.rows, self.cells // max(1, columns))

    def member_limit(self, rows, columns):
        return max(1, self.row_limit(columns) // max(1, rows))


P = ParamSpec("P")


def chunked_evaluate_maybe_inplace(
    f: Callable[Concatenate[torch.Tensor, P], torch.Tensor],
    x: torch.Tensor,
    save_peak_memory_factor: int | None,
    residual: bool,  # noqa: FBT001
    batch_dims: int,
    *args: P.args,
    **kwargs: P.kwargs,
) -> torch.Tensor:
    """Split x along the batch dimension(s), and sequentially evaluate f on the chunks.

    Computes either f(x) or x+f(x), depending on `residual`.
    If `save_peak_memory_factor` is an integer, the result is written in-place to the
    input tensor `x`, and `x` is returned. Otherwise, the result is returned as a new
    tensor.

    This is useful for reducing memory usage in the case where f() creates large tensors
    internally.

    Args:
        f: Function to evaluate.
        x: Input to chunk.
        save_peak_memory_factor: If set, splits x into that many chunks. If None,
            disables chunking.
        residual: Return x + f(x). Otherwise, return f(x).
        batch_dims: Indicates how many of the leading dimensions of x should be treated
            as batch dimensions.
        *args: Passed to f.
        **kwargs: Passed to f.
    """
    if save_peak_memory_factor is None:
        result = f(x.flatten(0, batch_dims - 1), *args, **kwargs).view(x.shape)
        return x + result if residual else result

    msg = "Gradients cannot be tracked save_peak_memory_factor is not None."
    assert not x.requires_grad, msg

    # The in-place write-back below only works if `x.flatten(...)` returns a view of
    # `x` rather than a copy, which requires the flattened leading dims to be
    # contiguous. For a non-contiguous `x`, `flatten` silently returns a copy, the
    # per-chunk in-place writes land in that copy, and `return x` would hand back the
    # unmodified input (a silent no-op). Guard against this here: `.contiguous()` is a
    # no-op (returns `x` unchanged) when `x` is already contiguous, so callers that
    # pass contiguous tensors pay nothing.
    x = x.contiguous()

    x_flat_batch = x.flatten(0, batch_dims - 1)
    split_size = (
        x_flat_batch.shape[0] + save_peak_memory_factor - 1
    ) // save_peak_memory_factor
    for x_chunk in torch.split(x_flat_batch, split_size):
        if residual:
            x_chunk.add_(f(x_chunk, *args, **kwargs))
        else:
            x_chunk[:] = f(x_chunk, *args, **kwargs)

    return x


def pad_rows_with_nan(x: torch.Tensor, num_rows: int) -> torch.Tensor:
    """Append NaN rows to ``x`` along its first dimension.

    Args:
        x: Tensor whose first dimension indexes rows.
        num_rows: Number of rows in the output. Must be at least ``x.shape[0]``.

    Returns:
        ``x`` followed by ``num_rows - x.shape[0]`` rows filled with NaN.
    """
    num_pad_rows = num_rows - x.shape[0]
    if x.device.type == "mps":
        # Avoid F.pad on MPS, which corrupts inputs with >= 2**16 rows (see the
        # module docstring). Building the NaN rows separately gives the same result.
        nan_rows = x.new_full((num_pad_rows, *x.shape[1:]), float("nan"))
        return torch.cat([x, nan_rows])
    # F.pad lists pad widths from the last dimension backwards, so only the final
    # pair (the first dimension) is non-zero.
    pad = (0, 0) * (x.ndim - 1) + (0, num_pad_rows)
    return F.pad(x, pad, value=float("nan"))


def torch_nanmean(
    x: torch.Tensor,
    axis: int = 0,
    *,
    include_inf: bool = False,
) -> torch.Tensor:
    """Compute the mean of a tensor over a given dimension, ignoring NaNs.

    Args:
        x: The input tensor.
        axis: The dimension to reduce.
        include_inf: If True, treat infinity as NaN for the purpose of the calculation.

    Returns:
        The mean of the input tensor, ignoring NaNs.
    """
    nan_mask = ~x.isfinite() if include_inf else x.isnan()

    num_valid = torch.where(
        nan_mask,
        torch.zeros_like(x),
        torch.ones_like(x),
    ).sum(dim=axis)
    value_sum = torch.where(nan_mask, torch.zeros_like(x), x).sum(dim=axis)

    return value_sum / num_valid.clamp(min=1.0)


def torch_nanstd(x: torch.Tensor, axis: int = 0) -> torch.Tensor:
    """Compute standard deviation of a tensor over a given dimension, ignoring NaNs.

    Args:
        x: The input tensor.
        axis: The dimension to reduce.

    Returns:
        The standard deviation of the input tensor, ignoring NaNs.
    """
    nan_mask = torch.isnan(x)
    num_valid = torch.where(
        nan_mask,
        torch.zeros_like(x),
        torch.ones_like(x),
    ).sum(dim=axis)
    value_sum = torch.where(nan_mask, torch.zeros_like(x), x).sum(dim=axis)

    mean = value_sum / num_valid.clamp(min=1.0)

    # Broadcast mean back to original shape for subtraction
    mean_broadcast = mean.unsqueeze(axis).expand_as(x)

    # Compute sum of squared differences, ignoring NaNs
    sq_diff = torch.where(
        nan_mask,
        torch.zeros_like(x),
        torch.square(x - mean_broadcast),
    ).sum(dim=axis)

    # Use correction (N-1) to match sklearn's behavior
    variance = sq_diff / (num_valid - 1).clamp(min=1.0)

    return torch.sqrt(variance)


class TorchStandardScaler:
    """Standard scaler for PyTorch tensors with NaN handling.

    Similar to sklearn's StandardScaler but without any implicit state.
    The state is returned explicitly.
    """

    def fit(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Compute the mean and standard deviation over the first dimension.

        Args:
            x: Input tensor with shape [T, ...] where T is the number of rows.

        Returns:
            Cache dictionary with the cache for the transform step.
        """
        mean = torch_nanmean(x, axis=0)
        std = torch_nanstd(x, axis=0)

        # Handle constant features (std=0) by setting std to 1
        std = torch.where(std == 0, torch.ones_like(std), std)

        if x.shape[0] == 1:
            std = torch.ones_like(std)

        return {"mean": mean, "std": std}

    def transform(
        self,
        x: torch.Tensor,
        fitted_cache: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """Apply the fitted scaling to the data.

        Args:
            x: Input tensor to transform.
            fitted_cache: Cache returned by fit.

        Returns:
            Scaled tensor with mean 0 and std 1.
        """
        if "mean" not in fitted_cache or "std" not in fitted_cache:
            raise ValueError("Invalid fitted cache. Must contain 'mean' and 'std'.")

        mean = fitted_cache["mean"]
        std = fitted_cache["std"]
        x = (x - mean) / (std + torch.finfo(std.dtype).eps)

        # Clip very large values
        return torch.clip(x, min=-100, max=100)


def is_oom_error(e: Exception) -> bool:
    """Return True if *e* is a GPU out-of-memory error (CUDA or MPS)."""
    return isinstance(e, torch.OutOfMemoryError) or (
        isinstance(e, RuntimeError) and "out of memory" in str(e).lower()
    )

# Adapted from Prior Labs TabPFN e1a3550. See LICENSE and NOTICE.
#  Copyright (c) Prior Labs GmbH 2026.
"""Distributions over binned (bucketed) continuous targets and related utilities."""

from __future__ import annotations

from typing import Any
from typing_extensions import override

import torch
from torch import nn


def _common_dtype(*tensors: torch.Tensor) -> torch.dtype:
    """The widest dtype among `tensors`, so float64 borders keep float64 results."""
    dtype = tensors[0].dtype
    for tensor in tensors[1:]:
        dtype = torch.promote_types(dtype, tensor.dtype)
    return dtype


def expected_value(logits: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
    """Softmax-weighted sum of `values`, in the wider of the two dtypes.

    The softmax runs in that dtype too, so the weights sum to 1 to that dtype's
    precision however far `values` lie from zero.
    """
    dtype = _common_dtype(logits, values)
    p = torch.softmax(logits.to(dtype), -1)
    return p @ values.to(device=logits.device, dtype=dtype)


class BarDistribution(nn.Module):
    """Distribution over buckets."""

    def __init__(self, borders: torch.Tensor, *, ignore_nan_targets: bool = True):
        """Loss for a distribution over bars. The bars are defined by the borders.
        The loss is the negative log density of the distribution. The density is defined
        as a softmax over the logits, where the softmax is scaled by the width of the
        bars. This means that the density is 0 outside of the borders and the density
        is 1 on the borders.

        Args:
            borders:
                Here borders should start with min and end with max, where all values
                lie in (min,max) and are sorted
            ignore_nan_targets:
                if `True`, nan targets will be ignored,
                if `False`, an error will be raised.
        """
        super().__init__()
        assert len(borders.shape) == 1
        borders = borders.contiguous()
        self.register_buffer("borders", borders)
        full_width = self.bucket_widths.sum()

        assert (1 - (full_width / (self.borders[-1] - self.borders[0]))).abs() < 1e-2, (
            f"diff: {full_width - (self.borders[-1] - self.borders[0])} with"
            f" {full_width} {self.borders[-1]} {self.borders[0]}"
        )

        # This also allows size zero buckets
        assert (self.bucket_widths >= 0.0).all(), "Please provide sorted borders!"

        self.ignore_nan_targets = ignore_nan_targets
        self.to(borders.device)

    @property
    def bucket_widths(self) -> torch.Tensor:
        """Width of each bucket."""
        return self.borders[1:] - self.borders[:-1]

    @property
    def num_bars(self) -> int:
        """Number of buckets (bars) in the distribution."""
        return len(self.borders) - 1

    def cdf(self, logits: torch.Tensor, ys: torch.Tensor) -> torch.Tensor:
        """Calculates the cdf of the distribution described by the logits.
        The cdf is scaled by the width of the bars.

        Args:
            logits:
                tensor of shape (batch_size, ..., num_bars) with the logits describing
                the distribution
            ys:
                tensor of shape (batch_size, ..., n_ys to eval) or (n_ys to eval)
                with the targets.
        """
        if len(ys.shape) < len(logits.shape) and len(ys.shape) == 1:
            # bring new borders to the same dim as logits up to the last dim
            ys = ys.repeat((*logits.shape[:-1], 1))
        else:
            assert ys.shape[:-1] == logits.shape[:-1], (
                f"ys.shape: {ys.shape} logits.shape: {logits.shape}"
            )
        probs = torch.softmax(logits, dim=-1)
        buckets_of_ys = self.map_to_bucket_idx(ys).clamp(0, self.num_bars - 1)

        prob_so_far = torch.cumsum(probs, dim=-1) - probs
        prob_left_of_bucket = prob_so_far.gather(-1, buckets_of_ys)

        share_of_bucket_left = (
            (ys - self.borders[buckets_of_ys]) / self.bucket_widths[buckets_of_ys]
        ).clamp(0.0, 1.0)
        prob_in_bucket = probs.gather(-1, buckets_of_ys) * share_of_bucket_left

        prob_left_of_ys = prob_left_of_bucket + prob_in_bucket

        # just to fix numerical inaccuracies, if we had *exact* computation above we
        # would not need the following:
        prob_left_of_ys[ys <= self.borders[0]] = 0.0
        prob_left_of_ys[ys >= self.borders[-1]] = 1.0
        assert not torch.isnan(prob_left_of_ys).any()

        return prob_left_of_ys.clip(0.0, 1.0)

    def map_to_bucket_idx(self, y: torch.Tensor) -> torch.Tensor:
        """Map each target value to the index of the bucket it falls into."""
        # assert the borders are actually sorted
        assert (self.borders[1:] - self.borders[:-1] >= 0.0).all()
        y = y.to(self.borders.dtype)
        target_sample = torch.searchsorted(self.borders, y) - 1
        target_sample[y == self.borders[0]] = 0
        target_sample[y == self.borders[-1]] = self.num_bars - 1
        return target_sample

    def ignore_init(self, y: torch.Tensor) -> torch.Tensor:
        """Return a mask of NaN targets to ignore, replacing them with a dummy value."""
        ignore_loss_mask = torch.isnan(y)
        if ignore_loss_mask.any() and not self.ignore_nan_targets:
            raise ValueError(f"Found NaN in target {y}")

        # this is just a default value, it will be ignored anyway
        y[ignore_loss_mask] = self.borders[0]
        return ignore_loss_mask

    def compute_scaled_log_probs(self, logits: torch.Tensor) -> torch.Tensor:
        """Compute per-bucket log densities (log-softmax scaled by bucket width)."""
        # this is equivalent to log(p(y)) of the density p
        bucket_log_probs = torch.log_softmax(logits, -1)
        return bucket_log_probs - torch.log(self.bucket_widths)

    def forward(
        self,
        logits: torch.Tensor,
        y: torch.Tensor,
        mean_prediction_logits: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return the negative log density (the loss) of ``y`` under ``logits``."""
        # gives the negative log density (the _loss_),
        # y: T x B, logits: T x B x self.num_bars
        y = y.clone().view(*logits.shape[:-1])  # no trailing one dimension
        ignore_loss_mask = self.ignore_init(y)
        target_sample = self.map_to_bucket_idx(y)
        assert (target_sample >= 0).all()
        assert (target_sample < self.num_bars).all(), (
            f"y {y} not in support set for borders (min_y, max_y) {self.borders}"
        )

        last_dim = logits.shape[-1]
        assert last_dim == self.num_bars, f"{last_dim} v {self.num_bars}"

        scaled_bucket_log_probs = self.compute_scaled_log_probs(logits)

        # T x B
        nll_loss = -scaled_bucket_log_probs.gather(
            -1,
            target_sample[..., None],
        ).squeeze(-1)

        # TODO(eddiebergman): Verify if this is still relevant
        # TO BE REMOVED AFTER BO SUBMISSION
        if mean_prediction_logits is not None:
            nll_loss = torch.cat(
                (nll_loss, self.mean_loss(logits, mean_prediction_logits)),
                0,
            )

        nll_loss[ignore_loss_mask] = 0.0
        return nll_loss

    # TODO(eddiebergman): Verify if this is still relevant
    def mean_loss(
        self,
        logits: torch.Tensor,
        mean_prediction_logits: torch.Tensor,
    ) -> torch.Tensor:  # TO BE REMOVED AFTER BO SUBMISSION
        """Auxiliary loss pulling the mean-prediction logits towards the mean."""
        scaled_mean_log_probs = self.compute_scaled_log_probs(mean_prediction_logits)
        if not self.training:
            pass
        assert len(logits.shape) == 3, len(logits.shape)
        assert len(scaled_mean_log_probs.shape) == 2, len(scaled_mean_log_probs.shape)

        means = self.mean(logits).detach()  # T x B

        # T x B
        target_mean = self.map_to_bucket_idx(means).clamp_(0, self.num_bars - 1)

        # 1 x B
        return -scaled_mean_log_probs.gather(1, target_mean.T).mean(1).unsqueeze(0)

    def bucket_means(self) -> torch.Tensor:
        """The mean of each bucket, the value `mean` weights by its probability."""
        return self.borders[:-1] + self.bucket_widths / 2

    def mean(self, logits: torch.Tensor) -> torch.Tensor:
        """Expected value of the distribution."""
        return expected_value(logits, self.bucket_means())

    def median(self, logits: torch.Tensor) -> torch.Tensor:
        """Median of the distribution."""
        return self.icdf(logits, 0.5)

    # TODO(eddiebergman): Check if still relevant
    def icdf(self, logits: torch.Tensor, left_prob: float) -> torch.Tensor:
        """Implementation of the quantile function
        :param logits: Tensor of any shape, with the last dimension being logits
        :param left_prob: float: The probability mass to the left of the result.
        :return: Position with `left_prob` probability weight to the left.
        """
        probs = logits.softmax(-1)
        cumprobs = torch.cumsum(probs, -1)
        idx = (
            torch.searchsorted(
                cumprobs,
                left_prob * torch.ones(*cumprobs.shape[:-1], 1, device=logits.device),
            )
            .squeeze(-1)
            .clamp(0, cumprobs.shape[-1] - 1)
        )  # this might not do the right for outliers
        cumprobs = torch.cat(
            [torch.zeros(*cumprobs.shape[:-1], 1, device=logits.device), cumprobs],
            -1,
        )

        rest_prob = left_prob - cumprobs.gather(-1, idx[..., None]).squeeze(-1)
        left_border = self.borders[idx]
        right_border = self.borders[idx + 1]
        return left_border + (right_border - left_border) * rest_prob / probs.gather(
            -1,
            idx[..., None],
        ).squeeze(-1)

    def quantile(
        self,
        logits: torch.Tensor,
        center_prob: float = 0.682,
    ) -> torch.Tensor:
        """Lower and upper quantiles bounding the central ``center_prob`` mass."""
        side_probs = (1.0 - center_prob) / 2
        return torch.stack(
            (self.icdf(logits, side_probs), self.icdf(logits, 1.0 - side_probs)),
            -1,
        )

    def mode(self, logits: torch.Tensor) -> torch.Tensor:
        """Mode of the distribution (center of the highest-density bucket)."""
        density = logits.softmax(-1) / self.bucket_widths
        mode_inds = density.argmax(-1)
        bucket_means = self.borders[:-1] + self.bucket_widths / 2
        return bucket_means[mode_inds]

    def mean_of_square(self, logits: torch.Tensor) -> torch.Tensor:
        """Computes E[x^2].

        Args:
            logits: Output of the model.

        Returns:
            mean of square
        """
        left_borders = self.borders[:-1]
        right_borders = self.borders[1:]
        bucket_mean_of_square = (
            left_borders.square()
            + right_borders.square()
            + left_borders * right_borders
        ) / 3.0
        return expected_value(logits, bucket_mean_of_square)

    def variance(self, logits: torch.Tensor) -> torch.Tensor:
        """Variance of the distribution."""
        return self.mean_of_square(logits) - self.mean(logits).square()

    # TODO: Move into standalone module for plotting
class FullSupportBarDistribution(BarDistribution):
    """Bar distribution with half-normal tails, giving support over all of R."""

    def __init__(
        self,
        borders: torch.Tensor,
        **kwargs: Any,
    ):
        # here borders should start with min and end with max, where all values
        # lie in (min,max) and are sorted
        """:param borders:"""
        super().__init__(borders, **kwargs)
        self.assert_support(allow_zero_bucket_left=False)

        # Retain the checkpoint key for strict loading. Published diagnostics
        # can contain infinities and must stay out of the training loss.
        self.register_buffer("losses_per_bucket", torch.zeros_like(self.bucket_widths))

    def assert_support(self, *, allow_zero_bucket_left: bool = False) -> None:
        """Validate (and optionally repair) the outer buckets used as tails."""
        if allow_zero_bucket_left:
            assert self.bucket_widths[-1] > 0, (
                f"Half Normal weight must be > 0 (got -1:{self.bucket_widths[-1]})."
            )
            # This fixes the distribution if the half normal at zero is width zero
            if self.bucket_widths[0] == 0:
                self.borders[0] = self.borders[0] - 1
                self.bucket_widths[0] = 1.0
        else:
            assert self.bucket_widths[0] > 0
            assert self.bucket_widths[-1] > 0

    @staticmethod
    def halfnormal_with_p_weight_before(
        range_max: float | torch.Tensor,
        p: float = 0.5,
    ) -> torch.distributions.HalfNormal:
        """Build a half-normal placing ``p`` of its mass below ``range_max``.

        The scale is computed in ``range_max``'s floating dtype, or in the
        default dtype when ``range_max`` is not a floating tensor.
        """
        as_tensor = torch.as_tensor(range_max)
        dtype = (
            as_tensor.dtype
            if as_tensor.dtype.is_floating_point
            else torch.get_default_dtype()
        )
        # The reference stays on the CPU: it is a scalar, and moving it would
        # expose the tiny CPU/CUDA `erfinv` differences to the caller's device.
        s = range_max / torch.distributions.HalfNormal(
            torch.tensor(1.0, dtype=dtype),
        ).icdf(torch.tensor(p, dtype=dtype))
        return torch.distributions.HalfNormal(s)

    @override
    def cdf(self, logits: torch.Tensor, ys: torch.Tensor) -> torch.Tensor:
        """Calculate the CDF, including the two half-normal tails."""
        if len(ys.shape) < len(logits.shape) and len(ys.shape) == 1:
            ys = ys.repeat((*logits.shape[:-1], 1))
        else:
            assert ys.shape[:-1] == logits.shape[:-1], (
                f"ys.shape: {ys.shape} logits.shape: {logits.shape}"
            )

        prob_left_of_ys = super().cdf(logits, ys)
        probs = torch.softmax(logits, dim=-1)
        side_normals = (
            self.halfnormal_with_p_weight_before(self.bucket_widths[0]),
            self.halfnormal_with_p_weight_before(self.bucket_widths[-1]),
        )

        left_tail_cdf = probs[..., 0, None] * (
            1.0 - side_normals[0].cdf((self.borders[1] - ys).clamp_min(0.0))
        )
        right_tail_cdf = 1.0 - probs[..., -1, None] * (
            1.0 - side_normals[1].cdf((ys - self.borders[-2]).clamp_min(0.0))
        )

        prob_left_of_ys = torch.where(
            ys < self.borders[1],
            left_tail_cdf,
            prob_left_of_ys,
        )
        prob_left_of_ys = torch.where(
            ys >= self.borders[-2],
            right_tail_cdf,
            prob_left_of_ys,
        )
        return prob_left_of_ys.clip(0.0, 1.0)

    @override
    def icdf(self, logits: torch.Tensor, left_prob: float) -> torch.Tensor:
        """Calculate quantiles using half-normal tails in the outer buckets."""
        # Do not let cumulative-probability roundoff make the endpoints finite.
        if left_prob == 0.0:
            return logits.new_full(logits.shape[:-1], float("-inf"))
        if left_prob == 1.0:
            return logits.new_full(logits.shape[:-1], float("inf"))

        probs = logits.softmax(-1)
        cumprobs = torch.cumsum(probs, -1)
        left_prob_tensor = torch.full(
            (*cumprobs.shape[:-1], 1),
            left_prob,
            dtype=logits.dtype,
            device=logits.device,
        )
        idx = torch.searchsorted(cumprobs, left_prob_tensor).squeeze(-1)
        idx = idx.clamp(0, self.num_bars - 1)

        cumprobs_before = torch.cat(
            (torch.zeros_like(cumprobs[..., :1]), cumprobs[..., :-1]),
            dim=-1,
        )
        selected_probs = probs.gather(-1, idx[..., None]).squeeze(-1)
        conditional_prob = (
            left_prob - cumprobs_before.gather(-1, idx[..., None]).squeeze(-1)
        ) / selected_probs
        conditional_prob = conditional_prob.clamp(0.0, 1.0)

        values = self.borders[idx] + self.bucket_widths[idx] * conditional_prob
        side_normals = (
            self.halfnormal_with_p_weight_before(self.bucket_widths[0]),
            self.halfnormal_with_p_weight_before(self.bucket_widths[-1]),
        )
        left_tail_values = self.borders[1] - side_normals[0].icdf(
            1.0 - conditional_prob,
        )
        right_tail_values = self.borders[-2] + side_normals[1].icdf(
            conditional_prob,
        )
        values = torch.where(idx == 0, left_tail_values, values)
        return torch.where(idx == self.num_bars - 1, right_tail_values, values)

    @override
    def forward(
        self,
        logits: torch.Tensor,
        y: torch.Tensor,
        mean_prediction_logits: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Returns the negative log density (the _loss_).

        y: T x B, logits: T x B x self.num_bars.

        :param logits: Tensor of shape T x B x self.num_bars
        :param y: Tensor of shape T x B
        :param mean_prediction_logits:
        :return:
        """
        assert self.num_bars > 1
        y = y.clone().view(*logits.shape[:-1])  # no trailing one dimension
        ignore_loss_mask = self.ignore_init(y)  # alters y
        target_sample = self.map_to_bucket_idx(y)  # shape: T x B (same as y)
        target_sample.clamp_(0, self.num_bars - 1)

        assert logits.shape[-1] == self.num_bars, (
            f"{logits.shape[-1]} vs {self.num_bars}"
        )
        assert (target_sample >= 0).all()
        assert (target_sample < self.num_bars).all(), (
            f"y {y} not in support set for borders (min_y, max_y) {self.borders}"
        )
        last_dim = logits.shape[-1]
        assert last_dim == self.num_bars, f"{last_dim} vs {self.num_bars}"
        # ignore all position with nan values

        scaled_bucket_log_probs = self.compute_scaled_log_probs(logits)

        assert len(scaled_bucket_log_probs) == len(target_sample), (
            len(scaled_bucket_log_probs),
            len(target_sample),
        )
        log_probs = scaled_bucket_log_probs.gather(
            -1,
            target_sample.unsqueeze(-1),
        ).squeeze(-1)

        side_normals = (
            self.halfnormal_with_p_weight_before(self.bucket_widths[0]),
            self.halfnormal_with_p_weight_before(self.bucket_widths[-1]),
        )

        log_probs[target_sample == 0] += side_normals[0].log_prob(
            (self.borders[1] - y[target_sample == 0]).clamp(min=0.00000001),
        ) + torch.log(self.bucket_widths[0])
        log_probs[target_sample == self.num_bars - 1] += side_normals[1].log_prob(
            (y[target_sample == self.num_bars - 1] - self.borders[-2]).clamp(
                min=0.00000001,
            ),
        ) + torch.log(self.bucket_widths[-1])

        nll_loss = -log_probs

        if mean_prediction_logits is not None:  # TO BE REMOVED AFTER BO PAPER IS DONE
            assert not ignore_loss_mask.any(), (
                "Ignoring examples is not implemented with mean pred."
            )
            if not torch.is_grad_enabled():
                pass
            nll_loss = torch.cat(
                (nll_loss, self.mean_loss(logits, mean_prediction_logits)),
                0,
            )

        if ignore_loss_mask.any():
            nll_loss[ignore_loss_mask] = 0.0

        return nll_loss

    def pdf(self, logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Probability density function at y."""
        return torch.exp(-self.forward(logits, y))

    def sample(self, logits: torch.Tensor, t: float = 1.0) -> torch.Tensor:
        """Samples values from the distribution.

        Temperature t.
        """
        bucket_indices = torch.distributions.Categorical(logits=logits / t).sample()
        uniform_samples = torch.rand(
            bucket_indices.shape,
            dtype=logits.dtype,
            device=logits.device,
        )
        samples = (
            self.borders[bucket_indices]
            + self.bucket_widths[bucket_indices] * uniform_samples
        )

        side_normals = (
            self.halfnormal_with_p_weight_before(self.bucket_widths[0]),
            self.halfnormal_with_p_weight_before(self.bucket_widths[-1]),
        )
        left_tail_samples = self.borders[1] - side_normals[0].sample(
            bucket_indices.shape,
        )
        right_tail_samples = self.borders[-2] + side_normals[1].sample(
            bucket_indices.shape,
        )
        samples = torch.where(bucket_indices == 0, left_tail_samples, samples)
        return torch.where(
            bucket_indices == self.num_bars - 1,
            right_tail_samples,
            samples,
        )

    @override
    def bucket_means(self) -> torch.Tensor:
        """The mean of each bucket; the end buckets are half-normal tails."""
        bucket_means = super().bucket_means()
        side_normals = (
            self.halfnormal_with_p_weight_before(self.bucket_widths[0]),
            self.halfnormal_with_p_weight_before(self.bucket_widths[-1]),
        )
        bucket_means[0] = -side_normals[0].mean + self.borders[1]
        bucket_means[-1] = side_normals[1].mean + self.borders[-2]
        return bucket_means

    @override
    def mean_of_square(self, logits: torch.Tensor) -> torch.Tensor:
        """Computes E[x^2].

        Args:
            logits: Output of the model.
        """
        left_borders = self.borders[:-1]
        right_borders = self.borders[1:]
        bucket_mean_of_square = (
            left_borders.square()
            + right_borders.square()
            + left_borders * right_borders
        ) / 3.0
        side_normals = (
            self.halfnormal_with_p_weight_before(self.bucket_widths[0]),
            self.halfnormal_with_p_weight_before(self.bucket_widths[-1]),
        )
        bucket_mean_of_square[0] = (
            side_normals[0].variance
            + (-side_normals[0].mean + self.borders[1]).square()
        )
        bucket_mean_of_square[-1] = (
            side_normals[1].variance
            + (side_normals[1].mean + self.borders[-2]).square()
        )
        return expected_value(logits, bucket_mean_of_square)

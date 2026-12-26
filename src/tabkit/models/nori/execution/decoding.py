# Adapted from Nori (Apache-2.0). See ../NOTICE.
"""Nori output validation, quantile aggregation and point estimates."""

from __future__ import annotations

import numpy as np
import torch

from ....postprocessing import mean_members
from ....processing_config import PostprocessingConfig


class NoriDecoder:
    """Decode each checkpoint's regression head and combine the ensemble in target space."""

    def __init__(self, model, mix_precision, postprocessing, *, quantile_collapse):
        self.model = model
        self.mix_precision = mix_precision
        self.postprocessing = postprocessing or PostprocessingConfig()
        valid_collapse = ("mean", "median", "trimmed_mean", "huber_mean", "tail_aware", "qdist", "qdist_simple")
        if quantile_collapse not in valid_collapse:
            raise ValueError(f"quantile_collapse must be one of {valid_collapse}, got {quantile_collapse!r}")
        self.quantile_collapse = quantile_collapse

    @staticmethod
    def unwrap(output):
        return output["reg_output"] if isinstance(output, dict) else output

    def check_finite(
        self,
        out: torch.Tensor,
        *,
        path: str,
        n_train: int,
        n_test: int,
    ) -> torch.Tensor:
        """Fail before a non-finite standardized value can reach target decoding."""
        if torch.isfinite(out).all():
            return out

        n_bad = int((~torch.isfinite(out)).sum())
        raise RuntimeError(
            f"Nori produced {n_bad}/{out.numel()} non-finite prediction values "
            f"(nan={int(torch.isnan(out).sum())}, inf={int(torch.isinf(out).sum())}) "
            f"on the {path} path: n_context={n_train}, n_query={n_test}, "
            f"dtype={out.dtype}, mixed_precision={self.mix_precision}."
        )

    def combine(self, members):
        policy = self.postprocessing
        return mean_members(
            members,
            policy.trim_fraction,
            reducer=policy.member_reducer,
            kind="standardized_quantiles",
        )

    def collapse(self, output: torch.Tensor) -> torch.Tensor:
        """Decode the ensemble mean using the head and grid resolved by the backbone."""
        if output.ndim == 0:
            return output.reshape(1)
        width = self.model.num_reg_quantiles
        if width > 1 and output.shape[-1] == width:
            if output.ndim == 1:
                output = output.unsqueeze(0)
            if self.model.regression_loss == "bar_distribution":
                borders = self.model.bar_borders_buffer.to(output)
                centers = 0.5 * (borders[:-1] + borders[1:])
                output = (output.float().softmax(dim=-1) * centers).sum(dim=-1)
            else:
                output = self._apply_quantile_collapse(output)
        return torch.atleast_1d(output.squeeze())

    def _apply_quantile_collapse(self, q: torch.Tensor) -> torch.Tensor:
        """Reduce each row's quantiles to a point estimate on the checkpoint grid."""
        mode = self.quantile_collapse
        K = q.shape[-1]
        if K <= 1:
            return q.mean(dim=-1)
        # MPS does not implement float64 tensors. Float32 still keeps every
        # level in the released 999-quantile grid distinct; retain float64 on
        # CPU/CUDA so their existing integration precision is unchanged.
        tau_dtype = torch.float32 if q.device.type == "mps" else torch.float64
        if mode in ("mean", "qdist_simple"):
            from ..layers.quantile_dist import quantile_dist_mean_simple

            tau_levels = torch.as_tensor(
                self.model.regression_quantiles,
                device=q.device,
                dtype=tau_dtype,
            )
            return quantile_dist_mean_simple(
                q,
                tau_levels,
                enforce_monotone_first=True,
            )
        if mode == "median":
            # For an even-sized bank there is no single middle level. Average
            # the two central predictions; choosing K // 2 alone makes K=2
            # return the upper endpoint instead of its median.
            middle = K // 2
            if K % 2:
                return q[..., middle]
            return q[..., middle - 1 : middle + 1].mean(dim=-1)
        if mode == "trimmed_mean":
            # Keep at least one value. The historical max(1, ...) made K=2
            # trim both endpoints and reduce an empty tensor to NaN.
            trim = min(max(1, int(K * 0.05)), (K - 1) // 2)
            if trim == 0:
                return q.mean(dim=-1)
            return q[..., trim : K - trim].mean(dim=-1)
        if mode == "huber_mean":
            # Sort defensively against quantile crossing — q should already be
            # monotonic in τ for a well-trained pinball head.
            q_sorted, _ = q.sort(dim=-1)
            center = q_sorted[..., K // 2 : K // 2 + 1]
            mad = (q_sorted - center).abs().median(dim=-1, keepdim=True).values
            mad = torch.clamp(mad, min=1e-8)
            dev = (q_sorted - center) / mad
            k_huber = 1.5
            w = torch.where(
                dev.abs() < k_huber,
                torch.ones_like(dev),
                k_huber / dev.abs().clamp(min=k_huber),
            )
            return (q_sorted * w).sum(dim=-1) / w.sum(dim=-1).clamp(min=1e-8)
        if mode == "tail_aware":
            # Use the shape of the predicted quantile distribution to detect
            # rows where the model is signaling an out-of-bulk prediction.
            # For such rows, collapse to the heavy-side quantile instead of
            # the mean (which gets pulled back by bulk-side quantile mass).
            # Pure bulk rows fall through to mean — no bias there.
            #
            # Rule:
            #   left_weight  = q[τ=0.5] - q[τ=0.01]   (median → low tail)
            #   right_weight = q[τ=0.99] - q[τ=0.5]   (median → high tail)
            #   LEFT_HEAVY  if left_weight  > SKEW_RATIO * right_weight
            #   RIGHT_HEAVY if right_weight > SKEW_RATIO * left_weight
            # Both require spread > MIN_SPREAD_RATIO × (batch-median spread)
            # so a uniformly-tiny quantile spread can't accidentally trigger.
            lo_idx = max(0, int(round(K * 0.01)))  # τ≈0.01
            mid_idx = K // 2  # τ=0.5
            hi_idx = min(K - 1, int(round(K * 0.99)) - 1)  # τ≈0.99
            q_lo = q[..., lo_idx]
            q_mid = q[..., mid_idx]
            q_hi = q[..., hi_idx]
            left_w = q_mid - q_lo
            right_w = q_hi - q_mid
            spread = (q_hi - q_lo).abs()
            # Relative threshold: a row's spread has to stand out from the batch.
            spread_thresh = spread.median() * 1.5 if q.shape[0] > 1 else spread.new_zeros(()) - 1.0
            SKEW_RATIO = 3.0
            left_heavy = (left_w.abs() > SKEW_RATIO * right_w.abs().clamp(min=1e-8)) & (spread > spread_thresh)
            right_heavy = (right_w.abs() > SKEW_RATIO * left_w.abs().clamp(min=1e-8)) & (spread > spread_thresh)
            from ..layers.quantile_dist import quantile_dist_mean_simple

            tau_levels = torch.as_tensor(
                self.model.regression_quantiles,
                device=q.device,
                dtype=tau_dtype,
            )
            mean_est = quantile_dist_mean_simple(
                q,
                tau_levels,
                enforce_monotone_first=True,
            )
            result = torch.where(left_heavy, q_lo.to(mean_est.dtype), mean_est)
            result = torch.where(right_heavy, q_hi.to(mean_est.dtype), result)
            return result
        if mode == "qdist":
            # Quantile-distribution decoder: sort + analytical mean with
            # exp tail extrapolation. K should be ≥ ~100 for stable tail fit.
            # Falls back to qdist_simple at K < 8.
            from ..layers.quantile_dist import quantile_dist_mean_batch

            tau_levels = np.asarray(
                self.model.regression_quantiles,
                dtype=np.float64,
            )
            return quantile_dist_mean_batch(
                q,
                tau_levels,
                enforce_monotone_first=True,
                tail_outer_n=20,
            )
        raise ValueError(f"Unsupported quantile_collapse={mode!r}")

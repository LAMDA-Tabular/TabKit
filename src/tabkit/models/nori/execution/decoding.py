# Adapted from Nori (Apache-2.0). See ../NOTICE.
"""Nori output validation, quantile aggregation and point estimates."""

from __future__ import annotations

from typing import List

import einops
import numpy as np
import torch

from ....postprocessing import mean_members
from ....processing_config import PostprocessingConfig
from .preprocess import (
    CategoricalFeatureEncoder,
    FeatureShuffler,
    FilterValidFeatures,
    RebalanceFeatureDistribution,
)


class NoriDecoder:
    """Decode each checkpoint's regression head and combine the ensemble in target space."""

    def __init__(
        self, model, device, mix_precision, postprocessing, *, quantile_collapse,
        bar_temperature, bar_point_estimator, discrete_y_snap_max_unique,
    ):
        self.model = model
        self.device = device
        self.mix_precision = mix_precision
        self.discrete_y_snap_max_unique = int(discrete_y_snap_max_unique)
        self.postprocessing = postprocessing or PostprocessingConfig()
        valid_collapse = ("mean", "median", "trimmed_mean", "huber_mean", "tail_aware", "qdist", "qdist_simple")
        if quantile_collapse not in valid_collapse:
            raise ValueError(f"quantile_collapse must be one of {valid_collapse}, got {quantile_collapse!r}")
        self.quantile_collapse = quantile_collapse
        valid_bar = ("mean", "mode", "median")
        if bar_point_estimator not in valid_bar:
            raise ValueError(f"bar_point_estimator must be one of {valid_bar}, got {bar_point_estimator!r}")
        self.bar_temperature = float(bar_temperature)
        self.bar_point_estimator = bar_point_estimator

    @staticmethod
    def unwrap(output, *, task_type: str):
        """Normalize model forward outputs across training/inference contracts.

        Most backbones return a tensor when mask_prediction=False. V14 always
        returns the trainer dict unless return_tensor=True is passed, so the
        predictor must unwrap it before stacking/chunk concatenation.
        """
        if isinstance(output, dict):
            if task_type == "reg":
                return output["reg_output"]
            if task_type == "cls":
                return output["cls_output"]
        return output

    def check_finite(
        self,
        out: torch.Tensor,
        *,
        path: str,
        n_train: int,
        n_test: int,
    ) -> torch.Tensor:
        """Raise when the model emits NaN/inf, instead of zero-filling it.

        Zero-filling was never a safe default here: the predictor works in
        standardized target space, so a zeroed prediction denormalizes to
        exactly ``y_mean``. A fully non-finite forward therefore became a
        *constant* prediction that was finite, plausible-looking, and useless —
        ROC AUC 0.5 with no error anywhere in the call. That silent conversion
        is what made issue #439 invisible for as long as it was.

        There is deliberately no opt-out. A caller who wants the old behavior
        can only want a number that is indistinguishable from a working
        prediction while carrying no signal, so the only honest thing this can
        return is an exception.
        """
        if torch.isfinite(out).all():
            return out

        n_bad = int((~torch.isfinite(out)).sum())
        raise RuntimeError(
            f"Nori produced {n_bad}/{out.numel()} non-finite prediction values "
            f"(nan={int(torch.isnan(out).sum())}, inf={int(torch.isinf(out).sum())}) "
            f"on the {path} path: n_context={n_train}, n_query={n_test}, "
            f"dtype={out.dtype}, mixed_precision={self.mix_precision}. "
            "These cannot be returned: in standardized target space they would "
            "denormalize to the context target mean, i.e. a constant prediction "
            "that scores at chance while reporting success."
        )

    def snap_discrete(self, y_train: np.ndarray, preds: np.ndarray) -> np.ndarray:
        """Snap regression predictions to nearest training y value when
        training y is discrete (low unique count).

        Detection: y_train has <= self.discrete_y_snap_max_unique unique
        values. When triggered, each prediction is replaced by the closest
        unique y value seen in training. Continuous targets (many unique
        values) pass through unchanged.

        This is a pure post-hoc adjustment — does not change the model
        forward pass; only the final decoded output. Safe to apply broadly.
        """
        try:
            y_arr = np.asarray(y_train, dtype=np.float64).reshape(-1)
            y_finite = y_arr[np.isfinite(y_arr)]
            if y_finite.size == 0:
                return preds
            unique_y = np.unique(y_finite)
            threshold = int(getattr(self, "discrete_y_snap_max_unique", 0))
            if len(unique_y) > threshold or len(unique_y) < 2:
                return preds
            # Sort uniques and snap each prediction to nearest by absolute
            # distance. Vectorized for speed even on large query sets.
            unique_sorted = np.sort(unique_y)
            preds_arr = np.asarray(preds).reshape(-1).astype(np.float64)
            # Find insertion index for each pred, compare neighbors.
            idx = np.searchsorted(unique_sorted, preds_arr)
            idx = np.clip(idx, 0, len(unique_sorted) - 1)
            left_idx = np.clip(idx - 1, 0, len(unique_sorted) - 1)
            d_right = np.abs(preds_arr - unique_sorted[idx])
            d_left = np.abs(preds_arr - unique_sorted[left_idx])
            chosen = np.where(d_left < d_right, unique_sorted[left_idx], unique_sorted[idx])
            return chosen.reshape(np.asarray(preds).shape).astype(np.asarray(preds).dtype)
        except Exception as _e:
            # Fail open — never break inference because of the snap helper.
            print(f"WARNING: discrete-y snap failed ({type(_e).__name__}: {_e}); returning unsnapped predictions.")
            return preds

    @property
    def regression_head(self) -> str:
        """'bar_distribution' or 'pinball' (quantile) — the decoder head type."""
        model = self.model
        regression_loss = getattr(model, "regression_loss", None)
        if regression_loss is None:
            # Legacy architecture records have only the decoder width. Their
            # default scalar head was MSE; width > 1 identified pinball. A
            # historical one-level pinball head cannot be distinguished, which
            # is why current checkpoints persist regression_loss explicitly.
            regression_loss = "mse" if int(getattr(model, "num_reg_quantiles", 1)) == 1 else "pinball"
        return str(regression_loss)

    @property
    def num_reg_quantiles(self) -> int:
        return int(getattr(self.model, "num_reg_quantiles", 1))

    @property
    def regression_quantiles(self) -> tuple[float, ...]:
        """Quantile levels carried by the checkpoint's pinball head.

        Checkpoints predating explicit level metadata stored only ``K``. Their
        training grid was ``i / (K + 1)``, so retain that as the legacy
        fallback rather than guessing from any current training defaults.
        """
        model = self.model
        levels = getattr(model, "regression_quantiles", None)
        if levels is not None:
            return tuple(float(level) for level in levels)
        count = int(getattr(model, "num_reg_quantiles", 1))
        return tuple((index + 1.0) / (count + 1.0) for index in range(count))

    def combine(self, members):
        policy = self.postprocessing
        return mean_members(
            members,
            policy.trim_fraction,
            reducer=policy.member_reducer,
            kind="standardized_quantiles",
        )

    def collapse(self, output: torch.Tensor) -> torch.Tensor:
        """Convert regression decoder output to one point prediction per test row.

        Pinball-trained checkpoints emit one column per quantile τ_i
        (ordered ascending, e.g. τ=0.01..0.99). This method collapses the
        [..., K] quantile bank to a [...] point estimate using
        self.quantile_collapse (set at __init__). ``mean`` integrates the
        piecewise-linear quantile function on its recorded τ grid; other
        strategies trade accuracy on symmetric bulk for robustness/tails.

        Bar-distribution-trained checkpoints emit K bin logits over a fixed
        [bar_borders_low, bar_borders_high] range. When we detect that mode on
        the loaded model, we skip the quantile-collapse path and decode via
        softmax → point estimate (mean/mode/median of the predicted density).
        """
        model_ref = self.model
        num_reg_quantiles = int(getattr(model_ref, "num_reg_quantiles", 1))
        regression_loss = self.regression_head
        if output.ndim == 0:
            output = output.unsqueeze(0)

        if num_reg_quantiles > 1:
            if regression_loss == "bar_distribution":
                num_bars = int(getattr(model_ref, "num_bars", num_reg_quantiles))
                lo = float(getattr(model_ref, "bar_borders_low", -10.0))
                hi = float(getattr(model_ref, "bar_borders_high", 10.0))
                # Prefer stored borders buffer (V12+ ships custom non-uniform
                # borders for normal-quantile mode). Fall back to uniform
                # [lo, hi] for older checkpoints.
                stored_borders = getattr(model_ref, "bar_borders_buffer", None)
                if output.ndim == 1 and output.shape[0] == num_bars:
                    # Single test row with num_bars logits
                    output = (
                        self._apply_bar_distribution_decode(
                            output.unsqueeze(0),
                            num_bars,
                            lo,
                            hi,
                            borders=stored_borders,
                        )
                        .squeeze(0)
                        .unsqueeze(0)
                    )
                elif output.shape[-1] == num_bars:
                    output = self._apply_bar_distribution_decode(
                        output,
                        num_bars,
                        lo,
                        hi,
                        borders=stored_borders,
                    )
            else:
                if output.ndim == 1 and output.shape[0] == num_reg_quantiles:
                    # Single test row with K quantiles — collapse, then re-expand
                    output = self._apply_quantile_collapse(output.unsqueeze(0)).squeeze(0).unsqueeze(0)
                elif output.shape[-1] == num_reg_quantiles:
                    output = self._apply_quantile_collapse(output)

        output = output.squeeze()
        if output.ndim == 0:
            output = output.unsqueeze(0)
        return output

    def _apply_bar_distribution_decode(
        self,
        logits: torch.Tensor,
        num_bars: int,
        lo: float,
        hi: float,
        borders: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Decode [..., num_bars] logits to [...] point estimate.

        probs = softmax(logits / T), where T = self.bar_temperature (default 1.0).
        Point estimate is selected by self.bar_point_estimator:
          'mean'   — E[y] = Σ prob_i * center_i   (default)
          'mode'   — bin_center at argmax(prob)
          'median' — bin_center where CDF first crosses 0.5

        If `borders` is provided (V12+ stored buffer), uses those non-uniform
        edges. Else constructs uniform [lo, hi] borders fresh on the logits
        device (legacy path, compile-compatible).
        """
        if borders is not None and borders.shape[0] == num_bars + 1:
            borders = borders.to(device=logits.device, dtype=logits.dtype)
        else:
            borders = torch.linspace(
                lo,
                hi,
                num_bars + 1,
                device=logits.device,
                dtype=logits.dtype,
            )
        bin_centers = 0.5 * (borders[:-1] + borders[1:])  # [num_bars]
        T = float(getattr(self, "bar_temperature", 1.0))
        if T <= 0:
            T = 1.0
        probs = torch.softmax(logits.float() / T, dim=-1)
        mode = getattr(self, "bar_point_estimator", "mean")
        if mode == "mode":
            idx = probs.argmax(dim=-1)
            return bin_centers[idx]
        if mode == "median":
            cdf = probs.cumsum(dim=-1)
            idx = (cdf >= 0.5).int().argmax(dim=-1)  # first bin where CDF crosses 0.5
            return bin_centers[idx]
        # mean (default)
        return (probs * bin_centers).sum(dim=-1)

    def _apply_quantile_collapse(self, q: torch.Tensor) -> torch.Tensor:
        """Collapse [..., K] quantile tensor to [...] point estimate.

        Strategies:
          mean          — current default; integral of the piecewise-linear
                          quantile function on the checkpoint's exact τ grid
          median        — q at the middle τ index; robust to quantile
                          crossing, but more conservative on skewed rows
          trimmed_mean  — drop outer 5% of τ indices, average rest
          huber_mean    — Huber-weighted mean with center = τ=0.5 quantile,
                          scale = MAD of quantile values
        """
        mode = getattr(self, "quantile_collapse", "mean")
        K = q.shape[-1]
        if K <= 1:
            return q.mean(dim=-1)
        # MPS does not implement float64 tensors. Float32 still keeps every
        # level in the released 999-quantile grid distinct; retain float64 on
        # CPU/CUDA so their existing integration precision is unchanged.
        tau_dtype = torch.float32 if q.device.type == "mps" else torch.float64
        if mode == "mean":
            from ..layers.quantile_dist import quantile_dist_mean_simple

            tau_levels = torch.as_tensor(
                self.regression_quantiles,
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
                self.regression_quantiles,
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
                self.regression_quantiles,
                dtype=np.float64,
            )
            return quantile_dist_mean_batch(
                q,
                tau_levels,
                enforce_monotone_first=True,
                tail_outer_n=20,
            )
        if mode == "qdist_simple":
            # Quantile-distribution decoder, pure-torch (no tail correction).
            # Faster, fully on-device. Use when tail extrapolation isn't needed
            # (e.g. K=999 already covers 99.9% of mass).
            from ..layers.quantile_dist import quantile_dist_mean_simple

            tau_levels = torch.as_tensor(
                self.regression_quantiles,
                device=q.device,
                dtype=tau_dtype,
            )
            return quantile_dist_mean_simple(
                q,
                tau_levels,
                enforce_monotone_first=True,
            )
        # Should be unreachable (validated in __init__), but fall back safely.
        return q.mean(dim=-1)

    def postprocess_in_model(self, feature_pred: torch.tensor, config: dict) -> torch.tensor:
        # Revert preprocess in model forward
        feature_pred = feature_pred / torch.sqrt(
            config["features_per_group"] / config["num_used_features"].to(self.device)
        )
        feature_pred = feature_pred * config["std_for_normalization"] + config["mean_for_normalization"]
        feature_pred = einops.rearrange(feature_pred, "b s f n -> s b (f n)").squeeze(1).float().cpu().numpy()
        if config["n_x_padding"] > 0:
            feature_pred = feature_pred[:, : -config["n_x_padding"]]
        return feature_pred

    def postprocess(
        self,
        feature_pred: np.ndarray,
        pipeline: List,
        config: dict,
        gt: bool = False,
        source_row_indices: np.ndarray | None = None,
    ) -> np.ndarray:
        # Revert preprocess in the Classifier
        for id_step, step in enumerate(reversed(pipeline)):
            if isinstance(step, FeatureShuffler):
                if step.mode == "shuffle":
                    inv_p = np.argsort(step.feature_indices)
                    feature_pred = feature_pred[:, inv_p]
                else:
                    raise NotImplementedError
            elif isinstance(step, CategoricalFeatureEncoder):
                if step.encoding_strategy != "onehot":
                    if step.category_mappings is not None:
                        categorical_indices = list(step.category_mappings.keys())
                        feature_pred[:, categorical_indices] = np.round(feature_pred[:, categorical_indices])
                    if step.transformer is not None:
                        for idx, p in step.category_mappings.items():
                            feature_pred[:, idx] = np.clip(feature_pred[:, idx], a_min=0, a_max=max(p))
                            inv_p = np.argsort(p)
                            feature_pred[:, idx] = inv_p[feature_pred[:, idx].astype(int)].astype(feature_pred.dtype)
                        inv_col = np.argsort(step.feature_indices)
                        feature_pred = feature_pred[:, inv_col]
                else:
                    if len(step.categorical_features) == 0 or step.transformer is None:
                        continue
                    cont_features_indices = [
                        idx for idx in range(feature_pred.shape[1]) if idx not in step.categorical_features
                    ]

                    assert np.array_equal(step.categorical_features, np.arange(len(step.categorical_features)))
                    start_idx = 0
                    for idx, out_category in enumerate(
                        step.transformer.named_transformers_["one_hot_encoder"].categories_
                    ):
                        assert len(out_category) >= 2
                        if not np.any(np.isnan(out_category)):
                            if len(out_category) == 2:  # e.g. [3, 5.5]
                                feature_pred[:, start_idx] = np.round(
                                    np.clip(feature_pred[:, start_idx], a_min=0, a_max=1)
                                )
                                start_idx += 1
                            else:
                                arr = feature_pred[:, start_idx : start_idx + len(out_category)]
                                feature_pred[:, start_idx : start_idx + len(out_category)] = (
                                    arr == arr.max(axis=1, keepdims=True)
                                ).astype(float)
                                start_idx += len(out_category)
                        else:
                            if len(out_category) == 2:  # e.g. [0, nan]
                                feature_pred[:, start_idx] = 0
                                start_idx += 1
                            else:
                                arr = feature_pred[:, start_idx : start_idx + len(out_category) - 1]
                                feature_pred[:, start_idx : start_idx + len(out_category) - 1] = (
                                    arr == arr.max(axis=1, keepdims=True)
                                ).astype(float)
                                feature_pred[:, start_idx + len(out_category) - 1] = 0
                                start_idx += len(out_category)
                    feature_pred = np.column_stack(
                        [
                            step.transformer.named_transformers_["one_hot_encoder"].inverse_transform(
                                feature_pred[:, step.categorical_features]
                            ),
                            feature_pred[:, cont_features_indices],
                        ]
                    )

            elif isinstance(step, RebalanceFeatureDistribution):
                if step.svd_tag == "svd" and step.svd_n_comp > 0:
                    feature_pred = feature_pred[:, : -step.svd_n_comp]
                if (
                    step.worker_tags[0] in ["quantile_uniform_10", "quantile_uniform_5", "quantile_uniform_all_data"]
                    and step.n_quantile_features > 0
                ):
                    feature_pred = feature_pred[:, : -step.n_quantile_features]
                elif step.worker_tags[0] == "power":
                    raise ValueError(
                        "Missing value imputation does not currently support the preprocessing method of power!"
                    )
                if step.feature_indices is not None:
                    inv_p = np.argsort(step.feature_indices)
                    feature_pred = feature_pred[:, inv_p]

            elif isinstance(step, FilterValidFeatures):
                invalid_mask = np.asarray(step.invalid_indices, dtype=bool)
                if np.any(invalid_mask):
                    invalid_features = np.asarray(step.invalid_features)
                    if source_row_indices is not None:
                        source_row_indices = np.asarray(source_row_indices, dtype=np.int64)
                        if source_row_indices.shape != (feature_pred.shape[0],):
                            raise ValueError(
                                "FilterValidFeatures inverse row index shape "
                                f"{source_row_indices.shape} does not match reconstructed "
                                f"rows {feature_pred.shape[0]}"
                            )
                        invalid_features = invalid_features[source_row_indices]
                    elif invalid_features.shape[0] != feature_pred.shape[0]:
                        raise ValueError(
                            "FilterValidFeatures inverse needs source_row_indices when "
                            f"reconstructing {feature_pred.shape[0]} rows from stored "
                            f"features for {invalid_features.shape[0]} rows"
                        )

                    valid_mask = ~invalid_mask
                    if feature_pred.shape[1] != int(valid_mask.sum()):
                        raise ValueError(
                            "FilterValidFeatures inverse column mismatch: "
                            f"{feature_pred.shape[1]} reconstructed valid columns for "
                            f"{int(valid_mask.sum())} expected"
                        )
                    if invalid_features.shape[1] != int(invalid_mask.sum()):
                        raise ValueError(
                            "FilterValidFeatures stored invalid-column mismatch: "
                            f"{invalid_features.shape[1]} for {int(invalid_mask.sum())} expected"
                        )
                    restored = np.empty(
                        (feature_pred.shape[0], invalid_mask.shape[0]),
                        dtype=np.result_type(feature_pred.dtype, invalid_features.dtype),
                    )
                    restored[:, valid_mask] = feature_pred
                    restored[:, invalid_mask] = invalid_features
                    feature_pred = restored
        return feature_pred

    @staticmethod
    def aggregate_reconstruction(
        chunks: list[np.ndarray],
        n_context: int,
    ) -> np.ndarray:
        """Rebuild one full context+query reconstruction from query chunks.

        Every model call reconstructs the complete context plus only that
        call's query rows. Context rows are therefore averaged across calls,
        while disjoint query blocks are concatenated in request order.
        """
        if not chunks:
            raise ValueError("At least one feature reconstruction chunk is required")
        context = np.stack([chunk[:n_context] for chunk in chunks]).mean(axis=0)
        query = np.concatenate([chunk[n_context:] for chunk in chunks], axis=0)
        return np.concatenate([context, query], axis=0)

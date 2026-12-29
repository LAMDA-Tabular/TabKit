import math
from typing import Literal, TypedDict, overload

import numpy as np
import torch

from ..._tabdpt_shared.ensemble import ensemble_regression
from .estimator import TabDPTEstimator

OutputType = Literal["mean", "full"]


class FullPrediction(TypedDict):
    """Pooled logits, original-unit borders and the ensemble's point prediction."""

    logits: torch.Tensor
    borders: torch.Tensor
    mean: torch.Tensor


class TabDPTRegressor(TabDPTEstimator):
    mode = "reg"

    def _borders_from_norm_stats(self, mean_y: torch.Tensor, std_y: torch.Tensor) -> torch.Tensor:
        borders = torch.linspace(
            self.model.regression_bin_min,
            self.model.regression_bin_max,
            self.model.regression_bin_count + 1,
            device=mean_y.device,
            dtype=mean_y.dtype,
        )
        return borders * std_y + mean_y

    @torch.inference_mode()
    def _predict(
        self,
        X: np.ndarray,
        context_size: int | None = None,
        batch_size: int | None = None,
        seed: int | None = None,
        return_logits: bool = False,
    ):
        prep = self._preprocess(X, context_size=context_size, seed=seed, normalize_y_ctx=True)
        X_ctx, y_ctx, X_query, mean_y, std_y = prep.X_ctx, prep.y_ctx, prep.X_query, prep.mean_y, prep.std_y

        if context_size is None:
            context_size = np.inf
        if batch_size is None:
            batch_size = self._default_batch_size()

        pred_list = []
        for b in range(math.ceil(len(X) / batch_size)):
            start = b * batch_size
            end = min(len(X), (b + 1) * batch_size)

            if self._uses_stacked_context(context_size):
                X_query_batch = X_query[:, start:end]
                X_ctx_batch = X_ctx
                y_ctx_batch = y_ctx
            else:
                X_query_batch = X_query[start:end]
                X_ctx_batch = X_ctx[prep.indices_nni[start:end]]
                y_ctx_batch = y_ctx[prep.indices_nni[start:end]]

            pred = self._forward_network(
                x_src=torch.cat([X_ctx_batch, X_query_batch], dim=1),
                y_src=y_ctx_batch,
                is_cls=False
            )
            if self._uses_stacked_context(context_size):
                pred = pred.squeeze(1)
            else:
                pred = pred.squeeze(0)
            logits = pred[:, self.max_num_classes:].float()

            if return_logits:
                pred_list.append(logits)
            else:
                y_hat = self._expectation_from_regression_logits(logits)
                pred_list.append(y_hat * std_y + mean_y)

        preds = torch.cat(pred_list, dim=0)
        if return_logits:
            return preds, mean_y, std_y
        return preds.detach().cpu().numpy()

    @overload
    def predict(
            self,
            X: np.ndarray,
            n_ensembles: int = 8,
            context_size: int | None = None,
            batch_size: int | None = None,
            seed: int | None = None,
            *,
            output_type: Literal["mean"] = "mean",
        ) -> np.ndarray: ...

    @overload
    def predict(
            self,
            X: np.ndarray,
            n_ensembles: int = 8,
            context_size: int | None = None,
            batch_size: int | None = None,
            seed: int | None = None,
            *,
            output_type: Literal["full"],
        ) -> FullPrediction: ...

    def predict(
            self,
            X: np.ndarray,
            n_ensembles: int = 8,
            context_size: int | None = None,
            batch_size: int | None = None,
            seed: int | None = None,
            *,
            output_type: OutputType = "mean",
        ) -> np.ndarray | FullPrediction:
        """Predict regression targets, or the full predictive distribution.

        Default `output_type="mean"` matches the original point-prediction path.
        `output_type="full"` returns ensembled logits and bin borders in raw target space
        (for median/mode/quantiles/samples).

        Args:
            X: Input inference instances, `n_instances` x `n_features`.
            n_ensembles: Number of TabDPT runs to ensemble together.
            context_size: Maximum number of train points in the context. Uses all points if `None`, which can lead to
                GPU OOMs. Otherwise reduces context size based on `context_reduction` setting.
            batch_size: Number of inference points to use in each batch. If `None`, defaults to 4096 on CPU and 128k on
                GPU. Can be increased for faster inference, or decreased to prevent OOMs.
            seed: Seed used for permuting feature order during ensembling. If `n_ensembles` is 1, then feature
                permutation will only be done if this is set to a non-`None` value.
            output_type: `"mean"` returns a point prediction. `"full"` returns a `FullPrediction` with logits and
                bin borders in raw target space.

        Returns:
            If `output_type="mean"`, a point prediction vector of length `n_instances`.
            If `output_type="full"`, a `FullPrediction` dict with `logits` and `borders`.
        """
        if output_type not in ("mean", "full"):
            raise ValueError(f"Invalid output type: {output_type}")

        if output_type == "full":
            logits, mean_y, std_y, point = ensemble_regression(
                self, X, n_ensembles, seed, return_logits=True,
                context_size=context_size, batch_size=batch_size,
            )
            return FullPrediction(
                logits=logits,
                borders=self._borders_from_norm_stats(mean_y, std_y),
                mean=point,
            )

        return ensemble_regression(
            self, X, n_ensembles, seed, context_size=context_size, batch_size=batch_size
        )

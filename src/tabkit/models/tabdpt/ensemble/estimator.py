"""Per-query retrieval for the original TabDPT."""

import warnings
from typing import Literal

import torch

from ..._tabdpt_shared.estimator import BaseTabDPTEstimator

_MAX_NEIGHBOR_CACHE_BYTES = 32 * 1024**2


class TabDPTEstimator(BaseTabDPTEstimator):
    def __init__(
        self,
        model: torch.nn.Module,
        *,
        inf_batch_size: int | None = None,
        normalizer: Literal["standard", "minmax", "robust", "power", "quantile-uniform", "quantile-normal", "log1p"] | None
            = "standard",
        missing_indicators: bool = False,
        clip_sigma: float = 4.,
        feature_reduction: Literal["pca", "subsample"] = "pca",
        faiss_metric: Literal["l2", "ip"] = "l2",
        device: str = None,
    ):
        super().__init__(
            model=model, normalizer=normalizer,
            missing_indicators=missing_indicators, feature_reduction=feature_reduction,
            faiss_metric=faiss_metric, clip_sigma=clip_sigma, device=device,
        )
        if inf_batch_size is None:
            if self.device == "cpu":
                self.inf_batch_size = 16
                warnings.warn(
                    "Using TabDPT on CPU, so setting inf_batch_size to 16. This helps to prevent "
                    "OOMs but can result in excessively slow inference, especially if retrieval is "
                    "not being used. Set inf_batch_size explicitly to suppress this warning."
                )
            else:
                self.inf_batch_size = 512
        else:
            self.inf_batch_size = inf_batch_size

    def _query_neighbor_indices(self, query, start, end, context_size, seed, cache):
        if cache is not None and start in cache:
            return cache[start]
        indices = self._get_faiss_knn_indices(query[start:end], context_size, seed)
        # Every member searches the same imputed and scaled query rows.
        # Bound the per-call cache even when the caller submits a large table.
        if cache is not None and end * context_size * indices.itemsize <= _MAX_NEIGHBOR_CACHE_BYTES:
            cache[start] = indices
        return indices

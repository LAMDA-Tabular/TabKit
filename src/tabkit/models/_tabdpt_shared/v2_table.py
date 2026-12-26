"""Stacked-context table preparation for TabDPT 1.2 and 1.3."""

from typing import Literal

import numpy as np
import torch

from .estimator import BaseTabDPTEstimator
from .utils import flash_context, generate_random_permutation, pad_x


class TabDPTEstimator(BaseTabDPTEstimator):
    def __init__(
        self,
        model: torch.nn.Module,
        *,
        normalizer: Literal["standard", "minmax", "robust", "power", "quantile-uniform", "quantile-normal", "log1p"] | None
            = "standard",
        missing_indicators: bool = False,
        clip_sigma: float = 8.,
        feature_reduction: Literal["pca", "subsample"] = "pca",
        context_reduction: Literal["retrieval", "subsample", "subsample-balanced"] = "subsample",
        faiss_metric: Literal["l2", "ip"] = "l2",
        device: str = None,
        use_flash: bool = True,
        compile: bool = True,
        verbose: bool = True,
    ):
        super().__init__(
            model=model, normalizer=normalizer,
            missing_indicators=missing_indicators, feature_reduction=feature_reduction,
            faiss_metric=faiss_metric, clip_sigma=clip_sigma, device=device,
            compile=compile, verbose=verbose,
        )
        self.flash_enabled = use_flash
        self.context_reduction = context_reduction
        if context_reduction not in ("retrieval", "subsample", "subsample-balanced"):
            raise ValueError(f"Unsupported TabDPT context reduction {context_reduction!r}")
        if self.mode == "reg" and context_reduction == "subsample-balanced":
            raise ValueError("Balanced subsampling requires classification")

    @property
    def use_flash(self):
        return self.flash_enabled and torch.device(self.device).type == "cuda"

    @flash_context
    def _forward_network(self, *args, **kwargs):
        return super()._forward_network(*args, **kwargs)

    def _get_subsample_indices(self, context_size: int, seed: int | None = None) -> np.ndarray:
        perm = generate_random_permutation(self.n_instances, seed)
        return perm[:context_size].cpu().numpy()

    def _get_balanced_subsample_indices(self, context_size: int, seed: int | None = None) -> np.ndarray:
        rng = np.random.default_rng(seed)
        # Identify unique classes and indices for each class in y_train
        classes = np.unique(self.y_train)
        class_indices = {c: np.where(self.y_train == c)[0] for c in classes}

        per_class = context_size // len(classes)  # Minimum samples per class
        remainder = context_size % len(classes)   # How many will need an extra sample to distribute exactly

        selected_parts = []
        for i, c in enumerate(classes):
            # Distribute extra samples among the first 'remainder' classes
            quota = per_class + (1 if i < remainder else 0)
            idx = class_indices[c]
            # Take as many as possible, up to the quota, with no replacement
            n_take = min(quota, len(idx))
            selected_parts.append(rng.choice(idx, size=n_take, replace=False))

        # Combine all sampled indices
        selected = np.concatenate(selected_parts)
        # If not enough samples (some classes had too few members), fill randomly from remaining indices
        if len(selected) < context_size:
            remaining = np.setdiff1d(np.arange(self.n_instances), selected)
            n_need = context_size - len(selected)
            if len(remaining) > 0:
                n_take = min(n_need, len(remaining))
                selected = np.concatenate([selected, rng.choice(remaining, size=n_take, replace=False)])

        return selected

    def _get_context_indices(
        self, X_test: np.ndarray, context_size: int, seed: int | None = None
    ) -> np.ndarray:
        if self.context_reduction == "retrieval":
            return self._get_faiss_knn_indices(X_test, context_size=context_size, seed=seed)
        if self.context_reduction == "subsample":
            return self._get_subsample_indices(context_size, seed)
        if self.context_reduction == "subsample-balanced":
            return self._get_balanced_subsample_indices(context_size, seed)
        raise ValueError(f"Invalid context reduction mode: {self.context_reduction}")

    def _uses_stacked_context(self, context_size: float) -> bool:
        if context_size >= self.n_instances:
            return True
        return self.context_reduction in ("subsample", "subsample-balanced")

    def _prepare_stacked_context(
        self,
        train_x: torch.Tensor,
        train_y: torch.Tensor,
        query: np.ndarray,
        context_size: float,
        seed: int | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if context_size >= self.n_instances:
            ctx_x, ctx_y = train_x, train_y
        else:
            idx = self._get_context_indices(query, int(context_size), seed=seed)
            ctx_x = train_x[idx]
            ctx_y = train_y[idx]
        X_ctx = pad_x(ctx_x[None, :, :], self.max_features).to(self.device)
        y_ctx = ctx_y[None, :].float()
        return X_ctx, y_ctx

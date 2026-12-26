"""Support preprocessing, label alignment and ensemble execution shared by TabDPT generations."""

import numpy as np
import torch
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import (
    MinMaxScaler,
    PowerTransformer,
    QuantileTransformer,
    RobustScaler,
    StandardScaler,
)

from .utils import (
    FAISS,
    Log1pScaler,
    convert_to_torch_tensor,
    generate_random_permutation,
)


class BaseTabDPTEstimator:
    mode: str

    def __init__(
        self,
        *,
        model,
        normalizer,
        missing_indicators,
        feature_reduction,
        faiss_metric,
        clip_sigma,
        device,
    ):
        if not isinstance(model, torch.nn.Module):
            raise TypeError("Expected a preloaded TabDPT network")
        if feature_reduction not in ("pca", "subsample"):
            raise ValueError("Expected pca or subsample feature reduction")
        if faiss_metric not in ("l2", "ip"):
            raise ValueError("Expected l2 or ip distance")
        self.model = model.eval()
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_features = self.model.num_features
        self.max_num_classes = self.model.n_out
        self.missing_indicators = missing_indicators
        self.feature_reduction = feature_reduction
        self.clip_sigma = clip_sigma
        self.faiss_metric = faiss_metric
        self.faiss_knn = None
        self.normalizer = normalizer
        self.scaler = _scaler(normalizer)
        self.V = None

    def fit(self, X: np.ndarray, y: np.ndarray):
        if not isinstance(X, np.ndarray) or not isinstance(y, np.ndarray):
            raise TypeError("Expected NumPy features and labels")
        if X.ndim != 2 or y.ndim != 1 or len(X) != len(y):
            raise ValueError("Expected X [rows, features] and y [rows]")
        if self.mode == "cls":
            self.num_classes = len(np.unique(y))
            if self.num_classes < 2:
                raise ValueError("TabDPT classification requires at least two classes")

        if self.missing_indicators:
            inds = np.isnan(X)
            self.has_missing_indicator = inds.any(axis=0)
            inds = inds[:, self.has_missing_indicator].astype(float)
            X = np.hstack((X, inds))

        self.imputer = SimpleImputer(strategy="mean")
        X = self.imputer.fit_transform(X)
        if self.scaler:
            X = self.scaler.fit_transform(X)
        if self.normalizer == "quantile-uniform":
            X = 2 * X - 1

        self.n_instances, self.n_features = X.shape
        self.V = None
        self.X_train = X
        self.y_train = y
        if self.n_features > self.max_features and self.feature_reduction == "pca":
            train_x = convert_to_torch_tensor(self.X_train).to(self.device).float()
            _, _, self.V = torch.pca_lowrank(train_x, q=min(train_x.shape[0], self.max_features))

        # Reset in case the model was previously fit, this will be lazily initialized
        self.faiss_knn = None

        return self

    def to(self, device: str):
        self.device = device
        self.model.to(device)

        if self.V is not None:
            self.V = self.V.to(device)

    def _get_faiss_knn_indices(self, X_test: np.ndarray, context_size: int, seed: int | None = None):
        if self.faiss_knn is None:  # Lazily perform initialization
            self.faiss_knn = FAISS(self.X_train, metric=self.faiss_metric)
            if seed is not None:
                self.faiss_knn.index.seed = seed

        return self.faiss_knn.get_knn_indices(X_test, k=context_size)

    def _prepare_prediction(
        self, X: np.ndarray, class_perm: np.ndarray | None = None, seed: int | None = None
    ):
        if self.missing_indicators:
            inds = np.isnan(X)[:, self.has_missing_indicator].astype(float)
            X = np.hstack((X, inds))
        X = self.imputer.transform(X)
        if self.scaler:
            X = self.scaler.transform(X)
            if self.normalizer == "quantile-uniform":
                X = 2 * X - 1

        train_x, train_y, test_x = (
            convert_to_torch_tensor(self.X_train).to(self.device).float(),
            convert_to_torch_tensor(self.y_train).to(self.device).float(),
            convert_to_torch_tensor(X).to(self.device).float(),
        )

        # TabDPT 1.3 reuses the sampled column order in its prediction head.
        feat_perm = None
        if self.n_features > self.max_features:
            if self.feature_reduction == "pca":
                train_x = train_x @ self.V
                test_x = test_x @ self.V
            elif self.feature_reduction == "subsample":
                feat_perm = generate_random_permutation(train_x.shape[1], seed)
                train_x = train_x[:, feat_perm][:, : self.max_features]
                test_x = test_x[:, feat_perm][:, : self.max_features]

        if class_perm is not None:
            if self.mode != "cls":
                raise ValueError("class_perm requires classification")
            inv_perm = np.argsort(class_perm)
            train_y = train_y.to(torch.long)
            inv_perm = torch.as_tensor(inv_perm, device=train_y.device)
            train_y = inv_perm[train_y].to(torch.float)

        return train_x, train_y, test_x, X, feat_perm

    def _forward_network(self, *args, **kwargs):
        execution = getattr(self, "member_execution", None)
        if execution is not None:
            return execution.forward(self.model, *args, **kwargs)
        return self.model(*args, **kwargs)


def _scaler(name):
    match name:
        case "standard":
            return StandardScaler()
        case "minmax":
            return MinMaxScaler(feature_range=(-1, 1))
        case "robust":
            return RobustScaler()
        case "power":
            return PowerTransformer()
        case "quantile-uniform" | "quantile-normal":
            return QuantileTransformer(output_distribution=name.removeprefix("quantile-"))
        case "log1p":
            return Log1pScaler()
        case None:
            return None
        case _:
            raise ValueError(f"Unsupported TabDPT normalizer {name!r}")

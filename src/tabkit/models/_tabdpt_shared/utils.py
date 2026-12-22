from collections import deque
from functools import wraps
from typing import Literal

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel


def generate_random_permutation(N, seed=None):
    generator = torch.Generator()
    if seed is not None:
        generator.manual_seed(seed)

    return torch.randperm(N, generator=generator)


def flash_context(func):
    @wraps(func)
    def wrapper(self, *args, **kwargs):
        if getattr(self, "use_flash", False):
            assert torch.cuda.is_available(), "FlashAttention requires CUDA support"
            bf_support = torch.cuda.get_device_capability()[0] >= 8
            dtype = torch.bfloat16 if bf_support else torch.float16
            with (
                torch.autocast(device_type="cuda", dtype=dtype),
                sdpa_kernel(SDPBackend.FLASH_ATTENTION),
            ):
                return func(self, *args, **kwargs)
        else:
            return func(self, *args, **kwargs)

    return wrapper


def maskmean(x, mask, dim):
    x = torch.where(mask, x, 0)
    return x.sum(dim=dim, keepdim=True) / mask.sum(dim=dim, keepdim=True)


def maskstd(x, mask, dim=0):
    num = mask.sum(dim=dim, keepdim=True)
    if x.size(dim) == 1:
        return torch.zeros_like(num, dtype=x.dtype)
    mean = maskmean(x, mask, dim=dim)
    diffs = torch.where(mask, mean - x, 0)
    variance = (diffs**2).sum(dim=dim, keepdim=True) / (num - 1)
    if variance.requires_grad:
        # The padded constant columns have zero std and a zero subgradient.
        constant = variance == 0
        return variance.masked_fill(constant, 1).sqrt().masked_fill(constant, 0)
    return variance ** 0.5


def normalize_data(data, eval_pos=-1, dim=0, return_mean_std: bool = False):
    X = data[:eval_pos] if eval_pos > 0 else data
    mask = ~torch.isnan(X)
    mean = maskmean(X, mask, dim=dim)
    std = maskstd(X, mask, dim=dim) + 1e-6
    data = (data - mean) / std
    if return_mean_std:
        return data, mean, std
    return data


def _clip_bounds(data, eval_pos, n_sigma, dim):
    X = data[:eval_pos] if eval_pos > 0 else data
    mask = ~torch.isnan(X)
    mean = maskmean(X, mask, dim=dim)
    cutoff = n_sigma * maskstd(X, mask, dim=dim)
    mask = mask & (cutoff >= torch.abs(X - mean))
    cutoff = n_sigma * maskstd(X, mask, dim=dim)
    return mean - cutoff, mean + cutoff


def clip_outliers(data, eval_pos=-1, n_sigma=4, dim=0):
    return torch.clip(data, *_clip_bounds(data, eval_pos, n_sigma, dim))


def normalized_rows(rows, support, sigma, *, store=None, cache=None):
    """Fit both clipping passes on support only. Cached calls take query rows only."""
    if cache is not None:
        first, mean, std, last = cache["normalization"]
        return ((rows.clip(*first) - mean) / std).clip(*last)
    first = _clip_bounds(rows, support, sigma, 0)
    scaled, mean, std = normalize_data(rows.clip(*first), support, return_mean_std=True)
    last = _clip_bounds(scaled, support, sigma, 0)
    if store is not None:
        store["normalization"] = (first, mean, std, last)
        store["rows"] = support
        store["layers"] = []
    return scaled.clip(*last)


def convert_to_torch_tensor(input):
    if isinstance(input, np.ndarray):
        return torch.from_numpy(input)
    elif torch.is_tensor(input):
        return input
    else:
        raise TypeError("Input must be a NumPy array or a PyTorch tensor.")


def pad_x(X: torch.Tensor, num_features: int = 100):
    if num_features is None:
        return X
    n_features = X.shape[-1]
    if n_features > num_features:
        raise ValueError(f"TabDPT received {n_features} features but supports at most {num_features}")
    if n_features == num_features:
        return X
    return torch.nn.functional.pad(X, (0, num_features - n_features))


class FAISS:
    """Exact brute-force kNN with torch, equivalent to faiss.IndexFlatL2/IndexFlatIP.

    The upstream release uses FAISS flat indexes, i.e. exhaustive search rather than
    an approximate index. Rank neighbors by L2 distance or inner product
    without a native FAISS dependency.
    """

    def __init__(self, X, metric: Literal["l2", "ip"] = "l2"):
        assert isinstance(X, np.ndarray), "X must be a numpy array"
        if metric not in ("l2", "ip"):
            raise ValueError('metric must be "l2" or "ip"')
        self.metric = metric
        self.data = torch.from_numpy(np.ascontiguousarray(X).astype(np.float32))
        self.seed = None
        # The upstream estimator assigns ``index.seed``; keep the attribute shape.
        self.index = self

    def get_knn_indices(self, queries, k):
        if isinstance(queries, torch.Tensor):
            q = queries.detach().cpu().to(torch.float32)
        else:
            q = torch.from_numpy(np.ascontiguousarray(queries).astype(np.float32))
        x = self.data
        assert isinstance(k, int) and 0 < k <= x.shape[0]
        largest = self.metric == "ip"
        if largest:
            scores = q @ x.T
        else:
            # The matrix-multiplication formula can round a near match to the
            # same distance as an exact match. Euclidean distances rank the same
            # as squared L2, so compute them directly before selecting neighbors.
            scores = torch.cdist(q, x, compute_mode="donot_use_mm_for_euclid_dist")
        values, indices = scores.topk(min(k + 1, len(x)), dim=-1, largest=largest)
        selected = indices[:, :k]
        if k < len(x):
            at_boundary = values[:, k - 1] == values[:, k]
            if at_boundary.any():
                if largest:
                    for row in at_boundary.nonzero().flatten().tolist():
                        cutoff = values[row, k - 1]
                        qualifying = (scores[row] >= cutoff).nonzero().flatten()
                        strictly_better = scores[row, qualifying] > cutoff
                        ties = deque()
                        better_rows = []
                        for index, better in zip(qualifying.tolist(), strictly_better.tolist()):
                            if better:
                                better_rows.append(index)
                                if len(ties) + len(better_rows) > k:
                                    ties.popleft()
                            elif len(ties) + len(better_rows) < k:
                                ties.append(index)
                        selected[row] = torch.tensor(better_rows + list(ties))
                else:
                    selected[at_boundary] = scores[at_boundary].argsort(
                        dim=-1, stable=True
                    )[:, :k]
        tied = (values[:, :k].diff(dim=-1) == 0).any(dim=-1)
        if largest and k < len(x):
            # Replacing a cutoff tie can also change the order of the winning rows.
            tied |= at_boundary
        if tied.any():
            # FAISS returns equal L2 values by increasing index and IP by decreasing index.
            ordered = selected[tied].sort(dim=-1, descending=largest).values
            order = scores[tied].gather(1, ordered).argsort(
                dim=-1, descending=largest, stable=True
            )
            selected[tied] = ordered.gather(1, order)
        return selected.contiguous().numpy()


class Log1pScaler:
    def fit(self, X: np.ndarray):
        pass

    def fit_transform(self, X: np.ndarray):
        return np.log1p(np.abs(X)) * np.sign(X)

    def transform(self, X: np.ndarray):
        return np.log1p(np.abs(X)) * np.sign(X)

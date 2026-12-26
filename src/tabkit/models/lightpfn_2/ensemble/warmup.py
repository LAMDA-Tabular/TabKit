# Adapted from LightPFN 2.0.1 (Apache-2.0); see ../NOTICE.
"""Warm up common LightPFN-2 inference shapes using seeded synthetic tables.

Triton caches each variant on first use. Rare shapes may still trigger compilation
during inference. The warm-up preserves the caller's NumPy and PyTorch RNG states."""

from __future__ import annotations

import gc
import time

import numpy as np
import torch

# (context rows, features, categorical features, classes; 0 = regression), chosen to cover the Triton
# specializations that the default configurations reach: one-pass and cached contexts, with and without categorical columns, binary and
# multiclass heads (one-vs-rest and one-vs-one members), narrow tables and the wide paths (above 160 features and
# above the 500-feature screen), small (below the Triton and fp16 thresholds), short and long contexts.
GRID = (
    (200, 4, 0, 2),
    (512, 8, 0, 2),
    (2_048, 10, 0, 2),
    (6_144, 24, 0, 2),
    (6_144, 24, 3, 2),
    (6_144, 24, 0, 5),
    (6_144, 24, 3, 5),
    (20_480, 24, 0, 2),
    (20_480, 24, 3, 6),
    (20_480, 200, 0, 3),
    (2_048, 72, 0, 2),
    (1_536, 200, 0, 2),
    (768, 640, 0, 2),
    (200, 4, 0, 0),
    (512, 8, 0, 0),
    (2_048, 10, 0, 0),
    (6_144, 24, 0, 0),
    (6_144, 24, 3, 0),
    (20_480, 24, 0, 0),
    (2_048, 72, 0, 0),
    (1_536, 200, 0, 0),
    (768, 640, 0, 0),
)
QUERY_ROWS = (64, 5_000)


def _table(rng, n, m, n_cat, n_classes):
    X = rng.standard_normal((n, m)).astype(np.float32)
    if n_cat:
        X[:, :n_cat] = rng.integers(0, 6, size=(n, n_cat))
    X[rng.random((n, m)) < 0.02] = np.nan
    signal = np.nansum(X[:, : min(m, 4)], axis=1)
    if n_classes:
        y = np.digitize(signal, np.quantile(signal, np.linspace(0, 1, n_classes + 1)[1:-1]))
    else:
        y = signal + 0.1 * rng.standard_normal(n)
    return X, y


def warmup(device, *, checkpoints, n_estimators):
    """Exercise cached and uncached predictions with one source network per task."""
    from ..._lightpfn_shared.device import kind, resolve_device
    from ..checkpoint import weights
    from ..layers import _triton_ops

    start = time.perf_counter()
    dev = resolve_device(device)
    if kind(dev) != "cuda" or not _triton_ops.triton_enabled():
        return {"device": str(dev), "fits": 0, "seconds": 0.0, "skipped": "no Triton kernels on this device"}
    from .classification import LightPFNClassifier
    from .regression import LightPFNRegressor

    members = sorted({1, int(n_estimators)})
    fits, skipped = 0, []
    np_state = np.random.get_state()
    tdev = torch.device(dev)
    # every GPU's generator is restored, and the kernels launch on the chosen device
    with torch.random.fork_rng(devices=list(range(torch.cuda.device_count()))), torch.cuda.device(tdev):
        try:
            rng = np.random.default_rng(0)
            models = {}
            for n, m, n_cat, n_classes in GRID:
                task = "classification" if n_classes else "regression"
                if task not in checkpoints:
                    continue
                estimator = LightPFNClassifier if n_classes else LightPFNRegressor
                X, y = _table(rng, n + max(QUERY_ROWS), m, n_cat, n_classes)
                Xc, yc, Xq = X[:n], y[:n], X[n:]
                for ne in members:
                    for cache in (False, True):
                        case = (n, m, n_cat, n_classes, ne, cache)
                        try:
                            if task not in models:
                                models[task] = weights.load_model(checkpoints[task])
                            est = estimator(model=models[task], device=dev, n_estimators=ne, cache_context=cache)
                            est.fit(Xc, yc)
                            for q in QUERY_ROWS:
                                (est.predict_proba if n_classes else est.predict)(Xq[:q])
                            fits += 1
                        except (torch.cuda.OutOfMemoryError, MemoryError) as exc:
                            skipped.append((case, type(exc).__name__))
                        except RuntimeError as exc:
                            if "out of memory" not in str(exc).lower():
                                raise
                            skipped.append((case, "out of memory"))
                        finally:
                            est = None
                        if skipped and skipped[-1][0] == case:
                            gc.collect()
                            torch.cuda.empty_cache()
            torch.cuda.synchronize(tdev)
        finally:
            np.random.set_state(np_state)
    return {"device": str(dev), "fits": fits, "skipped": skipped, "seconds": round(time.perf_counter() - start, 2)}

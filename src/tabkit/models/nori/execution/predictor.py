# Adapted from Nori (Apache-2.0). See ../NOTICE.
"""Orchestrate the released Nori regression recipe on a fitted TabKit network."""

from __future__ import annotations

import importlib.util
import logging
import os
import types
import warnings

import numpy as np
import torch

from ....processing_config import PostprocessingConfig
from .budget import NoriBudget
from .context_cache import NoriContextCache
from .decoding import NoriDecoder
from .degradation import (
    ContextSubsampledWarning,
    DegradedPipelineWarning,
)
from .features import NoriFeatures
from .grouped import try_grouped
from .memory_policy import (
    ContextTooLargeError,
    MemoryPolicy,
)
from .single import run_members

logger = logging.getLogger(__name__)


# Opt-in exact-serving mode: keep every ensemble member at B=1, but replay the
# cached per-layer eager kernels through CUDA graphs. This preserves B=1
# arithmetic while removing most Python/kernel-launch overhead on repeated,
# fixed-shape resident-cache queries. It is deliberately not the default:
# graph capture has a cold-start and persistent-memory cost, and is intended
# for fit-once/serve-many workloads.
EXACT_CACHED_CUDAGRAPHS_ENV = "SYNTHEFY_EXACT_CACHED_CUDAGRAPHS"


class NoriPredictor:
    """Coordinate Nori member transforms, memory planning and regression decoding."""

    def __init__(
        self,
        device: torch.device,
        model: torch.nn.Module,
        inference_config: list,
        seed: int = 0,
        augmentations: tuple | list | None = None,
        yj_skew_threshold: float = 10.0,
        quantile_collapse: str = "mean",
        memory_policy: "MemoryPolicy | dict | str | None" = None,
        postprocessing: PostprocessingConfig | None = None,
    ):
        """Execute an already resolved recipe on the fitted head's network."""
        self.model = model
        self.device = device
        self.mix_precision = device.type == "cuda"
        self.seed = seed
        self.augmentations = tuple(augmentations) if augmentations else ()
        self.yj_skew_threshold = float(yj_skew_threshold)

        self.features = NoriFeatures(inference_config, seed)
        self.budget = NoriBudget(device, inference_config, memory_policy, self._bare_model(), self.mix_precision)
        self.cache = NoriContextCache(device, seed)
        self.decoder = NoriDecoder(
            self._bare_model(), self.mix_precision, postprocessing, quantile_collapse=quantile_collapse,
        )
        self.member_cache_execution = None

    @property
    def memory_report_(self):
        return self.budget.memory_report_

    def _warn_once_per_call(self, key: str, message: str, category) -> None:
        """Emit ``message`` at most once per public ``predict`` call.

        The runtime warnings (plain-loop fallback, context subsampling) describe the
        REQUEST, so once per request is right -- but they are raised inside
        ``_predict_reg_single``, which runs once per inference pipeline (16 on the
        default config). Emitting there directly produced 16 identical copies per
        predict, and Python's per-location de-duplication does not help because
        ``stacklevel`` attributes them to a varying frame.

        Args:
            key: stable identifier for this warning kind.
            message: the full warning text.
            category: warning class to raise.
        """
        seen = getattr(self, "_warned_this_call", None)
        if seen is None:
            seen = self._warned_this_call = set()
        if key in seen:
            return
        seen.add(key)
        warnings.warn(message, category, stacklevel=4)

    def _log_once_per_call(self, key: str, level: int, message: str) -> None:
        """Log ``message`` at most once per public ``predict`` call.

        Same reason as :meth:`_warn_once_per_call`, for the logger: these sites run once
        per inference pipeline, and Python's logging has no de-duplication at all. With
        no handler configured, logging's handler-of-last-resort writes WARNING to
        stderr, so a user saw 16 identical lines per predict (measured 32 across two
        calls) before this.

        Args:
            key: stable identifier for this log kind.
            level: logging level.
            message: the full text.
        """
        seen = getattr(self, "_logged_this_call", None)
        if seen is None:
            seen = self._logged_this_call = set()
        if key in seen:
            return
        seen.add(key)
        logger.log(level, "%s", message)

    def predict(
        self, x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray, return_distribution: bool = False
    ) -> np.ndarray:
        """Predict points or the ensemble distribution on the original target scale."""
        self._warned_this_call = set()
        self._logged_this_call = set()
        self._exact_cudagraph_step_marked = False
        self.budget.reset()
        if not self._exact_cached_cudagraphs_requested():
            bare_model = self._bare_model()
            if getattr(bare_model, "_exact_cudagraphs_enabled", False):
                self._disable_exact_cached_cudagraphs(bare_model)
        # The encoder can also train a feature decoder. Skip it only during prediction.
        model = self._bare_model()
        previous = getattr(model, "_skip_feature_decoder", False)
        model._skip_feature_decoder = True
        try:
            return self._predict_reg(x_train, y_train, x_test, return_distribution=return_distribution)
        finally:
            model._skip_feature_decoder = previous

    def _bare_model(self):
        """Reach the underlying network when torch.compile wraps the model."""
        return getattr(self.model, "_orig_mod", self.model)

    def _predict_reg(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_test: np.ndarray,
        return_distribution: bool = False,
    ) -> np.ndarray:
        """Apply the optional Yeo-Johnson ensemble only to point predictions."""
        if return_distribution:
            return self._predict_reg_single(
                x_train,
                y_train,
                x_test,
                return_distribution=True,
            )
        base_pred = self._predict_reg_single(
            x_train,
            y_train,
            x_test,
        )
        if "yj" not in self.augmentations:
            return base_pred

        # Conditional YJ gate: only apply if y_train is sufficiently skewed.
        # Use bias=False for unbiased estimator; robust to NaN via nan_to_num.
        try:
            from scipy import stats as _stats

            y_np = np.asarray(y_train, dtype=np.float64)
            y_np = y_np[np.isfinite(y_np)]
            if len(y_np) < 10:
                return base_pred
            y_skew = float(_stats.skew(y_np, bias=False))
        except Exception:
            return base_pred
        if not np.isfinite(y_skew) or abs(y_skew) < self.yj_skew_threshold:
            # Skew below threshold — YJ not needed / harmful
            return base_pred

        # --- Yeo-Johnson target transform ensemble pass ---
        try:
            import warnings as _warnings

            from sklearn.preprocessing import PowerTransformer

            y_train_arr = np.asarray(y_train, dtype=np.float64).reshape(-1, 1)
            pt = PowerTransformer(method="yeo-johnson", standardize=True)
            with _warnings.catch_warnings():
                _warnings.simplefilter("ignore")
                y_train_yj = pt.fit_transform(y_train_arr).ravel()

            # Predict in YJ-transformed target space
            pred_yj_space = self._predict_reg_single(
                x_train,
                y_train_yj,
                x_test,
            )
            # base_pred may be torch.Tensor; normalize to numpy for transform
            pred_yj_np = (
                pred_yj_space.detach().cpu().numpy() if torch.is_tensor(pred_yj_space) else np.asarray(pred_yj_space)
            )

            # Clip in-transformed-space before inverse to avoid explosion
            y_tr_min, y_tr_max = y_train_yj.min(), y_train_yj.max()
            clip_range = (y_tr_max - y_tr_min) * 3.0 + 1e-6
            pred_yj_np_clipped = np.clip(pred_yj_np, y_tr_min - clip_range, y_tr_max + clip_range)

            with _warnings.catch_warnings():
                _warnings.simplefilter("ignore")
                pred_inv = pt.inverse_transform(pred_yj_np_clipped.reshape(-1, 1)).ravel()

            # Convert base_pred to numpy for averaging
            base_np = base_pred.detach().cpu().numpy() if torch.is_tensor(base_pred) else np.asarray(base_pred)
            base_np = base_np.ravel()
            pred_inv = pred_inv.ravel()

            # Per-row fallback: if inverse produced NaN/inf, use identity pass
            bad = ~np.isfinite(pred_inv)
            if bad.any():
                pred_inv[bad] = base_np[bad]

            ensembled = 0.5 * (base_np + pred_inv)

            # Return same type as base_pred
            if torch.is_tensor(base_pred):
                return torch.as_tensor(ensembled, dtype=base_pred.dtype, device=base_pred.device)
            return ensembled
        except DegradedPipelineWarning:
            # A warning escalated to an exception is a caller DEMANDING to hear
            # about degradation -- it is not a YJ failure to swallow. Warnings are
            # Exceptions, so without this the blanket handler below would catch it
            # and turn strict_pipeline() back into a silent degradation on this path.
            raise
        except Exception as _e:
            print(f"  [YJ] augmentation failed ({type(_e).__name__}: {_e}), falling back to identity-only prediction")
            return base_pred

    @staticmethod
    def _exact_cached_cudagraphs_requested() -> bool:
        return os.environ.get(EXACT_CACHED_CUDAGRAPHS_ENV, "0") == "1"

    def _maybe_enable_exact_cached_cudagraphs(self, bare_model) -> bool:
        """Compile cached B=1 encoder layers with the eager CUDA-graph backend.

        Unlike Inductor, the ``cudagraphs`` backend replays the original eager
        kernels and therefore preserves B=1 output bits. The compiled unbound
        method is shared by every encoder layer, mirroring training's regional
        compilation pattern without compiling one graph per layer instance.
        """
        if not self._exact_cached_cudagraphs_requested():
            return False
        attempted = getattr(bare_model, "_exact_cudagraphs_attempted", False)
        if attempted:
            return bool(getattr(bare_model, "_exact_cudagraphs_enabled", False))
        bare_model._exact_cudagraphs_attempted = True

        try:
            device = self.device if isinstance(self.device, torch.device) else torch.device(self.device)
        except (TypeError, RuntimeError):
            return False
        layers = getattr(getattr(bare_model, "transformer_encoder", None), "layers", None)
        if device.type != "cuda" or not layers or not hasattr(torch, "compile"):
            return False
        # Torch's backend discovery imports setuptools through its CPU ISA probe.
        # Serving-minimal environments may intentionally omit it; exact mode must
        # then remain a safe eager B=1 fallback instead of failing a request.
        if importlib.util.find_spec("setuptools") is None:
            self._log_once_per_call(
                "exact_cudagraphs_unavailable",
                logging.WARNING,
                f"{EXACT_CACHED_CUDAGRAPHS_ENV}=1 requested, but setuptools is "
                "unavailable; using exact eager B=1 inference.",
            )
            return False
        try:
            original = type(layers[0]).forward_test_with_cache
            compiled = torch.compile(
                original,
                backend="cudagraphs",
                dynamic=False,
                fullgraph=False,
            )
        except Exception as exc:  # pragma: no cover - backend availability varies
            self._log_once_per_call(
                "exact_cudagraphs_unavailable",
                logging.WARNING,
                f"Could not initialize exact cached CUDA graphs "
                f"({type(exc).__name__}: {exc}); using eager B=1 inference.",
            )
            return False
        for layer in layers:
            layer.forward_test_with_cache = types.MethodType(compiled, layer)
        bare_model._exact_cudagraphs_original = original
        bare_model._exact_cudagraphs_enabled = True
        return True

    @staticmethod
    def _is_torch_compiler_failure(exc: Exception) -> bool:
        module = type(exc).__module__
        return module.startswith(("torch._dynamo", "torch._inductor"))

    def _disable_exact_cached_cudagraphs(self, bare_model) -> None:
        original = getattr(bare_model, "_exact_cudagraphs_original", None)
        layers = getattr(getattr(bare_model, "transformer_encoder", None), "layers", ())
        if original is not None:
            for layer in layers:
                layer.forward_test_with_cache = types.MethodType(original, layer)
        bare_model._exact_cudagraphs_enabled = False

    def _apply_context_cache_exact_safe(self, bare_model, x_test, context, **kwargs):
        enabled = self._maybe_enable_exact_cached_cudagraphs(bare_model)
        if enabled and not getattr(self, "_exact_cudagraph_step_marked", False):
            torch.compiler.cudagraph_mark_step_begin()
            self._exact_cudagraph_step_marked = True
        try:
            return bare_model.apply_context_cache(x_test, context, **kwargs)
        except Exception as exc:
            if not enabled or not self._is_torch_compiler_failure(exc):
                raise
            self._disable_exact_cached_cudagraphs(bare_model)
            self._log_once_per_call(
                "exact_cudagraphs_runtime_fallback",
                logging.WARNING,
                f"Exact cached CUDA-graph compilation failed at runtime "
                f"({type(exc).__name__}: {exc}); retrying with eager B=1 inference.",
            )
            return bare_model.apply_context_cache(x_test, context, **kwargs)

    def _predict_reg_single(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_test: np.ndarray,
        return_distribution: bool = False,
    ) -> np.ndarray:
        # Check size constraints to avoid OOM
        n_features = x_train.shape[1] if x_train.ndim > 1 else 1
        n_samples_train = x_train.shape[0]
        n_samples_test = x_test.shape[0]
        requested_policy = self.budget.policy()
        MAX_ELEMENTS_BUDGET = self.budget.max_elements()

        # Calculate elements for one full forward pass (train + 1 test row at
        # minimum). Use the post-HighDimFeatureSelector feature count — the
        # model never sees the raw count when the config reduces dimensionality.
        budget_n_features = self.budget.effective_features(n_features, x_train)
        base_elements = (n_samples_train + 1) * budget_n_features
        dropped_context_rows = 0
        if base_elements > MAX_ELEMENTS_BUDGET and not requested_policy.stream_context:
            if not requested_policy.allow_subsample:
                raise ContextTooLargeError(
                    "memory_policy={'allow_subsample': False} forbids reducing context "
                    f"(n_train={n_samples_train}, eff_features={budget_n_features}, "
                    f"base_elements={base_elements} > budget={MAX_ELEMENTS_BUDGET}). "
                    "Increase memory_policy['elements_budget'] to use the full context."
                )
            max_train_samples = max(10, MAX_ELEMENTS_BUDGET // (2 * budget_n_features))
            dropped_context_rows = n_samples_train - max_train_samples
            _subsample_msg = (
                f"Nori: context subsampled {n_samples_train} -> {max_train_samples} rows "
                f"({dropped_context_rows} dropped) to fit an element budget of "
                f"{MAX_ELEMENTS_BUDGET} (base_elements={base_elements}, "
                f"eff_features={budget_n_features}). Raise "
                f"memory_policy={{'elements_budget': N}} for full context, or set "
                f"memory_policy={{'allow_subsample': False}} to make this an error."
            )
            self._log_once_per_call("subsample", logging.WARNING, _subsample_msg)
            # Same category tree as the SVD fallback: one escalation forbids every
            # fallback that hands the model less than the config promised.
            self._warn_once_per_call("subsample", _subsample_msg, ContextSubsampledWarning)
            # Randomly subsample the training data
            rng = np.random.default_rng(self.seed)
            idx = rng.choice(n_samples_train, max_train_samples, replace=False)
            x_train = x_train[idx]
            y_train = y_train[idx]
            n_samples_train = len(x_train)

        x_train, y_train = self.features.validate_data(
            x_train,
            y_train,
            reset=True,
            validate_separately=False,
            accept_sparse=False,
            dtype=None,
            ensure_all_finite=False,
        )
        x_test = self.features.validate_data(
            x_test, reset=False, validate_separately=False, accept_sparse=False, dtype=None, ensure_all_finite=False
        )

        x_train_base, x_test_base, categorical_idx = self.features.prepare(
            x_train,
            x_test,
        )

        inputs = dict(
            x_train_base=x_train_base, x_test_base=x_test_base,
            y_train=y_train, categorical_idx=categorical_idx,
            n_samples_train=n_samples_train, n_samples_test=n_samples_test,
            budget_n_features=budget_n_features, max_elements_budget=MAX_ELEMENTS_BUDGET,
            dropped_context_rows=dropped_context_rows,
        )
        if self.member_cache_execution is not None:
            outputs = self.member_cache_execution.run(self, self._bare_model(), **inputs)
        else:
            outputs = try_grouped(self, self._bare_model(), **inputs)
        if outputs is None:
            outputs = run_members(self, **inputs, requested_policy=requested_policy)
        output = self.decoder.combine(torch.stack(outputs))
        return output if return_distribution else self.decoder.collapse(output)

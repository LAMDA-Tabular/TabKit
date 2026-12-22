# Adapted from Nori (Apache-2.0). See ../NOTICE.
"""Orchestrate the released Nori regression recipe on a fitted TabKit network."""

from __future__ import annotations

import contextlib
import importlib.util
import logging
import os
import types
import warnings
from typing import Literal

import numpy as np
import torch

from ....processing_config import PostprocessingConfig
from ..layers.layer import RMSNorm
from .budget import NoriBudget
from .context_cache import NoriContextCache
from .decoding import NoriDecoder
from .degradation import (
    ContextSubsampledWarning,
    DegradedPipelineWarning,
)
from .features import NoriFeatures
from .grouped import try_grouped
from .inference_method import DistributedInference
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
        mix_precision: bool = True,
        mask_prediction: bool = False,
        inference_with_DDP: bool = False,
        seed: int = 0,
        augmentations: tuple | list | None = None,
        yj_skew_threshold: float = 10.0,
        quantile_collapse: str = "mean",
        bar_temperature: float = 1.0,
        bar_point_estimator: str = "mean",
        discrete_y_snap_max_unique: int = 0,
        memory_policy: "MemoryPolicy | dict | str | None" = None,
        skip_unused_feature_decoder: bool = True,
        native_rms_norm: bool | None = None,
        postprocessing: PostprocessingConfig | None = None,
    ):
        """Execute an already resolved recipe on the fitted head's network."""
        self.model = model
        self.device = device
        self.mix_precision = mix_precision
        self.seed = seed
        self.mask_prediction = mask_prediction
        self.skip_unused_feature_decoder = bool(skip_unused_feature_decoder)
        self.native_rms_norm = None if native_rms_norm is None else bool(native_rms_norm)
        self.inference_with_DDP = inference_with_DDP
        if self.inference_with_DDP and self.mask_prediction:
            raise ValueError("inference_with_DDP does not support mask_prediction")
        if self.inference_with_DDP and memory_policy is not None:
            raise ValueError("inference_with_DDP does not support memory_policy")
        self.augmentations = tuple(augmentations) if augmentations else ()
        self.yj_skew_threshold = float(yj_skew_threshold)

        device_type = device.type if isinstance(device, torch.device) else str(device).split(":")[0]
        if device_type == "cpu":
            self.mix_precision = False
            print("Mixed precision is not supported for CPU inference, so it has been automatically disabled")
        elif device_type == "mps" and self.mix_precision:
            # MPS autocast uses float16, while Nori's CPU path and checkpoint
            # weights use float32. The reduced precision can materially change
            # regression quality even when every output remains finite.
            self.mix_precision = False
            logger.info("Mixed precision is disabled on MPS to preserve inference quality")

        if self.mask_prediction and getattr(self._bare_model(), "feature_decoder", None) is None:
            raise ValueError(
                "mask_prediction=True requires a model with feature_decoder; "
                "the supplied model explicitly omits that head"
            )

        self.features = NoriFeatures(inference_config, seed, mask_prediction)
        self.budget = NoriBudget(device, inference_config, memory_policy, self._bare_model(), self.mix_precision)
        self.cache = NoriContextCache(device, seed)
        self.decoder = NoriDecoder(
            self._bare_model(), device, self.mix_precision, postprocessing,
            quantile_collapse=quantile_collapse, bar_temperature=bar_temperature,
            bar_point_estimator=bar_point_estimator, discrete_y_snap_max_unique=discrete_y_snap_max_unique,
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
        """
        Perform regression inference using the Nori model

        Args:
        x_train: Training data x
        y_train: Training data y
        x_test:  Testing data x
        return_distribution: when True, return the full per-row quantile bank
            (shape [n_test, num_reg_quantiles] for a pinball head, or the
            ensemble-averaged bar-distribution logits [n_test, num_bars] for a
            bar_distribution head) WITHOUT collapsing to a point estimate. The
            point-estimate post-processing (quantile collapse, discrete-y snap)
            and the Yeo-Johnson point ensemble are skipped — the raw decoder
            output is the predictive distribution callers want for scoring.
        """
        # Reset the per-call de-duplication sets. The runtime warnings and logs
        # below are raised once per inference pipeline (16 on the default
        # config); these make them once per user-visible predict instead.
        self._warned_this_call = set()
        self._logged_this_call = set()
        self._exact_cudagraph_step_marked = False
        self.budget.reset()
        if not self._exact_cached_cudagraphs_requested():
            bare_model = self._bare_model()
            if getattr(bare_model, "_exact_cudagraphs_enabled", False):
                self._disable_exact_cached_cudagraphs(bare_model)
        with self._execution_overrides():
            if return_distribution:
                return self._predict_reg(x_train, y_train, x_test, return_distribution=True)
            preds = self._predict_reg(x_train, y_train, x_test)
        if self.decoder.discrete_y_snap_max_unique > 0:
            preds = self.decoder.snap_discrete(y_train, preds)
        return preds

    def _bare_model(self):
        """Unwrap DDP / torch.compile wrappers to reach the backbone module."""
        model_ref = self.model
        if hasattr(model_ref, "module"):
            model_ref = model_ref.module
        # torch.compile wraps in an OptimizedModule; attributes set on the
        # wrapper never reach the module whose forward actually reads them, so
        # _skip_feature_decoder would silently do nothing.
        model_ref = getattr(model_ref, "_orig_mod", model_ref)
        return model_ref

    @contextlib.contextmanager
    def _execution_overrides(self):
        """Apply the execution-only speedups for the duration of one call.

        Both settings live on the model object, and ``model=`` may hand us a
        module the caller also trains with or uses for imputation elsewhere.
        Mutating it permanently would be a silent action at a distance — a
        leaked ``_skip_feature_decoder`` would zero the feature-reconstruction
        loss of a subsequent training step. So every change is undone on exit,
        including on exception.
        """
        model = self._bare_model()
        undo = []

        # Gate on mask_prediction at call time, not construction time: callers
        # do flip the attribute on an existing predictor.
        if self.skip_unused_feature_decoder and not self.mask_prediction:
            previous = getattr(model, "_skip_feature_decoder", False)
            if not previous:
                model._skip_feature_decoder = True
                undo.append(lambda: setattr(model, "_skip_feature_decoder", previous))

        # None = inherit the model's current setting and touch nothing.
        if self.native_rms_norm is not None:
            want = self.native_rms_norm
            for module in model.modules():
                if isinstance(module, RMSNorm) and module.use_native != want:
                    had = module.use_native
                    module.use_native = want
                    undo.append(lambda m=module, v=had: setattr(m, "use_native", v))

        try:
            yield
        finally:
            for revert in reversed(undo):
                revert()

    def get_embeddings(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_test: np.ndarray | None = None,
        data_source: Literal["test", "train"] = "test",
    ) -> np.ndarray:
        """Thin wrapper applying the execution overrides once for the call.

        Entering the context manager per query chunk would walk model.modules()
        on every chunk. Note the feature-decoder skip is inert here: the
        embedding forwards pass return_embeddings=True and return before the
        decode branch, so only native_rms_norm has any effect.
        """
        with self._execution_overrides():
            return self._get_embeddings_impl(x_train, y_train, x_test, data_source)

    def _get_embeddings_impl(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_test: np.ndarray | None = None,
        data_source: Literal["test", "train"] = "test",
    ) -> np.ndarray:
        """Extract per-row Nori embeddings for a context/query split.

        Runs each preprocessing pipeline (the inference ensemble) through the
        backbone with ``return_embeddings=True`` and collects the final-layer
        target-token representation for the requested rows.

        Args:
            x_train, y_train: context rows the model conditions on.
            x_test: query rows to embed. Required for ``data_source="test"``;
                genuinely ignored for ``data_source="train"`` (may be ``None``) —
                the context embeddings depend only on ``x_train``.
            data_source: ``"test"`` returns one embedding per query row,
                ``"train"`` returns one embedding per context row.

        Returns:
            ``np.ndarray`` of shape ``(n_estimators, n_samples, embed_dim)`` —
            one slice per preprocessing pipeline, never averaged. ``n_samples``
            is ``len(x_test)`` for ``data_source="test"`` and ``len(x_train)``
            for ``data_source="train"``.
        """
        if data_source not in ("test", "train"):
            raise ValueError(f"data_source must be 'test' or 'train', got {data_source!r}.")

        x_train, y_train = self.features.validate_data(
            x_train,
            y_train,
            reset=True,
            validate_separately=False,
            accept_sparse=False,
            dtype=None,
            ensure_all_finite=False,
        )
        if data_source == "train":
            # Context embeddings ignore the query rows entirely (the train branch
            # below uses a dummy query drawn from the context). Replace whatever
            # the caller passed with a single context row so no feature-count
            # check or full-size query preprocessing applies to unused input —
            # this is what lets x_test be omitted / mismatched for "train".
            x_test = x_train[:1]
        else:
            if x_test is None:
                raise ValueError("get_embeddings requires x_test for data_source='test'.")
            x_test = self.features.validate_data(
                x_test, reset=False, validate_separately=False, accept_sparse=False, dtype=None, ensure_all_finite=False
            )

        x_train_base, x_test_base, categorical_idx = self.features.prepare(
            x_train,
            x_test,
        )

        n_train = len(y_train)
        n_test = len(x_test)
        # Chunk the query rows along the same element budget the predictor uses,
        # so wide/large tables don't OOM while embedding.
        budget_n_features = self.budget.effective_features(x_train.shape[1] if x_train.ndim > 1 else 1, x_train)
        max_elements = self.budget.max_elements()

        # Context-size guard. Chunking below only splits the QUERY rows; every
        # forward still concatenates the full train context (and data_source=
        # "train" runs one unchunked forward over it). So when the context alone
        # is over budget, chunking cannot prevent an OOM. Unlike predict(), we do
        # NOT subsample the context here: it would silently change which rows
        # condition each embedding (breaking the NoriEmbedding OOF leakage
        # guarantee), and for data_source="train" it would return fewer rows than
        # requested. Raise a clear error instead — anything but OOM. This also
        # honors SYNTHEFY_FORBID_SUBSAMPLE by construction (we never subsample).
        base_elements = (n_train + 1) * budget_n_features
        if base_elements > max_elements:
            raise RuntimeError(
                f"get_embeddings: train context too large for the element budget "
                f"(n_train={n_train}, eff_features={budget_n_features}, "
                f"base_elements={base_elements} > budget={max_elements}). "
                f"Unlike predict(), embedding does not subsample the context "
                f"(it would change embedding semantics). Raise "
                f"SYNTHEFY_MAX_ELEMENTS_BUDGET or reduce the context size to run."
            )
        chunk_size = self.budget.query_chunk_size(max_elements, budget_n_features, n_train)

        # Run embeddings through the UNWRAPPED backbone (skip torch.compile). The
        # compiled graph is specialized for predict() and guards on the
        # return_embeddings bool (a dynamo constant); calling it with
        # return_embeddings=True fails those guards and triggers a second
        # multi-minute cold compile of a structurally different graph (early
        # return before the decoder) — a stall the predict-only warmup cannot
        # hide. The embedding path early-returns before the decoder, so it gains
        # nothing from the compiled decoder graph; eager is the right default for
        # this offline/OOF path.
        bare_model = self._bare_model()

        per_pipeline = []
        for id_pipe, pipe in enumerate(self.features.pipelines):
            y_ = y_train.copy()
            x_train_, x_test_ = self.features.transform_member(
                id_pipe, x_train_base, x_test_base, categorical_idx, y_
            )

            y_dev = torch.from_numpy(y_).float().to(self.device)
            train_t = torch.from_numpy(x_train_).float().to(self.device)
            # Feature positional embeddings are regenerated randomly on EVERY
            # forward pass (add_embeddings -> randn + orthogonal_). Reseed
            # immediately before each forward (below) so every query chunk — and
            # the data_source="train" forward — is embedded under the SAME random
            # basis. Seeding once here would leave chunks 2+ in an incomparable
            # subspace, adding a spurious chunk-boundary artifact and making
            # transform(X) depend on len(X). Mirrors _predict_reg_single.

            if data_source == "train":
                # Context embeddings are independent of the query rows, so one
                # forward with a single dummy query row suffices.
                x_all = torch.cat([train_t, train_t[:1]], dim=0).unsqueeze(0)
                y_all = torch.cat([y_dev, y_dev[:1]], dim=0).unsqueeze(0)
                bare_model.to(self.device)
                torch.manual_seed(self.seed)
                torch.cuda.manual_seed_all(self.seed)
                with (
                    torch.autocast(
                        device_type=self.device.type if isinstance(self.device, torch.device) else self.device,
                        enabled=self.mix_precision,
                    ),
                    torch.inference_mode(),
                ):
                    emb = bare_model(x=x_all, y=y_all, eval_pos=n_train, task_type="reg", return_embeddings=True)
                per_pipeline.append(emb[0, :n_train].float().cpu().numpy())
                continue

            # data_source == "test": embed every query row, chunked.
            test_t = torch.from_numpy(x_test_).float().to(self.device)
            chunks = []
            for i in range(0, n_test, chunk_size):
                end = min(i + chunk_size, n_test)
                x_all = torch.cat([train_t, test_t[i:end]], dim=0).unsqueeze(0)
                y_pad = torch.zeros(end - i, dtype=y_dev.dtype, device=y_dev.device)
                y_all = torch.cat([y_dev, y_pad], dim=0).unsqueeze(0)
                bare_model.to(self.device)
                torch.manual_seed(self.seed)
                torch.cuda.manual_seed_all(self.seed)
                with (
                    torch.autocast(
                        device_type=self.device.type if isinstance(self.device, torch.device) else self.device,
                        enabled=self.mix_precision,
                    ),
                    torch.inference_mode(),
                ):
                    emb = bare_model(x=x_all, y=y_all, eval_pos=n_train, task_type="reg", return_embeddings=True)
                chunks.append(emb[0, n_train:].float().cpu().numpy())
            per_pipeline.append(np.concatenate(chunks, axis=0))

        return np.stack(per_pipeline, axis=0)

    def _predict_reg(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_test: np.ndarray,
        return_distribution: bool = False,
    ) -> np.ndarray:
        if not getattr(self, "inference_with_DDP", False):
            return self._predict_reg_impl(
                x_train,
                y_train,
                x_test,
                return_distribution=return_distribution,
            )

        with DistributedInference(
            model=self.model,
            device=self.device,
            mix_precision=self.mix_precision,
        ) as inference:
            return self._predict_reg_impl(
                x_train,
                y_train,
                x_test,
                return_distribution=return_distribution,
                distributed_inference=inference,
            )

    def _predict_reg_impl(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_test: np.ndarray,
        return_distribution: bool = False,
        distributed_inference: DistributedInference | None = None,
    ) -> np.ndarray:
        """Regression predict with optional inference-time augmentations.

        Default: single pass on raw y_train.
        If 'yj' in self.augmentations AND |skew(y_train)| > yj_skew_threshold:
            ensemble [identity, Yeo-Johnson] passes.
        Otherwise (skew below threshold): return identity pass only.

        Ablation (96 datasets) showed unconditional YJ was net negative despite
        winning stock_fardamento02 (skew 17.7, +0.077 R²). The skew threshold
        default (10.0) preserves the wins on extreme-skew datasets while
        skipping moderately-skewed ones where YJ harms predictions.

        When return_distribution=True the YJ point ensemble is bypassed: it
        averages point predictions in original-y space and has no
        distribution-level analogue, so the distribution path returns the raw
        single-pass quantile bank.
        """
        if distributed_inference is None:
            predict_single = self._predict_reg_single
        else:

            def predict_single(
                x_train_single,
                y_train_single,
                x_test_single,
                return_distribution=False,
            ):
                return self._predict_reg_single_impl(
                    x_train_single,
                    y_train_single,
                    x_test_single,
                    return_distribution=return_distribution,
                    distributed_inference=distributed_inference,
                )

        if return_distribution:
            return predict_single(
                x_train,
                y_train,
                x_test,
                return_distribution=True,
            )
        base_pred = predict_single(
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
            pred_yj_space = predict_single(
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
        if not getattr(self, "inference_with_DDP", False):
            return self._predict_reg_single_impl(
                x_train,
                y_train,
                x_test,
                return_distribution=return_distribution,
            )

        with DistributedInference(
            model=self.model,
            device=self.device,
            mix_precision=self.mix_precision,
        ) as inference:
            return self._predict_reg_single_impl(
                x_train,
                y_train,
                x_test,
                return_distribution=return_distribution,
                distributed_inference=inference,
            )

    def _predict_reg_single_impl(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_test: np.ndarray,
        return_distribution: bool = False,
        distributed_inference: DistributedInference | None = None,
    ) -> np.ndarray:
        # Check size constraints to avoid OOM
        n_features = x_train.shape[1] if x_train.ndim > 1 else 1
        n_samples_train = x_train.shape[0]
        n_samples_test = x_test.shape[0]
        requested_policy = self.budget.policy()
        if requested_policy.stream_context and self.inference_with_DDP:
            raise NotImplementedError(
                "stream_context is not supported by distributed_inference; run one "
                "streamed context per model replica instead"
            )

        # If the number of elements is too large, we must chunk the test set to avoid OOM.
        # The default is VRAM-aware: anchored at 2M elements for a ~24GB GPU (the
        # historical conservative value) and scaled linearly with total VRAM, so a
        # large GPU (A100/H100/H200) uses big tables' full context instead of
        # silently subsampling, without manual tuning. SYNTHEFY_MAX_ELEMENTS_BUDGET
        # still overrides explicitly when set.
        MAX_ELEMENTS_BUDGET = self.budget.max_elements()

        # Calculate elements for one full forward pass (train + 1 test row at
        # minimum). Use the post-HighDimFeatureSelector feature count — the
        # model never sees the raw count when the config reduces dimensionality.
        budget_n_features = self.budget.effective_features(n_features, x_train)
        base_elements = (n_samples_train + 1) * budget_n_features
        dropped_context_rows = 0
        if base_elements > MAX_ELEMENTS_BUDGET and not requested_policy.stream_context:
            # Guard: SYNTHEFY_FORBID_SUBSAMPLE=1 makes context subsampling FAIL LOUDLY
            # instead of silently shrinking the training set. Use for full-context
            # evaluation where any subsampling must be visible, never silent.
            _forbid_env = os.environ.get("SYNTHEFY_FORBID_SUBSAMPLE") == "1"
            if not requested_policy.allow_subsample or _forbid_env:
                # Name whichever setting actually forbade it. Reporting the env var to
                # someone who set memory_policy={"allow_subsample": False} sends them hunting
                # a variable they never set.
                _source = "SYNTHEFY_FORBID_SUBSAMPLE=1" if _forbid_env else "memory_policy={'allow_subsample': False}"
                _remedy = "Raise memory_policy={'elements_budget': N} for full context, or allow subsampling."
                raise ContextTooLargeError(
                    f"{_source}: context subsampling required but forbidden "
                    f"(n_train={n_samples_train}, eff_features={budget_n_features}, "
                    f"base_elements={base_elements} > budget={MAX_ELEMENTS_BUDGET}). "
                    f"{_remedy}"
                )
            # If even the train set + 1 row is too big, we must subsample the training set
            max_train_samples = max(10, MAX_ELEMENTS_BUDGET // (2 * budget_n_features))
            # Not forbidden, so we proceed — but never SILENTLY: warn so a trimmed
            # context is always visible. Raise SYNTHEFY_MAX_ELEMENTS_BUDGET to keep
            # full context, or set SYNTHEFY_FORBID_SUBSAMPLE=1 to make this an error.
            # Never SILENTLY: both warn and log, with the exact row counts, so a
            # trimmed context is visible whichever channel the caller watches. The
            # count is also carried into memory_report_["dropped_context_rows"]
            # below, so it survives past the warning.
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
        outputs = None
        mask_predictions = []
        if distributed_inference is None:
            if self.member_cache_execution is not None:
                outputs = self.member_cache_execution.run(self, self._bare_model(), **inputs)
            else:
                outputs = try_grouped(self, self._bare_model(), **inputs)
        if outputs is None:
            outputs, mask_predictions = run_members(
                self, **inputs, requested_policy=requested_policy, distributed_inference=distributed_inference
            )
        members = torch.stack(outputs)
        output = self.decoder.combine(members)
        if return_distribution:
            # Return the ensemble-averaged decoder output BEFORE collapse: the
            # per-row quantile bank [n_test, num_reg_quantiles] (pinball head) or
            # bar-distribution logits [n_test, num_bars]. mask_prediction is not
            # combined with the distribution path.
            return output
        output = self.decoder.collapse(output)
        mask_prediction = np.stack(mask_predictions).mean(axis=0) if mask_predictions != [] else None

        if self.mask_prediction:
            return output, mask_prediction
        else:
            return output

"""TabArena's bag/refit lifecycle for native tabular foundation model heads."""

import logging
from contextlib import nullcontext
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from autogluon.core.constants import BINARY, MULTICLASS, REGRESSION
from autogluon.core.utils import normalize_pred_probas
from autogluon.tabular.models.abstract.abstract_torch_model import AbstractTorchModel

from tabkit import inference_preset
from tabkit._pinned_memory import reserve_pinned_memory
from tabkit.auto import native_family
from tabkit.diagnostics import record_batch_sizes as record_batch_sizes
from tabkit.frozen_weights import checkpoint_reductions
from tabkit.inference.loading import load_profile_head, network_reuse
from tabkit.inference.runtime import (
    TabInferenceState,
    prepare_profile_inputs,
    profile_threads,
)
from tabkit.integrations._tabarena_save import (
    loads_pinned_members,
    save_fitted_model,
)
from tabkit.nn._backends import operator_defaults, suspend_operator_recording

_pin_tensors_on_load = ContextVar("tabarena_pin_tensors_on_load", default=False)


class _PinTensorsOnLoad:
    """Expose the current artifact's policy through AutoGluon's class-level hook."""

    def __get__(self, instance, owner):
        return _pin_tensors_on_load.get()


class NativeTabArenaModel(AbstractTorchModel):
    """Run a registered inference preset through AutoGluon's bag/refit lifecycle."""

    ag_key = "TABKIT-NATIVE"
    ag_name = "TabKit"
    model_name = None
    pin_tensors_on_load = _PinTensorsOnLoad()
    _borrows_network = False
    # TabArena merges this flag into the temporary synthetic fit's parameters.
    cheap_hyperparameters = {"use_warmup_hyperparameters": True}

    _supported_problem_types = [BINARY, MULTICLASS, REGRESSION]
    seed_name = "random_state"
    default_num_gpus = 1
    default_resources_physical_cores_only = True
    _default_ag_args_ensemble_extra = {
        "fold_fitting_strategy": "sequential_local",
        "refit_folds": True,
        "vary_seed_across_folds": False,
    }

    @classmethod
    @suspend_operator_recording()
    def warmup(
        cls, *, problem_type=None, num_gpus=None, hyperparameters=None, **kwargs
    ):
        params = hyperparameters or {}
        name = params.get("model_name", cls.model_name)
        if name and num_gpus != 0 and torch.cuda.is_available():
            hook = inference_preset(name).benchmark_warmup
            if hook is not None:
                hook(problem_type, params)

    def __setstate__(self, state):
        # Deserialization creates its own module tree, including when tensors share storage.
        state.pop("_borrows_network", None)
        super().__setstate__(state)

    @classmethod
    def load(cls, path, reset_paths=True, verbose=True):
        pin = loads_pinned_members(path, cls.model_file_name)
        reservation = nullcontext(pin)
        if pin and torch.cuda.is_available():
            # AutoGluon can pin every CPU storage before member groups are
            # reconstructed. Bound that fast path by the uncompressed archive.
            tensors = Path(path) / cls.model_tensors_file_name
            torch.cuda.init()  # A fresh serving process has no host allocator stats yet.
            reservation = reserve_pinned_memory(tensors.stat().st_size, reclaim_on_pressure=True)
        with reservation as pin:
            token = _pin_tensors_on_load.set(pin)
            try:
                return super().load(path=path, reset_paths=reset_paths, verbose=verbose)
            finally:
                _pin_tensors_on_load.reset(token)

    def save(self, path=None, verbose=True, *, embed_weights=False):
        """Save the fitted model locally with checkpoint references or a standalone copy."""
        path = self.path if path is None else path
        if (
            self.model is None
            or "://" in str(path)
            or self._compiler is not None
            or self._get_compiler() is not None
        ):
            return super().save(path=path, verbose=verbose)

        reductions = {} if embed_weights else checkpoint_reductions(self.model.head)
        if reductions is not None and self.model.context is not None:
            reductions.update(self.model.context.checkpoint_execution_reductions())
        member_cache = (
            self._cache_device == "cpu_members" and self.model.context is not None
        )
        if reductions is None and not member_cache:
            return super().save(path=path, verbose=verbose)

        target = Path(path) / self.model_file_name
        if verbose:
            logging.getLogger(__name__).log(15, "Saving %s", target)
        original_device = self.device
        save_device = self._get_class_tags().get("set_device_on_save_to")
        move = (
            reductions is None
            and self._pickles_pretrained_weights()
            and save_device is not None
        )
        try:
            if move:
                self.set_device(save_device)
            save_fitted_model(self, target, reductions)
        finally:
            if move:
                self.set_device(original_device)
        return path

    def _set_default_params(self):
        self._set_default_param_value("cache_context", True)
        self._set_default_param_value("cache_device", None)
        self._set_default_param_value("column_types", "model")
        self._set_default_param_value("embed_weights", False)

    @classmethod
    def _get_model_params_static(
        cls, hyperparameters, convert_search_spaces_to_default=False
    ):
        params = hyperparameters.copy()
        warmup = params.pop("warmup_hyperparameters", {})
        if params.pop("use_warmup_hyperparameters", False):
            # A synthetic warm-up has neither the training row positions nor its time column.
            params.pop("context_selector", None)
            params.update(warmup)
        return super()._get_model_params_static(
            params, convert_search_spaces_to_default
        )

    def load_head(self, params, device):
        """Custom adapters may return a bare task head without an automatic batch plan."""
        name = params.get("model_name", self.model_name)
        if name is None:
            raise ValueError("Set model_name to a registered inference preset")
        task = "regression" if self.problem_type == REGRESSION else "classification"
        # Manual AutoGluon configurations can bypass the benchmark CLI.
        params = operator_defaults(native_family(name).config, benchmark=True) | params
        readonly_modules, reuse = network_reuse(
            inference_preset(name), params, self._cache_device,
            sequential=self._validation_fold, share_weights=self.aux_params.share_pretrained_weights,
        )
        self._borrows_network = bool(readonly_modules) or reuse
        return load_profile_head(
            name,
            task,
            self._context_shape,
            self.num_classes or 0,
            params,
            device=device,
            seed=self.random_seed,
            cache_device=self._cache_device,
            query_limit=self.aux_params.max_batch_size,
            share_weights=self.aux_params.share_pretrained_weights,
            reference_weights=not params.get("embed_weights", False),
            readonly_modules=readonly_modules,
            reuse=reuse,
        )

    def _fit(self, X, y, num_cpus=1, num_gpus=0, **kwargs):
        params = self._get_model_params()
        name = params.get("model_name", self.model_name)
        preset = inference_preset(name) if name else None
        # Direct AutoGluon fits also select shared rows before input transforms.
        if preset and preset.benchmark_context_sampling:
            params["member_config"] = {
                "context_sampling": preset.benchmark_context_sampling,
                **(params.get("member_config") or {}),
            }
        self._cache_device = params["cache_device"]
        if self._cache_device is None:
            self._cache_device = preset.benchmark_cache_device if preset else "device"
        if self._cache_device not in ("device", "cpu", "cpu_members"):
            raise ValueError("cache_device must be 'device', 'cpu' or 'cpu_members'")
        threads = profile_threads(params, num_cpus)
        device = self._resolve_fit_device(num_gpus)
        task = "regression" if self.problem_type == REGRESSION else "classification"
        inputs = prepare_profile_inputs(
            name, task, self.preprocess(X, y=y), y, params, self.random_seed
        )
        self._validation_fold = kwargs.get("X_val") is not None
        self._context_shape = inputs.frame.shape
        loaded = self.load_head(params, device)
        self.model = TabInferenceState.fit(
            loaded,
            inputs,
            params,
            self._cache_device,
            threads,
            seed=self.random_seed,
            borrowed_fold=self._validation_fold and self._borrows_network,
            fit_phase="warmup" if self._user_params.get("use_warmup_hyperparameters")
            else "validation" if self._validation_fold else "refit",
        )

    def _get_max_batch_size(self):
        if self.model is not None and self.model.plan is not None:
            return self.model.query_limit()
        return super()._get_max_batch_size()

    def get_info(self, include_feature_metadata=True):
        info = super().get_info(include_feature_metadata=include_feature_metadata)
        if self.model is not None:
            if self.model.plan is not None:
                info["batch_plan"] = asdict(self.model.plan)
            info["inference"] = self.model.info()
        return info

    def prepare_for_inference(self):
        super().prepare_for_inference()
        if self.model is not None and self.model.context is not None:
            self.model.context.prepare_network_for_inference()

    def _predict_proba_batch(self, X, max_batch_size, *, normalize=None, **kwargs):
        with self.model.query_batches(max_batch_size, len(X)) as request:
            if request.internal_batch_size is None:
                return super()._predict_proba_batch(
                    X, max_batch_size, query_request=request, normalize=normalize, **kwargs
                )
            proba = self._predict_proba_internal(
                X, query_request=request, normalize=False, **kwargs
            )
        if normalize is None:
            normalize = self.normalize_pred_probas
        if normalize:
            # AutoGluon's multiclass clipping uses the minimum of each original batch.
            for start in range(0, len(X), max_batch_size):
                rows = slice(start, start + max_batch_size)
                proba[rows] = normalize_pred_probas(proba[rows], self.problem_type)
        return proba

    def _predict_proba(self, X, *, query_request=None, **kwargs):
        fitted = self.model
        phase = (
            "validation"
            if getattr(self, "_validation_fold", fitted.context is None)
            else "refit"
        )
        if self._user_params.get("use_warmup_hyperparameters"):
            phase = "warmup"
        point = self.problem_type == REGRESSION
        prediction = fitted.predict_batch(
            self.preprocess(X),
            self._get_model_params(),
            phase=phase,
            validation=phase == "validation",
            point=point,
            request=query_request,
        )
        return prediction if point else self.prediction_values(prediction)

    def prediction_values(self, prediction):
        """Map the head's task prediction into AutoGluon's global class order or scale."""
        if self.problem_type == REGRESSION:
            return prediction.mean
        values = np.zeros(
            (len(prediction.probabilities), self.num_classes), dtype=np.float32
        )
        values[:, prediction.classes.astype(int)] = prediction.probabilities
        return self._convert_proba_to_unified_form(values)

    def get_device(self):
        return str(next(self.model.head.parameters()).device)

    def _set_device(self, device):
        fitted = self.model
        if self._borrows_network:
            current = next(fitted.head.parameters()).device
            target = torch.device(device)
            if target == current or (
                target.type == "cuda"
                and target.index is None
                and current == torch.device("cuda", torch.cuda.current_device())
            ):
                return
            # The fitted SDK and head reference the same network. Preserve that alias
            # in a private module tree before either is allowed to move the network.
            memo = {
                id(p): torch.nn.Parameter(p.detach(), requires_grad=False)
                for p in fitted.head.parameters()
            }
            fitted = deepcopy(fitted, memo)
        if fitted.context is None:
            fitted.head.to(device)
        else:
            fitted.context.move_with_owner(device)
        self.model = fitted
        self._borrows_network = False

    def _more_tags(self):
        return {"can_refit_full": True}

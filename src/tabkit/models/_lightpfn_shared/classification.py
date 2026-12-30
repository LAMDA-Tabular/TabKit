# Adapted from LightPFN (Apache-2.0). See ../lightpfn/NOTICE and ../lightpfn_v2/NOTICE.
"""LightPFN classifier execution devices, mixed precision and ensemble pooling."""

import logging
from contextlib import nullcontext

import numpy as np
import torch

from ...callbacks import member_block, requesting_logits
from ...postprocessing import classification_probabilities
from .batching import cell_chunk_size
from .device import kind, resolve_device
from .layers import fuse_enabled
from .precision import shared_fp16_view, shared_inference_nets, source_state


class LightPFNClassPooling:
    default_aggregation = "geometric"
    temperature = 1.0

    def _average_logits(self):
        return getattr(self, "aggregation", self.default_aggregation) == "geometric"

    member_policy = None

    def _class_accumulator(self, x):
        if self.member_policy is not None:
            # Only arbitrary reducers need all member scores at once.
            return {}
        return np.zeros((len(x), len(self.classes_)))

    def _accumulate_logits(self, acc, logits, row_slice=None):
        scores = logits.float()
        if self.member_policy is not None:
            start = 0 if row_slice is None else row_slice.start
            acc.setdefault(start, []).append(scores.cpu())
            return
        raw = requesting_logits()
        if raw:
            member_block(scores.cpu().numpy(), "logits", rows=row_slice)
        if self.temperature != 1:
            scores = scores / self.temperature
        values = torch.log_softmax(scores, -1) if self._average_logits() else torch.softmax(scores, -1)
        target = acc if row_slice is None else acc[row_slice]
        # Both generations accumulate in float64, one member at a time.
        host = values.cpu().numpy()
        if not raw:
            member_block(host, "log_probabilities" if self._average_logits() else "probabilities", rows=row_slice)
        for value in host:
            target += value

    def _finalize_proba(self, acc, n_members):
        if self.member_policy is not None:
            scores = torch.cat([torch.cat(acc[start]) for start in sorted(acc)], dim=1)
            if len(scores) != n_members:
                raise ValueError("LightPFN member groups did not cover every query row")
            return classification_probabilities(scores, self.member_policy).numpy()
        if self._average_logits():
            scores = acc / n_members
            acc = np.exp(scores - scores.max(axis=1, keepdims=True))
        return acc / acc.sum(axis=1, keepdims=True)


class LightPFNClassifierMixin(LightPFNClassPooling):
    """Share execution weights, precision fallback and class pooling across generations."""

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.allow_nan = True
        return tags

    def __sklearn_is_fitted__(self):
        return getattr(self, "_is_fitted", False)

    def _chunk_cells(self):
        return cell_chunk_size(self.chunk_cells, self.fit_device_, self.model_)

    def _autocast(self):
        return torch.autocast("cuda", dtype=torch.float16) if self.precision_ == "fp16" else nullcontext()

    def __getstate__(self):
        state = super().__getstate__().copy()
        state.pop("_fp16_net", None)
        state.pop("_fp16_source", None)
        return state

    def _inference_net(self):
        """A lazy inference view: share all FP32 parameters except the Block projections.

        Casting once has the same rounding as autocast's FP32 -> FP16 cast. Keep the original
        network for retries and device moves. Direct eval-time weight mutation requires refit
        with a fresh model (as for the folded network itself). The view is cached per source
        network (_FP16_VIEWS): classifiers sharing one folded network share one view; a device
        move or a replaced parameter rebuilds it, an in-place weight edit does not.
        """
        net = self.fit_net_
        if (self.precision_ != "fp16" or kind(self.fit_device_) != "cuda" or
                not getattr(net, "is_folded", False) or not fuse_enabled("halfw")):
            return net
        if getattr(self, "_fp16_source", None) is not net:
            half = shared_fp16_view(net)
            self._fp16_net, self._fp16_source = half, net
        return self._fp16_net

    def _precision_fallback(self, block):
        self.n_precision_fallbacks_ += 1
        logging.getLogger("lightpfn").debug("Non-finite fp16 %s; retrying in fp32", block)

    def _initialize_backend(self):
        device = resolve_device(self.device)
        state, signature = source_state(self.model)
        key = (id(self.model), device, self.fold, state)
        if getattr(self, "_backend_key", None) == key and getattr(self, "net_", None) is not None:
            return
        self._clear_fp16_net()
        if self.precision == "fp16" and kind(device) != "cuda":
            raise ValueError('precision="fp16" requires a CUDA/ROCm fit device.')
        self.model_, self.net_ = shared_inference_nets(self.model, device, self.fold, signature=signature)
        self.device_, self._backend_key = device, key

    def _build_members(self, X, y, plans):
        self._encode_members(X, y, plans)
        if kind(self.fit_device_) == "cuda":
            torch.cuda.synchronize(self.fit_device_)

    def _encode_members(self, X, y, plans):
        with self._autocast():
            self._encode_members_impl(X, y, plans)

    def _tensor_device(self):
        return self.fit_device_


def configure_class_pooling(estimator, policy):
    estimator.member_policy = policy if policy and policy.member_reducer is not None else None
    if policy is not None:
        estimator.temperature = policy.temperature
        estimator.aggregation = "geometric" if policy.average_logits else "arithmetic"

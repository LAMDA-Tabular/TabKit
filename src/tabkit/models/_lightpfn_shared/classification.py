# Adapted from LightPFN (Apache-2.0). See ../lightpfn/NOTICE and ../lightpfn_2/NOTICE.
"""LightPFN classifier execution devices, mixed precision and ensemble pooling."""

import logging
import warnings
from contextlib import nullcontext

import numpy as np
import torch

from ...callbacks import member_block
from ...postprocessing import classification_probabilities
from ..lightpfn.device import kind
from .batching import cell_chunk_size
from .layers import fuse_enabled
from .precision import resolve_device_was_auto, shared_fp16_view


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
        if self.temperature != 1:
            scores = scores / self.temperature
        values = torch.log_softmax(scores, -1) if self._average_logits() else torch.softmax(scores, -1)
        target = acc if row_slice is None else acc[row_slice]
        # Both generations accumulate in float64, one member at a time.
        host = values.cpu().numpy()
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

    def _member_seed(self):
        state = self.random_state
        if isinstance(state, np.random.RandomState):
            return state.randint(2**32)
        return 0 if state is None else state

    def _chunk_cells(self):
        return cell_chunk_size(self.chunk_cells, self.fit_device_, self.model_)

    def _autocast(self):
        # No autocast context at all on the original fp32/CPU/Vulkan paths.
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

    def _choose_backend(self, n, m):
        """The network and device of this fit: the classifier's, or the CPU when a Vulkan device chosen by
        "auto" cannot hold one estimator's caches and scratch buffers."""
        self.fit_device_, self.fit_net_ = self.device_, self.net_
        if kind(self.device_) == "vulkan" and self.net_.train_capacity(n, m) < 1:
            self._use_cpu(f"{n} x {m} training cells exceed a Vulkan cache/scratch buffer limit; "
                          "lower max_context or use device='cpu'")

    def _use_cpu(self, msg):
        if not resolve_device_was_auto(self.device):
            raise MemoryError(msg)
        warnings.warn(msg + ": running this fit on the CPU", RuntimeWarning, stacklevel=3)
        if self.cpu_net_ is None:
            self.cpu_net_ = self.model_.folded() if self.fold else self.model_
        self.fit_device_, self.fit_net_ = "cpu", self.cpu_net_

    def _tensor_device(self):
        return "cpu" if kind(self.fit_device_) == "vulkan" else self.fit_device_


def configure_class_pooling(estimator, policy):
    estimator.member_policy = policy if policy and policy.member_reducer is not None else None
    if policy is not None:
        estimator.temperature = policy.temperature
        estimator.aggregation = "geometric" if policy.average_logits else "arithmetic"

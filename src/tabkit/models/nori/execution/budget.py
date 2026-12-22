# Adapted from Nori (Apache-2.0). See ../NOTICE.
"""Runtime memory and chunk decisions for the resolved Nori memory policy."""

from __future__ import annotations

import logging
import os
from typing import Literal

import numpy as np
import torch

from .memory_policy import (
    FIT_ROW_CHUNK_RETRY_LADDER,
    RUNGS,
    MemoryAttempt,
    MemoryPolicy,
    estimate_cache_gb,
    total_host_ram_gb,
)
from .preprocess import (
    HighDimFeatureSelector,
)

logger = logging.getLogger(__name__)


class NoriBudget:
    """Resolve the serving policy and record retries separately for each prediction."""

    def __init__(self, device, inference_config, memory_policy, model, mix_precision):
        self.device = device
        self.inference_config = inference_config
        self.memory_policy = memory_policy

        self.bytes_per_element = 2 if mix_precision else 4
        self.features_per_group = max(int(getattr(model, "features_per_group", 2)), 1)
        self.embed_dim = int(getattr(model, "embed_dim", 128))
        self.nlayers = int(getattr(model, "nlayers", 16))
        heads = max(int(getattr(model, "nhead", 2)), 1)
        self.head_dim = max(self.embed_dim // heads, 1)

    def resolve(self, requested, n_train, groups):
        """Budget (feature width, member count) pairs for a single pipeline or a whole ensemble."""
        if not groups:
            return requested.resolve(
                est_cache_gb=0.0, bytes_per_element=1, head_dim=1, cache_eligible=False
            )
        fpg = self.features_per_group
        sizes = [
            count * estimate_cache_gb(
                n_context_rows=n_train, n_groups=(width + fpg - 1) // fpg,
                nlayers=self.nlayers, embed_dim=self.embed_dim, bytes_per_element=self.bytes_per_element,
            )
            for width, count in groups
        ]
        return requested.resolve(
            est_cache_gb=sum(sizes) if requested.reuse_context_cache else max(sizes),
            bytes_per_element=self.bytes_per_element, head_dim=self.head_dim,
            total_vram_gb=self.total_vram_gb(), total_ram_gb=total_host_ram_gb(),
        )

    def cache_attempts(self, requested, policy):
        """Try feasible placements first, then reduce prefill rows at the last placement."""
        first_chunk = policy.context_row_chunk if policy.stream_context else requested.context_row_chunk
        placements = requested.runtime_fallbacks(
            policy, bytes_per_element=self.bytes_per_element, head_dim=self.head_dim
        )
        attempts = [(choice, first_chunk) for choice in placements]
        attempts.extend((placements[-1], chunk) for chunk in self.fit_row_chunks(first_chunk))
        return attempts

    def reset(self):
        self.memory_report_ = None
        self._memory_attempt_history = []
        self._memory_outcome_policy = None

    def effective_features(self, n_features: int, x_train: np.ndarray) -> int:
        """Feature count the model actually sees after a HighDimFeatureSelector
        in the inference config reduces dimensionality.

        The OOM row-budget must use this reduced count. Using the raw count
        subsamples training rows to fit memory the model never uses:
        QSAR-TID-11 (1024 raw features, svd_all -> 256) was wrongly cut from
        4019 context rows to 976, costing ~0.10 R2.
        """
        eff = n_features
        binary_frac = None
        for item in self.inference_config:
            if not isinstance(item, dict):
                continue
            hdf = item.get("HighDimFeatureSelector")
            if not hdf:
                continue
            strategy = hdf.get("strategy", "passthrough")
            thr = int(hdf.get("n_features_threshold", 128))
            bthr = float(hdf.get("binary_threshold", 0.5))
            if binary_frac is None:
                try:
                    bm = HighDimFeatureSelector._detect_binary_cols(np.asarray(x_train, dtype=np.float64))
                    binary_frac = float(bm.mean()) if n_features else 0.0
                except Exception:
                    binary_frac = 0.0
            if not ((n_features > thr) or (binary_frac >= bthr)):
                continue
            if strategy == "svd_all":
                eff = min(eff, int(hdf.get("svd_components", 64)))
            elif strategy in ("corr", "mi", "extratrees"):
                eff = min(eff, int(hdf.get("top_k", 256)))
            # svd_binary output size is data-dependent (n_nonbinary +
            # components) — leave the budget conservative (no reduction).
        return max(1, eff)

    def _default_max_elements_budget(self) -> int:
        """Default per-forward element budget, scaled to accelerator memory.

        Anchored at 2M elements for a ~24GB GPU (the historical conservative
        default) and linear in total VRAM, so e.g. a 140GB H200 gets ~11.7M
        without manual tuning. Apple MPS uses Metal's recommended maximum
        working-set size. Falls back to the 2M floor on CPU or if the device
        cannot be queried. Overridden by
        SYNTHEFY_MAX_ELEMENTS_BUDGET when that env var is set.
        """
        base = 2_000_000
        total_gb = self.total_vram_gb()
        if total_gb is not None:
            return max(base, int(base * (total_gb / 24.0)))
        return base

    def budget_n_features(self, x_train: np.ndarray) -> int:
        """The feature count :meth:`max_context_rows` divides the budget by.

        Public because it is the expensive, *table-derived* half of that arithmetic and
        a caller re-checking the window every call should not repay it: detecting the
        binary columns costs a float64 copy of the whole table and a ``np.unique`` per
        column (~5s on 1M x 130). It depends only on ``inference_config`` and the
        values in ``x_train``, so it is fixed for the life of a fit, while callers may
        change the element budget between predictions. Cache this, pass it back to
        :meth:`max_context_rows`, and drop it on re-``fit``.
        """
        x_train = np.asarray(x_train)
        n_features = x_train.shape[1] if x_train.ndim > 1 else 1
        return self.effective_features(n_features, x_train)

    def max_context_rows(self, x_train: np.ndarray, *, budget_n_features: int | None = None) -> int:
        """Context rows one call can take for this table before subsampling engages.

        Mirrors the budget arithmetic in :meth:`_predict_reg_single` exactly: returns
        ``len(x_train)`` when the whole context already fits the element budget, and
        otherwise the same ``max_train_samples`` that path would trim it to.

        Exists so a large-context policy (:mod:`tabkit.models.nori.execution.large_context`) can size its
        shared context to the budget that would otherwise have cut it, instead of
        guessing a window and being silently subsampled underneath. Read-only: it
        resolves the budget but predicts nothing and changes no state.

        Args:
            x_train: the full context matrix, for its row and feature counts (the
                feature count is the post-``HighDimFeatureSelector`` one, and detecting
                that needs the values, not just the shape).
            budget_n_features: a previously computed :meth:`budget_n_features` for this
                same table, to skip re-deriving it. ``None`` derives it here.

        Returns:
            Rows per call, at least 10 -- the same floor ``_predict_reg_single`` uses.
        """
        x_train = np.asarray(x_train)
        # The budget is resolved on every call, never cached: it follows `memory_policy`
        # (re-declared per call) or the default derived from the device's total VRAM.
        budget = self.max_elements()
        if budget_n_features is None:
            budget_n_features = self.budget_n_features(x_train)
        if (len(x_train) + 1) * budget_n_features <= budget:
            return len(x_train)
        return max(10, budget // (2 * budget_n_features))

    def max_elements(self) -> int:
        """Per-forward element budget: the policy's value, else the VRAM-aware default.

        Single source of truth shared by the predict (``_predict_reg_single``) and
        embedding (``get_embeddings``) paths, which had duplicated — and drifted on
        — this resolution. Routed through :class:`MemoryPolicy` so
        ``memory_policy={"elements_budget": N}`` and the legacy
        ``SYNTHEFY_MAX_ELEMENTS_BUDGET`` land in the same place; this budget is
        upstream of the cache knobs, since the cached path engages only when the
        query set exceeds the chunk size it implies.
        """
        budget = self.policy().elements_budget
        if budget is not None:
            return int(budget)
        # Legacy, still supported: SYNTHEFY_MAX_ELEMENTS_BUDGET shipped on main long
        # before this policy existed, is documented in public/README.md, and is how
        # the eval CLI's --max-elements-budget reaches inference
        # (evaluation/cli.py sets it, evaluation/harness.py records it). It is NOT
        # part of the MemoryPolicy surface; prefer memory_policy={"elements_budget": N}.
        env_budget = os.environ.get("SYNTHEFY_MAX_ELEMENTS_BUDGET")
        return int(env_budget) if env_budget else self._default_max_elements_budget()

    #: Set by ``predict`` to the resolved :class:`MemoryPolicy` for the last call (as
    #: ``model_dump()``): which ladder rung ran, the precision chosen, the budgets
    #: used, and any context rows dropped. None until a prediction has run.
    #:
    #: Exists because the fallback ladder is otherwise invisible — a request that
    #: quietly dropped to ``plain_loop``, the one rung that may subsample the context,
    #: is indistinguishable from a fast one except by its numbers.
    memory_report_: dict | None = None

    # Derived from RUNGS (not hand-duplicated) so a rung added there cannot silently
    # fall back to severity -1 here and be treated as never-worse-than-anything.
    _MEMORY_RUNG_SEVERITY = {rung: index for index, rung in enumerate(RUNGS)}

    @staticmethod
    def fit_row_chunks(pinned: int | None) -> list[int]:
        """Return the smaller-than-`pinned` retry ladder (the pinned/None value
        itself is never a new attempt: it is already the first cache_attempts entry
        built from the placement ladder)."""
        return [chunk for chunk in FIT_ROW_CHUNK_RETRY_LADDER if pinned is None or chunk < pinned]

    def _memory_rung_sort_key(self, policy: MemoryPolicy) -> tuple[int, int, float, float]:
        """Comparable "how bad/complete is this outcome" key: rank, then dropped
        context rows, then context_row_chunk degradation, then query_chunk
        degradation.

        dropped_context_rows ranks directly under the rung because losing context
        rows is the most severe thing that can happen within one: a subsampled
        answer used less data than the caller supplied. It is computed once per
        predict() call, so it never oscillates — it only separates the opening
        ``resolve()`` policy, published before subsampling is known and therefore
        carrying 0, from the later outcome policy that carries the real count.
        Without it those two tie and the strict ``>`` below keeps the opening one,
        which reports dropped_context_rows=0 for a call that did drop rows.

        A smaller ``context_row_chunk`` is a more degraded outcome within that one
        rung (a harder-won escalation), so it sorts worse than a larger one. Every
        other rung always has ``context_row_chunk is None``, which ties there and
        falls through to the query_chunk component.

        query_chunk breaks what would otherwise be a remaining tie, and does so by
        VALUE, not just presence: the opening ``resolve()`` publishes a policy
        before any attempt has run, so it has no query_chunk yet, and a later
        attempt at the same rank that DID run must win that tie. But adaptive
        decode can also halve its chunk mid-attempt after an internal OOM, so
        among attempts that ran, the smaller (more degraded) query_chunk must win
        too, or the published report understates how hard-won the recovery was.
        """
        rank = self._MEMORY_RUNG_SEVERITY.get(policy.rung or "no_cache", -1)
        dropped_component = int(policy.dropped_context_rows or 0)
        chunk = policy.context_row_chunk
        chunk_component = -chunk if chunk is not None else float("-inf")
        query_chunk = policy.query_chunk
        query_component = -query_chunk if query_chunk is not None else float("-inf")
        return rank, dropped_component, chunk_component, query_component

    def publish(self, policy: MemoryPolicy) -> None:
        """Publish the worst successful/selected rung seen in this predict call."""
        current = getattr(self, "_memory_outcome_policy", None)
        if current is None or self._memory_rung_sort_key(policy) > self._memory_rung_sort_key(current):
            self._memory_outcome_policy = policy
            current = policy
        report = current.model_dump()
        # Reference, not copy: ``_memory_attempt_history`` is reassigned to a fresh
        # list at the start of every predict() call (never appended-to across
        # calls), so sharing this call's list is safe and avoids an O(attempts^2)
        # copy across a multi-attempt OOM-retry sequence.
        report["attempt_history"] = getattr(self, "_memory_attempt_history", [])
        self.memory_report_ = report

    def record_attempt(
        self,
        policy: MemoryPolicy,
        *,
        pipeline_ids: list[int],
        path: str,
        rung: str,
        context_row_chunk: int | None,
        outcome: str,
        reason: str,
        dropped_context_rows: int,
        query_chunk: int | None = None,
    ) -> None:
        """Append one validated attempt and refresh the public report."""
        attempt = MemoryAttempt(
            pipeline_ids=pipeline_ids,
            path=path,
            rung=rung,
            cache_dtype=policy.cache_dtype,
            offload_to_host=policy.offload_to_host,
            context_row_chunk=context_row_chunk,
            query_chunk=query_chunk,
            outcome=outcome,
            reason=reason,
            dropped_context_rows=dropped_context_rows,
        ).model_dump()
        history = getattr(self, "_memory_attempt_history", None)
        if history is None:
            history = self._memory_attempt_history = []
        history.append(attempt)
        current = getattr(self, "_memory_outcome_policy", None)
        if current is not None:
            self.publish(current)

    def record_cached_query(
        self,
        policy: MemoryPolicy,
        events: list[tuple[int, Literal["success", "oom"]]],
        *,
        pipeline_ids: list[int],
        path: Literal["pipeline_batch", "cached"],
        context_row_chunk: int | None,
        reason: str,
        dropped_context_rows: int,
    ) -> MemoryPolicy:
        """Append one row per adaptive decode event and return its final policy."""
        if not events:
            raise ValueError("cached query trace must contain at least one event")
        final_policy = policy
        for index, (query_chunk, outcome) in enumerate(events):
            final_policy = policy.escalated(
                policy.rung,
                dropped_context_rows=dropped_context_rows,
                query_chunk=query_chunk,
            )
            self.record_attempt(
                final_policy,
                pipeline_ids=pipeline_ids,
                path=path,
                rung=final_policy.rung,
                context_row_chunk=context_row_chunk,
                query_chunk=query_chunk,
                outcome=outcome,
                reason=(reason if index == 0 else "oom_retry"),
                dropped_context_rows=dropped_context_rows,
            )
            self.publish(final_policy)
        return final_policy

    def policy(self) -> MemoryPolicy:
        """This predictor's :class:`MemoryPolicy`.

        No environment variables feed the policy: it is configured through
        ``NoriPredictor(memory_policy=...)`` alone. The two env vars still honoured are
        pre-existing, shipped, and documented in ``public/README.md`` — the
        ``SYNTHEFY_DISABLE_CACHED_INFERENCE`` / ``SYNTHEFY_ENABLE_CACHED_INFERENCE``
        kill switches, applied here because an operator must be able to turn the
        cached path off in production without a redeploy.

        Returns:
            The still-unresolved policy for this predictor.

        Raises:
            RuntimeError: if an explicit streamed-context request conflicts with
                a cache kill switch, or if ``SYNTHEFY_CACHE_MAX_GB`` is set. The
                latter shipped with a different meaning (skip the cache above a
                full-precision footprint), so silently translating it could turn a
                working job into an OOM.
        """
        if os.environ.get("SYNTHEFY_CACHE_MAX_GB") is not None:
            raise RuntimeError(
                "SYNTHEFY_CACHE_MAX_GB is no longer supported. It used to SKIP the "
                "KV cache when the full-precision footprint exceeded it; the cache "
                "is now OFFLOADED to host RAM instead of skipped, so the old value "
                "does not translate. Use memory_policy={'gpu_budget_frac': 0.4} for a share "
                "of VRAM (portable across GPUs) or "
                "memory_policy={'gpu_budget_absolute_gb': N} for a hard cap on a "
                "co-tenanted GPU. Unset the variable to continue."
            )
        policy = MemoryPolicy.coerce(self.memory_policy)
        disabled = (
            os.environ.get("SYNTHEFY_DISABLE_CACHED_INFERENCE", "0") == "1"
            or os.environ.get("SYNTHEFY_ENABLE_CACHED_INFERENCE", "1") != "1"
        )
        if disabled and policy.stream_context:
            raise RuntimeError(
                "stream_context=True cannot run while cached inference is disabled "
                "by SYNTHEFY_DISABLE_CACHED_INFERENCE=1 or "
                "SYNTHEFY_ENABLE_CACHED_INFERENCE!=1. Remove the kill switch or "
                "disable stream_context explicitly; Nori will not silently use "
                "no_cache/plain_loop or subsample rows."
            )
        if disabled and policy.cache:
            logger.info("Nori KV cache disabled by environment kill switch")
            # Rebuild rather than model_copy(cache=False): flipping cache off while the
            # caller's cache-only levers are still set is precisely the state rule 1
            # rejects, and model_copy would smuggle it past validation -- the
            # inconsistency this branch removed everywhere else. Carry over only the
            # settings that still mean something without a cache.
            policy = MemoryPolicy(
                cache=False,
                elements_budget=policy.elements_budget,
                allow_subsample=policy.allow_subsample,
            )
        return policy

    def total_vram_gb(self) -> float | None:
        """Accelerator memory in GiB for this predictor, or None if unknowable.

        None rather than a guess, so :meth:`MemoryPolicy.resolve` applies its own
        documented fallback instead of this method inventing a number.
        """
        try:
            dev = self.device if isinstance(self.device, torch.device) else torch.device(self.device)
            if dev.type == "cuda" and torch.cuda.is_available():
                return torch.cuda.get_device_properties(dev).total_memory / (1024**3)
            if dev.type == "mps" and torch.backends.mps.is_available():
                recommended = getattr(torch.mps, "recommended_max_memory", None)
                if callable(recommended):
                    return recommended() / (1024**3)
        except Exception:
            pass
        return None

    @staticmethod
    def query_chunk_size(max_elements: int, budget_n_features: int, n_train: int) -> int:
        """Query rows per forward so ``(n_train + chunk) * budget_n_features``
        stays within ``max_elements``; floored at 256. Shared by predict and
        ``get_embeddings`` so the chunking formula cannot drift between them.
        """
        return max(256, (max_elements // max(budget_n_features, 1)) - n_train)

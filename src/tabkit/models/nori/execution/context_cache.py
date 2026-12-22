# Adapted from Nori (Apache-2.0). See ../NOTICE.
"""Support cache lifetime for the released Nori recipe."""

from __future__ import annotations

import torch


class NoriContextCache:
    """Retain reusable support tensors by pipeline and evict them within the device budget."""

    def __init__(self, device, seed):
        self.device = device
        self.seed = seed
        self._context_cache = {}

    def clear(self):
        self._context_cache.clear()

    def evict_member(self, id_pipe) -> None:
        """A failed attempt only invalidates this pipeline."""
        self._context_cache.pop(id_pipe, None)

    def get_or_build(
        self,
        bare_model,
        id_pipe,
        *,
        x_train_t,
        y_train_t,
        cache_dtype,
        offload_kv_cache,
        fit_row_chunk,
        reuse_context_cache,
        stream_context=False,
        _hybrid_resident_int8_prefill=False,
    ):
        """Reuse a fitted bundle only after matching its settings and exact support values."""

        def _build():
            build_kwargs = {
                "cache_dtype": cache_dtype,
                "offload_kv_cache": offload_kv_cache,
                "fit_row_chunk": fit_row_chunk,
            }
            # Preserve compatibility with older/custom cache builders that do not
            # accept the new keyword unless streaming was explicitly requested.
            if stream_context:
                build_kwargs["stream_context"] = True
            if _hybrid_resident_int8_prefill:
                build_kwargs["_hybrid_resident_int8_prefill"] = True
            return bare_model.build_context_cache(x_train_t, y_train_t, **build_kwargs)

        if not reuse_context_cache:
            self.clear()
            return _build()
        key = self._context_cache_key(
            cache_dtype,
            offload_kv_cache,
            fit_row_chunk,
            stream_context,
            _hybrid_resident_int8_prefill,
        )
        if id_pipe in self._context_cache:
            hit_key, hit_x, hit_y, hit_bundle = self._context_cache[id_pipe]
            if hit_key == key and self._same_context(hit_x, x_train_t) and self._same_context(hit_y, y_train_t):
                return hit_bundle
            self.evict_member(id_pipe)
            del hit_x, hit_y, hit_bundle
        bundle = _build()
        # Own the verification copies. The input view can otherwise keep a full query alive.
        if self._make_room(bundle):
            self._context_cache[id_pipe] = (
                key,
                x_train_t.detach().clone(memory_format=torch.contiguous_format),
                y_train_t.detach().clone(memory_format=torch.contiguous_format),
                bundle,
            )
        return bundle

    @staticmethod
    def _bundle_device_bytes(bundle) -> int:
        """Best-effort CUDA/MPS byte count for a context bundle.

        Walks the bundle's tensors rather than trusting a declared size: the cache may
        hold int8-quantized or host-offloaded K/V (``ScalableSeqKV``) whose real
        footprint differs from the bf16 estimate the policy reports. Host-resident
        tensors are excluded -- they are not what exhausts VRAM. Anything unrecognised
        counts as 0 rather than raising: mis-measuring a bundle must never break a
        prediction.
        """
        total = 0
        seen: set[int] = set()

        def walk(obj, depth: int = 0) -> None:
            nonlocal total
            if depth > 6 or id(obj) in seen:
                return
            seen.add(id(obj))
            if isinstance(obj, torch.Tensor):
                if obj.device.type in ("cuda", "mps"):
                    total += obj.element_size() * obj.nelement()
                return
            if isinstance(obj, dict):
                for v in obj.values():
                    walk(v, depth + 1)
            elif isinstance(obj, (list, tuple, set)):
                for v in obj:
                    walk(v, depth + 1)
            elif hasattr(obj, "__dict__"):
                for v in vars(obj).values():
                    walk(v, depth + 1)

        try:
            walk(bundle)
        except Exception:  # never let accounting break a predict
            return 0
        return total

    def _context_cache_budget_bytes(self) -> "int | None":
        """Bytes of retained context cache to allow, or ``None`` when no limit applies.

        ``None`` means this device has no measurable accelerator memory to exhaust -- CPU or
        an unknown backend. CUDA uses total device memory; Apple MPS uses Metal's recommended
        maximum working-set size.

        A CUDA device gets a share of total VRAM rather than an absolute, matching how every
        other budget in ``memory_policy`` is expressed, so one setting ports from a 24 GB
        laptop card to a 143 GB H200. Deliberately a MINORITY of the device: the cache is an
        optimization, and leaving the majority free for the forward pass is what stops a
        retained cache from turning a slow path into a fatal one.
        """
        frac = float(getattr(self, "_context_cache_budget_frac", 0.25))
        try:
            dev = self.device if isinstance(self.device, torch.device) else torch.device(self.device)
            if dev.type == "cuda" and torch.cuda.is_available():
                return int(torch.cuda.get_device_properties(dev).total_memory * frac)
            if dev.type == "mps" and torch.backends.mps.is_available():
                recommended = getattr(torch.mps, "recommended_max_memory", None)
                if callable(recommended):
                    return int(recommended() * frac)
        except Exception:
            pass
        return None  # cannot measure -> leave behaviour unchanged

    def _make_room(self, incoming) -> bool:
        """Evict old pipeline states in insertion order. A large state can be used once."""
        budget = self._context_cache_budget_bytes()
        if budget is None:
            return True
        incoming_bytes = self._bundle_device_bytes(incoming)
        if incoming_bytes > budget:
            self.clear()
            return False
        sizes = {
            slot: self._bundle_device_bytes(bundle)
            for slot, (_, _, _, bundle) in self._context_cache.items()
        }
        total = sum(sizes.values()) + incoming_bytes
        for slot, size in sizes.items():
            if total <= budget:
                break
            self.evict_member(slot)
            total -= size
        return True

    def _context_cache_key(
        self, cache_dtype, offload_kv_cache, fit_row_chunk, stream_context=False, _hybrid_resident_int8_prefill=False
    ) -> tuple:
        """The non-tensor half of the cache key: everything OUTSIDE the context table
        that changes what ``build_context_cache`` produces.

        ``cache_dtype``/``offload_kv_cache``/``fit_row_chunk`` come from the resolved
        :class:`MemoryPolicy`, so changing ``memory_policy=`` between calls (which a
        server does per request) invalidates the bundle. ``self.seed`` is in here
        because the bit-identity argument for reusing a bundle rests on the rebuild
        drawing the SAME random feature positional embedding, which only holds while
        the seed the predictor reseeds with is unchanged.
        """
        return (
            str(cache_dtype),
            bool(offload_kv_cache),
            fit_row_chunk,
            bool(stream_context),
            bool(_hybrid_resident_int8_prefill),
            self.seed,
        )

    @staticmethod
    def _same_context(cached: torch.Tensor, candidate: torch.Tensor) -> bool:
        """Exact sameness test between a cached context tensor and a candidate.

        Compares raw BIT PATTERNS rather than values or a digest, because both
        alternatives are wrong here:

        - ``torch.equal`` uses float equality, and NaN != NaN. Missing values are
          ordinary in a Nori context, so a value compare would miss on every
          NaN-bearing table and rebuild forever -- silently deleting the speedup.
        - a summary digest (shape/NaN-count/sum/sum-of-squares/endpoints) collides on
          trivially constructed inputs: any permutation of the interior preserves all
          of them, so two genuinely different contexts hash alike. On a false hit the
          cached bundle answers the new query rows, i.e. predictions computed against
          the WRONG context, returned as if correct. A cryptographic digest would fix
          the collision odds but still costs a full device->host copy per call, which
          a byte compare on-device does not.

        Bitwise identity has neither failure mode: NaN payloads match themselves, and
        there are no false positives at all. Its false NEGATIVES (+0.0 vs -0.0, or two
        distinct NaN payloads) merely rebuild something we could have reused, which
        costs time and never correctness.

        The ``uint8`` view works for every dtype -- 1-byte elements always divide the
        last dimension evenly -- so one path covers float32/float64/float16/bfloat16
        and the integer dtypes alike. Shape, dtype and device are checked separately
        so that two tables of equal byte length but different layout cannot match.
        """
        if cached.shape != candidate.shape or cached.dtype != candidate.dtype or cached.device != candidate.device:
            return False
        if cached.numel() == 0:
            return True
        return bool(
            torch.equal(
                cached.contiguous().view(torch.uint8),
                candidate.detach().contiguous().view(torch.uint8),
            )
        )

    def clear_groups(self, keep: set[tuple] | None = None) -> None:
        """Release grouped caches that cannot serve the current execution mode."""
        cache = self._context_cache
        keep = keep or set()
        for slot in list(cache):
            if isinstance(slot, tuple) and len(slot) == 2 and slot[0] == "pipeline_batch" and slot not in keep:
                cache.pop(slot, None)

    def clear_members(self, batch_slots: set[tuple]) -> None:
        """Release B=1 caches superseded by retained grouped cache slots."""
        cache = self._context_cache
        grouped_ids = {id_pipe for _, ids in batch_slots for id_pipe in ids}
        for id_pipe in grouped_ids:
            cache.pop(id_pipe, None)

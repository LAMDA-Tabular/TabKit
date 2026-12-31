# Adapted from Prior Labs TabPFN e1a3550. See LICENSE and NOTICE.
# Copyright (c) Prior Labs GmbH 2026.
"""Row conditioning, ICL layers and cache lifecycle shared by TabPFN-3 and 3.5."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.utils.checkpoint import checkpoint

from ...modeling_outputs import capturing_support, record_support_layer
from .cache import (
    LayerCacheEntry,
    TabPFNCache,
    context_cache_format,
    finish_layer_cache,
)
from .encoding import ECDF_CONTEXT_KEY, TaskType, prepare_targets
from .runtime import PerformanceOptions, TabPFNCacheMixin


@dataclass
class EncodedTable:
    """Batch-first ICL states. Only a fresh support pass produces new cache entries."""

    query: torch.Tensor
    support: torch.Tensor | None
    labels: torch.Tensor
    num_classes: int | None
    layer_cache: dict[int, LayerCacheEntry]
    kv_dtype: torch.dtype | None
    inducing_hidden: list[torch.Tensor] | None
    scaler_stats: dict[str, torch.Tensor]

    def decoder_keys(self, cache, project):
        if self.support is not None:
            return project(self.support)
        assert cache is not None and cache.decoder_keys is not None
        return cache.decoder_keys

    def build_cache(self, decoder_keys):
        # Keep decoder keys at compute precision even when the ICL cache is packed.
        assert self.layer_cache and self.kv_dtype is not None
        stats = {name: value.detach() for name, value in self.scaler_stats.items()}
        ecdf = stats.pop(ECDF_CONTEXT_KEY, None)
        return TabPFNCache(
            kv=self.layer_cache,
            num_classes=self.num_classes,
            decoder_keys=None
            if decoder_keys is None
            else decoder_keys.detach().to(self.kv_dtype),
            train_shape=(self.query.shape[0], self.labels.shape[1]),
            ecdf_context=ecdf,
            scaler_cache=stats,
            inducing_hidden=None
            if self.inducing_hidden is None
            else [h.detach() for h in self.inducing_hidden],
        )


class TabPFNV3Forward(TabPFNCacheMixin):
    """Shared sequence-first network API. Each generation owns its row encoder and readout."""

    def forward(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        task_type: TaskType | None = None,
        *,
        only_return_standard_out: bool = True,
        performance_options: PerformanceOptions | None = None,
        kv_cache: TabPFNCache | None = None,
        return_kv_cache: bool = False,
        x_is_test_only: bool = False,
    ):
        """Score the query rows, optionally collecting or reusing support state."""
        task_type = self._resolve_task(task_type)
        table = self._encode_table(
            x,
            y,
            task_type,
            performance_options,
            kv_cache,
            return_kv_cache,
            x_is_test_only,
        )
        scores, decoder_keys = self.decode(table, task_type, kv_cache)
        output = torch.nan_to_num(scores, nan=0.0)
        if not only_return_standard_out:
            output = {
                "standard": output,
                "test_embeddings": table.query.transpose(0, 1),
            }
            if table.support is not None:
                output["train_embeddings"] = table.support.transpose(0, 1)
        if return_kv_cache:
            cache = (
                kv_cache if table.support is None else table.build_cache(decoder_keys)
            )
            return output, cache
        return output

    def query_embeddings(self, x, y, task_type):
        """Skip the decoder and return [query rows, batch, width]."""
        table = self._encode_table(x, y, self._resolve_task(task_type))
        return table.query.transpose(0, 1)

    def _encode_table(
        self,
        x,
        y,
        task_type,
        options=None,
        cache=None,
        build_cache=False,
        x_is_test_only=False,
    ):
        options = options or PerformanceOptions()
        if x_is_test_only and (cache is None or cache.is_empty()):
            raise ValueError("x_is_test_only=True requires kv_cache to be provided")
        if y.ndim == 3 and y.shape[-1] == 1:
            y = y.squeeze(-1)
        if options.enable_torch_compile:
            torch._dynamo.config.cache_size_limit = max(
                32, torch._dynamo.config.cache_size_limit
            )
        num_classes = None
        if task_type == "multiclass":
            # Prefill validates the fixed support labels. Reading their maximum
            # again would synchronize the GPU on every query chunk.
            num_classes = cache.num_classes if x_is_test_only else None
            if num_classes is None:
                num_classes = self._class_count(y)
        return self._encode_icl(
            self.encode_rows(
                x,
                y,
                task_type,
                performance_options=options,
                return_inducing_hidden=build_cache,
                kv_cache=cache,
                x_is_test_only=x_is_test_only,
            ),
            y,
            task_type,
            num_classes,
            options,
            cache,
            build_cache,
        )

    def _encode_icl(
        self, encoded_rows, y, task_type, num_classes, options, cache, build_cache
    ):
        rows, inducing_hidden, scaler_stats = encoded_rows
        hidden = rows.flatten(-2)
        del rows, encoded_rows
        num_train = y.shape[0]
        from_cache = cache is not None and not cache.is_empty()
        if not from_cache and num_train:
            targets = prepare_targets(y, num_train, hidden.shape[0], task_type)
            hidden[:, :num_train] = hidden[:, :num_train] + self._embed_icl_y(
                targets, task_type
            )

        layer_cache = {}
        kv_dtype = None
        fmt = context_cache_format(options) if build_cache and not from_cache else None
        memory_factor = options.save_peak_memory_factor
        for i, block in enumerate(self.icl_blocks):
            if from_cache:
                hidden, _ = block(hidden, 0, memory_factor, cached_kv=cache.kv[i])
            elif build_cache:
                hidden, entry = block(
                    hidden,
                    num_train,
                    memory_factor,
                    return_kv=True,
                    kv_cache_format=fmt,
                    store_repr=options.store_icl_repr,
                )
                layer_cache[i], kv_dtype = finish_layer_cache(
                    entry, options, block.icl_attention.cache_site
                )
                if capturing_support(i):
                    record_support_layer(i, hidden[:, :num_train])
                del entry
            elif options.force_recompute_layer:
                hidden, _ = checkpoint(
                    block,
                    hidden,
                    num_train,
                    use_reentrant=False,
                    save_peak_memory_factor=memory_factor,
                )
            else:
                hidden, _ = block(hidden, num_train, memory_factor)

        hidden = self.output_norm(hidden)
        labels = y.transpose(0, 1) if y.ndim == 2 else y.unsqueeze(0)
        return EncodedTable(
            query=hidden if from_cache else hidden[:, num_train:],
            support=None if from_cache else hidden[:, :num_train],
            labels=labels[:, :num_train],
            num_classes=num_classes,
            layer_cache=layer_cache,
            kv_dtype=kv_dtype,
            inducing_hidden=inducing_hidden,
            scaler_stats=scaler_stats,
        )

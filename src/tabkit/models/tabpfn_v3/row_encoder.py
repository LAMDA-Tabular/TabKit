# Adapted from Prior Labs TabPFN e1a3550. See LICENSE and NOTICE.
# Copyright (c) Prior Labs GmbH 2026.
"""TabPFN-3 linear cell embedding and support-conditioned row encoding."""

from __future__ import annotations

import torch

from ...compilation import compile_region
from .._tabpfn_shared.cache import TabPFNCache
from .._tabpfn_shared.encoding import (
    _generate_nan_and_inf_indicator,
    _impute_nan_and_inf_with_mean,
    embed_targets,
    prepare_targets,
)
from .._tabpfn_shared.row_encoder import TabPFNRowEncoder
from .._tabpfn_shared.runtime import PerformanceOptions


class TabPFNV3RowEncoder(TabPFNRowEncoder):
    def _preprocess_raw(
        self,
        x_RiBC: torch.Tensor,
        num_train: int,
        scaler_cache: dict[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, dict[str, torch.Tensor]]:
        """NaN indicator capture → imputation → standardisation → transpose.

        When *scaler_cache* is provided the scaler is applied without refitting
        (inference mode); otherwise it is fitted on the first *num_train* rows
        *after* imputation, so the statistics are finite even when the raw input
        carried +/-inf (the ``passthrough_inf`` path).

        Returns ``(x_BRiC, nan_ind_BRiC, scaler_stats)`` where the first two are
        of shape ``(B, Ri, C)`` and ``scaler_stats`` is the (finite) scaler cache
        used for the standardisation. Returning it lets the caller store exactly
        these statistics in the inference cache, so test rows are standardised
        with the same statistics the train rows were — see :meth:`forward`.
        """
        nan_ind_BRiC: torch.Tensor | None = None
        if self.use_nan_indicators:
            # Note: Indicators need to be computed before imputation.
            nan_indicator_RiBC = _generate_nan_and_inf_indicator(x_RiBC)
            nan_ind_BRiC = nan_indicator_RiBC.transpose(0, 1)

        x_RiBC, _ = _impute_nan_and_inf_with_mean(x_RiBC, num_train, scaler_cache)
        if scaler_cache is None:
            # Fit on the imputed train rows (matching ``__call__``'s split), so the
            # returned statistics are exactly those applied here and can be reused.
            fit_data = x_RiBC[:num_train] if num_train > 0 else x_RiBC
            scaler_cache = self.standard_scaler.fit(fit_data)
        x_RiBC = self.standard_scaler.transform(x_RiBC, fitted_cache=scaler_cache)
        x_BRiC = x_RiBC.transpose(0, 1)

        return x_BRiC, nan_ind_BRiC, scaler_cache

    def _group_features(
        self,
        x_BRiC: torch.Tensor,
        nan_ind_BRiC: torch.Tensor | None,
    ) -> torch.Tensor:
        """Build the full grouped + indicator-concatenated tensor."""
        size = self.feature_group_size
        x_grouped = [torch.roll(x_BRiC, shifts=-(2**i), dims=2) for i in range(size)]
        x_grouped = torch.stack(x_grouped, dim=-1)
        if nan_ind_BRiC is not None:
            ind_grouped = [
                torch.roll(nan_ind_BRiC, shifts=-(2**i), dims=2) for i in range(size)
            ]
            ind_grouped = torch.stack(ind_grouped, dim=-1)
            x_grouped = torch.cat([x_grouped, ind_grouped], dim=-1)
        return x_grouped

    @compile_region(row_dim=0)
    def _preprocess_and_group(
        self,
        rows_RiBC: torch.Tensor,
        y: torch.Tensor,
        num_train: int,
        scaler_cache: dict[str, torch.Tensor] | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, dict[str, torch.Tensor]]:
        """Preprocess rows, embed y for the col stage, and group features.

        Combines the three pre-chunk-loop steps into one compiled pass.
        Returns the grouped x of shape `(B, Ri, C, G)` tensor, optionally
        the `(B, N_train, E)` y embedding, and the scaler statistics fitted
        during preprocessing (for reuse in the inference cache).
        """
        B = rows_RiBC.shape[1]
        x_BRiC, nan_ind_BRiC, scaler_stats = self._preprocess_raw(
            rows_RiBC, num_train, scaler_cache
        )
        y_col_emb_BNE: torch.Tensor | None = None
        if scaler_cache is None and num_train > 0:
            y_col_BN = prepare_targets(y, num_train, B, self.task_type)
            y_col_emb_BNE = embed_targets(self.col_y_encoder, y_col_BN, self.task_type)

        x_grouped_BRiCG = self._group_features(x_BRiC, nan_ind_BRiC)
        return x_grouped_BRiCG, y_col_emb_BNE, scaler_stats

    def encode_rows(
        self,
        x_RiBC: torch.Tensor,
        y: torch.Tensor,
        task_type: str,
        *,
        performance_options: PerformanceOptions,
        return_inducing_hidden: bool,
        kv_cache: TabPFNCache | None,
        x_is_test_only: bool,
    ) -> tuple[torch.Tensor, list[torch.Tensor] | None, dict[str, torch.Tensor]]:
        """Stages 0-2: feature embedding, distribution embedding, column aggregation.

        Handles all three computation paths (cache / chunked / full) and returns
        ``(x_BRiClE, inducing_hidden, scaler_stats)``.  ``inducing_hidden`` is
        ``None`` unless ``return_inducing_hidden`` is True (full path) or
        row-chunking is active (chunked path, where it is always computed as an
        intermediate).  ``scaler_stats`` is the scaler cache fitted during
        preprocessing (on the cache-consumption path it is the passed-in cache).
        """
        if performance_options.enable_torch_compile:
            torch._dynamo.mark_dynamic(x_RiBC, index=[0, 1, 2])
        num_train = y.shape[0]
        if kv_cache is not None and not kv_cache.is_empty():
            rows_RiBC = x_RiBC if x_is_test_only else x_RiBC[num_train:]
            scaler_cache = kv_cache.scaler_cache
            precomputed_hidden: list[torch.Tensor] | None = kv_cache.inducing_hidden
            effective_num_train = 0
        else:
            rows_RiBC = x_RiBC
            scaler_cache = None
            precomputed_hidden = None
            effective_num_train = num_train

        row_chunk_size = self._row_chunk_size(rows_RiBC, performance_options)
        compiled = performance_options.enable_torch_compile
        grouped, targets, scaler_stats = self._preprocess_and_group(
            rows_RiBC, y, num_train, scaler_cache, enable_torch_compile=compiled,
        )

        def column_group(start, stop, width):
            part = grouped[:, :num_train, start:stop]
            if compiled:
                torch._dynamo.mark_dynamic(part, index=[0, 1])
                if stop - start != width:
                    torch._dynamo.mark_dynamic(part, index=2)
            return part

        def row_group(start, stop):
            part = grouped[:, start:stop]
            if compiled:
                torch._dynamo.mark_dynamic(part, index=[0, 2])
                if stop - start != row_chunk_size:
                    torch._dynamo.mark_dynamic(part, index=1)
            return part

        columns = grouped.size(2)
        embeddings, summaries = self._encode_groups(
            rows_RiBC, effective_num_train, targets, precomputed_hidden,
            num_columns=columns, column_group=column_group, row_group=row_group,
            options=performance_options, return_hidden=return_inducing_hidden,
            row_chunk_size=row_chunk_size,
        )
        return embeddings, summaries, scaler_stats

    # V3 compiles an entire chunk. V3.5 compiles each attention/MLP region.
    _process_col_chunk = compile_region(TabPFNRowEncoder._process_col_chunk, row_dim=1)
    _process_row_chunk = compile_region(TabPFNRowEncoder._process_row_chunk, row_dim=1)

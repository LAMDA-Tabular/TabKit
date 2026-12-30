# Adapted from Prior Labs TabPFN e1a3550 for TabKit. See LICENSE and NOTICE.
# Copyright (c) Prior Labs GmbH 2026.
"""TabPFN-3.5 table-to-row encoder with shared full, chunked and cached execution."""

from __future__ import annotations

from functools import partial

import torch
from torch import nn

from ...nn.layernorm import LayerNorm
from .._tabpfn_shared.cache import TabPFNCache
from .._tabpfn_shared.encoding import (
    ECDF_CONTEXT_KEY,
    TaskType,
    _generate_nan_and_inf_indicator,
    _impute_nan_and_inf_with_mean,
    embed_targets,
    prepare_targets,
)
from .._tabpfn_shared.layers import TrainableOrthogonalEmbedding
from .._tabpfn_shared.row_encoder import (
    ColumnAggregator,
    FeatureDistributionEmbedder,
    TabPFNRowEncoder,
)
from .._tabpfn_shared.runtime import (
    PerformanceOptions,
    TorchStandardScaler,
)
from .configuration_tabpfn_v3_5 import TabPFNV35Architecture
from .layers import (
    CrossAttentionBlock,
    FourierPlusMetadataFeatureGroupEmbedder,
    TransformerBlock,
    _DtypeMatchingRMSNorm,
)


class TabPFNV35RowEncoder(TabPFNRowEncoder):
    """Encode support and query cells to one sequence of row tokens per table."""

    column_encoder_class = FeatureDistributionEmbedder
    row_encoder_class = ColumnAggregator

    def __init__(
        self,
        *,
        config: TabPFNV35Architecture,
        device: torch.device | str | None = None,
        dtype: torch.dtype | str | None = None,
    ):
        super().__init__()
        self.feature_group_size = config.feature_group_size
        self.ecdf_num_buckets = config.cell_ecdf_num_buckets
        kw = {"device": device, "dtype": dtype}

        norm_factory = partial(_DtypeMatchingRMSNorm, device=device, dtype=dtype)

        # ---- Cell embedding (ordinal: grouped raw values → E) ----
        self.x_embed = FourierPlusMetadataFeatureGroupEmbedder(
            config.feature_group_size,
            config.embed_dim,
            config.fourier_encoding_num_frequencies,
            ecdf_num_frequencies=config.cell_ecdf_num_frequencies,
            row_chunk_size=config.cell_embed_row_chunk_size,
            **kw,
        )

        # ---- Target-aware col embedding (one per task type) ----
        self.col_y_encoder = nn.ModuleDict(
            {
                "multiclass": TrainableOrthogonalEmbedding(
                    config.max_num_classes,
                    config.embed_dim,
                ),
                "regression": nn.Linear(1, config.embed_dim, bias=True, **kw),
            }
        )
        # Shared across task types so that the encoded train-label signal has
        # comparable magnitude regardless of which task-specific y-encoder
        # produced it.
        self.col_y_layernorm = LayerNorm(config.embed_dim, **kw)

        self.feature_distribution_embedder = self.column_encoder_class(
            config, CrossAttentionBlock, norm_factory, **kw
        )
        self.column_aggregator = self.row_encoder_class(
            config, TransformerBlock, norm_factory, **kw
        )

        self.standard_scaler = TorchStandardScaler()
        self.emsize = config.embed_dim
        self.inference_chunk_cells = config.inference_chunk_cells
        self.inference_col_chunk_size = config.inference_col_chunk_size

    def _preprocess_raw(
        self,
        x_RiBC: torch.Tensor,
        num_train: int,
        scaler_cache: dict[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """NaN indicator capture → imputation → standardisation → transpose.

        When *scaler_cache* is provided the scaler is applied without refitting
        (inference mode); otherwise it is fitted on the first *num_train* rows
        *after* imputation, so the statistics stay finite even when the raw input
        carried +/-inf.

        `ecdf_BRiC` holds the per-cell midrank ECDF against the train rows, one
        raw rank per cell — the cell embedder lifts it to sin/cos features.

        Returns `(x_BRiC, nan_ind_BRiC, ecdf_BRiC, scaler_stats)`. Returning the
        fitted statistics lets the caller store exactly these in the inference
        cache, so test rows are standardised (and ECDF-ranked) against the same
        train context.
        """
        # Note: Indicators need to be computed before imputation.
        nan_ind_BRiC = _generate_nan_and_inf_indicator(x_RiBC).transpose(0, 1)

        x_RiBC, is_finite_RiBC = _impute_nan_and_inf_with_mean(
            x_RiBC, num_train, scaler_cache
        )
        fit_stats = scaler_cache is None
        if fit_stats:
            fit_data = x_RiBC[:num_train] if num_train > 0 else x_RiBC
            scaler_cache = self.standard_scaler.fit(fit_data)
            # Align the fill value between train and cached test rows: the cached
            # path fills from `mean`, which differs from the nanmean by rounding,
            # enough to move a filled test cell out of the ECDF tie block.
            x_RiBC = torch.where(
                is_finite_RiBC,
                x_RiBC,
                scaler_cache["mean"].unsqueeze(0).expand_as(x_RiBC),
            )

        # Rank the imputed values, not the output of `standard_scaler.transform`
        # below: its +/-100 clip would collapse extreme outliers into ties.
        x_imputed_BRiC = x_RiBC.transpose(0, 1)
        if fit_stats:
            scaler_cache[ECDF_CONTEXT_KEY] = _build_ecdf_context(
                x_imputed_BRiC, num_train, self.ecdf_num_buckets
            )
        ecdf_BRiC = _in_context_ecdf(x_imputed_BRiC, scaler_cache[ECDF_CONTEXT_KEY])

        x_RiBC = self.standard_scaler.transform(x_RiBC, fitted_cache=scaler_cache)
        x_BRiC = x_RiBC.transpose(0, 1)

        return x_BRiC, nan_ind_BRiC, ecdf_BRiC, scaler_cache

    def _group_features(
        self,
        x_BRiC: torch.Tensor,
        nan_ind_BRiC: torch.Tensor,
        ecdf_BRiC: torch.Tensor,
    ) -> torch.Tensor:
        """Build the full grouped + indicator-concatenated tensor.

        Layout: standard-scaled values, then the NaN indicators, then the raw ECDF
        ranks. The cell embedder slices the values off the front and the ranks off
        the back, so those two blocks must stay at their ends.
        """
        shifts = [-(2**i) for i in range(self.feature_group_size)]
        return torch.cat(
            [
                torch.stack([torch.roll(t, shifts=s, dims=2) for s in shifts], dim=-1)
                for t in (x_BRiC, nan_ind_BRiC, ecdf_BRiC)
            ],
            dim=-1,
        )

    def _group_feature_cols(
        self,
        x_BRiC: torch.Tensor,
        nan_ind_BRiC: torch.Tensor,
        ecdf_BRiC: torch.Tensor,
        col_start: int,
        col_end: int,
    ) -> torch.Tensor:
        """Grouped features for columns `[col_start, col_end)` only.

        Equivalent to `_group_features(x, ind, ecdf)[:, :, col_start:col_end]` —
        `torch.roll(x, -s, dims=2)[:, :, c] == x[:, :, (c + s) % C]` — without
        materializing the full `(B, Ri, C, G)` tensor.
        """
        C = x_BRiC.shape[2]
        cols = torch.arange(col_start, col_end, device=x_BRiC.device)
        size = self.feature_group_size
        idx = [(cols + 2**i) % C for i in range(size)]
        return torch.cat(
            [
                torch.stack([t[:, :, i] for i in idx], dim=-1)
                for t in (x_BRiC, nan_ind_BRiC, ecdf_BRiC)
            ],
            dim=-1,
        )

    def _preprocess_and_group(
        self,
        rows_RiBC: torch.Tensor,
        y: torch.Tensor,
        num_train: int,
        scaler_cache: dict[str, torch.Tensor] | None,
        task_type: TaskType,
    ) -> tuple[torch.Tensor, torch.Tensor | None, dict[str, torch.Tensor]]:
        """Preprocess rows, embed y for the col stage, and group features.

        Runs eagerly before the aggregation blocks, which can be compiled separately.
        Returns the grouped x of shape `(B, Ri, C, G)` tensor, optionally the
        `(B, N_train, E)` y embedding, and the scaler statistics fitted during
        preprocessing (for reuse in the inference cache).
        """
        x_BRiC, nan_ind_BRiC, ecdf_BRiC, y_col_emb_BNE, scaler_stats = (
            self._preprocess_no_group(rows_RiBC, y, num_train, scaler_cache, task_type)
        )
        x_grouped_BRiCG = self._group_features(x_BRiC, nan_ind_BRiC, ecdf_BRiC)
        return x_grouped_BRiCG, y_col_emb_BNE, scaler_stats

    def _preprocess_no_group(
        self,
        rows_RiBC: torch.Tensor,
        y: torch.Tensor,
        num_train: int,
        scaler_cache: dict[str, torch.Tensor] | None,
        task_type: TaskType,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        dict[str, torch.Tensor],
    ]:
        """Preprocess rows and embed y, deferring feature grouping.

        Used on the chunked path so the `(B, Ri, C, G)` grouped tensor is never
        materialized for all rows at once — chunks are grouped on the fly,
        keeping only the `(B, Ri, C)` scaled features, NaN indicators and ECDF
        ranks resident.
        """
        B = rows_RiBC.shape[1]
        x_BRiC, nan_ind_BRiC, ecdf_BRiC, scaler_stats = self._preprocess_raw(
            rows_RiBC, num_train, scaler_cache
        )
        y_col_emb_BNE: torch.Tensor | None = None
        if scaler_cache is None and num_train > 0:
            y_col_BN = prepare_targets(y, num_train, B, task_type)
            y_col_emb_BNE = self.col_y_layernorm(
                embed_targets(self.col_y_encoder[task_type], y_col_BN, task_type)
            )
        return x_BRiC, nan_ind_BRiC, ecdf_BRiC, y_col_emb_BNE, scaler_stats

    def encode_rows(
        self,
        x_RiBC: torch.Tensor,
        y: torch.Tensor,
        task_type: TaskType,
        *,
        performance_options: PerformanceOptions,
        return_inducing_hidden: bool,
        kv_cache: TabPFNCache | None,
        x_is_test_only: bool,
    ) -> tuple[torch.Tensor, list[torch.Tensor] | None, dict[str, torch.Tensor]]:
        """Stages 0-2: feature embedding, distribution embedding, column aggregation.

        Handles all three computation paths (cache / chunked / full) and returns
        `(x_BRiClE, inducing_hidden, scaler_stats)`.  `inducing_hidden` is
        `None` unless
        `return_inducing_hidden` is True (full path) or row-chunking is active
        (chunked path, where it is always computed as an intermediate).
        """
        num_train = y.shape[0]
        if kv_cache is not None and not kv_cache.is_empty():
            rows_RiBC = x_RiBC if x_is_test_only else x_RiBC[num_train:]
            assert kv_cache.scaler_cache is not None
            assert kv_cache.ecdf_context is not None
            scaler_cache = {
                **kv_cache.scaler_cache,
                ECDF_CONTEXT_KEY: kv_cache.ecdf_context,
            }
            precomputed_hidden: list[torch.Tensor] | None = kv_cache.inducing_hidden
            effective_num_train = 0
        else:
            rows_RiBC = x_RiBC
            scaler_cache = None
            precomputed_hidden = None
            effective_num_train = num_train

        row_chunk_size = self._row_chunk_size(rows_RiBC, performance_options)
        columns = rows_RiBC.size(2)
        if row_chunk_size is not None and row_chunk_size < len(rows_RiBC):
            values, missing, ranks, targets, scaler_stats = self._preprocess_no_group(
                rows_RiBC, y, num_train, scaler_cache, task_type
            )

            def column_group(start, stop, width):
                return self._group_feature_cols(
                    values[:, :num_train], missing[:, :num_train], ranks[:, :num_train], start, stop
                )

            def row_group(start, stop):
                return self._group_features(
                    values[:, start:stop], missing[:, start:stop], ranks[:, start:stop]
                )
        else:
            grouped, targets, scaler_stats = self._preprocess_and_group(
                rows_RiBC, y, num_train, scaler_cache, task_type
            )
            column_group = None

            def row_group(start, stop):
                return grouped[:, start:stop]

        embeddings, summaries = self._encode_groups(
            rows_RiBC, effective_num_train, targets, precomputed_hidden,
            num_columns=columns, column_group=column_group, row_group=row_group,
            options=performance_options, return_hidden=return_inducing_hidden,
            row_chunk_size=row_chunk_size,
        )
        return embeddings, summaries, scaler_stats


ECDF_CONTEXT_DTYPE: torch.dtype = torch.float32
"""Storage dtype of the ECDF ranking context."""


_ECDF_CELL_BUDGET = 1 << 23
"""Cells the ECDF context build and query work on per pass.

Both carry several intermediates the size of the cells they are given, so a
million-row table done in one pass would cost a multiple of the table itself.
Neither result depends on how the cells are split — the context is built per
column, the ranks per cell — so this only bounds the transients.
"""


def _build_ecdf_context(
    x_BRiC: torch.Tensor, num_train: int, num_buckets: int
) -> torch.Tensor:
    """Summarise the train rows per (batch, column) into ECDF bucket edges.

    Returns `(3, B, C, K)` at `ECDF_CONTEXT_DTYPE`, holding for each of `K =
    min(num_buckets, num_train)` edges: the edge value, and the counts of train
    values strictly below it and at most equal to it. The counts are exact, so
    `_in_context_ecdf` reproduces the true midrank on any value that is an edge.

    A column with at most `K` distinct values gets one edge per distinct value,
    which is what makes it exact: consecutive edges then leave no unseen value
    between them for interpolation to guess at. Above `K` the edges are spaced
    over row positions instead, so every edge carries the same share of the
    column and no dense value is skipped.
    """
    rows_BNC = x_BRiC[:, :num_train] if num_train > 0 else x_BRiC
    columns = rows_BNC.shape[2]
    columns_per_pass = max(1, _ECDF_CELL_BUDGET // rows_BNC.shape[1])
    if columns_per_pass < columns:
        return torch.cat(
            [
                _build_ecdf_context(
                    x_BRiC[:, :, start : start + columns_per_pass],
                    num_train,
                    num_buckets,
                )
                for start in range(0, columns, columns_per_pass)
            ],
            dim=2,
        )

    sorted_BCN = (
        rows_BNC.transpose(1, 2).to(ECDF_CONTEXT_DTYPE).contiguous().sort(dim=-1).values
    )
    n = sorted_BCN.shape[-1]
    k = min(num_buckets, n)

    # Index of each sorted position within the column's distinct values, so a
    # searchsorted over it maps a distinct index back to a row position.
    is_new = torch.ones_like(sorted_BCN, dtype=torch.int32)
    is_new[..., 1:] = (sorted_BCN[..., 1:] != sorted_BCN[..., :-1]).to(torch.int32)
    # In place: on a tall table this is as large as the sorted values themselves.
    distinct_idx_BCN = is_new.cumsum_(-1).sub_(1)
    num_distinct_BC1 = distinct_idx_BCN[..., -1:] + 1

    steps = torch.arange(k, device=x_BRiC.device, dtype=ECDF_CONTEXT_DTYPE)
    if k > 1:
        # Two rulers, because they answer different questions. Evenly spaced
        # distinct indices hit every value a column has, but only while it has at
        # most `k` of them. Above that the rank error is paid in mass, not in
        # distinct values: a column whose rows pile onto a few values inside a
        # wide distinct range would starve exactly those values of edges, and
        # interpolating across them spans most of the column. Row positions are
        # mass-uniform by construction, so they take over there.
        distinct_BCK = steps * ((num_distinct_BC1 - 1).to(ECDF_CONTEXT_DTYPE) / (k - 1))
        rows_K = (steps * ((n - 1) / (k - 1))).round().to(torch.int64)
        targets_BCK = torch.where(
            num_distinct_BC1 <= k,
            distinct_BCK.round().to(torch.int32),
            distinct_idx_BCN.gather(-1, rows_K.expand(*sorted_BCN.shape[:2], k)),
        ).contiguous()
    else:
        targets_BCK = (
            steps.round().to(torch.int32).expand(*sorted_BCN.shape[:2], k).contiguous()
        )

    below = torch.searchsorted(distinct_idx_BCN, targets_BCK, side="left")
    at_most = torch.searchsorted(distinct_idx_BCN, targets_BCK, side="right")
    edges_BCK = sorted_BCN.gather(-1, below)
    return torch.stack(
        [edges_BCK, below.to(ECDF_CONTEXT_DTYPE), at_most.to(ECDF_CONTEXT_DTYPE)]
    )


def _ecdf_midrank_counts(
    values_BCRi: torch.Tensor, ecdf_context: torch.Tensor
) -> torch.Tensor:
    """Midrank of each value against the buckets, as a train-row count.

    A value outside the train range gets the midrank of the nearest train
    extreme, not 0 or the row count.
    """
    edges_BCK, below_BCK, at_most_BCK = ecdf_context
    k = edges_BCK.shape[-1]
    # int32 indices halve these two transients; K is a bucket count.
    left = torch.searchsorted(edges_BCK, values_BCRi, side="left", out_int32=True)
    right = torch.searchsorted(edges_BCK, values_BCRi, side="right", out_int32=True)

    lo_idx = (left - 1).clamp(min=0).to(torch.int64)
    hi_idx = left.clamp(max=k - 1).to(torch.int64)
    edge_lo = edges_BCK.gather(-1, lo_idx)
    edge_hi = edges_BCK.gather(-1, hi_idx)
    at_most_lo = at_most_BCK.gather(-1, lo_idx)
    below_hi = below_BCK.gather(-1, hi_idx)

    # The two ends coincide only outside the edge range, where the clamp already
    # leaves the right count: n above the last edge, and 0 below the first once
    # the override below applies.
    width = edge_hi - edge_lo
    inside = width > 0
    # Divide by 1 outside a bucket instead of masking the quotient: `where`
    # backpropagates through the branch it discards, and 0 * inf is NaN. Prompt
    # tuning optimises the cells, so that NaN would reach them.
    weight = torch.where(
        inside, (values_BCRi - edge_lo) / torch.where(inside, width, 1.0), 0.0
    )
    counts = at_most_lo + weight * (below_hi - at_most_lo)
    is_edge = right > left
    exact = 0.5 * (below_hi + at_most_BCK.gather(-1, hi_idx))
    counts = torch.where(is_edge, exact, counts)
    counts = torch.where((left == 0) & ~is_edge, counts.new_zeros(()), counts)

    # Hold values outside the train range at the midrank of the train extreme.
    # A tied extreme sits half its tie block below the count an out-of-range
    # value would otherwise get, so the rank gap across the boundary grows with
    # the tie count while the value gap stays one step, and the model reads the
    # difference as distance and over-extrapolates.
    mid_lo = 0.5 * (below_BCK[..., :1] + at_most_BCK[..., :1])
    mid_hi = 0.5 * (below_BCK[..., -1:] + at_most_BCK[..., -1:])
    return counts.clamp(min=mid_lo, max=mid_hi)


def _in_context_ecdf(x_BRiC: torch.Tensor, ecdf_context: torch.Tensor) -> torch.Tensor:
    """Midrank ECDF of each cell value against the train rows, via the buckets.

    A value that is itself a bucket edge gets that edge's exact midrank, which
    handles ties. A value inside a bucket is interpolated linearly between the
    two counts the bucket's ends bracket — an interval that is empty when the
    buckets hold every distinct train value, so the estimate is then exact too.
    Inputs must be finite: torch sorts NaN last, so a NaN query would come out at
    the top train value's rank.
    """
    num_rows, columns = x_BRiC.shape[1], x_BRiC.shape[2]
    at_most_BCK = ecdf_context[2]
    # The last edge is the column maximum, so its at-most count is the row count.
    n = at_most_BCK[..., -1:]

    def rank(rows_BRjC: torch.Tensor) -> torch.Tensor:
        values_BCRj = rows_BRjC.transpose(1, 2).to(ECDF_CONTEXT_DTYPE).contiguous()
        counts_BCRj = _ecdf_midrank_counts(values_BCRj, ecdf_context)
        return (counts_BCRj / n).transpose(1, 2).to(x_BRiC.dtype)

    if torch.compiler.is_compiling():
        # A Python loop over the row count would make Dynamo specialise on it,
        # which the dynamic-shape marking in `forward` forbids. The compiled path
        # ranks all rows in one pass; the inference row chunking bounds them.
        return rank(x_BRiC)

    rows_per_pass = max(1, _ECDF_CELL_BUDGET // columns)
    ecdf_BRiC = torch.empty(x_BRiC.shape, dtype=x_BRiC.dtype, device=x_BRiC.device)
    for start in range(0, num_rows, rows_per_pass):
        rows = slice(start, start + rows_per_pass)
        ecdf_BRiC[:, rows] = rank(x_BRiC[:, rows])
    return ecdf_BRiC

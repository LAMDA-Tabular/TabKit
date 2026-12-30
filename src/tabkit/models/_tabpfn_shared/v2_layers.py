# Adapted from Prior Labs TabPFN e1a3550. See ../_tabpfn_shared/LICENSE and NOTICE.
"""Building blocks shared by the v2 releases."""

from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from ...batching import MemberBatchBudget
from .runtime import PerformanceOptions, TabPFNCacheMixin


@dataclass
class ArchitectureConfig:
    max_num_classes: int = -1
    num_buckets: int = -1


class TabPFNV2Network(TabPFNCacheMixin, nn.Module):
    """Two-axis transformer shared by TabPFN-2, 2.5 and 2.6.

    The encoders supply the embedded cells, the query boundary and (on a cache
    build) fitted feature and target statistics. Only the task path projects rows.
    """

    member_batch_budget = MemberBatchBudget(rows=0, cells=0)

    def forward(
        self,
        x,
        y,
        task_type=None,
        *,
        only_return_standard_out=True,
        performance_options=None,
        kv_cache=None,
        return_kv_cache=False,
        x_is_test_only=False,
    ):
        query, support, cache = self._encode_table(
            x, y, performance_options, kv_cache, return_kv_cache, x_is_test_only
        )
        scores = self.output_projection(query)
        if not only_return_standard_out:
            scores = {
                "standard": scores,
                "train_embeddings": support,
                "test_embeddings": query,
            }
        return (scores, cache) if return_kv_cache else scores

    def query_embeddings(self, x, y):
        """Return [query rows, batch, width] without running the output projection."""
        return self._encode_table(x, y)[0]

    def _encode_table(
        self, x, y, options=None, cache=None, build_cache=False, x_is_test_only=False
    ):
        options = options or PerformanceOptions(use_chunkwise_inference=False)
        from_cache = cache is not None and not cache.is_empty()
        if x_is_test_only and not from_cache:
            raise ValueError("x_is_test_only=True requires a populated kv_cache")
        if y is None:
            y = x.new_empty(0)
        collect = build_cache and not from_cache
        hidden, start, cache = self.encode_rows(
            x, y, cache if from_cache else None, collect, x_is_test_only
        )

        factor = options.save_peak_memory_factor
        for i, block in enumerate(self.blocks):
            if options.force_recompute_layer and not (collect or from_cache):
                hidden, _ = checkpoint(
                    block, hidden, start, factor, use_reentrant=False
                )
                continue
            # Each block consumes this reference before allocating the next cell tensor.
            inputs = [hidden]
            del hidden
            hidden, entry = block(
                inputs,
                start,
                factor,
                return_kv=collect,
                cached_kv=cache.kv[i] if from_cache else None,
            )
            if collect:
                cache.kv[i] = entry

        # The final column is the target. Exclude any prepended thinking tokens.
        rows = hidden[:, :, -1].transpose(0, 1)
        support_start = 0 if from_cache else start - y.size(0)
        return rows[start:], rows[support_start:start], cache

    def _check_cells(self, cells):
        # Only check once to avoid a graph break on every forward.
        if self._do_encoder_nan_check:
            if torch.isnan(cells).any():
                raise ValueError(
                    "Found NaNs in the encoded x and y. Make sure to use a NaN-handling encoder."
                )
            self._do_encoder_nan_check = False


def translate_legacy_weights(
    state: dict[str, torch.Tensor],
    mapping: list[tuple[str, str]],
    *,
    num_heads: int,
    hidden_width: int,
) -> dict[str, torch.Tensor]:
    """Convert packed legacy attention weights without losing shape or key information."""
    mapped_keys = {source for source, _ in mapping}
    translated = {key: value for key, value in state.items() if key not in mapped_keys}
    projection_shape = (num_heads, hidden_width // num_heads, hidden_width)

    for source, target in mapping:
        if source not in state:
            continue
        value = state[source]
        if source.endswith(("._w_qkv", "._w_out")):
            packed = source.endswith("._w_qkv")
            expected = (3, *projection_shape) if packed else projection_shape
            if tuple(value.shape) != expected:
                raise RuntimeError(
                    f"Invalid shape for {source}: expected {expected}, got {tuple(value.shape)}"
                )
            if packed:
                projections = {
                    target.replace(
                        "qkv_projection", f"{kind}_projection"
                    ): part.flatten(0, 1)
                    for kind, part in zip(("q", "k", "v"), value.unbind(0), strict=True)
                }
            else:
                projections = {target: value.flatten(0, 1).T}
        else:
            projections = {target: value}

        for key, parameter in projections.items():
            if key in translated:
                raise RuntimeError(
                    f"Multiple checkpoint weights map to {key} (including {source})"
                )
            translated[key] = parameter
    return translated


def load_column_embeddings():
    return torch.load(
        Path(__file__).with_name("tabpfn_col_embedding.pt"), weights_only=True
    )


def select_features(x: torch.Tensor, sel: torch.Tensor) -> torch.Tensor:
    """Select features from the input tensor based on the selection mask,
    and arrange them contiguously in the last dimension.
    If batch size is bigger than 1, we pad the features with zeros to make the number of
    features fixed.

    Args:
        x: The input tensor of shape (sequence_length, batch_size, total_features)
        sel: The boolean selection mask indicating which features to keep of shape
        (batch_size, total_features)

    Returns:
        The tensor with selected features.
        The shape is (sequence_length, batch_size, number_of_selected_features) if
        batch_size is 1.
        The shape is (sequence_length, batch_size, total_features) if batch_size is
        greater than 1.
    """
    B, total_features = sel.shape

    # Do nothing if we need to select all of the features
    if torch.all(sel):
        return x

    # If B == 1, we don't need to append zeros, as the number of features don't need to
    # be fixed.
    if B == 1:
        return x[:, :, sel[0]]

    num_rows = x.shape[0]

    # Compute destination indices using cumsum
    # (It would be easier to do argsort but that's not ONNX compatible).
    # Selected features go to positions [0, num_selected), unselected go to
    # [num_selected, total_features).
    sel_cumsum_BF = sel.cumsum(dim=-1)
    not_sel_cumsum_BF = (~sel).cumsum(dim=-1)
    num_selected_B1 = sel.sum(dim=-1, keepdim=True)

    # For selected features: destination = cumsum - 1
    # For unselected features: destination = num_selected + not_sel_cumsum - 1
    dest_indices_BF = torch.where(
        sel,
        sel_cumsum_BF - 1,
        num_selected_B1 + not_sel_cumsum_BF - 1,
    )

    # Compute source indices (inverse permutation) using scatter.
    # For each destination position, this tells us which source position it comes from.
    source_positions_BF = torch.arange(total_features, device=x.device).expand(B, -1)
    src_indices_BF = torch.zeros(B, total_features, dtype=torch.long, device=x.device)
    src_indices_BF.scatter_(dim=-1, index=dest_indices_BF, src=source_positions_BF)

    # Use gather to reorder features
    src_indices_RBF = src_indices_BF.unsqueeze(0).expand(num_rows, -1, -1)
    new_x_RBF = torch.gather(x, dim=2, index=src_indices_RBF)

    # Create a mask to zero out the padding positions.
    position_indices_F = torch.arange(total_features, device=x.device)
    padding_mask_BF = position_indices_F >= num_selected_B1

    return new_x_RBF.masked_fill(padding_mask_BF.unsqueeze(0), 0)

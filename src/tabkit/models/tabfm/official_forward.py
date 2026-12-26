# SPDX-FileCopyrightText: Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0
"""Google's BF16 forward uses full-sequence masks and rounds each Fourier projection."""

import torch

from ..._projection import project_once
from ...fit_offload import FitBuffer, offloading_fit
from ...modeling_outputs import record_query_features
from ...nn.kv_cache import prepare_context_kv


def _cells(layer, x, mask):
    group = layer.group_indices(x)
    values = x[..., group, None].float()
    kind = mask[:, None, group, None]

    def project(freq, linear):
        phase = values * freq.float()
        return linear(torch.cat((phase.sin(), phase.cos()), -1).to(x.dtype))

    return torch.where(
        kind,
        project(layer.cat_freq, layer.cat_lin),
        project(layer.num_freq, layer.num_lin),
    ).sum(-2)


def release_embeddings(network, x, y, categorical, *, store=None, cache=None, cache_content="kv"):
    enc, icl = network.row_embedding, network.icl_block
    x = x.nan_to_num(nan=-100.0).to(enc.readout_token.dtype)
    n = 0 if cache is not None else y.size(1)
    if n and hasattr(enc, "y_emb"):
        y = y.long()
    elif n:
        # Google's regression label MLP runs over the full table, then masks queries.
        # Matching the GEMM shape also matches BF16 rounding on CUDA.
        y = torch.nn.functional.pad(y.float(), (0, x.size(1) - n), value=-100).to(
            x.dtype
        )
    workspace = None
    if store is not None and offloading_fit():
        # The Google recipe builds one member at a time. Keep the same groups
        # of 16 columns as replay, including their cache keys and BF16 rounding.
        count, dim = enc.readout_token.shape
        workspace = FitBuffer((*x.shape[:2], count + x.size(2), dim), x.device, x.dtype)
        labels = enc.labels(y).unsqueeze(-2)
        for rows, dest in workspace.rows(limit=4096):
            dest[:, :, count:].copy_(_cells(enc.cell_embedding, x[:, rows], categorical) + labels[:, rows])
        cells = workspace.data[:, :, count:]
    else:
        cells = torch.cat(
            [_cells(enc.cell_embedding, part, categorical) for part in x.split(4096, dim=1)],
            dim=1,
        )
        if n:
            cells[:, :n] = cells[:, :n] + enc.labels(y)[:, :n].unsqueeze(-2)
    support_mask = (torch.arange(x.size(1), device=x.device) < n)[None, None, None]
    for i, (columns, project, rows, norm) in enumerate(
        zip(
            enc.col_blocks,
            enc.col_projections,
            enc.row_blocks,
            enc.row_norms,
            strict=True,
        )
    ):
        batch, length, width, dim = cells.shape
        flat = cells.transpose(1, 2).reshape(batch * width, length, dim)
        if width:
            pieces = []
            for j, source in enumerate(flat.split(16)):
                part = source.to(x.device)
                for k, block in enumerate(columns):
                    key = ("column", i, j, k)
                    if cache is not None:
                        part = block.output_block(part, cache[key])
                        continue
                    points = block.inducing_points.expand(len(part), -1, -1)
                    hidden = block.inducing_block(
                        points,
                        block.inducing_block.projections(part),
                        support_mask.expand(len(part), -1, -1, -1),
                    )
                    kv = block.output_block.projections(hidden)
                    if store is not None:
                        kv, store[key] = prepare_context_kv(
                            kv, enc.kv_cache_format, site=block.output_block.site
                        )
                    part = block.output_block(part, kv)
                if workspace:
                    source.copy_(project(part))
                else:
                    pieces.append(project(part))
            if not workspace:
                cells = torch.cat(pieces).view(batch, width, length, dim).transpose(1, 2)
        if i == 0:
            record_query_features(enc, cells)
            tokens = enc.readout_token.expand(batch, length, -1, -1)
            if workspace:
                cells = workspace.data
                cells[:, :, :count].copy_(tokens)
            else:
                cells = torch.cat((tokens, cells), dim=2)
        width = cells.size(2)
        pieces = []
        step = min(4096, workspace.step(-3)) if workspace else 4096
        for source in cells.reshape(batch * length, width, dim).split(step):
            part = source.to(x.device)
            if workspace and i:
                # Later repeats normally enter the row block as a transposed
                # column projection. The stride changes BF16 linear rounding.
                part = part.transpose(0, 1).contiguous().transpose(0, 1)
            valid = torch.ones(
                (len(part), 1, 1, width), dtype=torch.bool, device=x.device
            )
            for block in rows:
                part = block(part, block.projections(part), valid)
            if i == len(enc.row_blocks) - 1:
                part = part[:, : len(enc.readout_token)]
            if workspace and i < len(enc.row_blocks) - 1:
                source.copy_(norm(part))
            else:
                pieces.append(norm(part))
        if pieces:
            cells = torch.cat(pieces).reshape(batch, length, -1, dim)
    reps = cells.flatten(2)
    if n:
        reps[:, :n] = reps[:, :n] + icl.labels(y)[:, :n]
    for i, block in enumerate(icl.layers):
        key = ("icl", i)
        if cache is not None:
            state, scale = cache[key]
            kv = project_once(block, state, block.projections) if cache_content == "repr" else state
            reps = block(reps, kv, query_scale=scale)
            continue
        kv = block.projections(reps)
        q, scale = block.calibrated_queries(reps, n, icl.fp8_min_context)
        if store is not None:
            if cache_content == "repr":
                saved = reps[:, :n]
            else:
                kv, saved = prepare_context_kv(kv, icl.kv_cache_format, site=block.site)
            store[key] = (saved, scale)
        if scale is None:
            reps = block(reps, kv, support_mask.expand(batch, -1, -1, -1))
        else:
            # This mask always exposes exactly the support prefix to every query.
            if store is None:
                kv = tuple(t[:, :n] for t in kv)
            reps = block(reps, kv, projected_query=q, query_scale=scale)
    return icl.norm(reps)

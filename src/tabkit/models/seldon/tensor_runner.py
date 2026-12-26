# Copyright (c) 2026 Neuralk-AI
# SPDX-License-Identifier: Apache-2.0
"""Execute a batch of Seldon members, optionally expanded into ECOC tasks."""

import torch
from torch.utils._pytree import tree_leaves


class SeldonRunner:
    def __init__(self, network, config):
        self.model = network
        self.max_query_rows = config.max_query_rows
        self.budget = (
            None if config.max_cache_gb is None else config.max_cache_gb * 2**30
        )
        self.cached_bytes = 0
        self.member_bytes = 0

    @staticmethod
    def _features(x, mask, book):
        if book is None:
            return x, mask
        tasks = book.size(0)
        return (
            x.expand(tasks, *x.shape).flatten(0, 1),
            mask.expand(tasks, *mask.shape).flatten(0, 1),
        )

    def prepare(self, support, mask, book, *, cache, project_kv=False):
        x = torch.stack([x for x, _ in support])
        y = torch.stack([y for _, y in support])
        x, mask = self._features(x, mask, book)
        if book is not None:
            y = book.gather(-1, y.expand(book.size(0), *y.shape)).flatten(0, 1)

        remaining = (
            None
            if self.budget is None or not cache
            else self.budget - self.cached_bytes
        )
        if remaining is not None and (
            remaining <= 0 or self.member_bytes * len(x) > remaining
        ):
            return {"raw": (x, y)}
        context = self.model.encode_context(x, y, mask, project_kv=project_kv)
        if remaining is not None:
            size = sum(t.nbytes for t in tree_leaves(context))
            self.member_bytes = size / len(x)
            if size > remaining:
                return {"raw": (x, y)}
            self.cached_bytes += size
        return {"encoded": context}

    def predict(self, x, mask, book, state, classes):
        members = len(x)
        x, mask = self._features(x, mask, book)
        context = state.get("encoded")
        if context is None:
            context = self.model.encode_context(*state["raw"], mask)
        out = self.model.predict_query(
            x, context, mask, chunk_size=self.max_query_rows
        )
        if book is not None:
            out = out.unflatten(0, (book.size(0), members))
            index = book.unsqueeze(-2).expand(-1, -1, out.size(-2), -1)
            scores = out.log_softmax(-1).gather(-1, index)
            active = book.unsqueeze(-2) != self.model.max_classes - 1
            out = scores.masked_fill(~active, 0).sum(0) / active.sum(0)
        elif classes is not None:
            out = out[..., :classes]
        return out.float()

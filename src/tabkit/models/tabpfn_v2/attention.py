"""TabPFN v2 rows attend to context. Query rows use the first KV head."""

import torch
from torch import nn

from ...nn.attention import attend


class TabPFNRowAttention(nn.Module):
    def __init__(self, original, config):
        super().__init__()
        self.head_dim = original.head_dim
        self.q_projection = original.q_projection
        self.k_projection = original.k_projection
        self.v_projection = original.v_projection
        self.out_projection = original.out_projection
        self.site = f"{config.model_type}.column.rows"
        self.backend = config.attention_backend
        self.chunk_size = config.attention_chunk_size

    def _attend(self, q, k, v):
        return attend(
            self.backend,
            q,
            k,
            v,
            site=self.site,
            chunk_size=self.chunk_size,
        )

    def forward(self, x, single_eval_pos=None, *, cached_kv=None, return_kv=False):
        from .._tabpfn_shared.cache import KVCacheEntry

        q = self.q_projection(x).unflatten(-1, (-1, self.head_dim))
        entry = None
        if cached_kv is not None:
            result = self._attend(q, cached_kv.key.to(q), cached_kv.value.to(q))
        else:
            n = x.shape[1] if single_eval_pos is None else single_eval_pos
            k = self.k_projection(x[:, :n]).unflatten(-1, (-1, self.head_dim))
            v = self.v_projection(x[:, :n]).unflatten(-1, (-1, self.head_dim))
            result = self._attend(q[:, :n], k, v)
            if n < x.shape[1]:
                queries = self._attend(q[:, n:], k[:, :, :1], v[:, :, :1])
                result = torch.cat((result, queries), dim=1)
            if return_kv:
                entry = KVCacheEntry(
                    key=k[:, :, :1].detach().contiguous(),
                    value=v[:, :, :1].detach().contiguous(),
                )
        return self.out_projection(result.flatten(-2)), entry

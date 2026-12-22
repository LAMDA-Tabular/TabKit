"""Context-only row attention shared by all three TabDPT generations."""

from torch import nn
from torch.nn import functional as F

from ...modeling_outputs import record_attention_heads
from ...nn.attention import ICLRowAttention
from ...nn.kv_cache import KVCacheEntry


class TabDPTRowLayer(nn.Module):
    """Use each generation's own Q/K/V, scaling and gating."""

    row_attention = ICLRowAttention("tabdpt.icl.rows")

    def attend_rows(self, q, k, v, *, store, cached=None, scale=None):
        policy = self.row_attention
        if store is not None:
            k, v = policy.pack((k, v))
        entry = KVCacheEntry(k, v) if cached is None else KVCacheEntry(*cached)
        if policy.dispatch is None:
            record_attention_heads(self, q, k, backend="native", scale=scale)
            out = F.scaled_dot_product_attention(q, k, v, scale=scale)
        else:
            out = policy.dispatch(
                q, k, v, scale=scale, scale_cache=entry, readout=self,
                calibration_rows=k.shape[-2] if cached is None else 0,
            )
        if store is not None:
            store.append(entry.as_tuple())
        return out.transpose(1, 2)

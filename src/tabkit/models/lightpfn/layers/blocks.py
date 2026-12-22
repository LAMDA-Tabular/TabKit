"""Building blocks shared by the three stages of the model.

Tensors are (batch, sequence, dim) unless a name says otherwise. Attention runs through
F.scaled_dot_product_attention, so the same code uses flash kernels on GPU and fused CPU kernels.
"""


import torch
from torch import nn

from ....modeling_outputs import record_attention_heads
from ....nn.attention import batched_sdpa as sdpa
from ....nn.kv_cache import KVCacheEntry
from ....nn.residual import add_rms_norm_layer
from ....nn.rmsnorm import RMSNorm
from ..._lightpfn_shared.layers import AttentionProjections, fuse_enabled
from ..._lightpfn_shared.mlp import MLP as MLP


class Attention(AttentionProjections):
    norm_class = RMSNorm
    # The ICL stage can override the kernel. Keep the feature stages and
    # task readout independent, including their native batch slicing.
    dispatch_heads = None

    def attend_projected(self, q, k, v, mask=None, kv_heads=None, scale_cache=None):
        if kv_heads is not None and k.shape[1] != kv_heads:
            k, v = k[:, :kv_heads], v[:, :kv_heads]
        if self.dispatch_heads is not None:
            # Full heads advance the support rows. The query branch only reads the GQA prefix.
            return self.dispatch_heads(
                q, k, v, mask=mask, scale_cache=scale_cache, readout=self,
                calibration_rows=k.shape[-2] if kv_heads is None else 0,
            )
        record_attention_heads(self, q, k, backend="native", mask=mask)
        if kv_heads is not None:
            repeats = self.n_heads // kv_heads
            k = k.repeat_interleave(repeats, dim=1)
            v = v.repeat_interleave(repeats, dim=1)
        return sdpa(q, k, v, mask)

    def attend(self, x, k, v, mask=None, q_rope=None, kv_heads=None, scale_cache=None):
        """x: (B, Lq, dim) queries; k, v: (B, Hkv, Lk, D). kv_heads=h: all query heads use the
        first h key/value heads."""
        q = self.queries(x)
        if q_rope is not None:
            q = q_rope(q)
        if self.scaling is not None:
            q = self.scaling(q, k.shape[2])
        o = self.attend_projected(q, k, v, mask, kv_heads, scale_cache)
        B, H, L, D = o.shape
        return self.out(o.transpose(1, 2).reshape(B, L, H * D))


class Block(nn.Module):
    """Pre-norm residual block: attention of x on a key/value sequence, then an MLP."""

    def __init__(self, dim, n_heads, ff_factor=2, scaling=False, ff_hidden=None):
        super().__init__()
        self.norm_q = RMSNorm(dim)
        self.norm_kv = RMSNorm(dim)
        self.norm_ff = RMSNorm(dim)
        self.attn = Attention(dim, n_heads, scaling)
        self.mlp = MLP(dim, dim * ff_factor if ff_hidden is None else ff_hidden)

    def keys_values(self, kv_input):
        return self._keys_values(kv_input)

    def _keys_values(self, kv_input):
        return self.attn.keys_values(self.norm_kv(kv_input))

    def forward(self, x, k, v, mask=None, q_rope=None, kv_heads=None, scale_cache=None):
        update = self.attn.attend(self.norm_q(x), k, v, mask, q_rope, kv_heads, scale_cache)
        return self._finish(x, update)

    def _finish(self, x, update):
        x, normalized = add_rms_norm_layer(x, update, self.norm_ff, enabled=fuse_enabled("rms"))
        return x + self.mlp(normalized)

    def forward_split(self, x, split, k, v, kv_heads):
        """Inference: forward(x[:, :split], k, v) and forward(x[:, split:], k, v, kv_heads=kv_heads) in one
        call. Both parts share the norms, projections and MLP; only the two attention calls differ."""
        a = self.attn
        q = a.split(a.q(self.norm_q(x)))
        if hasattr(a, "q_norm"):
            q = a.q_norm(q)
        if a.scaling is not None:
            q = a.scaling(q, k.shape[2])
        scale = KVCacheEntry()
        o = torch.cat([
            a.attend_projected(q[:, :, :split], k, v, scale_cache=scale),
            a.attend_projected(q[:, :, split:], k, v, kv_heads=kv_heads, scale_cache=scale),
        ], 2)
        B, H, L, D = o.shape
        return self._finish(x, a.out(o.transpose(1, 2).reshape(B, L, H * D)))

"""Building blocks shared by the three stages of the model.

Tensors are (batch, sequence, dim) unless a name says otherwise. Attention runs through
F.scaled_dot_product_attention, so the same code uses flash kernels on GPU and fused CPU kernels.
"""


import torch
from torch import nn

from ....nn.attention import batched_sdpa as sdpa
from ....nn.kv_cache import KVCacheEntry
from ....nn.residual import add_rms_norm_layer
from ....nn.rmsnorm import RMSNorm
from ..._lightpfn_shared.layers import SoftmaxScaling, fuse_enabled
from ..._lightpfn_shared.mlp import MLP as MLP


class Attention(nn.Module):
    """Multi-head attention with separate query and key/value inputs.

    kv_heads_query < n_heads lets a set of queries use only the first key/value heads (multi-query
    attention for test rows, as in TabPFN-3.5): keys/values of the other heads never need to be
    cached for prediction."""

    def __init__(self, dim, n_heads, scaling=False, *, qk_norm=False):
        super().__init__()
        assert dim % n_heads == 0
        self.n_heads, self.head_dim = n_heads, dim // n_heads
        self.q = nn.Linear(dim, dim, bias=False)
        self.kv = nn.Linear(dim, 2 * dim, bias=False)
        self.out = nn.Linear(dim, dim, bias=False)
        nn.init.zeros_(self.out.weight)
        self.scaling = SoftmaxScaling(n_heads, self.head_dim) if scaling else None
        if qk_norm:
            self.q_norm = RMSNorm(self.head_dim, eps=1e-6, elementwise_affine=False)
            self.k_norm = RMSNorm(self.head_dim, eps=1e-6, elementwise_affine=False)

    def split(self, x):
        B, L, _ = x.shape
        return x.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)  # (B, H, L, D)

    def keys_values(self, x):
        k, v = self.kv(x).chunk(2, dim=-1)
        k = self.split(k)
        if hasattr(self, "k_norm"):
            k = self.k_norm(k)
        return k, self.split(v)

    # The ICL stage can override the kernel. Keep the feature stages and
    # task readout independent, including their native batch slicing.
    dispatch_heads = None

    def attend_projected(self, q, k, v, mask=None, kv_heads=None, scale_cache=None):
        if kv_heads is not None and k.shape[1] != kv_heads:
            k, v = k[:, :kv_heads], v[:, :kv_heads]
        if self.dispatch_heads is not None:
            # Full heads advance the support rows. The query branch only reads the GQA prefix.
            return self.dispatch_heads(
                q, k, v, mask=mask, scale_cache=scale_cache,
                calibration_rows=k.shape[-2] if kv_heads is None else 0,
            )
        if kv_heads is not None:
            repeats = self.n_heads // kv_heads
            k = k.repeat_interleave(repeats, dim=1)
            v = v.repeat_interleave(repeats, dim=1)
        return sdpa(q, k, v, mask)

    def attend(self, x, k, v, mask=None, q_rope=None, kv_heads=None, scale_cache=None):
        """x: (B, Lq, dim) queries; k, v: (B, Hkv, Lk, D). kv_heads=h: all query heads use the
        first h key/value heads."""
        q = self.split(self.q(x))
        if hasattr(self, "q_norm"):
            q = self.q_norm(q)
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

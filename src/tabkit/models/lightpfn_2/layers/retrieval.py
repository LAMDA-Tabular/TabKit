# Adapted from LightPFN 2.0.1 (Apache-2.0); see ../NOTICE.
"""Retrieval over support keys for classification and regression."""


import torch
import torch.nn.functional as F
from torch import nn

from ....modeling_outputs import record_attention_heads
from ..._lightpfn_shared.layers import (
    SoftmaxScaling,
    fuse_enabled,
)
from . import _triton_ops as _triton


class RetrievalDecoder(nn.Module):
    """p(class | test row) = attention-weighted average of the one-hot training labels, averaged
    over heads; logits are its log. Any number of classes up to the head dim."""

    # Training only, opt-in (train.py --bf16-moments): regression moments with a bf16 SDPA. The variance is
    # E[z^2] - E[z]^2 read from a bf16 output (8-bit mantissa), so the decoder sd has a rounding floor of about
    # 1e-2..1e-1 in z units where the local mean is far from 0 and the noise is low (runs/genopt_20261125/
    # RESULTS.md). The default keeps the fp32 moments of every released model.
    train_bf16_moments = False

    def __init__(self, cfg):
        super().__init__()
        D, H = cfg.icl_dim, cfg.decoder_heads
        self.n_heads, self.head_dim = H, D // H
        assert cfg.label_slots <= self.head_dim
        self.q = nn.Linear(D, D, bias=False)
        self.k = nn.Linear(D, D, bias=False)
        self.scaling = SoftmaxScaling(H, self.head_dim)

    def keys(self, h_train, keep_fp32=False):
        if not self.training and h_train.device.type == "cuda" and torch.is_autocast_enabled("cuda"):
            with torch.autocast("cuda", enabled=False):
                k = self.keys(h_train.float())
            if not keep_fp32 and fuse_enabled("halfdec"):
                k = k.to(torch.get_autocast_dtype("cuda"))
            return k
        B, N, _ = h_train.shape
        return self.k(h_train).view(B, N, self.n_heads, self.head_dim).transpose(1, 2)

    def _one_hot(self, y, dtype):
        """F.one_hot(y, head_dim).to(dtype) without its int64 intermediate (8 bytes per entry)."""
        return torch.zeros(*y.shape, self.head_dim, dtype=dtype, device=y.device).scatter_(-1, y[..., None], 1.0)

    def forward(self, k, y, h_test, n_classes, key_mask=None, n_keys=None):
        # Inference AMP keeps projections, scaling, mean and log in fp32; classification SDPA uses
        # fp16 tensor cores when halfdec is enabled (10x+ faster at 100k context, with fp32 fallback).
        attn_mask = None if key_mask is None else key_mask[:, None, None, :]
        nk = k.shape[2] if n_keys is None else n_keys
        if not self.training and h_test.device.type == "cuda" and torch.is_autocast_enabled("cuda"):
            use_half = fuse_enabled("halfdec")
            with torch.autocast("cuda", enabled=False):
                B, M, _ = h_test.shape
                q = self.q(h_test.float()).view(B, M, self.n_heads, self.head_dim).transpose(1, 2)
                q = self.scaling(q, nk)
                dtype = torch.get_autocast_dtype("cuda") if use_half else torch.float32
                q, k = q.to(dtype), k.to(dtype)
                record_attention_heads(self, q, k, backend="sdpa", mask=attn_mask)
                v = self._one_hot(y, dtype)[:, None].expand(-1, self.n_heads, -1, -1)
                p = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask).float().mean(1)[..., :n_classes]
                return torch.log(p.clamp(min=1e-5) + 3e-5)
        B, M, _ = h_test.shape
        q = self.q(h_test).view(B, M, self.n_heads, self.head_dim).transpose(1, 2)
        q = self.scaling(q, nk)
        record_attention_heads(self, q, k, backend="sdpa", mask=attn_mask)
        # one-hot values padded to the head dim so fused attention kernels apply
        v = F.one_hot(y, self.head_dim).to(q.dtype)[:, None].expand(-1, self.n_heads, -1, -1)
        p = F.scaled_dot_product_attention(q, k.to(q.dtype), v, attn_mask=attn_mask).float().mean(1)[..., :n_classes]
        return torch.log(p.clamp(min=1e-5) + 3e-5)

    def moments(self, k, z, h_test):
        """Attention-weighted mean and standard deviation of the context targets z (B, N), averaged over
        heads: (B, M, 1) each. One SDPA call with values [z, z^2] (as the one-hot labels of forward).
        Under CUDA inference autocast, keeps projections, scaling and SDPA in fp32 up to 4096 context rows
        (negligible cost, exact on small low-noise tables), and for N > 4096 with halfdec enabled packs
        shifted basis channels [(z - c_j), (z - c_j)^2] into the unused head_dim padding of v so a single
        fp16 FlashAttention call achieves near-fp32 variance accuracy without m2 - mean^2 cancellation."""
        if not self.training and h_test.device.type == "cuda" and torch.is_autocast_enabled("cuda"):
            kc = min(30, (self.head_dim - 2) // 2)
            use_half = fuse_enabled("halfdec") and k.shape[2] > 4096 and kc >= 16
            with torch.autocast("cuda", enabled=False):
                B, M, _ = h_test.shape
                q = self.q(h_test.float()).view(B, M, self.n_heads, self.head_dim).transpose(1, 2)
                q = self.scaling(q, k.shape[2])
                zf = z.float()
                if use_half:
                    dt = torch.get_autocast_dtype("cuda")
                    zmin = zf.amin(-1, keepdim=True)
                    zmax = zf.amax(-1, keepdim=True)
                    lo = zmin.amin().clamp(-4.0, 4.0)
                    hi = zmax.amax().clamp(-4.0, 4.0)
                    c = lo + (hi - lo) * torch.linspace(0.0, 1.0, kc, device=z.device, dtype=torch.float32)
                    zabs = torch.maximum(zmin.abs(), zmax.abs())
                    s1 = (zabs / 16384.0).clamp_min(1.0)
                    s2 = (zabs.square() / 16384.0).clamp_min(1.0)
                    dmax = torch.maximum((zmax - c[None, :]).abs(), (zmin - c[None, :]).abs())
                    sc = (dmax / 16384.0).clamp_min(1.0)[:, None, :]
                    sc2 = (dmax.square() / 16384.0).clamp_min(1.0)[:, None, :]
                    if _triton.triton_enabled("triton_dec") and self.head_dim in (64, 128):
                        v = _triton.pack_reg_moments_v(zf, c, s1, s2, sc, sc2, self.head_dim, dt)
                        v = v[:, None].expand(-1, self.n_heads, -1, -1)
                    else:
                        z2 = zf * zf
                        dz = zf[..., None] - c
                        dz2 = dz * dz
                        v = torch.cat([zf[..., None] / s1[..., None], z2[..., None] / s2[..., None],
                                       dz / sc, dz2 / sc2], -1)
                        if v.shape[-1] < self.head_dim:
                            v = F.pad(v, (0, self.head_dim - v.shape[-1]))
                        v = v[:, None].expand(-1, self.n_heads, -1, -1).to(dt)
                    out = F.scaled_dot_product_attention(q.to(dt), k.to(dt), v).float().mean(1)
                    mu0 = out[..., :1] * s1[:, None]
                    m20 = out[..., 1:2] * s2[:, None]
                    idx = (mu0 - c).abs().argmin(-1, keepdim=True)
                    d1 = torch.gather(out[..., 2 : 2 + kc] * sc, -1, idx)
                    d2 = torch.gather(out[..., 2 + kc : 2 + 2 * kc] * sc2, -1, idx)
                    in_range = (mu0 >= lo - 0.25) & (mu0 <= hi + 0.25)
                    mean = torch.where(in_range, c[idx] + d1, mu0)
                    var = torch.where(in_range, d2 - d1.square(), m20 - mu0.square())
                    return mean, var.clamp_min(1e-6).sqrt()
                z2 = zf * zf
                v = torch.stack([zf, z2], -1)
                v = F.pad(v, (0, self.head_dim - 2))[:, None].expand(-1, self.n_heads, -1, -1)
                out = F.scaled_dot_product_attention(q, k.float(), v).mean(1)
                mean, m2 = out[..., :1], out[..., 1:2]
                return mean, (m2 - mean.square()).clamp_min(1e-6).sqrt()
        if (self.train_bf16_moments and self.training and h_test.device.type == "cuda"
                and torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == torch.bfloat16):
            # bf16 has the fp32 range: no value scaling is needed (unlike the fp16 inference path above).
            B, M, _ = h_test.shape
            q = self.q(h_test).view(B, M, self.n_heads, self.head_dim).transpose(1, 2)
            q = self.scaling(q, k.shape[2])
            zf = z.float()
            v = torch.stack([zf, zf * zf], -1).to(q.dtype)
            v = F.pad(v, (0, self.head_dim - 2))[:, None].expand(-1, self.n_heads, -1, -1)
            out = F.scaled_dot_product_attention(q, k.to(q.dtype), v).float().mean(1)
            mean, m2 = out[..., :1], out[..., 1:2]
            return mean, (m2 - mean.square()).clamp_min(1e-6).sqrt()
        B, M, _ = h_test.shape
        q = self.q(h_test).view(B, M, self.n_heads, self.head_dim).transpose(1, 2)
        q = self.scaling(q, k.shape[2])
        z = z.float()
        v = torch.stack([z, z * z], -1)
        v = F.pad(v, (0, self.head_dim - 2))[:, None].expand(-1, self.n_heads, -1, -1)
        with torch.autocast(h_test.device.type, enabled=False):
            out = F.scaled_dot_product_attention(q.float(), k.float(), v).mean(1)
        mean = out[..., :1]
        return mean, (out[..., 1:2] - mean.square()).clamp_min(1e-6).sqrt()

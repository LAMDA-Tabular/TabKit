# Adapted from LightPFN (Apache-2.0). See ../lightpfn/NOTICE and ../lightpfn_v2/NOTICE.
"""LightPFN attention scaling, rotary tables, normalization and label initialization."""

import math
import os
from collections import OrderedDict
from functools import lru_cache

import torch
from torch import nn
from torch.nn import functional as F

from ...kernels.triton import can_fuse
from ...nn.rmsnorm import rms_norm
from ...nn.rotary import apply_rotary

N_COUNT = 3  # log1p(rows the statistics use), log1p(other rows of the category), their fraction of the rows


def category_keys(x):
    """Category keys: the values, with missing values as one key that sorts last."""
    x = x.float()
    return torch.where(torch.isnan(x), torch.full_like(x, math.inf), x)


def category_features(counts, n_used, n_freq, prior, n, smooth):
    """counts (..., C) class counts of the rows used, n_used/n_freq (...) row counts, prior (B, C)
    broadcastable to counts; returns (..., C + N_COUNT)."""
    delta = (counts - n_used[..., None] * prior) / (n_used[..., None] + smooth)
    cnt = torch.stack([torch.log1p(n_used) / 4, torch.log1p(n_freq) / 4, n_freq / n], -1)
    return torch.cat([delta, cnt], -1)


def normalize_cells(x, st):
    """Return clipped z-scores, support mid-ranks and missing flags per cell."""
    x = x.float()
    nan = torch.isnan(x)
    # Mask before tanh so missing values cannot produce NaNs in its backward.
    safe = x.masked_fill(nan, 0.0)
    z = (safe - st["mean"][:, None]) / (st["std"][:, None] + 1e-6)
    z = torch.where(nan | (st["std"][:, None] == 0), 0.0, 5.0 * torch.tanh(z / 5.0))
    q = safe.transpose(1, 2).contiguous()  # (B, m, n)
    srt = st["sorted"]
    q_s = q.to(srt.device) if srt.device != q.device else q
    if srt.shape[0] == 1 and q_s.shape[0] > 1:
        B, m, nq = q_s.shape
        q_flat = q_s.transpose(0, 1).contiguous().view(1, m, B * nq)
        lo = torch.searchsorted(srt, q_flat, right=False).view(m, B, nq).transpose(0, 1)
        hi = torch.searchsorted(srt, q_flat, right=True).view(m, B, nq).transpose(0, 1)
    else:
        lo = torch.searchsorted(srt, q_s, right=False)
        hi = torch.searchsorted(srt, q_s, right=True)
    if lo.device != q.device:
        lo, hi = lo.to(q.device), hi.to(q.device)
    cnt = st["cnt"][..., None]
    r = ((lo + hi).float() / 2 / cnt.clamp(min=1)).clamp(0, 1)
    r = torch.where(cnt > 0, r, 0.5).transpose(1, 2)
    r = torch.where(nan, 0.5, r)
    return z, r, nan.float()


@lru_cache(maxsize=1)
def _disabled_fusions(value):
    return frozenset(value.split(","))


def fuse_enabled(name):
    return name not in _disabled_fusions(os.environ.get("LIGHTPFN_FUSE_DISABLE", ""))


def _stream_key(device):
    # Tables created on one stream must not be read before completion on another.
    return (
        torch.cuda.current_stream(device).cuda_stream if device.type == "cuda" else None
    )


@lru_cache(maxsize=32)
def _rope_tables(length, d, base, dtype, device, interleaved, stream):
    # Do not retain graphs or inference tensors: an inference call must not poison autograd.
    with torch.inference_mode(False), torch.no_grad():
        pos = torch.arange(length, device=device)
        return _make_rope_tables(pos, d, base, dtype, device, interleaved)


def _make_rope_tables(pos, d, base, dtype, device, interleaved):
    inv_freq = base ** (-torch.arange(0, d, 2, device=device, dtype=torch.float32) / d)
    ang = pos.to(torch.float32)[:, None] * inv_freq[None]
    if interleaved and dtype in (torch.float32, torch.float64):
        return torch.complex(ang.cos(), ang.sin()).to(
            torch.complex64 if dtype == torch.float32 else torch.complex128
        )
    return ang.cos().to(dtype), ang.sin().to(dtype)


def rope_tables(length, d, base, dtype, device, interleaved=False):
    """Precompute RoPE tables for positions 0..length-1 (detached constants, reusable across blocks)."""
    if not torch.is_grad_enabled() and fuse_enabled("rope"):
        return _rope_tables(
            length, d, base, dtype, device, interleaved, _stream_key(device)
        )
    with torch.no_grad():
        return _make_rope_tables(
            torch.arange(length, device=device), d, base, dtype, device, interleaved
        )


def apply_rope_tables(x, tables, interleaved=False, skip=0, *, backend="torch"):
    """Apply precomputed RoPE tables to x: (..., L, D), optionally leaving the first `skip` tokens unrotated."""
    if skip:
        return torch.cat(
            [
                x[..., :skip, :],
                apply_rope_tables(x[..., skip:, :], tables, interleaved, backend=backend),
            ],
            dim=-2,
        )
    d = x.shape[-1]
    if (
        interleaved
        and x.dtype in (torch.float32, torch.float64)
        and not isinstance(tables, tuple)
    ):
        return torch.view_as_real(
            torch.view_as_complex(x.unflatten(-1, (d // 2, 2))) * tables
        ).flatten(-2)
    cos, sin = tables
    if cos.dtype != x.dtype:
        cos, sin = cos.to(x.dtype), sin.to(x.dtype)
    return apply_rotary(x, (cos, sin), interleaved=interleaved, sequence_dim=-2, backend=backend)


def rope(x, pos=None, base=10000.0, interleaved=False, *, backend="torch"):
    """Rotary position embedding (rotate-half form) on the last dim of x: (..., L, D) with
    positions pos: (L,). interleaved=True rotates the pairs (2i, 2i + 1) instead of (i, i + D/2),
    with one complex multiply: the same function for weights passed through interleave_rotary().
    pos=None explicitly means arange(L), the only cached case. Arbitrary positions and autograd
    keep the original calculation, including gradients through caller-supplied positions."""
    # Interleaved FP32 uses a complex multiply on the release path. The
    # shared CUDA operator consumes real cos/sin tables, even for adjacent pairs.
    real_tables = backend == "triton" or (backend == "auto" and can_fuse(x))
    complex_pairs = interleaved and not real_tables
    d = x.shape[-1]
    if pos is None and not torch.is_grad_enabled() and fuse_enabled("rope"):
        tables = _rope_tables(
            x.shape[-2], d, base, x.dtype, x.device, complex_pairs, _stream_key(x.device)
        )
    else:
        if pos is None:
            pos = torch.arange(x.shape[-2], device=x.device)
        tables = _make_rope_tables(pos, d, base, x.dtype, x.device, complex_pairs)
    return apply_rope_tables(x, tables, interleaved, backend=backend)


class SoftmaxScaling(nn.Module):
    """Scales attention queries as a function of the number of keys n (TabPFN-3 SoftmaxScalingMLP):
    q * base(log n) * (1 + tanh(mod(q))). Keeps attention sharp when the context grows far beyond
    the lengths seen in training. base starts at 1 so the layer starts as a no-op."""

    def __init__(self, n_heads, head_dim, hidden=64, base_cap=0.0, base_mode="legacy"):
        super().__init__()
        if not math.isfinite(base_cap) or base_cap < 0:
            raise ValueError("base_cap must be finite and nonnegative")
        self.base_cap = base_cap
        if base_mode not in ("legacy", "atan") or (base_mode != "legacy" and base_cap):
            raise ValueError("base_mode must be legacy or atan; smooth mode excludes a hard cap")
        self.base_mode = base_mode
        self.n_heads, self.head_dim = n_heads, head_dim
        self.base = nn.Sequential(nn.Linear(1, hidden), nn.GELU(), nn.Linear(hidden, n_heads * head_dim))
        self.mod = nn.Sequential(nn.Linear(head_dim, hidden), nn.GELU(), nn.Linear(hidden, head_dim))
        nn.init.zeros_(self.base[2].weight)
        nn.init.ones_(self.base[2].bias)
        nn.init.zeros_(self.mod[2].weight)
        nn.init.zeros_(self.mod[2].bias)

    def effective_base(self, raw):
        """atan: (-4, 4), f(1)=f'(1)=1, no trainable/buffer state.

        With b=tan(pi/8), a=(pi/8)*(1+b*b), f(x)=8/pi*atan(a*(x-1)+b).
        f'(x)=8*a/pi/(1+(a*(x-1)+b)**2)>0 for every finite real x.
        Evaluate reduced-precision inputs in fp32; finite arithmetic still rounds
        extreme outputs to the endpoints and can underflow extreme gradients.
        """
        if self.base_mode == "atan":
            x = raw.float() if raw.dtype in (torch.bfloat16, torch.float16) else raw
            b = math.tan(math.pi / 8)
            a = math.pi / 8 * (1 + b * b)
            return ((8 / math.pi) * torch.atan(a * (x - 1) + b)).to(raw.dtype)
        return raw.clamp(-self.base_cap, self.base_cap) if self.base_cap else raw

    def _clear_base_cache(self):
        self.__dict__.pop("_base_cache", None)

    def _apply(self, fn, recurse=True):
        self._clear_base_cache()
        return super()._apply(fn, recurse)

    def train(self, mode=True):
        self._clear_base_cache()
        return super().train(mode)

    def _load_from_state_dict(self, *args, **kwargs):
        self._clear_base_cache()
        return super()._load_from_state_dict(*args, **kwargs)

    def __getstate__(self):
        state = super().__getstate__().copy()
        state.pop("_base_cache", None)
        return state

    def cached_base(self, n, dtype, device):
        """Return (1, H, 1, D) effective base tensor for context length n, cached at inference."""
        ac = torch.get_autocast_dtype(device.type) if torch.is_autocast_enabled(device.type) else None
        key = (max(n, 2), dtype, device, ac, self.base_mode, self.base_cap, _stream_key(device))
        cache = self.__dict__.setdefault("_base_cache", OrderedDict())
        base = cache.get(key)
        if base is not None:
            cache.move_to_end(key)
            return base
        in_dt = dtype if ac is not None else self.base[0].weight.dtype
        logn = torch.full((1, 1), math.log(max(n, 2)), device=device, dtype=in_dt)
        base = self.effective_base(self.base(logn).view(1, self.n_heads, 1, self.head_dim)).detach()
        cache[key] = base
        if len(cache) > 32:
            cache.popitem(last=False)
        return base

    def forward(self, q, n):
        """q: (B, H, L, D) queries, n: number of keys (int or (B,) tensor of per-task counts)."""
        if isinstance(n, torch.Tensor):
            logn = n.to(device=q.device, dtype=torch.float32).clamp_min(2).log().to(q.dtype)[:, None]
            base = self.effective_base(self.base(logn).view(q.shape[0], self.n_heads, 1, self.head_dim))
        else:
            cached = not self.training and not torch.is_grad_enabled() and fuse_enabled("scale")
            base = None
            if cached:
                base = self.cached_base(n, q.dtype, q.device)
            elif torch.compiler.is_compiling():
                # Under torch.compile (training, --compile all/block) math.log on the symbolic n would specialize the
                # graph on every context length (a recompile per n, then eager after the cache limit). Tensor log in
                # fp32 instead; eager and inference keep the exact legacy value below.
                logn = (torch.ones((1, 1), device=q.device, dtype=torch.float32) * n).clamp_min(2).log().to(q.dtype)
                base = self.effective_base(self.base(logn).view(1, self.n_heads, 1, self.head_dim))
            if base is None:
                logn = torch.full((1, 1), math.log(max(n, 2)), device=q.device, dtype=q.dtype)
                base = self.effective_base(self.base(logn).view(1, self.n_heads, 1, self.head_dim))
        if (not self.training and not torch.is_grad_enabled() and q.device.type == "cuda"
                and q.dtype in (torch.float16, torch.bfloat16)):
            # Attention splits a contiguous (B, L, H*D) projection into (B, H, L, D).
            # Restore its physical row order for two ordinary 2D GEMMs. This avoids
            # the fp16 strided-batched cuBLAS path that failed on torch 2.15/cu132,
            # without copying the usual interleaved-head input or changing weights.
            b, h, length, d = q.shape
            modulation = self.mod(q.transpose(1, 2).reshape(-1, d)).view(b, length, h, d).transpose(1, 2)
        else:
            modulation = self.mod(q)
        return q * base * (1 + torch.tanh(modulation))


class AttentionProjections(nn.Module):
    """Multi-head attention with separate query and key/value inputs.

    kv_heads_query < n_heads lets a set of queries use only the first key/value heads (multi-query
    attention for test rows, as in TabPFN-3.5): keys/values of the other heads never need to be
    cached for prediction."""

    norm_class = nn.RMSNorm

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
            self.q_norm = self.norm_class(self.head_dim, eps=1e-6, elementwise_affine=False)
            self.k_norm = self.norm_class(self.head_dim, eps=1e-6, elementwise_affine=False)

    def split(self, x):
        B, L, _ = x.shape
        return x.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)  # (B, H, L, D)

    def queries(self, x):
        q = self.split(self.q(x))
        return self.q_norm(q) if hasattr(self, "q_norm") else q

    def keys_values(self, x):
        k, v = self.kv(x).chunk(2, dim=-1)
        k = self.split(k)
        if hasattr(self, "k_norm"):
            k = self.k_norm(k)
        return k, self.split(v)


class FoldedRMSNorm(nn.RMSNorm):
    """Inference RMSNorm with scale already folded into all consuming projections."""

    rmsnorm_backend = "torch"

    def __init__(self, dim, eps, max_cuda_elements):
        super().__init__(dim, eps=eps, elementwise_affine=False)
        self.max_cuda_elements = max_cuda_elements

    def forward(self, x):
        acc = torch.promote_types(x.dtype, torch.float32)
        eps = torch.finfo(acc).eps if self.eps is None else self.eps
        # Folding removes the learned gain, not the operator choice. Match
        # the activation dtype even under AMP as the next projection expects it.
        backend = self.rmsnorm_backend
        if backend == "auto" and (not can_fuse(x) or not fuse_enabled("rms")):
            backend = "torch"
        if backend != "torch":
            return rms_norm(x, eps=eps, output_dtype=x.dtype, backend=backend)
        limit = 1_000_000 if torch.version.hip else self.max_cuda_elements
        if (
            x.is_cuda
            and not torch.is_grad_enabled()
            and torch.is_autocast_enabled("cuda")
            and x.numel() <= limit
            and fuse_enabled("rms")
        ):
            # Native RMSNorm already accumulates in FP32. Keep its output dtype.
            with torch.autocast("cuda", enabled=False):
                return F.rms_norm(x, self.normalized_shape, None, eps)
        ms = (
            torch.linalg.vector_norm(x, dim=-1, keepdim=True, dtype=acc)
            .square()
            .div_(self.normalized_shape[0])
        )
        return x * ms.add_(eps).rsqrt_().to(x.dtype)


@torch.no_grad()
def fold_norm(norm, *linears, max_cuda_elements):
    """Fold a learned scale into the input columns of each following linear layer."""
    for linear in linears:
        linear.weight.mul_(norm.weight)
    folded = FoldedRMSNorm(norm.weight.numel(), norm.eps, max_cuda_elements)
    folded.rmsnorm_backend = getattr(norm, "rmsnorm_backend", "torch")
    return folded


@torch.no_grad()
def interleave_rotary(block):
    """Reorders the query and key dims of each head of a block from (i, i + D/2) pairs to adjacent
    (2i, 2i + 1) pairs: q.k is unchanged (same permutation on both), and rope(..., interleaved=True)
    rotates the same pairs."""
    a = block.attn
    H, D = a.n_heads, a.head_dim
    pairs = torch.stack(
        [torch.arange(D // 2), torch.arange(D // 2) + D // 2], -1
    ).flatten()
    rows = (torch.arange(H)[:, None] * D + pairs).flatten().to(a.q.weight.device)
    a.q.weight.copy_(a.q.weight[rows])
    a.kv.weight[: H * D].copy_(a.kv.weight[rows])


class OrthogonalEmbedding(nn.Embedding):
    """Label embedding with orthonormal initial rows (TabPFN-3 TrainableOrthogonalEmbedding)."""

    def __init__(self, n, dim):
        super().__init__(n, dim)
        with torch.no_grad():
            q, _ = torch.linalg.qr(torch.randn(dim, min(n, dim)))
            self.weight[: q.shape[1]] = q.T

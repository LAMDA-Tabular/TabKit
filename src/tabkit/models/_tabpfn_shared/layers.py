# Adapted from Prior Labs TabPFN e1a3550 for TabKit. See LICENSE and NOTICE.
# Copyright (c) Prior Labs GmbH 2026.
"""RoPE, embeddings, MLPs and scaled attention used by both generations."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.attention import SDPBackend
from typing_extensions import override

from ..._projection import project_once
from ...nn.attention import calibrated_queries, configured_group_backend
from ...nn.kv_cache import prepare_context_kv
from ...nn.rotary import apply_rotary, rotary_tables
from .attention import scaled_dot_product_attention
from .cache import KVCacheEntry, LayerRepr, QuantizedKVCacheEntry
from .runtime import chunked_evaluate_maybe_inplace


def apply_rope(
    t: torch.Tensor,
    inv_freq: torch.Tensor,
    *,
    interleaved: bool = False,
    backend: str = "torch",
) -> torch.Tensor:
    """Apply rotary positional embeddings to `t` along seq_dim=-2.

    All intermediate math is done in `inv_freq.dtype` (fp32 by
    construction) and the result is cast back to `t.dtype`.

    Args:
        t: Tensor of shape `(..., S, D)` where the head dim `D` is
            even. The sequence dim is the second-to-last axis.
        inv_freq: `(D // 2,)` inverse frequencies (typically
            `1 / theta ** (2i / D)`).
        interleaved: When `True`, rotates dimension pairs
            `(0, 1), (2, 3), …` (LLaMA/HF interleaved layout). When
            `False` (default), splits the last dim into two contiguous
            halves and rotates them against each other.
    """
    tables = rotary_tables(
        t, inv_freq, sequence_dim=-2, position_dtype=inv_freq.dtype, table_dtype=inv_freq.dtype
    )
    return apply_rotary(t, tables, interleaved=interleaved, sequence_dim=-2, backend=backend)


class RotaryEmbedding(nn.Module):
    """Compile-friendly rotary positional embedding.

    Args:
        dim: Per-head rotation dimension. Must be even.
        theta: Base for the rotary frequencies (10_000 in the original
            paper, 100_000 in our configs).
        interleaved: See `apply_rope`.
    """

    def __init__(
        self,
        dim: int,
        *,
        theta: float = 10_000.0,
        interleaved: bool = False,
    ) -> None:
        super().__init__()
        assert dim % 2 == 0, f"RoPE head dim must be even, got {dim}"
        inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        # Store as a non-learnable nn.Parameter (not a buffer) to match the
        # upstream RotaryEmbedding which has `self.freqs = nn.Parameter(...,
        # requires_grad=False)`. This preserves the parameter count seen by
        # the optimizer, avoiding subtle numerical drift in training due to
        # Adam state ordering changes.
        self.freqs = nn.Parameter(inv_freq, requires_grad=False)
        self.interleaved = interleaved
        self.rotary_backend = "torch"

    def rotate_queries_or_keys(self, t_BHSD: torch.Tensor) -> torch.Tensor:
        """Apply RoPE to t_BSHD."""
        return apply_rope(t_BHSD, self.freqs, interleaved=self.interleaved, backend=self.rotary_backend)


class TrainableOrthogonalEmbedding(nn.Module):
    """Trainable class embeddings initialized with orthogonal initialization."""

    def __init__(self, num_classes: int, embed_dim: int) -> None:
        super().__init__()
        self.embedding = nn.Embedding(num_classes, embed_dim)
        self._init()

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map integer labels (B, T) -> embeddings (B, T, embed_dim)."""
        return self.embedding(x.long())

    def _init(self) -> None:
        """Initialize embedding weight rows orthogonally in-place.

        The first `min(num_classes, embed_dim)` rows are set to orthonormal
        vectors via QR decomposition; remaining rows (when `num_classes >
        embed_dim`) are unit-normalized random vectors.
        """
        weight = self.embedding.weight
        num_classes, embed_dim = weight.shape
        k = min(num_classes, embed_dim)
        q, _ = torch.linalg.qr(torch.randn(embed_dim, k))
        ortho_rows = q.T  # (k, embed_dim)
        with torch.no_grad():
            weight[:k].copy_(ortho_rows)
            if num_classes > embed_dim:
                extra = torch.randn(num_classes - k, embed_dim)
                extra = extra / extra.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                weight[k:].copy_(extra)


class MLP(nn.Sequential):
    """Two-layer GELU feed-forward network with zero-initialized output."""

    def __init__(
        self,
        emsize: int,
        dim_feedforward: int,
        device: torch.device | str | None = None,
        dtype: torch.dtype | str | None = None,
    ) -> None:
        kw = {"device": device, "dtype": dtype}
        linear2 = nn.Linear(dim_feedforward, emsize, bias=False, **kw)
        nn.init.zeros_(linear2.weight)
        super().__init__(
            nn.Linear(emsize, dim_feedforward, bias=False, **kw),
            nn.GELU(),
            linear2,
        )


class SoftmaxScalingMLP(nn.Module):
    """Query-aware attention scaling using MLPs to compute scaling factors.

    Applies scaling to queries:

    q_scaled = q * base_mlp(logn) * (1 + tanh(query_mlp(q))),

    where the base MLP learns length-dependent scaling and the query MLP
    learns query-dependent modulation.
    """

    def __init__(
        self,
        num_heads: int,
        head_dim: int,
        n_hidden: int = 64,
    ):
        """Initializes the SoftmaxScalingMLP module.

        Args:
            num_heads: Number of attention heads.
            head_dim: Dimension of each attention head.
            n_hidden: Number of hidden units in the MLPs.
        """
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim

        base_out_dim = num_heads * head_dim
        query_out_dim = head_dim

        self.base_mlp = nn.Sequential(
            nn.Linear(1, n_hidden), nn.GELU(), nn.Linear(n_hidden, base_out_dim)
        )
        self.query_mlp = nn.Sequential(
            nn.Linear(head_dim, n_hidden), nn.GELU(), nn.Linear(n_hidden, query_out_dim)
        )
        # ensures initial modulation is zero
        nn.init.zeros_(self.query_mlp[-1].weight)  # type: ignore
        nn.init.zeros_(self.query_mlp[-1].bias)  # type: ignore

    @override
    def forward(self, q_BSHD: torch.Tensor, n: int) -> torch.Tensor:
        """Applies scalable attention scaling to queries.

        Args:
            q_BSHD: Query tensor after projection, shape `[B, S, H, D]`.
                B: Batch size.
                S: Sequence length.
                H: Number of heads.
                D: Head dimension.
            n: Number of elements for log-n scaling.

        Returns:
            Scaled query tensor, same shape as `q_BSHD`.
        """
        logn_11 = _safe_log_seqlen(n, q_BSHD.device, q_BSHD.dtype).reshape(1, 1)
        base_scales = self.base_mlp(logn_11).view(1, 1, self.num_heads, self.head_dim)
        modulation = 1 + torch.tanh(self.query_mlp(q_BSHD))
        scales = base_scales * modulation
        return q_BSHD * scales


def _safe_log_seqlen(
    n: int | torch.Tensor, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    """Compute log(n) safely, avoiding fp16 overflow for large `n`."""
    if isinstance(n, torch.Tensor):
        return n.to(torch.float32).clamp(min=1).log().to(dtype)
    # Materialise `n` via arithmetic on a 0-d tensor rather than
    # `torch.as_tensor(n, ...)`. The latter bakes `n` into the graph as a constant and
    # emits a `n == <value>` guard, triggering a recompile on every new value
    # `one * n` keeps the value symbolic when `n` is a SymInt.
    one = torch.ones((), dtype=torch.float32, device=device)
    return (one * n).clamp(min=1).log().to(dtype)


class ICLAttentionBase(nn.Module):
    """Only train-row attention is replaceable; encoders keep their native kernels."""

    dispatch = None

    def __init__(
        self,
        embedding_size: int,
        num_heads: int,
        head_dim: int,
        softmax_scaling_layer: nn.Module | None = None,
        num_kv_heads: int | None = None,
        num_kv_heads_test: int | None = None,
        device: torch.device | str | None = None,
        dtype: torch.dtype | str | None = None,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.softmax_scaling_layer = softmax_scaling_layer
        self.num_kv_heads = num_kv_heads if num_kv_heads is not None else num_heads
        self.num_kv_heads_test = num_kv_heads_test
        kw = {"device": device, "dtype": dtype, "bias": False}

        self.q_projection = nn.Linear(embedding_size, head_dim * num_heads, **kw)
        self.out_projection = nn.Linear(head_dim * num_heads, embedding_size, **kw)

        torch.nn.init.xavier_uniform_(self.q_projection.weight)
        torch.nn.init.zeros_(self.out_projection.weight)

        kv_dim = self.num_kv_heads * head_dim
        self.k_projection = nn.Linear(embedding_size, kv_dim, **kw)
        self.v_projection = nn.Linear(embedding_size, kv_dim, **kw)
        nn.init.xavier_uniform_(self.k_projection.weight)
        nn.init.xavier_uniform_(self.v_projection.weight)

    def _project_query(self, x):
        return self.q_projection(x).unflatten(-1, (self.num_heads, self.head_dim))

    def _project_context(self, x):
        shape = (self.num_kv_heads, self.head_dim)
        k = self.k_projection(x).unflatten(-1, shape)
        v = self.v_projection(x).unflatten(-1, shape)
        return k, v

    def _calibrated_queries(self, q, support_rows, cached_kv):
        if self.dispatch is None:
            return q, None
        projected, scale = calibrated_queries(
            self.dispatch[0],
            q,
            support_rows,
            self.fp8_min_context,
            site=self.dispatch[1],
            row_dim=1,
            project=(lambda: self.softmax_scaling_layer(q, support_rows))
            if self.softmax_scaling_layer is not None
            else None,
            calibration_rows=support_rows if cached_kv is None else 0,
            cached_scale=cached_kv.query_scale if cached_kv is not None else None,
        )
        return q if projected is None else projected, scale

    def _attend_entry(self, q, entry, scale):
        if isinstance(entry, QuantizedKVCacheEntry):
            return self.attend(q, None, None, quantized_kv=entry, query_scale=scale)
        k, v = entry.key, entry.value
        if scale is None and k.dtype != q.dtype:
            k, v = k.to(q.dtype), v.to(q.dtype)
        return self.attend(q, k, v, query_scale=scale)

    def _build_quantized_context(self, q, k, v, n, fmt, scale):
        support, retained = prepare_context_kv(
            (k.detach().to(v.dtype), v.detach()),
            fmt,
            query_heads=self.num_kv_heads_test,
            site=self.cache_site,
        )
        full = QuantizedKVCacheEntry.from_projections(support, scale, v.dtype)
        if self.num_kv_heads_test is None or self.num_kv_heads_test == self.num_kv_heads:
            return self._attend_entry(q, full, scale), full
        entry = QuantizedKVCacheEntry.from_projections(retained, scale, v.dtype)
        out = self._attend_entry(q[:, :n], full, scale)
        if n < q.size(1):
            out = torch.cat((out, self._attend_entry(q[:, n:], entry, scale)), dim=1)
        return out, entry

    def forward(
        self,
        x_BRE,
        single_eval_pos,
        *,
        cached_kv=None,
        return_kv=False,
        kv_cache_format=None,
        fp8_per_head=False,
        store_repr=False,
    ):
        """Attend only to support rows. A fitted cache holds just the test KV heads."""
        q = self._project_query(x_BRE)
        entry = None
        if isinstance(cached_kv, LayerRepr):
            k, v = project_once(self, cached_kv.rows, self._project_context)
            heads = self.num_kv_heads_test or self.num_kv_heads
            cached_kv = KVCacheEntry(k[:, :, :heads].to(v.dtype), v[:, :, :heads],
                                     query_scale=cached_kv.query_scale)
        if cached_kv is not None:
            q, scale = self._calibrated_queries(q, cached_kv.key.size(1), cached_kv)
            if self.num_kv_heads_test is not None:
                assert (
                    cached_kv.key.size(2)
                    == cached_kv.value.size(2)
                    == self.num_kv_heads_test
                )
            out = self._attend_entry(q, cached_kv, scale)
            entry = cached_kv if return_kv else None
        else:
            n = x_BRE.size(1) if single_eval_pos is None else single_eval_pos
            q, scale = self._calibrated_queries(q, n, None)
            k, v = self._project_context(x_BRE[:, :n])
            fmt = "fp8_per_head" if fp8_per_head else kv_cache_format
            if return_kv and fmt not in (None, "native"):
                out, entry = self._build_quantized_context(q, k, v, n, fmt, scale)
            else:
                # FP8 compute packs at projection precision even with native KV storage.
                if scale is not None:
                    k = k.to(v.dtype)
                heads = self.num_kv_heads_test
                if heads is not None and n < q.size(1):
                    train = self.attend(q[:, :n], k, v, query_scale=scale)
                    test = self.attend(
                        q[:, n:], k[:, :, :heads], v[:, :, :heads], query_scale=scale
                    )
                    out = torch.cat((train, test), dim=1)
                else:
                    out = self.attend(q, k, v, query_scale=scale)
                if return_kv and store_repr:
                    entry = LayerRepr(x_BRE[:, :n].detach(), v.dtype, scale)
                elif return_kv:
                    _, retained = prepare_context_kv(
                        (k.detach().to(v.dtype), v.detach()),
                        None,
                        query_heads=heads,
                    )
                    entry = KVCacheEntry(*retained, query_scale=scale)
        return self.out_projection(out.flatten(-2)), entry

    def configure_dispatch(self, config):
        self.fp8_min_context = config.fp8_min_context
        backend = configured_group_backend(config, "icl", native="native")
        self.dispatch = (
            backend,
            self.cache_site,
            config.attention_chunk_size,
        )

    def attend(self, q, k, v, *, quantized_kv=None, query_scale=None):
        if query_scale is not None:
            # Q already includes the learned softmax scaling used for calibration.
            return scaled_dot_product_attention(
                q,
                k,
                v,
                quantized_kv=quantized_kv,
                dispatch=self.dispatch,
                query_scale=query_scale,
                readout_module=self,
            )
        return _batched_scaled_dot_product_attention(
            q,
            k,
            v,
            self.softmax_scaling_layer,
            quantized_kv=quantized_kv,
            dispatch=self.dispatch,
            readout_module=self,
        )


class ICLTransformerBlockBase(nn.Module):
    """Run the family's attention and MLP with aligned query/cache batches."""

    def forward(
        self,
        x_BRE,
        single_eval_pos,
        save_peak_memory_factor=None,
        *,
        cached_kv=None,
        return_kv=False,
        kv_cache_format=None,
        fp8_per_head=False,
        store_repr=False,
    ):
        entry = None
        if return_kv or cached_kv is not None:
            # The generic chunker only slices queries. Here their batch indices
            # must agree with every KV tensor being recorded or replayed.
            update, entry = self.icl_attention(
                self.layernorm(x_BRE),
                single_eval_pos,
                cached_kv=cached_kv,
                return_kv=return_kv,
                kv_cache_format=kv_cache_format,
                fp8_per_head=fp8_per_head,
                store_repr=store_repr,
            )
            x_BRE = x_BRE + update
            del update
        else:

            def attention(x):
                return self.icl_attention(self.layernorm(x), single_eval_pos)[0]

            x_BRE = chunked_evaluate_maybe_inplace(
                attention,
                x_BRE,
                save_peak_memory_factor,
                residual=True,
                batch_dims=1,
            )
        x_BRE = chunked_evaluate_maybe_inplace(
            lambda x: self.mlp(self.layernorm_mlp(x)),
            x_BRE,
            save_peak_memory_factor,
            residual=True,
            batch_dims=2,
        )
        return x_BRE, entry


def _batched_scaled_dot_product_attention(
    q_BSHD: torch.Tensor,
    k_BSJD: torch.Tensor | None,
    v_BSJD: torch.Tensor | None,
    softmax_scaling_layer: nn.Module | None = None,
    _backends_override: list[SDPBackend] | None = None,
    quantized_kv: QuantizedKVCacheEntry | None = None,
    *,
    dispatch=None,
    readout_module=None,
) -> torch.Tensor:
    """SDPA with optional query scaling.

    Args:
        q_BSHD (torch.Tensor): Queries of shape (batch, seq len, num heads, head dim).
        k_BSJD (torch.Tensor | None): Keys of shape (batch, seq len, num heads or
            num kv heads, head dim). None when `quantized_kv` carries them.
        v_BSJD (torch.Tensor | None): Values of shape (batch, seq len, num heads
            or num kv heads, head dim). None when `quantized_kv` carries them.
        softmax_scaling_layer (nn.Module | None): Optional module to apply
            SSMax scaling to queries before attention. `n` for the scaling is the
            KV sequence length, read from `k_BSJD` or the quantized cache entry.
        _backends_override (list[SDPBackend] | None): Optional list of SDP backends.
        quantized_kv (QuantizedKVCacheEntry | None): Keys and values as a
            quantized cache entry, in place of `k_BSJD`/`v_BSJD`. The dispatcher
            casts it and folds its scales into q and the output, unless the
            backend it picks consumes it as stored.

    Returns:
        torch.Tensor: Attention output, shape (B, S, H, D).
    """
    if softmax_scaling_layer is not None:
        k = quantized_kv.key if quantized_kv is not None else k_BSJD
        assert k is not None
        src_len = k.shape[1]
        q_BSHD = softmax_scaling_layer(q_BSHD, src_len)
    if q_BSHD.dtype == torch.float16 and q_BSHD.device.type == "cpu":
        # The scaled queries reach ~1e4, so the scores exceed the fp16 range. The
        # CUDA kernels accumulate in fp32; the CPU flash kernel of older torch
        # releases does not and returns NaN.
        out = scaled_dot_product_attention(
            q_BSHD.float(),
            None if k_BSJD is None else k_BSJD.float(),
            None if v_BSJD is None else v_BSJD.float(),
            _backends_override,
            quantized_kv=quantized_kv,
            dispatch=dispatch,
            readout_module=readout_module,
        )
        return out.to(q_BSHD.dtype)
    return scaled_dot_product_attention(
        q_BSHD,
        k_BSJD,
        v_BSJD,
        _backends_override,
        quantized_kv=quantized_kv,
        dispatch=dispatch,
        readout_module=readout_module,
    )


def _class_attention(
    q_BMHD: torch.Tensor,
    k_BNHD: torch.Tensor,
    targets_BN: torch.Tensor,
    *,
    num_classes: int,
) -> torch.Tensor:
    """Attention of test rows over the one-hot train targets: `(B, M, H, num_classes)`.

    Runs one attention call per head_dim classes. Each call's values are the
    one-hot columns of its classes, a `(B, N, head_dim)` tensor expanded over the
    heads, so their size does not grow with the class count. Backends that need
    contiguous inputs copy them over the heads, one chunk at a time.

    Args:
        q_BMHD: Queries of the test rows.
        k_BNHD: Keys of the train rows.
        targets_BN: Integer class of each train row. A row that matches no
            class id in `[0, num_classes)` gets no vote.
        num_classes: Width of the class axis of the output.
    """
    head_dim, num_heads = q_BMHD.shape[-1], k_BNHD.shape[2]
    chunks_BMHD = []
    for first_class in range(0, num_classes, head_dim):
        class_ids = torch.arange(
            first_class, first_class + head_dim, device=targets_BN.device
        )
        v_BND = (targets_BN.unsqueeze(-1) == class_ids).to(q_BMHD.dtype)
        v_BNHD = v_BND.unsqueeze(2).expand(-1, -1, num_heads, -1)
        chunks_BMHD.append(
            _batched_scaled_dot_product_attention(q_BMHD, k_BNHD, v_BNHD)
        )
    return torch.cat(chunks_BMHD, dim=-1)[..., :num_classes]


class ManyClassDecoder(nn.Module):
    """Read class probabilities from support keys and return row-first log scores."""

    def __init__(
        self,
        max_num_classes: int,
        input_size: int,
        head_dim: int = 64,
        num_heads: int = 6,
        softmax_scaling_layer: nn.Module | None = None,
    ):
        super().__init__()
        self.max_num_classes = max_num_classes
        self.head_dim = head_dim
        self.num_heads = num_heads
        self.q_projection = nn.Linear(input_size, head_dim * num_heads)
        self.k_projection = nn.Linear(input_size, head_dim * num_heads)
        self.softmax_scaling_layer = softmax_scaling_layer

    def project_keys(self, support: torch.Tensor) -> torch.Tensor:
        """Project support once so later queries can reuse the keys."""
        return self.k_projection(support).unflatten(-1, (self.num_heads, self.head_dim)).contiguous()

    def _project_queries(self, keys, query):
        q = self.q_projection(query).unflatten(-1, (self.num_heads, self.head_dim)).contiguous()
        keys = keys.to(q.dtype)
        if self.softmax_scaling_layer is not None:
            q = self.softmax_scaling_layer(q, keys.shape[1])
        return q, keys

    def forward(
        self,
        keys: torch.Tensor,
        query: torch.Tensor,
        targets: torch.Tensor,
        *,
        num_present_classes: int,
    ) -> torch.Tensor:
        q, k = self._project_queries(keys, query)
        if query.size(1) == 0:
            # Skip Flash attention for an empty query while preserving gradients.
            empty = query.new_empty((0, query.size(0), self.max_num_classes))
            return empty + (q.sum() + k.sum()) * 0.0
        votes = _class_attention(q, k, targets.long(), num_classes=num_present_classes)
        scores = votes.mean(2)
        missing = self.max_num_classes - num_present_classes
        if missing:
            scores = F.pad(scores, (0, missing))
        return torch.log(scores.transpose(0, 1).clamp_min(1e-5) + 3e-5)

    def attention_weights(self, keys: torch.Tensor, query: torch.Tensor) -> torch.Tensor:
        """Return the mean attention over heads for explicit readout requests."""
        q, k = self._project_queries(keys, query)
        scores = torch.einsum("bmhd,bnhd->bhmn", q, k).float()
        return torch.softmax(scores / math.sqrt(self.head_dim), dim=-1).mean(dim=1)

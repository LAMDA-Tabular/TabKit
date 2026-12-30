# Adapted from Inpriora, Lattice and Causilo. See models/{inpriora,lattice,causilo_v1_5}/NOTICE.
"""One elementwise launch for split projections and both packed SwiGLU layouts."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit(do_not_specialize=["elements"])
def _swiglu(
    gate, value, out, elements,
    WIDTH: tl.constexpr, GATE_FIRST: tl.constexpr,
    ROUND_SILU: tl.constexpr, BLOCK: tl.constexpr,
):
    if WIDTH:
        # Two-dimensional tiles keep one vectorized load per projection,
        # even when the packed halves are stored in the reverse order.
        row = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        col = tl.arange(0, triton.next_power_of_2(WIDTH))
        source = row[:, None] * (2 * WIDTH) + col[None, :]
        offset = row[:, None] * WIDTH + col[None, :]
        active = (row < elements)[:, None] & (col < WIDTH)[None, :]
    else:
        offset = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        source = offset
        active = offset < elements
    g = tl.load(gate + source + (0 if GATE_FIRST else WIDTH), active, 0.).to(tl.float32)
    v = tl.load(value + source + (WIDTH if GATE_FIRST else 0), active, 0.).to(tl.float32)
    if not WIDTH or ROUND_SILU:
        # Split projections use ATen SiLU even when writing a BF16 workspace.
        # ATen rounds the division, which can change the subsequent FP16 rounding.
        silu = tl.div_rn(g, 1.0 + libdevice.exp(-g))
        if ROUND_SILU:
            silu = silu.to(gate.dtype.element_ty).to(tl.float32)
        product = silu * v
    else:
        product = v * g * tl.sigmoid(g)
    tl.store(out + offset, product, active)


def swiglu(gate, value, out, *, packed_width=0, gate_first=True, round_silu=True):
    elements = out.numel()
    block = 512
    if packed_width:
        elements //= packed_width
        block = max(1, min(8, 1024 // triton.next_power_of_2(packed_width)))
    with torch.cuda.device(gate.device):
        _swiglu[(triton.cdiv(elements, block),)](
            gate, value, out, elements, packed_width, gate_first, round_silu,
            block, num_warps=4,
        )
    return out

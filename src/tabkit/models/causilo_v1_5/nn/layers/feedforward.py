"""Gated feedforward transformation shared by attention and row layers."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .....compilation import compile_region
from .....nn.swiglu import silu_mul, try_silu_mul
from ...kernels import triton_enabled


def _bf16_gated_product(value: Tensor, gate: Tensor) -> Tensor:
    product = try_silu_mul(gate, value, bf16_workspace=True) if triton_enabled() else None
    if product is not None:
        return product
    return silu_mul(gate.float(), value.float()).bfloat16()


class FeedForward(nn.Module):
    """Expand and contract the final hidden-width axis with SwiGLU."""

    def __init__(self, width: int, expansion: int) -> None:
        super().__init__()
        self.value = nn.Linear(width, width * expansion)
        self.gate = nn.Linear(width, width * expansion)
        self.output = nn.Linear(width * expansion, width)
        self.register_buffer("_output_weight_bf16", None, persistent=False)
        self.register_buffer("_output_bias_bf16", None, persistent=False)

    def prepare_bf16_output(self) -> None:
        """Prepare the fixed output projection once per CUDA replica."""
        self._output_weight_bf16 = self.output.weight.detach().to(torch.bfloat16)
        self._output_bias_bf16 = self.output.bias.detach().to(torch.bfloat16)
        self._bf16_stamp = self._projection_stamp()

    def _projection_stamp(self):
        tensors = (self.output.weight, self.output.bias, self._output_weight_bf16, self._output_bias_bf16)
        if any(t is None or t.is_inference() for t in tensors):
            return None
        return tuple((t.data_ptr(), t._version, t.dtype, t.device, t.shape, t.stride()) for t in tensors)

    def has_current_bf16_output(self):
        stamp = getattr(self, "_bf16_stamp", None)
        return stamp is not None and stamp == self._projection_stamp()

    def __getstate__(self):
        state = super().__getstate__()
        stamp = state.pop("_bf16_stamp", None)
        if self._output_weight_bf16 is None or self._output_bias_bf16 is None:
            return state
        if stamp is not None:
            current = stamp == self._projection_stamp()
        else:
            # Older loads and inference tensors have no usable version stamp.
            current = all(
                buf.dtype == torch.bfloat16 and buf.device == src.device
                and torch.equal(buf, src.detach().bfloat16())
                for buf, src in ((self._output_weight_bf16, self.output.weight),
                                 (self._output_bias_bf16, self.output.bias))
            )
        if current:
            # Pickle includes nonpersistent module buffers, unlike state_dict.
            state["_buffers"] = {**self._buffers, "_output_weight_bf16": None, "_output_bias_bf16": None}
            state["_rebuild_bf16_output"] = True
        return state

    def __setstate__(self, state):
        rebuild = state.pop("_rebuild_bf16_output", False)
        super().__setstate__(state)
        if rebuild:
            self.prepare_bf16_output()

    @compile_region
    def forward(self, rows: Tensor) -> Tensor:
        if (
            rows.dtype == torch.float32
            and rows.is_cuda
            and torch.is_autocast_enabled("cuda")
            and torch.get_autocast_dtype("cuda") == torch.float16
        ):
            # Share the autocast conversion between the two projections.
            rows = rows.to(torch.float16)
        value = self.value(rows)
        gate = self.gate(rows)
        if value.is_cuda and value.dtype == torch.float16:
            # Keep the gated product in FP32 so it can exceed the FP16 range.
            with torch.autocast("cuda", enabled=False):
                frozen = not (self.output.weight.requires_grad or self.output.bias.requires_grad)
                if self._output_weight_bf16 is not None and (not torch.is_grad_enabled() or frozen):
                    product = _bf16_gated_product(value, gate)
                    del value, gate  # Release both projections before allocating the output.
                    return F.linear(product, self._output_weight_bf16, self._output_bias_bf16).float()
                return self.output(silu_mul(gate.float(), value.float()))
        return self.output(silu_mul(gate, value))

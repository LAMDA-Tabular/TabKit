"""Inference execution helpers."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Callable, Dict, Iterator, Union

import torch
from torch import Tensor

from ....batching import forward_in_chunks
from ....modeling_utils import input_grad_enabled

_ROW_BLOCK_START = 4096


class InferenceRunner:
    """Wrap forward passes with no-grad, mixed precision, and OOM recovery."""

    def __init__(self, device: torch.device, amp: bool = True) -> None:
        self.device = torch.device(device)
        self.amp = bool(amp and self.device.type == "cuda")

    @contextmanager
    def context(self) -> Iterator[None]:
        """Enter the inference execution context."""
        # Cached tensors may be saved for backward by a subsequent query.
        with torch.set_grad_enabled(input_grad_enabled()):
            if self.amp:
                with torch.autocast("cuda", dtype=torch.float16):
                    yield
            else:
                yield

    def run_row_blocks(
        self,
        forward: Callable[[int, int], Union[Tensor, Dict[str, Tensor]]],
        n_rows: int,
        dim: int = 1,
        start_block: int = _ROW_BLOCK_START,
    ) -> Union[Tensor, Dict[str, Tensor]]:
        """Run a forward over row blocks, halving the block on device OOM.

        Parameters
        ----------
        forward : callable
            Called as ``forward(start, stop)``.
        n_rows : int
            Number of rows to process.
        dim : int, default=1
            Axis along which block outputs are concatenated.
        start_block : int, default=4096
            Initial block size on CUDA.

        Returns
        -------
        Tensor or dict
            Concatenated block outputs.
        """
        block = n_rows if self.device.type != "cuda" else min(start_block, n_rows)
        return forward_in_chunks(
            lambda part: forward(part.start, part.stop),
            rows=n_rows, batch_size=block, device=self.device, dim=dim,
            retry_if=lambda error: isinstance(error, torch.OutOfMemoryError),
        )

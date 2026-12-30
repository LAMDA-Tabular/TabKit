# Copyright (c) 2026 the LG AI Research. Adapted from EXAONE Tabular 1.5. See LICENSE.
"""Error-correcting output codes for more than ten classes."""

import torch

_CAPACITY = 10
#: Distinguished classes per code word (symbols ``0 .. 8``).
_WIDTH = _CAPACITY - 1
#: Symbol shared by all pooled classes of a code word.
_POOL = _CAPACITY - 1
_CANDIDATES = 50
_COMPARED_UP_TO = 200
#: Largest pairwise-equality block (elements) built at once by the comparison.
_PAIR_CHUNK = 1 << 27
#: Largest agreement count kept in one byte.
_BYTE_MAX = 255


def _count_locally(classes: int) -> int:

    if classes <= _CAPACITY:
        return 1
    digits = 0
    power = 1
    while power < classes:
        power *= 10
        digits += 1
    return max(-(-classes // _WIDTH), 4 * digits)


def _generate(
    classes: int,
    words: int,
    count: int,
    device: torch.device,
    generator: torch.Generator,
) -> torch.Tensor:
    slots = _WIDTH * words
    rounds = -(-slots // classes)
    key_size = rounds * count * 2 * classes
    noise = torch.rand(
        key_size + count * words * _WIDTH, generator=generator, device=device, dtype=torch.float64
    )
    # Per round two independent uniform key rows: plane 0 chooses the completion
    # of a straddling code word, plane 1 orders the rest of the round.
    keys = noise[:key_size].view(rounds, count, 2, classes)
    order = torch.empty((rounds, count, classes), dtype=torch.int64, device=device)
    sorted_keys = torch.empty((count, classes), dtype=torch.float64, device=device)
    for r in range(rounds):
        ordering = keys[r, :, 1]
        left = (r * classes) % _WIDTH
        if r and left:
            completion = keys[r, :, 0]
            # The leftover classes may not complete their own code word.
            completion.scatter_(1, order[r - 1, :, classes - left :], 2.0)
            head = torch.topk(completion, _WIDTH - left, dim=1, largest=False, sorted=False).indices
            ordering.scatter_(1, head, -1.0)
        torch.sort(ordering, dim=1, out=(sorted_keys, order[r]))
    sequence = order.transpose(0, 1).reshape(count, rounds * classes)
    members = sequence[:, :slots].view(count, words, _WIDTH)
    symbols = noise[key_size:].view(count, words, _WIDTH).argsort(dim=-1)
    tables = torch.full((count, words, classes), _POOL, dtype=torch.int64, device=device)
    tables.scatter_(2, members, symbols)
    return tables


def _worst_agreement(candidates: torch.Tensor) -> torch.Tensor:
    """Find the largest pairwise agreement count for each candidate."""
    count, words, classes = candidates.shape
    step = max(1, min(words, _PAIR_CHUNK // max(1, count * classes * classes)))
    if step >= words and words <= _BYTE_MAX:
        same = candidates.unsqueeze(3) == candidates.unsqueeze(2)
        # Reinterpret (no copy) so that the reduction does not convert the block first.
        agree = same.view(torch.uint8).sum(1, dtype=torch.uint8)
        del same
    else:  # oversized stacks given to select: accumulate over slices of code words
        agree = torch.zeros((count, classes, classes), dtype=torch.int32, device=candidates.device)
        for start in range(0, words, step):
            part = candidates[:, start : start + step]
            agree += (part.unsqueeze(3) == part.unsqueeze(2)).view(torch.uint8).sum(1, dtype=torch.int32)
    agree.diagonal(dim1=1, dim2=2).zero_()
    return agree.amax(dim=(1, 2))


def draw_table(
    classes: int,
    device: torch.device | str,
    generator: torch.Generator,
) -> torch.Tensor | None:
    """Draw an int64 code table of shape ``(T(n), n)`` on ``device``.

    Drawing advances the supplied generator without reseeding it. For ten
    or fewer classes, return ``None`` and leave the generator unchanged.
    """
    if classes <= _CAPACITY:
        return None
    words = _count_locally(classes)
    device = torch.device(device)
    count = _CANDIDATES if classes <= _COMPARED_UP_TO else 1
    tables = _generate(classes, words, count, device, generator)
    if count == 1:
        return tables[0]
    kept = _worst_agreement(tables).argmin()
    return tables.index_select(0, kept.view(1)).squeeze(0)

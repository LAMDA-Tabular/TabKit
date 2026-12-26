# Adapted from Prior Labs TabPFN e1a3550 for TabKit.
#  Copyright (c) Prior Labs GmbH 2026.

"""Feature naming shared by both TabPFN preprocessing pipelines."""

from collections.abc import Iterable


def make_names_unique(names: Iterable[str], *, existing: Iterable[str] = ()) -> list[str]:
    """Append numeric suffixes to collisions while preserving column order."""
    seen: set[str] = set(existing)
    out: list[str] = []
    for name in names:
        candidate = name
        suffix = 1
        while candidate in seen:
            candidate = f"{name}_{suffix}"
            suffix += 1
        seen.add(candidate)
        out.append(candidate)
    return out

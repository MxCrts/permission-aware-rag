"""Access control. The single rule: a user may read a chunk iff they share at least one
group with the chunk's `access` list. Everything else in the pipeline relies on this."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np

from .models import Chunk


def can_read(access: Iterable[str], groups: Iterable[str]) -> bool:
    return not set(access).isdisjoint(groups)


def allowed_indices(chunks: Sequence[Chunk], groups: Iterable[str]) -> np.ndarray:
    groups = frozenset(groups)
    return np.array([i for i, c in enumerate(chunks) if can_read(c.access, groups)], dtype=np.int64)

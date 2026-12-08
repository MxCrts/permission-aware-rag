"""Access control - the single source of truth for "may this user read this?".

Rules:
1. An inactive (or deprovisioned) account grants nothing: its effective groups are empty.
2. Otherwise a user may read a chunk iff they share at least one group with its `access` list.

Every component that needs an access decision - the retriever (production), the dataset validator
and the leak checks (evaluation) - goes through `effective_groups` / `user_can_read`, never through
`user.groups` directly, so the evaluator can never disagree with the system it measures.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np

from .models import Chunk, User

NO_GROUPS: frozenset[str] = frozenset()


def can_read(access: Iterable[str], groups: Iterable[str]) -> bool:
    """Low-level group check. Callers holding a User must use `user_can_read` instead."""
    return not set(access).isdisjoint(groups)


def effective_groups(user: User) -> frozenset[str]:
    """Groups that actually grant access right now. Inactive accounts get none."""
    return user.groups if user.active else NO_GROUPS


def user_can_read(user: User, access: Iterable[str]) -> bool:
    return can_read(access, effective_groups(user))


def allowed_indices(chunks: Sequence[Chunk], user: User) -> np.ndarray:
    groups = effective_groups(user)
    return np.array([i for i, c in enumerate(chunks) if can_read(c.access, groups)], dtype=np.int64)

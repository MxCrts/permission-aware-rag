"""Simulated identity provider. Groups are resolved at EVERY request: the file is re-read
when it changes, so revoking a group takes effect on the next question (no stale grants)."""

from __future__ import annotations

import json
import threading
from pathlib import Path

from .models import User


class Directory:
    def __init__(self, path: Path):
        self.path = Path(path)
        self._lock = threading.Lock()
        self._mtime_ns: int | None = None
        self._users: dict[str, dict] = {}

    def _refresh(self) -> None:
        mtime = self.path.stat().st_mtime_ns
        with self._lock:
            if mtime != self._mtime_ns:
                data = json.loads(self.path.read_text(encoding="utf-8"))
                self._users = data.get("users", {})
                self._mtime_ns = mtime

    def get_user(self, user_id: str) -> User | None:
        self._refresh()
        raw = self._users.get(user_id)
        if raw is None:
            return None
        return User(
            id=user_id,
            name=raw.get("name", user_id),
            groups=frozenset(raw.get("groups", [])),
            active=bool(raw.get("active", False)),
        )

    def user_for_token(self, token: str) -> User | None:
        """Simulates validating a bearer token. In production this would be a signed JWT
        verified against the IdP, with groups taken from a fresh lookup, not from the token."""
        self._refresh()
        for user_id, raw in self._users.items():
            if raw.get("token") and raw.get("token") == token:
                return self.get_user(user_id)
        return None

    def user_ids(self) -> list[str]:
        self._refresh()
        return list(self._users)

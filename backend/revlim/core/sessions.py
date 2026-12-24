"""Isolated, bounded LRU session store for multi-agent proxy traffic."""

from __future__ import annotations

import hashlib
import re
import threading
import time
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from revlim.core.envelope import NormalizedRequestEnvelope

_SAFE_SESSION_RE = re.compile(r"[^A-Za-z0-9._:-]+")


def _now_ms() -> int:
    return int(time.time() * 1000)


def _extract_auth_fingerprint(headers: Mapping[str, str]) -> str:
    lower = {k.lower(): v for k, v in headers.items()}
    raw_auth = (
        lower.get("x-api-key")
        or lower.get("authorization")
        or lower.get("api-key")
        or ""
    ).strip()
    if raw_auth.lower().startswith("bearer "):
        raw_auth = raw_auth[7:].strip()
    if not raw_auth:
        return "anon"
    raw = f"revlim-key-fp:{raw_auth}".encode("utf-8", errors="replace")
    return hashlib.sha256(raw).hexdigest()[:16]


def derive_session_key(
    headers: Mapping[str, str],
    envelope: NormalizedRequestEnvelope,
) -> str:
    """Derive a stable, secret-free session key isolating concurrent agents."""
    lower = {k.lower(): v for k, v in headers.items()}
    explicit = (
        lower.get("x-revlim-session")
        or lower.get("x-session-id")
        or envelope.prompt_cache_key
        or ""
    ).strip()
    if explicit:
        cleaned = _SAFE_SESSION_RE.sub("_", explicit)[:96]
        if cleaned:
            return f"sid:{cleaned}"

    key_fp = _extract_auth_fingerprint(lower)
    ua = (lower.get("user-agent") or "unknown").strip()[:64]
    raw = (
        f"{key_fp}|{ua}|{envelope.protocol.value}|"
        f"{envelope.system_prompt_hash}"
    )
    digest = hashlib.sha256(raw.encode("utf-8", errors="replace")).hexdigest()
    return f"auto:{digest[:20]}"


@dataclass(slots=True)
class SessionState:
    """Mutable per-session state isolated from all other concurrent sessions."""

    session_id: str
    created_at_ms: int
    last_seen_ms: int
    request_count: int = 0
    total_spend_usd: float = 0.0
    last_cache_read_tokens: int = 0
    immutable_tool_result_hashes: set[str] = field(default_factory=set)
    recent_turn_signatures: list[str] = field(default_factory=list)
    custom_state: dict[str, Any] = field(default_factory=dict)

    def mark_tool_hash_immutable(
        self,
        content_sha256: str,
        *,
        max_hashes: int = 512,
    ) -> None:
        if not content_sha256:
            return
        if len(self.immutable_tool_result_hashes) >= max_hashes:
            self.immutable_tool_result_hashes.pop()
        self.immutable_tool_result_hashes.add(content_sha256)

    def push_turn_signature(self, sig: str, *, max_len: int = 32) -> None:
        self.recent_turn_signatures.append(sig)
        if len(self.recent_turn_signatures) > max_len:
            del self.recent_turn_signatures[:-max_len]


class SessionStore:
    """Thread-safe bounded LRU store with TTL expiry for active sessions."""

    def __init__(
        self,
        *,
        max_sessions: int = 256,
        ttl_ms: int = 7_200_000,
    ) -> None:
        if max_sessions < 1:
            raise ValueError("max_sessions must be >= 1")
        if ttl_ms < 1:
            raise ValueError("ttl_ms must be >= 1")
        self._max_sessions = max_sessions
        self._ttl_ms = ttl_ms
        self._lock = threading.RLock()
        self._sessions: OrderedDict[str, SessionState] = OrderedDict()

    def _evict_expired_locked(self, now_ms: int) -> None:
        expired = [
            sid
            for sid, st in self._sessions.items()
            if (now_ms - st.last_seen_ms) > self._ttl_ms
        ]
        for sid in expired:
            self._sessions.pop(sid, None)

    def get_or_create(
        self,
        session_id: str,
        *,
        now_ms: int | None = None,
    ) -> SessionState:
        ts = _now_ms() if now_ms is None else now_ms
        with self._lock:
            self._evict_expired_locked(ts)
            st = self._sessions.get(session_id)
            if st is not None:
                st.last_seen_ms = ts
                self._sessions.move_to_end(session_id)
                return st
            while len(self._sessions) >= self._max_sessions:
                self._sessions.popitem(last=False)
            st = SessionState(
                session_id=session_id,
                created_at_ms=ts,
                last_seen_ms=ts,
            )
            self._sessions[session_id] = st
            return st

    def get(
        self,
        session_id: str,
        *,
        now_ms: int | None = None,
    ) -> SessionState | None:
        ts = _now_ms() if now_ms is None else now_ms
        with self._lock:
            self._evict_expired_locked(ts)
            return self._sessions.get(session_id)

    def active_count(self, *, now_ms: int | None = None) -> int:
        ts = _now_ms() if now_ms is None else now_ms
        with self._lock:
            self._evict_expired_locked(ts)
            return len(self._sessions)

    def clear(self) -> None:
        with self._lock:
            self._sessions.clear()

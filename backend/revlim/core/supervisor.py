"""Fail-open execution boundary with internal circuit breaking."""

from __future__ import annotations

import threading
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import TypeVar

from revlim.config import scrub_secrets

T = TypeVar("T")


@dataclass(frozen=True, slots=True)
class SupervisorOutcome[T]:
    """Result envelope returned by FailOpenSupervisor."""

    ok: bool
    value: T
    elapsed_ms: float
    error_type: str | None = None
    error_message: str | None = None
    circuit_open: bool = False


@dataclass(frozen=True, slots=True)
class ComponentStats:
    """Health snapshot for one supervised middleware component."""

    name: str
    calls: int
    errors: int
    consecutive_errors: int
    circuit_opens: int
    circuit_open_until_ms: int
    max_ms: float
    last_error: str | None


@dataclass(slots=True)
class _MutableStats:
    calls: int = 0
    errors: int = 0
    consecutive_errors: int = 0
    circuit_opens: int = 0
    circuit_open_until_ms: int = 0
    max_ms: float = 0.0
    last_error: str | None = None


class FailOpenSupervisor:
    """Guarantees middleware errors never crash or stall a live request."""

    def __init__(
        self,
        *,
        max_consecutive_errors: int = 5,
        cooldown_ms: int = 30_000,
    ) -> None:
        if max_consecutive_errors < 1:
            raise ValueError("max_consecutive_errors must be >= 1")
        if cooldown_ms < 1:
            raise ValueError("cooldown_ms must be >= 1")
        self._max_consecutive_errors = max_consecutive_errors
        self._cooldown_ms = cooldown_ms
        self._lock = threading.RLock()
        self._stats: dict[str, _MutableStats] = {}

    def _now_ms(self) -> int:
        return int(time.monotonic() * 1000)

    def _is_open_locked(self, st: _MutableStats, now_ms: int) -> bool:
        return st.circuit_open_until_ms > now_ms

    def _record_success(self, name: str, elapsed_ms: float) -> None:
        with self._lock:
            st = self._stats.setdefault(name, _MutableStats())
            st.calls += 1
            st.consecutive_errors = 0
            st.max_ms = max(st.max_ms, elapsed_ms)

    def _record_error(
        self,
        name: str,
        exc: Exception,
        elapsed_ms: float,
    ) -> tuple[str, str]:
        err_type = type(exc).__name__
        safe_msg = scrub_secrets(str(exc))[:300]
        now_ms = self._now_ms()
        with self._lock:
            st = self._stats.setdefault(name, _MutableStats())
            st.calls += 1
            st.errors += 1
            st.consecutive_errors += 1
            st.last_error = f"{err_type}: {safe_msg}"
            st.max_ms = max(st.max_ms, elapsed_ms)
            if st.consecutive_errors >= self._max_consecutive_errors:
                st.circuit_opens += 1
                st.circuit_open_until_ms = now_ms + self._cooldown_ms
                st.consecutive_errors = 0
        return err_type, safe_msg

    def run_sync(
        self,
        name: str,
        fn: Callable[[], T],
        *,
        default: T,
    ) -> SupervisorOutcome[T]:
        with self._lock:
            st = self._stats.setdefault(name, _MutableStats())
            if self._is_open_locked(st, self._now_ms()):
                return SupervisorOutcome(
                    ok=False,
                    value=default,
                    elapsed_ms=0.0,
                    error_type="CircuitOpen",
                    error_message=st.last_error,
                    circuit_open=True,
                )
        t0 = time.perf_counter()
        try:
            res = fn()
        except Exception as exc:
            dt_ms = (time.perf_counter() - t0) * 1000.0
            et, em = self._record_error(name, exc, dt_ms)
            return SupervisorOutcome(
                ok=False,
                value=default,
                elapsed_ms=dt_ms,
                error_type=et,
                error_message=em,
                circuit_open=False,
            )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        self._record_success(name, dt_ms)
        return SupervisorOutcome(ok=True, value=res, elapsed_ms=dt_ms)

    async def run_async(
        self,
        name: str,
        fn: Callable[[], Awaitable[T]],
        *,
        default: T,
    ) -> SupervisorOutcome[T]:
        with self._lock:
            st = self._stats.setdefault(name, _MutableStats())
            if self._is_open_locked(st, self._now_ms()):
                return SupervisorOutcome(
                    ok=False,
                    value=default,
                    elapsed_ms=0.0,
                    error_type="CircuitOpen",
                    error_message=st.last_error,
                    circuit_open=True,
                )
        t0 = time.perf_counter()
        try:
            res = await fn()
        except Exception as exc:
            dt_ms = (time.perf_counter() - t0) * 1000.0
            et, em = self._record_error(name, exc, dt_ms)
            return SupervisorOutcome(
                ok=False,
                value=default,
                elapsed_ms=dt_ms,
                error_type=et,
                error_message=em,
                circuit_open=False,
            )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        self._record_success(name, dt_ms)
        return SupervisorOutcome(ok=True, value=res, elapsed_ms=dt_ms)

    def snapshot(self) -> dict[str, ComponentStats]:
        with self._lock:
            return {
                name: ComponentStats(
                    name=name,
                    calls=st.calls,
                    errors=st.errors,
                    consecutive_errors=st.consecutive_errors,
                    circuit_opens=st.circuit_opens,
                    circuit_open_until_ms=st.circuit_open_until_ms,
                    max_ms=st.max_ms,
                    last_error=st.last_error,
                )
                for name, st in self._stats.items()
            }

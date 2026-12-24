"""Pre-first-byte multi-provider failover router with health cooldowns."""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field

from revlim.config import scrub_secrets
from revlim.core.envelope import NormalizedRequestEnvelope, ProtocolKind

_DEFAULT_RETRYABLE = frozenset({408, 429, 500, 502, 503, 504, 529})


class MidStreamError(RuntimeError):
    """Raised when an upstream fails after bytes were already sent to client."""


@dataclass(frozen=True, slots=True)
class FailoverTarget:
    """One upstream endpoint in an ordered failover chain."""

    name: str
    base_url: str
    protocols: frozenset[ProtocolKind] = field(
        default_factory=lambda: frozenset({ProtocolKind.OPENAI_CHAT})
    )
    model_map: Mapping[str, str] = field(default_factory=dict)
    default_model: str | None = None
    api_key_env: str | None = None
    priority: int = 0
    is_local: bool = False
    cooldown_base_ms: int = 15_000
    cooldown_max_ms: int = 300_000

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("FailoverTarget.name must be non-empty")
        if not self.base_url.strip():
            raise ValueError("FailoverTarget.base_url must be non-empty")
        if self.cooldown_base_ms < 1 or self.cooldown_max_ms < 1:
            raise ValueError("cooldown bounds must be >= 1")

    def resolve_model(self, requested_model: str) -> str:
        req = (requested_model or "").strip()
        if req in self.model_map:
            return self.model_map[req]
        req_low = req.lower()
        for k, v in self.model_map.items():
            if k.lower() == req_low:
                return v
        if self.default_model:
            return self.default_model
        return req

    def resolve_api_key(self) -> str | None:
        if not self.api_key_env:
            return None
        val = os.environ.get(self.api_key_env, "").strip()
        return val or None


@dataclass(frozen=True, slots=True)
class FailoverConfig:
    """Retry and circuit-cooldown policy for pre-first-byte failover."""

    retryable_statuses: frozenset[int] = _DEFAULT_RETRYABLE
    max_attempts: int = 4
    respect_retry_after: bool = True

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")


@dataclass(frozen=True, slots=True)
class TargetHealth:
    """Read-only health snapshot for one upstream failover target."""

    name: str
    healthy: bool
    consecutive_failures: int
    cooldown_until_ms: int
    total_requests: int
    total_failures: int
    last_status: int | None
    last_error: str | None


@dataclass(slots=True)
class _MutableHealth:
    consecutive_failures: int = 0
    cooldown_until_ms: int = 0
    total_requests: int = 0
    total_failures: int = 0
    last_status: int | None = None
    last_error: str | None = None


@dataclass(frozen=True, slots=True)
class AttemptResponse[T]:
    """Result returned by caller's upstream transport callable."""

    status_code: int
    value: T | None = None
    headers: Mapping[str, str] = field(default_factory=dict)
    first_byte_sent: bool = False
    error: str | None = None


@dataclass(frozen=True, slots=True)
class FailoverAttemptRecord:
    """Audit record for one attempted upstream target."""

    target_name: str
    resolved_model: str
    status_code: int
    succeeded: bool
    retried: bool
    first_byte_sent: bool
    elapsed_ms: float
    error: str | None = None


@dataclass(frozen=True, slots=True)
class FailoverExecutionResult[T]:
    """Final outcome of FailoverRouter.execute()."""

    ok: bool
    value: T | None
    selected_target: str
    resolved_model: str
    failover_used: bool
    final_status_code: int
    attempts: tuple[FailoverAttemptRecord, ...]
    skipped_failover_reason: str
    total_ms: float


def _parse_retry_after_ms(
    headers: Mapping[str, str],
    *,
    max_ms: int,
) -> int | None:
    for k, v in headers.items():
        if k.lower() == "retry-after":
            raw = str(v).strip()
            try:
                secs = float(raw)
            except ValueError:
                return None
            if secs <= 0:
                return None
            return min(max_ms, max(1_000, int(secs * 1000)))
    return None


class FailoverRouter:
    """Pre-first-byte failover router isolating stateful and mid-stream traffic."""

    def __init__(
        self,
        targets: list[FailoverTarget] | tuple[FailoverTarget, ...],
        *,
        config: FailoverConfig | None = None,
    ) -> None:
        if not targets:
            raise ValueError("FailoverRouter requires at least one target")
        seen_names: set[str] = set()
        for tgt in targets:
            if tgt.name in seen_names:
                raise ValueError(f"Duplicate target name: {tgt.name!r}")
            seen_names.add(tgt.name)
        self._targets = tuple(
            sorted(targets, key=lambda t: (t.priority, t.name))
        )
        self._cfg = config or FailoverConfig()
        self._lock = threading.RLock()
        self._health: dict[str, _MutableHealth] = {
            t.name: _MutableHealth() for t in self._targets
        }

    def _now_ms(self) -> int:
        return int(time.monotonic() * 1000)

    def _mark_success(self, name: str, status_code: int) -> None:
        with self._lock:
            st = self._health[name]
            st.total_requests += 1
            st.consecutive_failures = 0
            st.cooldown_until_ms = 0
            st.last_status = status_code
            st.last_error = None

    def _mark_failure(
        self,
        target: FailoverTarget,
        *,
        status_code: int,
        error: str,
        headers: Mapping[str, str],
        now_ms: int,
    ) -> None:
        safe_err = scrub_secrets(error)[:240]
        with self._lock:
            st = self._health[target.name]
            st.total_requests += 1
            st.total_failures += 1
            st.consecutive_failures += 1
            st.last_status = status_code
            st.last_error = safe_err

            ra_ms = (
                _parse_retry_after_ms(headers, max_ms=target.cooldown_max_ms)
                if self._cfg.respect_retry_after
                else None
            )
            if ra_ms is not None:
                cooldown_ms = ra_ms
            else:
                exp = min(6, st.consecutive_failures - 1)
                cooldown_ms = min(
                    target.cooldown_max_ms,
                    target.cooldown_base_ms * (2**exp),
                )
            st.cooldown_until_ms = now_ms + cooldown_ms

    def plan(
        self,
        envelope: NormalizedRequestEnvelope,
        *,
        now_ms: int | None = None,
    ) -> tuple[list[FailoverTarget], str]:
        """Compute ordered eligible targets respecting protocol & stateful rules."""
        ts = self._now_ms() if now_ms is None else int(now_ms)
        compat = [t for t in self._targets if envelope.protocol in t.protocols]
        if not compat:
            return [], "no_protocol_compatible_target"

        if not envelope.failover_eligible:
            return [compat[0]], "ineligible_stateful_or_hosted_tools"

        with self._lock:
            ready = [
                t for t in compat if self._health[t.name].cooldown_until_ms <= ts
            ]
            cooling = sorted(
                (t for t in compat if self._health[t.name].cooldown_until_ms > ts),
                key=lambda t: self._health[t.name].cooldown_until_ms,
            )

        ordered = (ready + cooling)[: self._cfg.max_attempts]
        return ordered, ""

    async def execute[T](
        self,
        envelope: NormalizedRequestEnvelope,
        attempt_fn: Callable[
            [FailoverTarget, str], Awaitable[AttemptResponse[T]]
        ],
        *,
        now_ms: int | None = None,
    ) -> FailoverExecutionResult[T]:
        """Execute request across failover chain with strict pre-first-byte guard."""
        t_start = time.perf_counter()
        candidates, skip_reason = self.plan(envelope, now_ms=now_ms)
        if not candidates:
            return FailoverExecutionResult(
                ok=False,
                value=None,
                selected_target="",
                resolved_model=envelope.model,
                failover_used=False,
                final_status_code=503,
                attempts=(),
                skipped_failover_reason=skip_reason,
                total_ms=(time.perf_counter() - t_start) * 1000.0,
            )

        records: list[FailoverAttemptRecord] = []
        last_val: T | None = None
        last_status = 503
        last_target = candidates[0].name
        last_model = candidates[0].resolve_model(envelope.model)

        for idx, target in enumerate(candidates):
            resolved_model = target.resolve_model(envelope.model)
            last_target = target.name
            last_model = resolved_model
            is_last = idx == len(candidates) - 1
            t0 = time.perf_counter()

            try:
                resp = await attempt_fn(target, resolved_model)
            except MidStreamError as exc:
                dt_ms = (time.perf_counter() - t0) * 1000.0
                safe_err = scrub_secrets(str(exc))[:240]
                records.append(
                    FailoverAttemptRecord(
                        target_name=target.name,
                        resolved_model=resolved_model,
                        status_code=502,
                        succeeded=False,
                        retried=False,
                        first_byte_sent=True,
                        elapsed_ms=dt_ms,
                        error=safe_err,
                    )
                )
                return FailoverExecutionResult(
                    ok=False,
                    value=None,
                    selected_target=target.name,
                    resolved_model=resolved_model,
                    failover_used=idx > 0,
                    final_status_code=502,
                    attempts=tuple(records),
                    skipped_failover_reason="mid_stream_abort_no_retry",
                    total_ms=(time.perf_counter() - t_start) * 1000.0,
                )
            except Exception as exc:
                dt_ms = (time.perf_counter() - t0) * 1000.0
                cur_ts = self._now_ms() if now_ms is None else int(now_ms)
                err_txt = f"{type(exc).__name__}: {exc}"
                self._mark_failure(
                    target,
                    status_code=503,
                    error=err_txt,
                    headers={},
                    now_ms=cur_ts,
                )
                records.append(
                    FailoverAttemptRecord(
                        target_name=target.name,
                        resolved_model=resolved_model,
                        status_code=503,
                        succeeded=False,
                        retried=not is_last,
                        first_byte_sent=False,
                        elapsed_ms=dt_ms,
                        error=scrub_secrets(err_txt)[:240],
                    )
                )
                last_status = 503
                continue

            dt_ms = (time.perf_counter() - t0) * 1000.0
            last_val = resp.value
            last_status = resp.status_code

            if 200 <= resp.status_code < 300:
                self._mark_success(target.name, resp.status_code)
                records.append(
                    FailoverAttemptRecord(
                        target_name=target.name,
                        resolved_model=resolved_model,
                        status_code=resp.status_code,
                        succeeded=True,
                        retried=False,
                        first_byte_sent=resp.first_byte_sent,
                        elapsed_ms=dt_ms,
                        error=None,
                    )
                )
                return FailoverExecutionResult(
                    ok=True,
                    value=resp.value,
                    selected_target=target.name,
                    resolved_model=resolved_model,
                    failover_used=idx > 0,
                    final_status_code=resp.status_code,
                    attempts=tuple(records),
                    skipped_failover_reason=skip_reason,
                    total_ms=(time.perf_counter() - t_start) * 1000.0,
                )

            # Invariant 3: NEVER retry after first byte has been emitted.
            if resp.first_byte_sent:
                records.append(
                    FailoverAttemptRecord(
                        target_name=target.name,
                        resolved_model=resolved_model,
                        status_code=resp.status_code,
                        succeeded=False,
                        retried=False,
                        first_byte_sent=True,
                        elapsed_ms=dt_ms,
                        error=scrub_secrets(resp.error or "mid_stream_error")[:240],
                    )
                )
                return FailoverExecutionResult(
                    ok=False,
                    value=resp.value,
                    selected_target=target.name,
                    resolved_model=resolved_model,
                    failover_used=idx > 0,
                    final_status_code=resp.status_code,
                    attempts=tuple(records),
                    skipped_failover_reason="mid_stream_abort_no_retry",
                    total_ms=(time.perf_counter() - t_start) * 1000.0,
                )

            retryable = resp.status_code in self._cfg.retryable_statuses
            if retryable:
                cur_ts = self._now_ms() if now_ms is None else int(now_ms)
                self._mark_failure(
                    target,
                    status_code=resp.status_code,
                    error=resp.error or f"HTTP {resp.status_code}",
                    headers=resp.headers,
                    now_ms=cur_ts,
                )
            records.append(
                FailoverAttemptRecord(
                    target_name=target.name,
                    resolved_model=resolved_model,
                    status_code=resp.status_code,
                    succeeded=False,
                    retried=retryable and not is_last,
                    first_byte_sent=False,
                    elapsed_ms=dt_ms,
                    error=scrub_secrets(resp.error or "")[:240] or None,
                )
            )
            if not retryable:
                return FailoverExecutionResult(
                    ok=False,
                    value=resp.value,
                    selected_target=target.name,
                    resolved_model=resolved_model,
                    failover_used=idx > 0,
                    final_status_code=resp.status_code,
                    attempts=tuple(records),
                    skipped_failover_reason="non_retryable_status",
                    total_ms=(time.perf_counter() - t_start) * 1000.0,
                )

        return FailoverExecutionResult(
            ok=False,
            value=last_val,
            selected_target=last_target,
            resolved_model=last_model,
            failover_used=len(records) > 1,
            final_status_code=last_status,
            attempts=tuple(records),
            skipped_failover_reason=skip_reason or "all_targets_exhausted",
            total_ms=(time.perf_counter() - t_start) * 1000.0,
        )

    def health_snapshot(
        self,
        *,
        now_ms: int | None = None,
    ) -> dict[str, TargetHealth]:
        ts = self._now_ms() if now_ms is None else int(now_ms)
        with self._lock:
            return {
                name: TargetHealth(
                    name=name,
                    healthy=st.cooldown_until_ms <= ts,
                    consecutive_failures=st.consecutive_failures,
                    cooldown_until_ms=st.cooldown_until_ms,
                    total_requests=st.total_requests,
                    total_failures=st.total_failures,
                    last_status=st.last_status,
                    last_error=st.last_error,
                )
                for name, st in self._health.items()
            }

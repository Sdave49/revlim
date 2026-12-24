"""Non-blocking telemetry fan-out, schema-compliant envelopes, and bounded RAM TraceStore."""

from __future__ import annotations

import asyncio
import contextlib
import json
import math
import time
from collections import deque
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from revlim.config import SENSITIVE_HEADERS, RevLimSettings
from revlim.detector import StepEvaluation, build_fail_open_metrics
from revlim.proxy.capabilities import CapabilityMode, ProviderKind
from revlim.proxy.security import scrub_text_with_secrets

SCHEMA_VERSION = "2.0.0"


def now_ms() -> int:
    """Return current non-negative Unix timestamp in milliseconds."""
    return max(0, int(time.time() * 1000))


def _scrub_value(
    value: Any,
    settings: RevLimSettings,
    *,
    extra_secrets: Iterable[str] = (),
) -> Any:
    """Recursively scrub secrets and strip sensitive header keys from nested objects."""
    if isinstance(value, str):
        return scrub_text_with_secrets(value, settings, extra_secrets=extra_secrets)
    if isinstance(value, Mapping):
        cleaned: dict[str, Any] = {}
        for k, v in value.items():
            key_str = str(k)
            if key_str.lower() in SENSITIVE_HEADERS:
                cleaned[key_str] = "[REDACTED]"
            else:
                cleaned[key_str] = _scrub_value(v, settings, extra_secrets=extra_secrets)
        return cleaned
    if isinstance(value, list):
        return [_scrub_value(item, settings, extra_secrets=extra_secrets) for item in value]
    if isinstance(value, tuple):
        return [_scrub_value(item, settings, extra_secrets=extra_secrets) for item in value]
    return value


def build_envelope(
    *,
    event_type: str,
    request_id: str,
    payload: Mapping[str, Any],
    timestamp_ms: int | None = None,
) -> dict[str, Any]:
    """Build a root telemetry envelope conforming strictly to docs/TELEMETRY_SCHEMA.json."""
    return {
        "schema_version": SCHEMA_VERSION,
        "event_type": event_type,
        "request_id": request_id or "unknown",
        "timestamp_ms": now_ms() if timestamp_ms is None else max(0, int(timestamp_ms)),
        "payload": dict(payload),
    }


def build_session_status_envelope(
    *,
    settings: RevLimSettings,
    embedder_backend: str,
    capability_mode: CapabilityMode = CapabilityMode.FULL_ACTIVE,
) -> dict[str, Any]:
    """Build a schema-valid session_status telemetry envelope."""
    return build_envelope(
        event_type="session_status",
        request_id="session",
        payload={
            "bind": f"{settings.host}:{settings.port}",
            "mode": settings.mode,
            "capability_mode": str(capability_mode),
            "embedder_backend": embedder_backend,
            "offline_tier0": settings.offline_tier0,
            "demo_mode": False,
        },
    )


def build_request_started_envelope(
    *,
    request_id: str,
    model: str,
    provider: ProviderKind,
    capability_mode: CapabilityMode,
    proxy_mode: str,
    stream_requested: bool,
    stream_upgraded: bool,
    tools_present: bool,
    settings: RevLimSettings,
    extra_secrets: Iterable[str] = (),
) -> dict[str, Any]:
    """Build a schema-valid request_started telemetry envelope without secrets."""
    return build_envelope(
        event_type="request_started",
        request_id=request_id,
        payload={
            "model": scrub_text_with_secrets(model, settings, extra_secrets=extra_secrets),
            "provider": str(provider),
            "capability_mode": str(capability_mode),
            "proxy_mode": proxy_mode,
            "stream_requested": bool(stream_requested),
            "stream_upgraded": bool(stream_upgraded),
            "tools_present": bool(tools_present),
        },
    )


def build_step_envelope(
    *,
    request_id: str,
    evaluation: StepEvaluation,
) -> dict[str, Any]:
    """Build a schema-valid step_evaluated/pivot_protected/exit_triggered/fail_open envelope."""
    return evaluation.to_telemetry_envelope(request_id=request_id, timestamp_ms=now_ms())


def build_proxy_fail_open_envelope(
    *,
    request_id: str,
    step_index: int,
    char_count: int,
    est_tokens_total: int,
    provisional_answer_seen: bool = False,
    eval_ms: float = 0.0,
) -> dict[str, Any]:
    """Build a fail_open envelope whose payload strictly matches $defs.step_metrics."""
    safe_eval_ms = max(0.0, float(eval_ms)) if math.isfinite(eval_ms) else 0.0
    metrics = build_fail_open_metrics(
        step_index=step_index,
        char_count=char_count,
        est_tokens_total=est_tokens_total,
        eval_ms=round(safe_eval_ms, 6),
        provisional_answer_seen=provisional_answer_seen,
    )
    return build_envelope(
        event_type="fail_open",
        request_id=request_id,
        payload=metrics.to_dict(),
    )


def build_stream_complete_envelope(
    *,
    request_id: str,
    outcome: str,
    capability_mode: CapabilityMode,
    proxy_mode: str,
    intervened: bool,
    exit_decision: str | None,
    fail_open_reason: str | None,
    headroom_blocked: bool,
    steps_evaluated: int,
    est_reasoning_tokens: int,
    call2_attempts: int,
    finish_reason: str | None,
    usage: Mapping[str, Any] | None,
    settings: RevLimSettings,
    extra_secrets: Iterable[str] = (),
    usage_ledger: Mapping[str, Any] | None = None,
    policy_decision: Mapping[str, Any] | None = None,
    intervention_stage: Mapping[str, Any] | None = None,
    segmenter_delay: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a schema-valid stream_complete telemetry envelope."""
    clean_reason = (
        scrub_text_with_secrets(fail_open_reason, settings, extra_secrets=extra_secrets)
        if fail_open_reason
        else None
    )
    return build_envelope(
        event_type="stream_complete",
        request_id=request_id,
        payload={
            "outcome": outcome,
            "capability_mode": str(capability_mode),
            "proxy_mode": proxy_mode,
            "intervened": bool(intervened),
            "exit_decision": exit_decision,
            "fail_open_reason": clean_reason,
            "headroom_blocked": bool(headroom_blocked),
            "steps_evaluated": max(0, int(steps_evaluated)),
            "est_reasoning_tokens": max(0, int(est_reasoning_tokens)),
            "call2_attempts": max(0, int(call2_attempts)),
            "finish_reason": finish_reason,
            "usage": (
                _scrub_value(dict(usage), settings, extra_secrets=extra_secrets)
                if usage is not None
                else None
            ),
            **(
                {
                    "usage_ledger": _scrub_value(
                        dict(usage_ledger), settings, extra_secrets=extra_secrets
                    )
                }
                if usage_ledger is not None
                else {}
            ),
            **(
                {
                    "policy_decision": _scrub_value(
                        dict(policy_decision), settings, extra_secrets=extra_secrets
                    )
                }
                if policy_decision is not None
                else {}
            ),
            **(
                {
                    "intervention_stage": _scrub_value(
                        dict(intervention_stage), settings, extra_secrets=extra_secrets
                    )
                }
                if intervention_stage is not None
                else {}
            ),
            **(
                {
                    "segmenter_delay": _scrub_value(
                        dict(segmenter_delay), settings, extra_secrets=extra_secrets
                    )
                }
                if segmenter_delay is not None
                else {}
            ),
        },
    )


class TelemetryHub:
    """Bounded, non-blocking fan-out hub using asyncio.Queue(maxsize=64) + drop-oldest."""

    def __init__(self, *, queue_maxsize: int = 64, history_limit: int = 512) -> None:
        self._queue_maxsize = max(1, queue_maxsize)
        self._subscribers: set[asyncio.Queue[dict[str, Any]]] = set()
        self._recent_events: deque[dict[str, Any]] = deque(maxlen=max(1, history_limit))

    @property
    def subscriber_count(self) -> int:
        """Return number of currently registered subscriber queues."""
        return len(self._subscribers)

    @property
    def recent_events(self) -> list[dict[str, Any]]:
        """Return a snapshot list of recent emitted telemetry envelopes."""
        return list(self._recent_events)

    def subscribe(self) -> asyncio.Queue[dict[str, Any]]:
        """Register a bounded subscriber queue."""
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=self._queue_maxsize)
        self._subscribers.add(queue)
        return queue

    def unsubscribe(self, queue: asyncio.Queue[dict[str, Any]]) -> None:
        """Remove a subscriber queue cleanly."""
        self._subscribers.discard(queue)

    def emit(self, envelope: dict[str, Any]) -> None:
        """Emit an event synchronously without ever awaiting or stalling callers."""
        self._recent_events.append(envelope)
        for queue in tuple(self._subscribers):
            try:
                queue.put_nowait(envelope)
            except asyncio.QueueFull:
                with contextlib.suppress(asyncio.QueueEmpty):
                    queue.get_nowait()
                with contextlib.suppress(asyncio.QueueFull):
                    queue.put_nowait(envelope)


class TraceStore:
    """RAM-only bounded ring buffer (maxlen=100, 50 MB cap) with optional JSONL persistence."""

    def __init__(self, settings: RevLimSettings) -> None:
        self._settings = settings
        self._entries: deque[tuple[int, dict[str, Any]]] = deque()
        self._total_bytes: int = 0
        self.max_items = settings.trace_max_items
        self.max_bytes = settings.trace_max_bytes
        self.record_traces = settings.record_traces
        self.trace_file: Path = settings.trace_dir / "revlim_traces.jsonl"

    @property
    def total_bytes(self) -> int:
        """Return total tracked UTF-8 byte size currently held in RAM."""
        return self._total_bytes

    def __len__(self) -> int:
        return len(self._entries)

    def list_traces(self) -> list[dict[str, Any]]:
        """Return scrubbed traces currently in RAM from oldest to newest."""
        return [entry for _, entry in self._entries]

    def add(self, trace: Mapping[str, Any], *, extra_secrets: Iterable[str] = ()) -> None:
        """Scrub, bound to 100 items / 50 MB RAM, and persist only when record_traces=True."""
        scrubbed = _scrub_value(dict(trace), self._settings, extra_secrets=extra_secrets)
        serialized = json.dumps(scrubbed, ensure_ascii=False)
        entry_bytes = len(serialized.encode("utf-8"))

        if entry_bytes > self.max_bytes:
            trimmed = {
                "request_id": scrubbed.get("request_id", "unknown"),
                "outcome": scrubbed.get("outcome", "truncated"),
                "truncated_for_ram_cap": True,
            }
            serialized = json.dumps(trimmed, ensure_ascii=False)
            entry_bytes = len(serialized.encode("utf-8"))
            scrubbed = trimmed
            if entry_bytes > self.max_bytes:
                return

        while self._entries and (
            len(self._entries) >= self.max_items
            or self._total_bytes + entry_bytes > self.max_bytes
        ):
            evicted_bytes, _ = self._entries.popleft()
            self._total_bytes = max(0, self._total_bytes - evicted_bytes)

        self._entries.append((entry_bytes, scrubbed))
        self._total_bytes += entry_bytes

        if self.record_traces:
            self.trace_file.parent.mkdir(parents=True, exist_ok=True)
            with self.trace_file.open("a", encoding="utf-8") as handle:
                handle.write(serialized + "\n")

"""Dual-mode streaming and non-streaming proxy orchestrator with strict fail-open."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import time
import uuid
from collections.abc import AsyncIterator, Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import anyio
import httpx
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.types import Receive, Scope, Send

from revlim.config import RevLimSettings
from revlim.core.usage import aggregate_logical_usage
from revlim.detector import DetectorConfig, Embedder, RevLimDetector, StepDecision
from revlim.detector.breakeven import BreakEvenInput, evaluate_call2_breakeven
from revlim.detector.policy import (
    CalibrationProfileRegistry,
    InterventionPolicyMode,
    PolicyEvaluationInput,
    SignalDriftMonitor,
    TraceFormatProfile,
    classify_trace_profile,
    evaluate_intervention_policy,
)
from revlim.proxy.adapters import ProviderAdapter, _merge_usage, get_adapter, request_has_tools
from revlim.proxy.capabilities import (
    CapabilityDecision,
    CapabilityMode,
    ProviderKind,
    classify_capability,
    detect_provider,
)
from revlim.proxy.providers import infer_upstream_base_url, join_provider_url
from revlim.proxy.security import (
    UpstreamSecurityError,
    extract_caller_secrets,
    sanitize_error_detail,
    strip_hop_by_hop_headers,
    validate_upstream_url,
)
from revlim.proxy.sse import IncrementalSSEParser, SSEFrame, StreamReassembler
from revlim.proxy.telemetry import (
    TelemetryHub,
    TraceStore,
    build_proxy_fail_open_envelope,
    build_request_started_envelope,
    build_step_envelope,
    build_stream_complete_envelope,
)

logger = logging.getLogger("revlim.proxy")

_SWALLOWED_CLOSE_ERRORS = (
    ConnectionResetError,
    BrokenPipeError,
    httpx.RemoteProtocolError,
    httpx.ReadError,
    httpx.CloseError,
)
_CLEANUP_SHIELD_TIMEOUT_S = 2.0
_JSON_STRIP_HEADERS = ("content-type", "content-length", "content-encoding", "transfer-encoding")
_STREAM_STRIP_HEADERS = ("content-encoding", "content-length", "transfer-encoding")


async def _safe_close_response(resp: httpx.Response | None) -> None:
    """Close upstream httpx.Response while swallowing benign abort/WinError 10054 errors."""
    if resp is None:
        return
    try:
        await resp.aclose()
    except _SWALLOWED_CLOSE_ERRORS:
        return
    except OSError:
        return


def _join_chat_completions_url(base_url: str) -> str:
    """Join a validated base URL with chat/completions without double-/v1 bugs."""
    return join_provider_url(base_url, "v1/chat/completions")


def _build_synthetic_chunk_bytes(
    *,
    chunk_id: str,
    created: int,
    model: str,
    delta: Mapping[str, Any],
    finish_reason: str | None = None,
    usage: Mapping[str, Any] | None = None,
) -> bytes:
    payload: dict[str, Any] = {
        "id": chunk_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [
            {
                "index": 0,
                "delta": dict(delta),
                "finish_reason": finish_reason,
            }
        ],
    }
    if usage is not None:
        payload["usage"] = dict(usage)
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode()


@dataclass(slots=True)
class _RequestLifecycle:
    """Per-request mutable lifecycle state guaranteeing idempotent, shielded cleanup."""

    orchestrator: ProxyOrchestrator
    request_id: str
    capability: CapabilityDecision
    proxy_mode: str
    detector: RevLimDetector
    recorded_events: list[dict[str, Any]]
    extra_secrets: tuple[str, ...]
    call1_resp: httpx.Response | None = None
    call2_resp: httpx.Response | None = None
    intervened: bool = False
    exit_decision: str | None = None
    fail_open_reason: str | None = None
    headroom_blocked: bool = False
    call2_attempts: int = 0
    finish_reason: str | None = None
    usage: dict[str, Any] | None = None
    call1_usage_raw: dict[str, Any] | None = None
    call2_usage_raw: dict[str, Any] | None = None
    retry_usages_raw: list[dict[str, Any]] = field(default_factory=list)
    usage_ledger: dict[str, Any] | None = None
    policy_decision: dict[str, Any] | None = None
    intervention_stage: dict[str, Any] | None = None
    outcome: str = "completed"
    completed_normally: bool = False
    active_decremented: bool = False
    finalized: bool = False

    async def close_call1(self) -> None:
        """Close Call-1 upstream response at most once."""
        resp = self.call1_resp
        if resp is not None:
            self.call1_resp = None
            await _safe_close_response(resp)

    async def close_call2(self) -> None:
        """Close Call-2 upstream response at most once."""
        resp = self.call2_resp
        if resp is not None:
            self.call2_resp = None
            await _safe_close_response(resp)

    def finalize_once(self) -> None:
        """Emit stream_complete, record scrubbed trace, and decrement active_requests once."""
        try:
            if not self.finalized:
                self.finalized = True
                c1_raw = (
                    self.call1_usage_raw
                    if self.call1_usage_raw is not None
                    else (None if self.intervened else self.usage)
                )
                ledger = aggregate_logical_usage(
                    c1_raw,
                    self.call2_usage_raw,
                    retries=self.retry_usages_raw,
                    est_call1_reasoning_tokens=self.detector.est_tokens_total,
                    call1_aborted=self.intervened,
                )
                self.usage_ledger = ledger.to_dict()
                seg_delay = self.detector.segmenter_delay_report()
                last_m = self.detector.last_metrics
                if last_m is not None:
                    self.orchestrator.drift_monitor.record(
                        self.capability.model,
                        phi_max=last_m.phi_max,
                        q_ratio=last_m.q_ratio,
                        identifier_novelty_ratio=last_m.identifier_novelty_ratio,
                    )
                complete_env = build_stream_complete_envelope(
                    request_id=self.request_id,
                    outcome=self.outcome,
                    capability_mode=self.capability.capability_mode,
                    proxy_mode=self.proxy_mode,
                    intervened=self.intervened,
                    exit_decision=self.exit_decision,
                    fail_open_reason=self.fail_open_reason,
                    headroom_blocked=self.headroom_blocked,
                    steps_evaluated=self.detector.completed_steps,
                    est_reasoning_tokens=self.detector.est_tokens_total,
                    call2_attempts=self.call2_attempts,
                    finish_reason=self.finish_reason,
                    usage=self.usage,
                    usage_ledger=self.usage_ledger,
                    policy_decision=self.policy_decision,
                    intervention_stage=self.intervention_stage,
                    segmenter_delay=seg_delay,
                    settings=self.orchestrator.settings,
                    extra_secrets=self.extra_secrets,
                )
                self.orchestrator._emit_and_record(complete_env, self.recorded_events)
                self.orchestrator.trace_store.add(
                    {
                        "request_id": self.request_id,
                        "outcome": self.outcome,
                        "model": self.capability.model,
                        "provider": str(self.capability.provider),
                        "capability_mode": str(self.capability.capability_mode),
                        "proxy_mode": self.proxy_mode,
                        "intervened": self.intervened,
                        "exit_decision": self.exit_decision,
                        "steps_evaluated": self.detector.completed_steps,
                        "est_reasoning_tokens": self.detector.est_tokens_total,
                        "events": self.recorded_events,
                    },
                    extra_secrets=self.extra_secrets,
                )
        finally:
            if not self.active_decremented:
                self.active_decremented = True
                self.orchestrator.active_requests = max(
                    0, self.orchestrator.active_requests - 1
                )

    async def cleanup(self, *, outcome_on_incomplete: str = "client_disconnected") -> None:
        """Close open upstream streams and finalize request exactly once."""
        try:
            try:
                await self.close_call1()
            finally:
                await self.close_call2()
        finally:
            if not self.completed_normally and self.outcome == "completed":
                self.outcome = outcome_on_incomplete
            self.finalize_once()


class _ShieldedStreamingResponse(StreamingResponse):
    """StreamingResponse guaranteeing shielded generator + lifecycle cleanup on all ASGI paths."""

    def __init__(
        self,
        content: AsyncIterator[bytes],
        *,
        lifecycle: _RequestLifecycle,
        status_code: int = 200,
        headers: Mapping[str, str] | None = None,
        media_type: str | None = None,
    ) -> None:
        super().__init__(
            content,
            status_code=status_code,
            headers=headers,
            media_type=media_type,
            background=None,
        )
        self._lifecycle = lifecycle

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            with anyio.move_on_after(_CLEANUP_SHIELD_TIMEOUT_S, shield=True):
                aclose_fn = getattr(self.body_iterator, "aclose", None)
                if callable(aclose_fn):
                    with contextlib.suppress(RuntimeError):
                        await aclose_fn()
                await self._lifecycle.cleanup()


class ProxyOrchestrator:
    """Coordinates dual-mode detection, fail-open passthrough, active cut, and Call-2 stitching."""

    def __init__(
        self,
        *,
        settings: RevLimSettings,
        http_client: httpx.AsyncClient,
        embedder: Embedder,
        telemetry_hub: TelemetryHub,
        trace_store: TraceStore,
        detector_factory: Callable[[DetectorConfig, Embedder], RevLimDetector] | None = None,
    ) -> None:
        self.settings = settings
        self.http_client = http_client
        self.embedder = embedder
        self.telemetry_hub = telemetry_hub
        self.trace_store = trace_store
        self._detector_factory = detector_factory
        self.active_requests: int = 0
        self.calibration_registry = CalibrationProfileRegistry()
        self.drift_monitor = SignalDriftMonitor()

    def _create_detector(self, *, tools_present: bool) -> RevLimDetector:
        cfg = DetectorConfig(tools_present=tools_present)
        if self._detector_factory is not None:
            return self._detector_factory(cfg, self.embedder)
        return RevLimDetector(config=cfg, embedder=self.embedder)

    def _emit_and_record(self, envelope: dict[str, Any], events: list[dict[str, Any]]) -> None:
        self.telemetry_hub.emit(envelope)
        events.append(envelope)

    async def handle_chat_completions(
        self,
        *,
        payload: dict[str, Any],
        incoming_headers: Mapping[str, str],
        upstream_override: str | None = None,
        raw_body: bytes | None = None,
    ) -> JSONResponse | StreamingResponse:
        """Process /v1/chat/completions with pre-parsed JSON body."""
        request_id = f"req-{uuid.uuid4().hex[:16]}"
        extra_secrets = extract_caller_secrets(incoming_headers)
        raw_upstream = infer_upstream_base_url(
            headers=incoming_headers,
            settings=self.settings,
            model=str(payload.get("model") or ""),
            path="/v1/chat/completions",
            explicit_override=upstream_override,
        )

        try:
            validated_base = validate_upstream_url(raw_upstream, self.settings)
        except UpstreamSecurityError as exc:
            return JSONResponse(
                status_code=exc.status_code,
                content={
                    "detail": sanitize_error_detail(
                        str(exc), self.settings, extra_secrets=extra_secrets
                    )
                },
            )

        raw_mode = incoming_headers.get("x-revlim-mode", "").strip().lower()
        proxy_mode = raw_mode if raw_mode in ("observe", "active") else self.settings.mode

        model = str(payload.get("model") or "")
        provider = detect_provider(validated_base, incoming_headers)
        adapter = get_adapter(provider)
        capability = classify_capability(
            provider=provider,
            model=model,
            mode=proxy_mode,  # type: ignore[arg-type]
            request_payload=payload,
        )
        tools_present = request_has_tools(payload)
        stream_requested = bool(payload.get("stream", False))
        stream_upgraded = (
            (not stream_requested)
            and capability.allows_any_intervention
            and self.settings.allow_non_streaming_upgrade
        )

        target_url = _join_chat_completions_url(validated_base)
        upstream_headers = adapter.build_upstream_headers(incoming_headers, self.settings)
        upstream_payload = adapter.build_upstream_payload(
            payload,
            upgrade_to_stream=stream_upgraded,
        )

        self.active_requests += 1
        stream_handed_off = False
        recorded_events: list[dict[str, Any]] = []
        detector = self._create_detector(tools_present=tools_present)
        lifecycle = _RequestLifecycle(
            orchestrator=self,
            request_id=request_id,
            capability=capability,
            proxy_mode=proxy_mode,
            detector=detector,
            recorded_events=recorded_events,
            extra_secrets=extra_secrets,
        )

        try:
            self._emit_and_record(
                build_request_started_envelope(
                    request_id=request_id,
                    model=model,
                    provider=provider,
                    capability_mode=capability.capability_mode,
                    proxy_mode=proxy_mode,
                    stream_requested=stream_requested,
                    stream_upgraded=stream_upgraded,
                    tools_present=tools_present,
                    settings=self.settings,
                    extra_secrets=extra_secrets,
                ),
                recorded_events,
            )

            raw_forward_body: bytes | None = (
                raw_body
                if (
                    raw_body is not None
                    and not stream_upgraded
                    and upstream_payload == payload
                )
                else None
            )
            if raw_forward_body is not None and not any(
                k.lower() == "content-type" for k in upstream_headers
            ):
                upstream_headers = {**upstream_headers, "Content-Type": "application/json"}

            if not stream_requested and not stream_upgraded:
                return await self._handle_direct_non_streaming(
                    lifecycle=lifecycle,
                    target_url=target_url,
                    upstream_headers=upstream_headers,
                    upstream_payload=upstream_payload,
                    adapter=adapter,
                    raw_body=raw_forward_body,
                )

            try:
                if raw_forward_body is not None:
                    call1_req = self.http_client.build_request(
                        "POST",
                        target_url,
                        headers=upstream_headers,
                        content=raw_forward_body,
                    )
                else:
                    call1_req = self.http_client.build_request(
                        "POST",
                        target_url,
                        headers=upstream_headers,
                        json=upstream_payload,
                    )
                call1_resp = await self.http_client.send(call1_req, stream=True)
                lifecycle.call1_resp = call1_resp
            except asyncio.CancelledError:
                lifecycle.outcome = "client_disconnected"
                raise
            except (httpx.HTTPError, Exception) as exc:
                detail = sanitize_error_detail(
                    f"Upstream request failed: {exc}",
                    self.settings,
                    extra_secrets=extra_secrets,
                )
                lifecycle.outcome = "upstream_error"
                lifecycle.fail_open_reason = detail
                return JSONResponse(status_code=502, content={"detail": detail})

            if 300 <= call1_resp.status_code < 400:
                await lifecycle.close_call1()
                detail = "Upstream HTTP redirects are disallowed"
                lifecycle.outcome = "upstream_error"
                lifecycle.fail_open_reason = detail
                return JSONResponse(status_code=502, content={"detail": detail})

            if call1_resp.status_code >= 400:
                try:
                    err_bytes = await call1_resp.aread()
                except asyncio.CancelledError:
                    lifecycle.outcome = "client_disconnected"
                    raise
                except (httpx.HTTPError, Exception) as exc:
                    detail = sanitize_error_detail(
                        f"Upstream error read failed: {exc}",
                        self.settings,
                        extra_secrets=extra_secrets,
                    )
                    lifecycle.outcome = "upstream_error"
                    lifecycle.fail_open_reason = detail
                    return JSONResponse(status_code=502, content={"detail": detail})
                finally:
                    await lifecycle.close_call1()
                err_text = err_bytes.decode("utf-8", errors="replace")
                detail = sanitize_error_detail(
                    err_text or "Upstream error",
                    self.settings,
                    extra_secrets=extra_secrets,
                )
                lifecycle.outcome = "upstream_error"
                lifecycle.fail_open_reason = detail
                return JSONResponse(
                    status_code=call1_resp.status_code, content={"detail": detail}
                )

            content_type = call1_resp.headers.get("content-type", "").lower()
            if stream_upgraded and (
                "application/json" in content_type or "+json" in content_type
            ):
                return await self._consume_unexpected_json_response(
                    lifecycle=lifecycle,
                    resp=call1_resp,
                    adapter=adapter,
                )

            sse_stream = self._stream_and_orchestrate(
                lifecycle=lifecycle,
                target_url=target_url,
                upstream_headers=upstream_headers,
                original_payload=payload,
                adapter=adapter,
            )

            if not stream_requested:
                json_headers = strip_hop_by_hop_headers(
                    call1_resp.headers,
                    extra_strip=_JSON_STRIP_HEADERS,
                    strip_revlim_internal=False,
                )
                reassembler = StreamReassembler(
                    fallback_id=f"chatcmpl-revlim-{request_id[:16]}",
                    fallback_created=int(time.time()),
                    fallback_model=model,
                )
                try:
                    async for sse_bytes in sse_stream:
                        reassembler.feed_sse_bytes(sse_bytes)
                    reassembler.finish()
                except asyncio.CancelledError:
                    lifecycle.outcome = "client_disconnected"
                    raise
                finally:
                    with anyio.move_on_after(_CLEANUP_SHIELD_TIMEOUT_S, shield=True):
                        aclose_fn = getattr(sse_stream, "aclose", None)
                        if callable(aclose_fn):
                            with contextlib.suppress(RuntimeError):
                                await aclose_fn()
                        await lifecycle.cleanup()
                return JSONResponse(
                    content=reassembler.to_chat_completion(),
                    headers=json_headers,
                )

            stream_headers = strip_hop_by_hop_headers(
                call1_resp.headers,
                extra_strip=_STREAM_STRIP_HEADERS,
                strip_revlim_internal=False,
            )
            stream_headers["Content-Type"] = "text/event-stream; charset=utf-8"
            stream_headers.setdefault("Cache-Control", "no-cache")
            stream_handed_off = True
            return _ShieldedStreamingResponse(
                sse_stream,
                lifecycle=lifecycle,
                status_code=call1_resp.status_code,
                headers=stream_headers,
                media_type="text/event-stream",
            )
        finally:
            if not stream_handed_off:
                with anyio.move_on_after(_CLEANUP_SHIELD_TIMEOUT_S, shield=True):
                    await lifecycle.cleanup(outcome_on_incomplete="upstream_error")

    async def _handle_direct_non_streaming(
        self,
        *,
        lifecycle: _RequestLifecycle,
        target_url: str,
        upstream_headers: dict[str, str],
        upstream_payload: dict[str, Any],
        adapter: ProviderAdapter,
        raw_body: bytes | None = None,
    ) -> JSONResponse:
        try:
            if raw_body is not None:
                req = self.http_client.build_request(
                    "POST",
                    target_url,
                    headers=upstream_headers,
                    content=raw_body,
                )
            else:
                req = self.http_client.build_request(
                    "POST",
                    target_url,
                    headers=upstream_headers,
                    json=upstream_payload,
                )
            resp = await self.http_client.send(req, stream=True)
            lifecycle.call1_resp = resp
            if 300 <= resp.status_code < 400:
                detail = "Upstream HTTP redirects are disallowed"
                lifecycle.outcome = "upstream_error"
                lifecycle.fail_open_reason = detail
                return JSONResponse(status_code=502, content={"detail": detail})

            raw_body = await resp.aread()
            if resp.status_code >= 400:
                detail = sanitize_error_detail(
                    raw_body.decode("utf-8", errors="replace") or "Upstream error",
                    self.settings,
                    extra_secrets=lifecycle.extra_secrets,
                )
                lifecycle.outcome = "upstream_error"
                lifecycle.fail_open_reason = detail
                return JSONResponse(status_code=resp.status_code, content={"detail": detail})

            return self._finalize_json_response(
                lifecycle=lifecycle,
                raw_body=raw_body,
                status_code=resp.status_code,
                response_headers=resp.headers,
                adapter=adapter,
            )
        except asyncio.CancelledError:
            lifecycle.outcome = "client_disconnected"
            raise
        except (httpx.HTTPError, Exception) as exc:
            detail = sanitize_error_detail(
                f"Upstream request failed: {exc}",
                self.settings,
                extra_secrets=lifecycle.extra_secrets,
            )
            lifecycle.outcome = "upstream_error"
            lifecycle.fail_open_reason = detail
            return JSONResponse(status_code=502, content={"detail": detail})
        finally:
            with anyio.move_on_after(_CLEANUP_SHIELD_TIMEOUT_S, shield=True):
                await lifecycle.cleanup(outcome_on_incomplete="upstream_error")

    async def _consume_unexpected_json_response(
        self,
        *,
        lifecycle: _RequestLifecycle,
        resp: httpx.Response,
        adapter: ProviderAdapter,
    ) -> JSONResponse:
        try:
            raw_body = await resp.aread()
            return self._finalize_json_response(
                lifecycle=lifecycle,
                raw_body=raw_body,
                status_code=resp.status_code,
                response_headers=resp.headers,
                adapter=adapter,
            )
        except asyncio.CancelledError:
            lifecycle.outcome = "client_disconnected"
            raise
        except (httpx.HTTPError, Exception) as exc:
            detail = sanitize_error_detail(
                f"Upstream response read failed: {exc}",
                self.settings,
                extra_secrets=lifecycle.extra_secrets,
            )
            lifecycle.outcome = "upstream_error"
            lifecycle.fail_open_reason = detail
            return JSONResponse(status_code=502, content={"detail": detail})
        finally:
            with anyio.move_on_after(_CLEANUP_SHIELD_TIMEOUT_S, shield=True):
                await lifecycle.cleanup(outcome_on_incomplete="upstream_error")

    def _finalize_json_response(
        self,
        *,
        lifecycle: _RequestLifecycle,
        raw_body: bytes,
        status_code: int,
        response_headers: Mapping[str, str],
        adapter: ProviderAdapter,
    ) -> JSONResponse:
        text = raw_body.decode("utf-8", errors="replace")
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            lifecycle.outcome = "fail_open"
            lifecycle.fail_open_reason = "invalid_non_streaming_json"
            lifecycle.completed_normally = True
            lifecycle.finalize_once()
            return JSONResponse(
                status_code=502,
                content={"detail": "Upstream returned invalid JSON response"},
            )

        if not isinstance(parsed, dict):
            lifecycle.outcome = "fail_open"
            lifecycle.fail_open_reason = "non_object_non_streaming_json"
            lifecycle.completed_normally = True
            lifecycle.finalize_once()
            return JSONResponse(
                status_code=502,
                content={"detail": "Upstream returned non-object JSON response"},
            )

        norm = adapter.extract_chunk(parsed)
        if norm.reasoning_text:
            eval_start = time.perf_counter()
            try:
                evaluations = [
                    *lifecycle.detector.process_text(norm.reasoning_text),
                    *lifecycle.detector.flush(),
                ]
            except Exception as exc:
                eval_ms = (time.perf_counter() - eval_start) * 1000.0
                lifecycle.outcome = "fail_open"
                lifecycle.fail_open_reason = f"detector_unexpected_error:{type(exc).__name__}"
                self._emit_and_record(
                    build_proxy_fail_open_envelope(
                        request_id=lifecycle.request_id,
                        step_index=lifecycle.detector.completed_steps,
                        char_count=len(norm.reasoning_text),
                        est_tokens_total=lifecycle.detector.est_tokens_total,
                        provisional_answer_seen=lifecycle.detector.provisional_answer_seen,
                        eval_ms=eval_ms,
                    ),
                    lifecycle.recorded_events,
                )
            else:
                for ev in evaluations:
                    self._emit_and_record(
                        build_step_envelope(request_id=lifecycle.request_id, evaluation=ev),
                        lifecycle.recorded_events,
                    )
                    if ev.should_exit and lifecycle.exit_decision is None:
                        lifecycle.exit_decision = str(ev.metrics.decision)
                        lifecycle.outcome = "observe_exit"

        clean_headers = strip_hop_by_hop_headers(
            response_headers,
            extra_strip=_JSON_STRIP_HEADERS,
            strip_revlim_internal=False,
        )
        lifecycle.finish_reason = norm.finish_reason
        lifecycle.usage = norm.usage
        lifecycle.completed_normally = True
        lifecycle.finalize_once()
        return JSONResponse(status_code=status_code, content=parsed, headers=clean_headers)

    async def _stream_and_orchestrate(
        self,
        *,
        lifecycle: _RequestLifecycle,
        target_url: str,
        upstream_headers: dict[str, str],
        original_payload: dict[str, Any],
        adapter: ProviderAdapter,
    ) -> AsyncIterator[bytes]:
        call1_resp = lifecycle.call1_resp
        assert call1_resp is not None
        call1_headers = call1_resp.headers
        detector = lifecycle.detector
        recorded_events = lifecycle.recorded_events
        request_id = lifecycle.request_id
        proxy_mode = lifecycle.proxy_mode

        parser = IncrementalSSEParser()

        state = "INIT"
        disarmed = False
        passthrough_only = False
        inline_think_active = False
        inline_think_tail = ""
        init_lookahead_text = ""
        init_lookahead_frames: list[bytes] = []
        reasoning_chunks: list[str] = []
        reasoning_char_total = 0
        max_retained_reasoning = self.settings.call2_max_reasoning_chars * 2

        call1_started_at = time.perf_counter()
        call1_wall_ms: float | None = None
        cancel_ms: float | None = None
        call1_id: str | None = None
        call1_created: int | None = None
        call1_model: str = str(original_payload.get("model") or "")
        call1_usage: dict[str, Any] | None = None
        active_capability = lifecycle.capability

        def can_intervene_for(decision: StepDecision) -> bool:
            if disarmed or proxy_mode != "active":
                return False
            if decision == StepDecision.CONVERGED_EXIT:
                return active_capability.can_intervene_converged
            if decision == StepDecision.LOOP_BREAKER_EXIT:
                return active_capability.can_intervene_loop_breaker
            return False

        def record_reasoning_for_call2(text: str) -> None:
            nonlocal reasoning_char_total
            if not text:
                return
            reasoning_chunks.append(text)
            reasoning_char_total += len(text)
            while reasoning_char_total > max_retained_reasoning and len(reasoning_chunks) > 1:
                removed = reasoning_chunks.pop(0)
                reasoning_char_total -= len(removed)

        def latch_proxy_fail_open(*, reason: str, char_count: int, start_t: float) -> None:
            nonlocal passthrough_only
            eval_ms = (time.perf_counter() - start_t) * 1000.0
            passthrough_only = True
            lifecycle.fail_open_reason = reason
            lifecycle.outcome = "fail_open"
            self._emit_and_record(
                build_proxy_fail_open_envelope(
                    request_id=request_id,
                    step_index=detector.completed_steps,
                    char_count=char_count,
                    est_tokens_total=detector.est_tokens_total,
                    provisional_answer_seen=detector.provisional_answer_seen,
                    eval_ms=eval_ms,
                ),
                recorded_events,
            )

        def evaluate_reasoning(text: str, *, allow_exit: bool) -> StepDecision | None:
            nonlocal passthrough_only
            if not text:
                return None
            record_reasoning_for_call2(text)
            eval_start = time.perf_counter()
            try:
                evals = detector.process_text(text)
            except Exception as exc:
                latch_proxy_fail_open(
                    reason=f"detector_unexpected_error:{type(exc).__name__}",
                    char_count=len(text),
                    start_t=eval_start,
                )
                return None
            for ev in evals:
                self._emit_and_record(
                    build_step_envelope(request_id=request_id, evaluation=ev),
                    recorded_events,
                )
            if detector.passthrough_only:
                passthrough_only = True
                lifecycle.fail_open_reason = (
                    evals[-1].fail_open_reason if evals else None
                ) or "detector_fail_open"
                lifecycle.outcome = "fail_open"
                return None
            for ev in evals:
                if ev.should_exit:
                    if allow_exit and can_intervene_for(ev.metrics.decision):
                        return ev.metrics.decision
                    if lifecycle.exit_decision is None:
                        lifecycle.exit_decision = str(ev.metrics.decision)
                        if lifecycle.outcome == "completed":
                            lifecycle.outcome = "observe_exit"
            return None

        def flush_detector_safely() -> None:
            if passthrough_only or detector.passthrough_only:
                return
            flush_start = time.perf_counter()
            try:
                flushed = detector.flush()
            except Exception as exc:
                latch_proxy_fail_open(
                    reason=f"detector_flush_error:{type(exc).__name__}",
                    char_count=0,
                    start_t=flush_start,
                )
                return
            for ev in flushed:
                self._emit_and_record(
                    build_step_envelope(request_id=request_id, evaluation=ev),
                    recorded_events,
                )
            if detector.passthrough_only:
                lifecycle.fail_open_reason = (
                    flushed[-1].fail_open_reason if flushed else None
                ) or "detector_fail_open"
                lifecycle.outcome = "fail_open"

        def process_sse_frame(
            frame: SSEFrame,
            *,
            allow_exit: bool,
            frame_start: float,
        ) -> tuple[list[bytes], bool, StepDecision | None]:
            nonlocal state, disarmed, inline_think_active, inline_think_tail
            nonlocal init_lookahead_text, call1_id, call1_created, call1_model
            nonlocal call1_usage, active_capability

            out: list[bytes] = []
            if frame.kind in ("comment", "empty"):
                if state == "INIT" and init_lookahead_frames:
                    init_lookahead_frames.append(frame.raw_bytes)
                else:
                    out.append(frame.raw_bytes)
                return out, False, None

            if frame.kind == "malformed":
                latch_proxy_fail_open(
                    reason=frame.error or "malformed_upstream_frame",
                    char_count=len(frame.raw_bytes),
                    start_t=frame_start,
                )
                if init_lookahead_frames:
                    out.append(b"".join(init_lookahead_frames))
                    init_lookahead_frames.clear()
                out.append(frame.raw_bytes)
                trailing = parser.take_remaining_chunk_bytes()
                if trailing:
                    out.append(trailing)
                return out, True, None

            if frame.kind == "done":
                if init_lookahead_frames:
                    out.append(b"".join(init_lookahead_frames))
                    init_lookahead_frames.clear()
                if state == "THINKING":
                    if inline_think_tail:
                        evaluate_reasoning(inline_think_tail, allow_exit=False)
                        inline_think_tail = ""
                    flush_detector_safely()
                state = "DONE"
                out.append(frame.raw_bytes)
                return out, True, None

            payload = frame.payload or {}
            norm = adapter.extract_chunk(payload)

            if call1_id is None and norm.chunk_id:
                call1_id = norm.chunk_id
            if call1_created is None and norm.created is not None:
                call1_created = norm.created
            if norm.model:
                call1_model = norm.model
            if norm.usage is not None:
                call1_usage = norm.usage
                lifecycle.call1_usage_raw = copy_usage_or_none(norm.usage)
                lifecycle.usage = norm.usage
            if norm.finish_reason is not None:
                lifecycle.finish_reason = norm.finish_reason

            if (
                norm.has_encrypted_reasoning
                and active_capability.capability_mode != CapabilityMode.WATCHDOG_ONLY
            ):
                active_capability = CapabilityDecision(
                    provider=active_capability.provider,
                    model=active_capability.model,
                    capability_mode=CapabilityMode.WATCHDOG_ONLY,
                    can_intervene_converged=False,
                    can_intervene_loop_breaker=False,
                    reason="encrypted_reasoning_detected",
                )
                lifecycle.capability = active_capability
                disarmed = True

            if state == "ANSWERING_OR_TOOLING":
                out.append(frame.raw_bytes)
                return out, False, None

            prev_state = state
            reasoning_to_eval = ""
            if state == "INIT":
                if norm.has_tool_calls:
                    if init_lookahead_frames:
                        out.append(b"".join(init_lookahead_frames))
                        init_lookahead_frames.clear()
                    state = "ANSWERING_OR_TOOLING"
                    disarmed = True
                    out.append(frame.raw_bytes)
                    return out, False, None

                if norm.reasoning_text:
                    if init_lookahead_frames:
                        out.append(b"".join(init_lookahead_frames))
                        init_lookahead_frames.clear()
                    state = "THINKING"
                    if norm.content_text:
                        state = "ANSWERING_OR_TOOLING"
                        disarmed = True
                    if norm.finish_reason is not None:
                        disarmed = True
                    reasoning_to_eval = norm.reasoning_text
                    out.append(frame.raw_bytes)
                elif norm.content_text:
                    init_lookahead_frames.append(frame.raw_bytes)
                    init_lookahead_text += norm.content_text
                    stripped = init_lookahead_text.lstrip()
                    if stripped.startswith("<think>"):
                        state = "THINKING"
                        inline_think_active = True
                        out.append(b"".join(init_lookahead_frames))
                        init_lookahead_frames.clear()
                        after_open = stripped[len("<think>") :]
                        combined = inline_think_tail + after_open
                        close_idx = combined.find("</think>")
                        if close_idx != -1:
                            reasoning_to_eval = combined[:close_idx]
                            inline_think_tail = ""
                            inline_think_active = False
                            state = "ANSWERING_OR_TOOLING"
                            disarmed = True
                        elif len(combined) > 7:
                            reasoning_to_eval = combined[:-7]
                            inline_think_tail = combined[-7:]
                        else:
                            inline_think_tail = combined
                        if norm.finish_reason is not None:
                            disarmed = True
                    elif (
                        (stripped == "" and len(init_lookahead_text) < 32)
                        or (
                            stripped != ""
                            and "<think>".startswith(stripped)
                            and len(init_lookahead_text) < 32
                        )
                    ) and norm.finish_reason is None:
                        return out, False, None
                    else:
                        out.append(b"".join(init_lookahead_frames))
                        init_lookahead_frames.clear()
                        state = "ANSWERING_OR_TOOLING"
                        disarmed = True
                        return out, False, None
                else:
                    if init_lookahead_frames:
                        init_lookahead_frames.append(frame.raw_bytes)
                        if norm.finish_reason is not None:
                            out.append(b"".join(init_lookahead_frames))
                            init_lookahead_frames.clear()
                            state = "ANSWERING_OR_TOOLING"
                            disarmed = True
                    else:
                        out.append(frame.raw_bytes)
                    return out, False, None
            elif state == "THINKING":
                if inline_think_active:
                    if norm.has_tool_calls:
                        disarmed = True
                        state = "ANSWERING_OR_TOOLING"
                        inline_think_active = False
                        if inline_think_tail:
                            reasoning_to_eval = inline_think_tail
                            inline_think_tail = ""
                    elif norm.content_text:
                        combined = inline_think_tail + norm.content_text
                        close_idx = combined.find("</think>")
                        if close_idx != -1:
                            reasoning_to_eval = combined[:close_idx]
                            inline_think_tail = ""
                            inline_think_active = False
                            state = "ANSWERING_OR_TOOLING"
                            disarmed = True
                        elif len(combined) > 7:
                            reasoning_to_eval = combined[:-7]
                            inline_think_tail = combined[-7:]
                        else:
                            inline_think_tail = combined
                    if norm.reasoning_text:
                        reasoning_to_eval += norm.reasoning_text
                else:
                    if norm.has_tool_calls or norm.content_text:
                        disarmed = True
                        state = "ANSWERING_OR_TOOLING"
                    reasoning_to_eval = norm.reasoning_text

                if norm.finish_reason is not None:
                    disarmed = True
                out.append(frame.raw_bytes)

            triggered = evaluate_reasoning(
                reasoning_to_eval,
                allow_exit=allow_exit and not disarmed,
            )
            if (
                prev_state == "THINKING"
                and state != "THINKING"
                and triggered is None
                and not passthrough_only
            ):
                flush_detector_safely()
            if passthrough_only:
                trailing = parser.take_remaining_chunk_bytes()
                if trailing:
                    out.append(trailing)
                return out, True, None
            return out, False, triggered

        try:
            async for raw_chunk in call1_resp.aiter_bytes():
                if passthrough_only:
                    yield raw_chunk
                    continue

                for frame in parser.feed(raw_chunk):
                    frame_start = time.perf_counter()
                    out_chunks, stop_loop, triggered_decision = process_sse_frame(
                        frame,
                        allow_exit=True,
                        frame_start=frame_start,
                    )
                    for out_chunk in out_chunks:
                        yield out_chunk

                    if triggered_decision is not None:
                        if active_capability.capability_mode == CapabilityMode.GATED_ACTIVE:
                            headroom = adapter.parse_headroom(call1_headers)
                            if not headroom.allows_abort(
                                min_rpm=self.settings.openrouter_min_rpm_headroom,
                                min_rpd=self.settings.openrouter_min_rpd_headroom,
                            ):
                                lifecycle.headroom_blocked = True
                                disarmed = True
                                active_capability = CapabilityDecision(
                                    provider=active_capability.provider,
                                    model=active_capability.model,
                                    capability_mode=CapabilityMode.WATCHDOG_ONLY,
                                    can_intervene_converged=False,
                                    can_intervene_loop_breaker=False,
                                    reason="openrouter_headroom_exhausted",
                                )
                                lifecycle.capability = active_capability
                                if lifecycle.exit_decision is None:
                                    lifecycle.exit_decision = str(triggered_decision)
                                if lifecycle.outcome == "completed":
                                    lifecycle.outcome = "observe_exit"
                                continue

                        reasoning_text = "".join(reasoning_chunks)
                        r_prof = classify_trace_profile(reasoning_text)
                        msg_sample = _extract_messages_text_sample(original_payload)
                        m_prof = classify_trace_profile(msg_sample) if msg_sample else None
                        combined_inj = tuple(
                            dict.fromkeys(
                                r_prof.injection_matches
                                + (m_prof.injection_matches if m_prof is not None else ())
                            )
                        )
                        trace_prof = TraceFormatProfile(
                            language_family=r_prof.language_family,
                            non_latin_ratio=r_prof.non_latin_ratio,
                            accented_latin_ratio=r_prof.accented_latin_ratio,
                            code_heavy=r_prof.code_heavy,
                            json_heavy=r_prof.json_heavy,
                            symbolic_math_heavy=r_prof.symbolic_math_heavy,
                            outside_english_calibration=r_prof.outside_english_calibration,
                            prompt_injection_detected=bool(combined_inj),
                            injection_matches=combined_inj,
                        )
                        policy_mode_val = (
                            InterventionPolicyMode.OBSERVE
                            if proxy_mode == "observe"
                            else InterventionPolicyMode(self.settings.intervention_policy)
                        )
                        last_m = detector.last_metrics
                        est_prompt_tok = (
                            int(call1_usage.get("prompt_tokens") or 0)
                            if isinstance(call1_usage, Mapping)
                            else max(1, len(msg_sample) // 4)
                        )
                        native_providers = (
                            ProviderKind.VLLM,
                            ProviderKind.LLAMACPP,
                            ProviderKind.OLLAMA,
                        )
                        supports_native = active_capability.provider in native_providers
                        be_eval = evaluate_call2_breakeven(
                            BreakEvenInput(
                                model=call1_model or active_capability.model,
                                prompt_tokens=est_prompt_tok,
                                prefix_reasoning_tokens=detector.est_tokens_total,
                                expected_remaining_loop_tokens=max(
                                    200, detector.est_tokens_total
                                ),
                                supports_inplace_close=(
                                    policy_mode_val == InterventionPolicyMode.RUNTIME_NATIVE
                                    and supports_native
                                ),
                            )
                        )
                        cal_prof = self.calibration_registry.resolve(
                            call1_model or active_capability.model
                        )
                        drift_st = self.drift_monitor.check(
                            call1_model or active_capability.model,
                            profile=cal_prof,
                        )
                        cfg = self.settings
                        policy_dec = evaluate_intervention_policy(
                            PolicyEvaluationInput(
                                policy_mode=policy_mode_val,
                                candidate_decision=str(triggered_decision),
                                capability_allows_intervention=(
                                    active_capability.allows_any_intervention
                                ),
                                embedder_load_status=self.embedder.load_status,
                                phi_max=last_m.phi_max if last_m is not None else 0.0,
                                jaccard_max=last_m.jaccard_max if last_m is not None else 0.0,
                                q_ratio=last_m.q_ratio if last_m is not None else 1.0,
                                identifier_novelty_ratio=(
                                    last_m.identifier_novelty_ratio
                                    if last_m is not None
                                    else 0.0
                                ),
                                provisional_answer_seen=(
                                    last_m.provisional_answer_seen
                                    if last_m is not None
                                    else False
                                ),
                                reflection_hit=(
                                    last_m.reflection_hit if last_m is not None else False
                                ),
                                tools_present=detector.config.tools_present,
                                trace_profile=trace_prof,
                                breakeven_decision=(
                                    be_eval if cfg.enforce_breakeven_gate else None
                                ),
                                calibration_profile=cal_prof,
                                drift_status=drift_st,
                                abstain_on_fallback_backend=cfg.abstain_on_fallback_embedder,
                                abstain_on_uncalibrated_format=(
                                    cfg.abstain_on_uncalibrated_format
                                ),
                                require_verified_model_profile=(
                                    cfg.require_verified_model_profile
                                ),
                                supports_runtime_native=supports_native,
                            )
                        )
                        lifecycle.policy_decision = {
                            **policy_dec.to_dict(),
                            "breakeven_estimate": {
                                "allow": be_eval.allow,
                                "reason": be_eval.reason,
                                "net_saved_usd": round(be_eval.net_saved_usd, 8),
                                "net_saved_ms": round(be_eval.net_saved_ms, 2),
                                "enforced": cfg.enforce_breakeven_gate,
                            },
                        }
                        if not policy_dec.allow_intervention:
                            disarmed = True
                            lifecycle.exit_decision = str(triggered_decision)
                            lifecycle.fail_open_reason = policy_dec.abstain_reason
                            if lifecycle.outcome == "completed":
                                lifecycle.outcome = "abstained"
                            continue

                        lifecycle.intervened = True
                        lifecycle.exit_decision = str(triggered_decision)
                        lifecycle.outcome = "active_exit"
                        call1_wall_ms = (time.perf_counter() - call1_started_at) * 1000.0
                        cancel_start = time.perf_counter()
                        await lifecycle.close_call1()
                        cancel_ms = (time.perf_counter() - cancel_start) * 1000.0
                        break

                    if stop_loop:
                        break

                if lifecycle.intervened:
                    break

            if not lifecycle.intervened and not passthrough_only:
                for trailing_frame in parser.finish():
                    if passthrough_only:
                        yield trailing_frame.raw_bytes
                        continue
                    frame_start = time.perf_counter()
                    out_chunks, stop_loop, _ = process_sse_frame(
                        trailing_frame,
                        allow_exit=False,
                        frame_start=frame_start,
                    )
                    for out_chunk in out_chunks:
                        yield out_chunk
                    if stop_loop:
                        break
                if init_lookahead_frames:
                    yield b"".join(init_lookahead_frames)
                    init_lookahead_frames.clear()
                if state == "THINKING" and not passthrough_only:
                    if inline_think_tail:
                        evaluate_reasoning(inline_think_tail, allow_exit=False)
                        inline_think_tail = ""
                    flush_detector_safely()

            if lifecycle.intervened:
                resolved_id = call1_id or f"chatcmpl-revlim-{request_id[:16]}"
                resolved_created = (
                    call1_created if call1_created is not None else int(time.time())
                )
                est_c1_tokens = detector.est_tokens_total
                base_call1_usage = copy_usage_or_none(call1_usage)
                final_usage = base_call1_usage
                call2_saw_usage = False
                was_inline_think = inline_think_active
                call2_started_at = time.perf_counter()
                call2_first_token_at: float | None = None
                call2_output_chars = 0
                call2_relapse_chars = 0

                def rewrite_and_record_call2(raw_payload: Mapping[str, Any]) -> bytes:
                    nonlocal call2_finish_seen, final_usage, call2_saw_usage
                    nonlocal call2_first_token_at, call2_output_chars, call2_relapse_chars
                    raw_c2_norm = adapter.extract_chunk(raw_payload)
                    if raw_c2_norm.reasoning_text:
                        call2_relapse_chars += len(raw_c2_norm.reasoning_text)
                        if call2_first_token_at is None:
                            call2_first_token_at = time.perf_counter()
                    if raw_c2_norm.content_text:
                        if "<think>" in raw_c2_norm.content_text:
                            call2_relapse_chars += len(raw_c2_norm.content_text)
                        call2_output_chars += len(raw_c2_norm.content_text)
                        if call2_first_token_at is None:
                            call2_first_token_at = time.perf_counter()
                    if raw_c2_norm.usage is not None:
                        lifecycle.call2_usage_raw = copy_usage_or_none(raw_c2_norm.usage)
                    rewritten = adapter.rewrite_call2_chunk(
                        raw_payload,
                        call1_id=resolved_id,
                        call1_created=resolved_created,
                        call1_usage=base_call1_usage,
                        est_call1_reasoning_tokens=est_c1_tokens,
                    )
                    c2_norm = adapter.extract_chunk(rewritten)
                    if c2_norm.finish_reason is not None:
                        call2_finish_seen = True
                        lifecycle.finish_reason = c2_norm.finish_reason
                    if c2_norm.usage is not None:
                        final_usage = c2_norm.usage
                        lifecycle.usage = final_usage
                        call2_saw_usage = True
                    return f"data: {json.dumps(rewritten, ensure_ascii=False)}\n\n".encode()

                if was_inline_think:
                    yield _build_synthetic_chunk_bytes(
                        chunk_id=resolved_id,
                        created=resolved_created,
                        model=call1_model,
                        delta={"content": "</think>\n\n"},
                    )
                    inline_think_active = False

                call2_payload = adapter.build_call2_payload(
                    original_payload,
                    "".join(reasoning_chunks),
                    used_inline_think=was_inline_think,
                    max_reasoning_chars=self.settings.call2_max_reasoning_chars,
                )

                call2_emitted_done = False
                call2_finish_seen = False

                for attempt in range(self.settings.call2_max_retries + 1):
                    if attempt > 0 and lifecycle.call2_usage_raw is not None:
                        lifecycle.retry_usages_raw.append(lifecycle.call2_usage_raw)
                        lifecycle.call2_usage_raw = None
                    lifecycle.call2_attempts = attempt + 1
                    try:
                        c2_req = self.http_client.build_request(
                            "POST",
                            target_url,
                            headers=upstream_headers,
                            json=call2_payload,
                        )
                        c2_resp = await self.http_client.send(c2_req, stream=True)
                        lifecycle.call2_resp = c2_resp
                    except asyncio.CancelledError:
                        lifecycle.outcome = "client_disconnected"
                        raise
                    except (httpx.HTTPError, Exception) as exc:
                        logger.warning(
                            "Call-2 transport error: %s",
                            sanitize_error_detail(
                                exc, self.settings, extra_secrets=lifecycle.extra_secrets
                            ),
                        )
                        if attempt < self.settings.call2_max_retries:
                            if self.settings.call2_retry_backoff_s > 0:
                                await asyncio.sleep(
                                    self.settings.call2_retry_backoff_s * (2**attempt)
                                )
                            continue
                        break

                    if 300 <= c2_resp.status_code < 400:
                        await lifecycle.close_call2()
                        break

                    if adapter.should_retry_call2(
                        c2_resp.status_code,
                        attempt,
                        self.settings.call2_max_retries,
                    ):
                        await lifecycle.close_call2()
                        if self.settings.call2_retry_backoff_s > 0:
                            await asyncio.sleep(
                                self.settings.call2_retry_backoff_s * (2**attempt)
                            )
                        continue

                    if c2_resp.status_code >= 400:
                        await lifecycle.close_call2()
                        break

                    c2_parser = IncrementalSSEParser()
                    c2_error: str | None = None
                    try:
                        async for c2_bytes in c2_resp.aiter_bytes():
                            for c2_frame in c2_parser.feed(c2_bytes):
                                if c2_frame.kind in ("comment", "empty"):
                                    continue
                                if c2_frame.kind == "done":
                                    call2_emitted_done = True
                                    yield b"data: [DONE]\n\n"
                                    break
                                if c2_frame.kind == "malformed":
                                    c2_error = c2_frame.error or "malformed_call2_frame"
                                    break
                                c2_payload = c2_frame.payload or {}
                                yield rewrite_and_record_call2(c2_payload)
                            if call2_emitted_done or c2_error:
                                break
                    except asyncio.CancelledError:
                        lifecycle.outcome = "client_disconnected"
                        raise
                    except httpx.HTTPError as exc:
                        c2_error = sanitize_error_detail(
                            exc, self.settings, extra_secrets=lifecycle.extra_secrets
                        )

                    if c2_error is not None:
                        lifecycle.fail_open_reason = c2_error

                    if not call2_emitted_done and not c2_error:
                        for c2_tail in c2_parser.finish():
                            if c2_tail.kind == "done":
                                call2_emitted_done = True
                                yield b"data: [DONE]\n\n"
                            elif c2_tail.kind == "data" and c2_tail.payload is not None:
                                yield rewrite_and_record_call2(c2_tail.payload)
                    await lifecycle.close_call2()
                    break

                if not call2_finish_seen:
                    lifecycle.finish_reason = "stop"
                    if not call2_saw_usage:
                        final_usage = _merge_usage(
                            base_call1_usage,
                            None,
                            est_call1_reasoning_tokens=est_c1_tokens,
                            call1_aborted=True,
                        )
                        lifecycle.usage = final_usage
                    yield _build_synthetic_chunk_bytes(
                        chunk_id=resolved_id,
                        created=resolved_created,
                        model=call1_model,
                        delta={},
                        finish_reason="stop",
                        usage=final_usage,
                    )
                if not call2_emitted_done:
                    yield b"data: [DONE]\n\n"

                call2_wall_ms = (time.perf_counter() - call2_started_at) * 1000.0
                call2_ttft_ms = (
                    round((call2_first_token_at - call2_started_at) * 1000.0, 2)
                    if call2_first_token_at is not None
                    else None
                )
                relapsed = call2_relapse_chars > 0
                lifecycle.intervention_stage = {
                    "policy_mode": self.settings.intervention_policy,
                    "call1_est_reasoning_tokens": est_c1_tokens,
                    "call1_wall_ms": (
                        round(call1_wall_ms, 2) if call1_wall_ms is not None else None
                    ),
                    "cancel_ms": round(cancel_ms, 3) if cancel_ms is not None else None,
                    "call2_attempts": lifecycle.call2_attempts,
                    "call2_retries": max(0, lifecycle.call2_attempts - 1),
                    "call2_ttft_ms": call2_ttft_ms,
                    "call2_wall_ms": round(call2_wall_ms, 2),
                    "call2_output_chars": call2_output_chars,
                    "call2_relapse_chars": call2_relapse_chars,
                    "call2_reasoning_relapsed": relapsed,
                    "call2_concise_followed": (not relapsed) and (0 < call2_output_chars <= 1024),
                }

            lifecycle.completed_normally = True
        except asyncio.CancelledError:
            lifecycle.outcome = "client_disconnected"
            raise
        except httpx.HTTPError as exc:
            lifecycle.outcome = "upstream_error"
            lifecycle.fail_open_reason = sanitize_error_detail(
                exc, self.settings, extra_secrets=lifecycle.extra_secrets
            )
        finally:
            with anyio.move_on_after(_CLEANUP_SHIELD_TIMEOUT_S, shield=True):
                await lifecycle.cleanup()


def _extract_messages_text_sample(
    payload: Mapping[str, Any],
    *,
    max_chars: int = 8000,
) -> str:
    """Safely extract recent user/tool/system text for prompt-injection screening."""
    msgs = payload.get("messages")
    if not isinstance(msgs, list):
        return ""
    parts: list[str] = []
    total = 0
    for msg in msgs:
        if not isinstance(msg, Mapping):
            continue
        content = msg.get("content")
        if isinstance(content, str):
            text = content
        elif isinstance(content, list):
            chunks = [
                str(block.get("text") or "")
                for block in content
                if isinstance(block, Mapping) and isinstance(block.get("text"), str)
            ]
            text = "\n".join(chunks)
        else:
            continue
        if text:
            parts.append(text)
            total += len(text)
            if total >= max_chars:
                break
    joined = "\n".join(parts)
    return joined[-max_chars:] if len(joined) > max_chars else joined


def copy_usage_or_none(usage: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Return a shallow-copied usage mapping when present."""
    return dict(usage) if usage is not None else None

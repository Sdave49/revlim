"""Protocol-native proxy routes & Seatbelt stream tap for RevLim v2.0."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import time
from collections.abc import AsyncIterator, Mapping
from typing import Any

import httpx
from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from starlette.types import Receive, Scope, Send

from revlim.config import RevLimSettings, scrub_secrets
from revlim.core import ProtocolKind, ReceiptSummary
from revlim.detector.output_guard import OutputGuard
from revlim.proxy.providers import infer_upstream_base_url, join_provider_url
from revlim.proxy.seatbelt import PreflightResult, SeatbeltPipeline
from revlim.proxy.security import (
    UpstreamSecurityError,
    sanitize_error_detail,
    strip_hop_by_hop_headers,
    validate_upstream_url,
)
from revlim.proxy.sse import (
    build_anthropic_graceful_stop_sse,
    build_responses_graceful_stop_sse,
    extract_anthropic_thinking_delta,
    extract_chat_reasoning_delta,
    extract_responses_reasoning_delta,
)
from revlim.routing import AttemptResponse, FailoverTarget, MidStreamError

_LOG = logging.getLogger(__name__)
_STRIP_RESP_HEADERS: frozenset[str] = frozenset(
    {
        "content-encoding",
        "content-length",
        "transfer-encoding",
        "connection",
        "keep-alive",
    }
)
_PASSTHROUGH_ERROR_HEADERS: tuple[str, ...] = (
    "retry-after",
    "x-ratelimit-limit-requests",
    "x-ratelimit-remaining-requests",
    "x-ratelimit-reset-requests",
    "x-ratelimit-limit-tokens",
    "x-ratelimit-remaining-tokens",
    "x-ratelimit-reset-tokens",
    "request-id",
    "x-request-id",
)

VALID_RECEIPT_WINDOWS: tuple[str, ...] = (
    "1h",
    "today",
    "24h",
    "7d",
    "30d",
    "all_time",
)

_STRIP_REQ_HEADERS = frozenset(
    {
        "host",
        "content-length",
        "accept-encoding",
        "x-revlim-token",
        "x-revlim-upstream",
        "x-revlim-session",
        "x-revlim-provider",
        "x-revlim-mode",
    }
)


async def parse_json_object(request: Request) -> dict[str, Any]:
    """Read and validate a non-empty JSON object body before streaming starts."""
    raw_body = await request.body()
    if not raw_body:
        raise HTTPException(
            status_code=400, detail="Request body must not be empty"
        )
    try:
        payload = json.loads(raw_body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise HTTPException(
            status_code=400, detail="Invalid JSON request body"
        ) from exc
    if not isinstance(payload, dict):
        raise HTTPException(
            status_code=400, detail="Request body must be a JSON object"
        )
    return payload


def serialize_receipt_summary(summary: ReceiptSummary) -> dict[str, Any]:
    """Convert ReceiptSummary dataclass to a strict JSON-safe dict."""
    return {
        "window_label": summary.window_label,
        "requests_total": summary.requests_total,
        "shadow_requests": summary.shadow_requests,
        "active_requests": summary.active_requests,
        "actual_spend_usd": round(summary.actual_spend_usd, 6),
        "saved_usd": round(summary.saved_usd, 6),
        "shadow_would_save_usd": round(summary.shadow_would_save_usd, 6),
        "saved_tokens": summary.saved_tokens,
        "shadow_would_save_tokens": summary.shadow_would_save_tokens,
        "saved_ms": round(summary.saved_ms, 2),
        "shadow_would_save_ms": round(summary.shadow_would_save_ms, 2),
        "reasoning_loops_caught": summary.reasoning_loops_caught,
        "output_loops_caught": summary.output_loops_caught,
        "agent_doom_loops_caught": summary.agent_doom_loops_caught,
        "noise_chars_trimmed": summary.noise_chars_trimmed,
        "cache_hits": summary.cache_hits,
        "cache_busts": summary.cache_busts,
        "failovers": summary.failovers,
        "budget_blocks": summary.budget_blocks,
    }


def _sse_event(data: dict[str, Any], event: str | None = None) -> bytes:
    prefix = f"event: {event}\n" if event else ""
    return f"{prefix}data: {json.dumps(data, ensure_ascii=False)}\n\n".encode()


def _short_circuit_sse(preflight: PreflightResult) -> StreamingResponse:
    body = preflight.short_circuit_body or {}
    env = preflight.envelope
    nudge = ""
    if preflight.agent_loop_decision is not None:
        nudge = preflight.agent_loop_decision.nudge_text
    if not nudge:
        nudge = str(body.get("message") or "Paused by RevLim circuit breaker.")

    async def _gen() -> AsyncIterator[bytes]:
        if env.protocol == ProtocolKind.ANTHROPIC_MESSAGES:
            yield _sse_event(
                {
                    "type": "message_start",
                    "message": {
                        "id": body.get("id", "msg_revlim_cb"),
                        "type": "message",
                        "role": "assistant",
                        "model": env.model or "revlim-circuit-breaker",
                        "content": [],
                        "usage": {"input_tokens": 0, "output_tokens": 0},
                    },
                },
                event="message_start",
            )
            yield _sse_event(
                {
                    "type": "content_block_start",
                    "index": 0,
                    "content_block": {"type": "text", "text": ""},
                },
                event="content_block_start",
            )
            yield _sse_event(
                {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "text_delta", "text": nudge},
                },
                event="content_block_delta",
            )
            yield _sse_event(
                {"type": "content_block_stop", "index": 0},
                event="content_block_stop",
            )
            yield _sse_event(
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                    "usage": {"output_tokens": 0},
                },
                event="message_delta",
            )
            yield _sse_event({"type": "message_stop"}, event="message_stop")
            return

        if env.protocol == ProtocolKind.OPENAI_RESPONSES:
            yield _sse_event(
                {
                    "type": "response.output_text.delta",
                    "delta": nudge,
                },
                event="response.output_text.delta",
            )
            yield _sse_event(
                {
                    "type": "response.completed",
                    "response": body,
                },
                event="response.completed",
            )
            return

        chunk = {
            "id": body.get("id", "chatcmpl-revlim-cb"),
            "object": "chat.completion.chunk",
            "created": int(time.time()),
            "model": env.model or "revlim-circuit-breaker",
            "choices": [
                {
                    "index": 0,
                    "delta": {"role": "assistant", "content": nudge},
                    "finish_reason": None,
                }
            ],
        }
        end_chunk = {
            "id": body.get("id", "chatcmpl-revlim-cb"),
            "object": "chat.completion.chunk",
            "created": int(time.time()),
            "model": env.model or "revlim-circuit-breaker",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        }
        yield _sse_event(chunk)
        yield _sse_event(end_chunk)
        yield b"data: [DONE]\n\n"

    return StreamingResponse(
        _gen(),
        status_code=200,
        media_type="text/event-stream",
        headers=preflight.response_headers,
    )


def short_circuit_response(preflight: PreflightResult) -> Any:
    """Return protocol-native JSON or SSE response for a preflight stop."""
    status = preflight.short_circuit_status or 429
    if preflight.envelope.stream and status == 200:
        return _short_circuit_sse(preflight)
    return JSONResponse(
        status_code=status,
        content=preflight.short_circuit_body or {},
        headers=preflight.response_headers,
    )


class _StreamUsageTap:
    """Lightweight non-blocking SSE tap capturing usage & latency metrics."""

    def __init__(self, protocol: ProtocolKind) -> None:
        self._protocol = protocol
        self._t_start = time.perf_counter()
        self._t_first_tok: float | None = None
        self._line_buf = ""
        self.usage: dict[str, Any] = {}
        self.reasoning_chars = 0
        self.content_chars = 0
        self.thinking_deltas = 0
        self.last_content_delta = ""
        self.last_reasoning_delta = ""
        self._chunk_content_parts: list[str] = []
        self._chunk_reasoning_parts: list[str] = []
        self.active_block_index = 0
        self.block_open = False
        self.response_id = ""
        self.response_model = ""
        self.has_tool_call_delta = False

    def _note_first_tok(self) -> None:
        if self._t_first_tok is None:
            self._t_first_tok = time.perf_counter()

    def _merge_usage(self, incoming: dict[str, Any]) -> None:
        for k, v in incoming.items():
            if v is not None:
                self.usage[k] = v

    def _inspect_event(self, obj: dict[str, Any]) -> None:
        if isinstance(obj.get("usage"), dict):
            self._merge_usage(obj["usage"])

        if self._protocol == ProtocolKind.ANTHROPIC_MESSAGES:
            ev_type = obj.get("type")
            if ev_type == "message_start":
                msg = obj.get("message")
                if isinstance(msg, dict) and isinstance(msg.get("usage"), dict):
                    self._merge_usage(msg["usage"])
            elif ev_type == "content_block_start":
                self.block_open = True
                idx = obj.get("index")
                if isinstance(idx, int) and not isinstance(idx, bool):
                    self.active_block_index = idx
                cb = obj.get("content_block")
                if isinstance(cb, dict) and cb.get("type") == "tool_use":
                    self.has_tool_call_delta = True
            elif ev_type == "content_block_stop":
                self.block_open = False
            elif ev_type == "content_block_delta":
                delta = obj.get("delta")
                if isinstance(delta, dict):
                    txt = delta.get("text")
                    if isinstance(txt, str) and txt:
                        self._note_first_tok()
                        self.content_chars += len(txt)
                        self._chunk_content_parts.append(txt)
                    thk = extract_anthropic_thinking_delta(obj)
                    if thk:
                        self._note_first_tok()
                        self.reasoning_chars += len(thk)
                        self.thinking_deltas += 1
                        self._chunk_reasoning_parts.append(thk)
                    if delta.get("type") == "input_json_delta" and delta.get("partial_json"):
                        self._note_first_tok()
                        self.has_tool_call_delta = True
            return

        if self._protocol == ProtocolKind.OPENAI_RESPONSES:
            ev_type = obj.get("type")
            if ev_type in ("response.created", "response.in_progress"):
                resp = obj.get("response")
                if isinstance(resp, dict):
                    rid = resp.get("id")
                    rmodel = resp.get("model")
                    if isinstance(rid, str) and rid:
                        self.response_id = rid
                    if isinstance(rmodel, str) and rmodel:
                        self.response_model = rmodel
            elif ev_type == "response.output_text.delta":
                delta = obj.get("delta")
                if isinstance(delta, str) and delta:
                    self._note_first_tok()
                    self.content_chars += len(delta)
                    self._chunk_content_parts.append(delta)
            elif ev_type == "response.function_call_arguments.delta":
                delta = obj.get("delta")
                if isinstance(delta, str) and delta:
                    self._note_first_tok()
                    self.has_tool_call_delta = True
            elif ev_type in ("response.completed", "response.incomplete"):
                resp = obj.get("response")
                if isinstance(resp, dict) and isinstance(
                    resp.get("usage"), dict
                ):
                    self._merge_usage(resp["usage"])
            else:
                r_piece = extract_responses_reasoning_delta(obj)
                if r_piece:
                    self._note_first_tok()
                    self.reasoning_chars += len(r_piece)
                    self.thinking_deltas += 1
                    self._chunk_reasoning_parts.append(r_piece)
            return

        choices = obj.get("choices")
        if isinstance(choices, list) and choices:
            first = choices[0]
            delta = first.get("delta") if isinstance(first, dict) else None
            if isinstance(delta, dict):
                c_txt = delta.get("content")
                if isinstance(c_txt, str) and c_txt:
                    self._note_first_tok()
                    self.content_chars += len(c_txt)
                    self._chunk_content_parts.append(c_txt)
                r_txt = extract_chat_reasoning_delta(delta)
                if r_txt:
                    self._note_first_tok()
                    self.reasoning_chars += len(r_txt)
                    self.thinking_deltas += 1
                    self._chunk_reasoning_parts.append(r_txt)
                if delta.get("tool_calls"):
                    self.has_tool_call_delta = True

    def feed_bytes(self, chunk: bytes) -> None:
        self._chunk_content_parts.clear()
        self._chunk_reasoning_parts.clear()
        self.last_content_delta = ""
        self.last_reasoning_delta = ""
        if not chunk:
            return
        self._line_buf += chunk.decode("utf-8", errors="replace")
        while "\n" in self._line_buf:
            line, self._line_buf = self._line_buf.split("\n", 1)
            stripped = line.strip()
            if not stripped.startswith("data:"):
                continue
            raw = stripped[5:].strip()
            if not raw or raw == "[DONE]":
                continue
            try:
                parsed = json.loads(raw)
            except (json.JSONDecodeError, ValueError):
                continue
            if isinstance(parsed, dict):
                self._inspect_event(parsed)
        if self._chunk_content_parts:
            self.last_content_delta = "".join(self._chunk_content_parts)
        if self._chunk_reasoning_parts:
            self.last_reasoning_delta = "".join(self._chunk_reasoning_parts)

    def latency_ms(self) -> tuple[float | None, float]:
        now = time.perf_counter()
        if self._t_first_tok is None:
            return None, max(0.0, (now - self._t_start) * 1000.0)
        ttft = (self._t_first_tok - self._t_start) * 1000.0
        gen = max(0.0, (now - self._t_first_tok) * 1000.0)
        return ttft, gen


class _SeatbeltASGIWrapper(Response):
    """Wraps any Starlette/FastAPI Response to add headers & run postflight."""

    def __init__(
        self,
        inner: Any,
        *,
        seatbelt: SeatbeltPipeline,
        preflight: PreflightResult,
    ) -> None:
        self._inner = inner
        self._seatbelt = seatbelt
        self._preflight = preflight
        self.status_code = getattr(inner, "status_code", 200)
        self.media_type = getattr(inner, "media_type", None)
        self.background = getattr(inner, "background", None)
        self.raw_headers = list(getattr(inner, "raw_headers", ()))

    async def __call__(
        self, scope: Scope, receive: Receive, send: Send
    ) -> None:
        tap = _StreamUsageTap(self._preflight.envelope.protocol)
        is_json = False
        json_chunks: list[bytes] = []
        json_len = 0
        extra_hdrs = [
            (k.lower().encode("latin-1"), v.encode("latin-1"))
            for k, v in self._preflight.response_headers.items()
        ]
        extra_keys = {k for k, _ in extra_hdrs}

        async def _wrapped_send(message: dict[str, Any]) -> None:
            nonlocal is_json, json_len
            mtype = message.get("type")
            if mtype == "http.response.start":
                raw_hdrs = list(message.get("headers") or [])
                for hk, hv in raw_hdrs:
                    if (
                        hk.lower() == b"content-type"
                        and b"application/json" in hv.lower()
                    ):
                        is_json = True
                filtered = [
                    (hk, hv)
                    for hk, hv in raw_hdrs
                    if hk.lower() not in extra_keys
                ]
                filtered.extend(extra_hdrs)
                updated = dict(message)
                updated["headers"] = filtered
                await send(updated)
                return
            if mtype == "http.response.body":
                body = message.get("body") or b""
                if body:
                    if is_json:
                        if json_len < 2_000_000:
                            json_chunks.append(body)
                            json_len += len(body)
                    else:
                        tap.feed_bytes(body)
            await send(message)

        try:
            await self._inner(scope, receive, _wrapped_send)
        finally:
            usage: dict[str, Any] | None = tap.usage or None
            if is_json and json_chunks:
                with contextlib.suppress(
                    UnicodeDecodeError, json.JSONDecodeError, ValueError
                ):
                    parsed = json.loads(b"".join(json_chunks).decode("utf-8"))
                    if isinstance(parsed, dict) and isinstance(
                        parsed.get("usage"), dict
                    ):
                        usage = parsed["usage"]
            ttft_ms, gen_ms = tap.latency_ms()
            self._seatbelt.postflight(
                self._preflight,
                raw_usage=usage,
                reasoning_chars=tap.reasoning_chars,
                content_chars=tap.content_chars,
                ttft_ms=ttft_ms,
                generation_ms=gen_ms,
            )


def wrap_chat_response_with_seatbelt(
    response: Any,
    *,
    seatbelt: SeatbeltPipeline,
    preflight: PreflightResult,
) -> Any:
    """Attach Seatbelt headers and non-blocking postflight usage capture."""
    return _SeatbeltASGIWrapper(
        response, seatbelt=seatbelt, preflight=preflight
    )


def _resolve_protocol_base_url(
    protocol: ProtocolKind,
    settings: RevLimSettings,
    override_up: str,
    *,
    headers: Mapping[str, str] | None = None,
    model: str = "",
) -> str:
    path = (
        "/v1/messages"
        if protocol == ProtocolKind.ANTHROPIC_MESSAGES
        else "/v1/responses"
    )
    return infer_upstream_base_url(
        headers=headers or {},
        settings=settings,
        model=model,
        path=path,
        explicit_override=override_up or None,
    )


def _join_protocol_url(base_url: str, protocol: ProtocolKind) -> str:
    subpath = (
        "v1/messages"
        if protocol == ProtocolKind.ANTHROPIC_MESSAGES
        else "v1/responses"
    )
    return join_provider_url(base_url, subpath)


def _copy_safe_response_headers(
    upstream_headers: Mapping[str, str],
    extra: Mapping[str, str] | None = None,
    *,
    only_passthrough_diag: bool = False,
) -> dict[str, str]:
    out: dict[str, str] = {}
    for k, v in upstream_headers.items():
        kl = k.lower()
        if kl in _STRIP_RESP_HEADERS:
            continue
        if only_passthrough_diag and kl not in _PASSTHROUGH_ERROR_HEADERS:
            continue
        out[k] = v
    if extra:
        out.update(extra)
    return out


def _build_upstream_headers(
    incoming: Mapping[str, str],
    *,
    protocol: ProtocolKind,
    target_api_key: str | None = None,
    streaming: bool = False,
) -> dict[str, str]:
    cleaned = strip_hop_by_hop_headers(dict(incoming))
    out: dict[str, str] = {}
    for k, v in cleaned.items():
        kl = k.lower()
        if kl in _STRIP_REQ_HEADERS or kl == "content-length":
            continue
        out[k] = v
    out["content-type"] = "application/json"
    if streaming:
        out["accept-encoding"] = "identity"
    if target_api_key:
        if protocol == ProtocolKind.ANTHROPIC_MESSAGES:
            out["x-api-key"] = target_api_key
            out.pop("authorization", None)
        else:
            out["authorization"] = f"Bearer {target_api_key}"
    return out


async def handle_protocol_passthrough(
    *,
    request: Request,
    payload: dict[str, Any],
    path: str,
    settings: RevLimSettings,
    http_client: httpx.AsyncClient,
    seatbelt: SeatbeltPipeline,
    raw_body: bytes | None = None,
    upstream_override: str | None = None,
) -> Any:
    """Handle /v1/messages & /v1/responses with fail-open Seatbelt and byte forwarding."""
    preflight: PreflightResult | None = None
    try:
        preflight = seatbelt.preflight(
            payload, path=path, headers=request.headers
        )
    except Exception as exc:
        _LOG.warning(
            "Seatbelt preflight fail-open on %s: %s",
            path,
            scrub_secrets(str(exc)),
        )
        return await handle_transparent_passthrough(
            request=request,
            subpath=path.lstrip("/"),
            settings=settings,
            http_client=http_client,
            upstream_override=upstream_override,
            raw_body=raw_body,
            extra_response_headers={"X-RevLim-Fail-Open": "preflight"},
        )

    if preflight.short_circuit:
        return short_circuit_response(preflight)

    env = preflight.envelope
    override_up = (
        upstream_override
        or request.headers.get("x-revlim-upstream", "").strip()
    )
    base_url = _resolve_protocol_base_url(
        env.protocol,
        settings,
        override_up,
        headers=request.headers,
        model=str(payload.get("model") or ""),
    )

    try:
        validated_primary = validate_upstream_url(base_url, settings)
    except UpstreamSecurityError as exc:
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": sanitize_error_detail(str(exc), settings)},
            headers=preflight.response_headers,
        )

    router = seatbelt.failover_router
    failover_used = False
    open_resp: httpx.Response | None = None
    selected_url = _join_protocol_url(validated_primary, env.protocol)
    fwd_headers = _build_upstream_headers(
        request.headers, protocol=env.protocol, streaming=env.stream
    )
    fwd_body = dict(preflight.forward_payload)
    payload_unmodified = (
        raw_body is not None
        and (preflight.noise_result is None or preflight.noise_result.chars_saved == 0)
        and preflight.forward_payload == payload
    )
    t_start = time.perf_counter()

    if router is not None and not override_up:
        async def _attempt(
            target: FailoverTarget, model: str
        ) -> AttemptResponse[httpx.Response]:
            try:
                val_url = validate_upstream_url(target.base_url, settings)
            except UpstreamSecurityError as sec_exc:
                return AttemptResponse(
                    status_code=sec_exc.status_code,
                    error=sanitize_error_detail(str(sec_exc), settings),
                )
            t_url = _join_protocol_url(val_url, env.protocol)
            t_body = dict(preflight.forward_payload)
            if model:
                t_body["model"] = model
            t_hdrs = _build_upstream_headers(
                request.headers,
                protocol=env.protocol,
                target_api_key=target.resolve_api_key(),
            )
            req = http_client.build_request(
                "POST", t_url, headers=t_hdrs, json=t_body
            )
            resp = await http_client.send(req, stream=env.stream)
            if not (200 <= resp.status_code < 300):
                err_bytes = await resp.aread()
                await resp.aclose()
                return AttemptResponse(
                    status_code=resp.status_code,
                    headers=dict(resp.headers),
                    first_byte_sent=False,
                    error=scrub_secrets(
                        err_bytes.decode("utf-8", errors="replace")[:300]
                    ),
                )
            return AttemptResponse(
                status_code=resp.status_code,
                value=resp,
                headers=dict(resp.headers),
                first_byte_sent=False,
            )

        route_res = await router.execute(env, _attempt)
        failover_used = route_res.failover_used
        if not route_res.ok or route_res.value is None:
            return JSONResponse(
                status_code=route_res.final_status_code,
                content={
                    "error": {
                        "message": (
                            f"Upstream failed ({route_res.skipped_failover_reason})"
                        ),
                        "type": "upstream_error",
                    }
                },
                headers={
                    **preflight.response_headers,
                    "X-RevLim-Failover": str(failover_used).lower(),
                },
            )
        open_resp = route_res.value
    else:
        try:
            if payload_unmodified and raw_body is not None:
                req = http_client.build_request(
                    "POST", selected_url, headers=fwd_headers, content=raw_body
                )
            else:
                req = http_client.build_request(
                    "POST", selected_url, headers=fwd_headers, json=fwd_body
                )
            open_resp = await http_client.send(req, stream=env.stream)
        except httpx.HTTPError as exc:
            safe_msg = sanitize_error_detail(str(exc), settings)
            return JSONResponse(
                status_code=502,
                content={"detail": f"Upstream connection error: {safe_msg}"},
                headers=preflight.response_headers,
            )

    resp_headers = _copy_safe_response_headers(
        open_resp.headers,
        {
            **preflight.response_headers,
            "X-RevLim-Failover": str(failover_used).lower(),
        },
        only_passthrough_diag=True,
    )

    if not env.stream:
        try:
            raw_bytes = await open_resp.aread()
        finally:
            await open_resp.aclose()
        usage: dict[str, Any] | None = None
        c_chars = 0
        try:
            data = json.loads(raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return JSONResponse(
                status_code=open_resp.status_code,
                content={
                    "detail": scrub_secrets(
                        raw_bytes.decode("utf-8", errors="replace")[:300]
                    )
                },
                headers=resp_headers,
            )
        if 200 <= open_resp.status_code < 300 and isinstance(data, dict):
            if isinstance(data.get("usage"), dict):
                usage = data["usage"]
            if env.protocol == ProtocolKind.ANTHROPIC_MESSAGES:
                content = data.get("content")
                if isinstance(content, list):
                    c_chars = sum(
                        len(str(b.get("text") or ""))
                        for b in content
                        if isinstance(b, dict) and b.get("type") == "text"
                    )
            try:
                seatbelt.postflight(
                    preflight,
                    raw_usage=usage,
                    content_chars=c_chars,
                    generation_ms=(time.perf_counter() - t_start) * 1000.0,
                    failover_used=failover_used,
                )
            except Exception as pf_exc:
                _LOG.warning(
                    "Seatbelt postflight fail-open: %s",
                    scrub_secrets(str(pf_exc)),
                )
        return JSONResponse(
            status_code=open_resp.status_code,
            content=data,
            headers=resp_headers,
        )

    if not (200 <= open_resp.status_code < 300):
        try:
            err_bytes = await open_resp.aread()
        finally:
            await open_resp.aclose()
        return JSONResponse(
            status_code=open_resp.status_code,
            content={
                "detail": scrub_secrets(
                    err_bytes.decode("utf-8", errors="replace")[:300]
                )
            },
            headers=resp_headers,
        )

    tap = _StreamUsageTap(env.protocol)
    output_guard = OutputGuard()
    stream_resp_headers = {
        **resp_headers,
        "Cache-Control": "no-cache, no-transform",
        "X-Accel-Buffering": "no",
    }
    keepalive_s = float(getattr(settings, "sse_keepalive_interval_s", 15.0))

    async def _stream_body() -> AsyncIterator[bytes]:
        aiter = open_resp.aiter_bytes().__aiter__()
        pending: asyncio.Task[bytes] | None = None
        output_loop_caught = False
        est_saved_tokens = 0
        est_saved_ms = 0.0
        try:
            while True:
                if await request.is_disconnected():
                    break
                if pending is None:
                    pending = asyncio.create_task(aiter.__anext__())
                done, _ = await asyncio.wait({pending}, timeout=keepalive_s)
                if not done:
                    if await request.is_disconnected():
                        break
                    yield b": keepalive\n\n"
                    continue
                try:
                    chunk = pending.result()
                except StopAsyncIteration:
                    pending = None
                    break
                pending = None
                if not chunk:
                    continue
                try:
                    tap.feed_bytes(chunk)
                except Exception as tap_exc:
                    _LOG.warning("Stream tap fail-open: %s", scrub_secrets(str(tap_exc)))
                if (
                    not output_loop_caught
                    and tap.last_content_delta
                    and not tap.has_tool_call_delta
                ):
                    try:
                        guard_ev = output_guard.feed(tap.last_content_delta)
                    except Exception as guard_exc:
                        _LOG.warning(
                            "Output guard fail-open: %s", scrub_secrets(str(guard_exc))
                        )
                        guard_ev = None
                    if guard_ev is not None and guard_ev.should_stop:
                        output_loop_caught = True
                        est_saved_tokens = max(64, guard_ev.repeated_span_chars // 4)
                        est_saved_ms = max(500.0, float(est_saved_tokens) * 18.0)
                        if preflight.mode == "active":
                            est_out_tok = max(
                                1, (tap.content_chars + tap.reasoning_chars) // 4
                            )
                            if env.protocol == ProtocolKind.ANTHROPIC_MESSAGES:
                                yield build_anthropic_graceful_stop_sse(
                                    content_block_index=tap.active_block_index,
                                    stop_reason="end_turn",
                                    output_tokens=est_out_tok,
                                    close_open_block=tap.block_open,
                                )
                                break
                            if env.protocol == ProtocolKind.OPENAI_RESPONSES:
                                yield build_responses_graceful_stop_sse(
                                    response_id=tap.response_id or "resp_revlim_stop",
                                    model=tap.response_model or env.model,
                                    reason="revlim_loop_stop",
                                    output_tokens=est_out_tok,
                                )
                                break
                yield chunk
        except (httpx.HTTPError, asyncio.CancelledError) as exc:
            if isinstance(exc, httpx.HTTPError):
                raise MidStreamError(scrub_secrets(str(exc))[:200]) from exc
            raise
        finally:
            if pending is not None and not pending.done():
                pending.cancel()
                with contextlib.suppress(BaseException):
                    await pending
            await open_resp.aclose()
            ttft_ms, gen_ms = tap.latency_ms()
            try:
                seatbelt.postflight(
                    preflight,
                    raw_usage=tap.usage or None,
                    reasoning_chars=tap.reasoning_chars,
                    content_chars=tap.content_chars,
                    ttft_ms=ttft_ms,
                    generation_ms=gen_ms,
                    output_loop_caught=output_loop_caught,
                    extra_saved_tokens=est_saved_tokens,
                    extra_saved_ms=est_saved_ms,
                    failover_used=failover_used,
                )
            except Exception as pf_exc:
                _LOG.warning(
                    "Seatbelt stream postflight fail-open: %s",
                    scrub_secrets(str(pf_exc)),
                )

    return StreamingResponse(
        _stream_body(),
        status_code=open_resp.status_code,
        media_type=open_resp.headers.get("content-type", "text/event-stream"),
        headers=stream_resp_headers,
    )


async def handle_transparent_passthrough(
    *,
    request: Request,
    subpath: str,
    settings: RevLimSettings,
    http_client: httpx.AsyncClient,
    upstream_override: str | None = None,
    raw_body: bytes | None = None,
    extra_response_headers: Mapping[str, str] | None = None,
) -> Any:
    """Transparently proxy non-chat endpoints (/v1/models, /count_tokens, /embeddings, etc.)."""
    base_url = infer_upstream_base_url(
        headers=request.headers,
        settings=settings,
        path="/" + subpath.lstrip("/"),
        explicit_override=upstream_override,
    )
    try:
        validated_base = validate_upstream_url(base_url, settings)
    except UpstreamSecurityError as exc:
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": sanitize_error_detail(str(exc), settings)},
            headers=dict(extra_response_headers or {}),
        )

    target_url = join_provider_url(validated_base, subpath)
    if request.url.query:
        target_url = f"{target_url}?{request.url.query}"

    cleaned = strip_hop_by_hop_headers(dict(request.headers))
    fwd_headers: dict[str, str] = {}
    for k, v in cleaned.items():
        kl = k.lower()
        if kl in _STRIP_REQ_HEADERS or kl == "content-length":
            continue
        fwd_headers[k] = v

    body = raw_body if raw_body is not None else await request.body()
    try:
        req = http_client.build_request(
            request.method,
            target_url,
            headers=fwd_headers,
            content=body if body else None,
        )
        upstream_resp = await http_client.send(req, stream=True)
    except httpx.HTTPError as exc:
        safe_msg = sanitize_error_detail(str(exc), settings)
        return JSONResponse(
            status_code=502,
            content={"detail": f"Upstream connection error: {safe_msg}"},
            headers=dict(extra_response_headers or {}),
        )

    content_type = upstream_resp.headers.get("content-type", "")
    is_sse = "text/event-stream" in content_type.lower()
    resp_headers = _copy_safe_response_headers(
        upstream_resp.headers,
        extra_response_headers,
    )
    if is_sse:
        resp_headers["Cache-Control"] = "no-cache, no-transform"
        resp_headers["X-Accel-Buffering"] = "no"

        async def _stream_raw() -> AsyncIterator[bytes]:
            try:
                async for chunk in upstream_resp.aiter_bytes():
                    if await request.is_disconnected():
                        break
                    if chunk:
                        yield chunk
            finally:
                await upstream_resp.aclose()

        return StreamingResponse(
            _stream_raw(),
            status_code=upstream_resp.status_code,
            media_type=content_type or "text/event-stream",
            headers=resp_headers,
        )

    try:
        resp_bytes = await upstream_resp.aread()
    finally:
        await upstream_resp.aclose()

    return Response(
        content=resp_bytes,
        status_code=upstream_resp.status_code,
        media_type=content_type or None,
        headers=resp_headers,
    )

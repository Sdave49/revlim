"""Protocol-native proxy routes & Seatbelt stream tap for RevLim v2.0."""

from __future__ import annotations

import asyncio
import contextlib
import json
import time
from collections.abc import AsyncIterator, Mapping
from typing import Any

import httpx
from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from starlette.types import Receive, Scope, Send

from revlim.config import RevLimSettings, scrub_secrets
from revlim.core import ProtocolKind, ReceiptSummary
from revlim.proxy.seatbelt import PreflightResult, SeatbeltPipeline
from revlim.proxy.security import (
    UpstreamSecurityError,
    sanitize_error_detail,
    strip_hop_by_hop_headers,
    validate_upstream_url,
)
from revlim.routing import AttemptResponse, FailoverTarget, MidStreamError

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
            elif ev_type == "content_block_delta":
                delta = obj.get("delta")
                if isinstance(delta, dict):
                    txt = delta.get("text")
                    thk = delta.get("thinking")
                    if isinstance(txt, str) and txt:
                        self._note_first_tok()
                        self.content_chars += len(txt)
                    if isinstance(thk, str) and thk:
                        self._note_first_tok()
                        self.reasoning_chars += len(thk)
            return

        if self._protocol == ProtocolKind.OPENAI_RESPONSES:
            ev_type = obj.get("type")
            if ev_type == "response.output_text.delta":
                delta = obj.get("delta")
                if isinstance(delta, str) and delta:
                    self._note_first_tok()
                    self.content_chars += len(delta)
            elif ev_type == "response.completed":
                resp = obj.get("response")
                if isinstance(resp, dict) and isinstance(
                    resp.get("usage"), dict
                ):
                    self._merge_usage(resp["usage"])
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
                r_txt = delta.get("reasoning_content") or delta.get("reasoning")
                if isinstance(r_txt, str) and r_txt:
                    self._note_first_tok()
                    self.reasoning_chars += len(r_txt)

    def feed_bytes(self, chunk: bytes) -> None:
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
) -> str:
    if override_up:
        return override_up
    default_base = type(settings).model_fields["upstream_base_url"].default
    if settings.upstream_base_url != default_base:
        return settings.upstream_base_url
    if protocol == ProtocolKind.ANTHROPIC_MESSAGES:
        return "https://api.anthropic.com"
    if protocol == ProtocolKind.OPENAI_RESPONSES:
        return "https://api.openai.com/v1"
    return settings.upstream_base_url


def _join_protocol_url(base_url: str, protocol: ProtocolKind) -> str:
    clean = base_url.strip().rstrip("/")
    suffix = (
        "/messages"
        if protocol == ProtocolKind.ANTHROPIC_MESSAGES
        else "/responses"
    )
    if clean.endswith(suffix):
        return clean
    if clean.endswith("/v1"):
        return f"{clean}{suffix}"
    return f"{clean}/v1{suffix}"


def _build_upstream_headers(
    incoming: Mapping[str, str],
    *,
    protocol: ProtocolKind,
    target_api_key: str | None = None,
) -> dict[str, str]:
    cleaned = strip_hop_by_hop_headers(dict(incoming))
    out: dict[str, str] = {}
    for k, v in cleaned.items():
        if k.lower() in _STRIP_REQ_HEADERS:
            continue
        out[k] = v
    out["content-type"] = "application/json"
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
) -> Any:
    """Handle /v1/messages and /v1/responses with Seatbelt & safe failover."""
    preflight = seatbelt.preflight(
        payload, path=path, headers=request.headers
    )
    if preflight.short_circuit:
        return short_circuit_response(preflight)

    env = preflight.envelope
    override_up = request.headers.get("x-revlim-upstream", "").strip()
    base_url = _resolve_protocol_base_url(env.protocol, settings, override_up)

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
    fwd_headers = _build_upstream_headers(request.headers, protocol=env.protocol)
    fwd_body = dict(preflight.forward_payload)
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

    resp_headers = {
        **preflight.response_headers,
        "X-RevLim-Failover": str(failover_used).lower(),
    }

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
            seatbelt.postflight(
                preflight,
                raw_usage=usage,
                content_chars=c_chars,
                generation_ms=(time.perf_counter() - t_start) * 1000.0,
                failover_used=failover_used,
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

    async def _stream_body() -> AsyncIterator[bytes]:
        try:
            async for chunk in open_resp.aiter_bytes():
                if not chunk:
                    continue
                tap.feed_bytes(chunk)
                yield chunk
        except (httpx.HTTPError, asyncio.CancelledError) as exc:
            if isinstance(exc, httpx.HTTPError):
                raise MidStreamError(scrub_secrets(str(exc))[:200]) from exc
            raise
        finally:
            await open_resp.aclose()
            ttft_ms, gen_ms = tap.latency_ms()
            seatbelt.postflight(
                preflight,
                raw_usage=tap.usage or None,
                reasoning_chars=tap.reasoning_chars,
                content_chars=tap.content_chars,
                ttft_ms=ttft_ms,
                generation_ms=gen_ms,
                failover_used=failover_used,
            )

    return StreamingResponse(
        _stream_body(),
        status_code=open_resp.status_code,
        media_type=open_resp.headers.get("content-type", "text/event-stream"),
        headers=resp_headers,
    )

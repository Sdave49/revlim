"""Phase 3 proxy reliability, fuzzing, backpressure, cancellation & provider contracts."""

from __future__ import annotations

import asyncio
import json
import random
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx
import pytest

from revlim.config import RevLimSettings
from revlim.proxy.adapters import (
    OllamaAdapter,
    OpenRouterAdapter,
    VLLMLlamaCppAdapter,
    _BaseOpenAIAdapter,
    get_adapter,
)
from revlim.proxy.app import create_app
from revlim.proxy.capabilities import (
    CapabilityMode,
    ProviderKind,
    classify_capability,
    detect_provider,
)
from revlim.proxy.provider_matrix import PROVIDER_CONTRACT_MATRIX, render_providers_markdown
from revlim.proxy.seatbelt import SeatbeltConfig
from revlim.proxy.sse import IncrementalSSEParser, StreamReassembler


def _sse_frame(
    delta: dict[str, Any],
    *,
    finish: str | None = None,
    usage: dict[str, Any] | None = None,
    chunk_id: str = "chatcmpl-p3",
    model: str = "deepseek/deepseek-r1",
    sep: str = "\n\n",
) -> bytes:
    obj: dict[str, Any] = {
        "id": chunk_id,
        "object": "chat.completion.chunk",
        "created": 1700000100,
        "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }
    if usage is not None:
        obj["usage"] = usage
    return f"data: {json.dumps(obj, ensure_ascii=False)}{sep}".encode()


def _minimal_seatbelt() -> SeatbeltConfig:
    return SeatbeltConfig(
        default_mode="shadow",
        enable_noise_filter=False,
        enable_agent_loop_breaker=False,
        enable_spend_guard=False,
    )


async def _invoke_asgi_stream(
    app: Any,
    body_bytes: bytes,
    *,
    headers: list[tuple[bytes, bytes]] | None = None,
    disconnect_after_body_chunks: int | None = None,
    per_chunk_delay_s: float = 0.0,
) -> tuple[int, list[bytes]]:
    """Invoke ASGI app directly to exercise real incremental streaming & http.disconnect."""
    req_headers = headers or [
        (b"host", b"127.0.0.1:18789"),
        (b"content-type", b"application/json"),
        (b"content-length", str(len(body_bytes)).encode("ascii")),
    ]
    scope: dict[str, Any] = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/v1/chat/completions",
        "raw_path": b"/v1/chat/completions",
        "query_string": b"",
        "headers": req_headers,
        "client": ("127.0.0.1", 55000),
        "server": ("127.0.0.1", 18789),
    }

    body_sent = False
    disconnect_ev = asyncio.Event()
    status_code = 0
    chunks: list[bytes] = []

    async def receive() -> dict[str, Any]:
        nonlocal body_sent
        if not body_sent:
            body_sent = True
            return {"type": "http.request", "body": body_bytes, "more_body": False}
        await disconnect_ev.wait()
        return {"type": "http.disconnect"}

    async def send(message: dict[str, Any]) -> None:
        nonlocal status_code
        msg_type = message["type"]
        if msg_type == "http.response.start":
            status_code = int(message["status"])
        elif msg_type == "http.response.body":
            chunk = message.get("body", b"")
            if chunk:
                chunks.append(chunk)
                if per_chunk_delay_s > 0:
                    await asyncio.sleep(per_chunk_delay_s)
                if (
                    disconnect_after_body_chunks is not None
                    and len(chunks) >= disconnect_after_body_chunks
                ):
                    disconnect_ev.set()

    await asyncio.wait_for(app(scope, receive, send), timeout=15.0)
    return status_code, chunks


# ---------------------------------------------------------------------------
# 1. Byte-boundary SSE, multi-byte UTF-8, CRLF & malformed-frame fuzzing
# ---------------------------------------------------------------------------


def test_sse_byte_boundary_utf8_crlf_and_malformed_fuzzing() -> None:
    rng = random.Random(20260401)
    wire = b"".join(
        [
            b": keepalive comment\r\n\r\n",
            _sse_frame(
                {"role": "assistant", "reasoning_content": "计算 α+β=γ 🚀 "},
                sep="\r\n\r\n",
            ),
            _sse_frame({"content": "答えは 42 ✨"}, sep="\n\n"),
            b"data: {not-valid-json\r\n\r\n",
            _sse_frame(
                {"content": " — verified!"},
                finish="stop",
                usage={"prompt_tokens": 12, "completion_tokens": 9, "total_tokens": 21},
                sep="\r\n\r\n",
            ),
            b"data: [DONE]\r\n\r\n",
        ]
    )

    for trial in range(12):
        parser = IncrementalSSEParser()
        frames = []
        pos = 0
        while pos < len(wire):
            step = 1 if trial == 0 else (2 if trial == 1 else rng.randint(1, 17))
            frames.extend(parser.feed(wire[pos : pos + step]))
            pos += step
        frames.extend(parser.finish())

        assert b"".join(f.raw_bytes for f in frames) == wire
        data_frames = [f for f in frames if f.kind == "data" and f.payload is not None]
        malformed_frames = [f for f in frames if f.kind == "malformed"]
        done_frames = [f for f in frames if f.kind == "done"]

        assert len(data_frames) == 3
        assert len(malformed_frames) == 1
        assert len(done_frames) == 1

        reasm = StreamReassembler(fallback_id="id", fallback_created=1, fallback_model="m")
        for df in data_frames:
            reasm.feed_sse_bytes(df.raw_bytes)
        reasm.finish()
        comp = reasm.to_chat_completion()
        msg = comp["choices"][0]["message"]
        assert msg["content"] == "答えは 42 ✨ — verified!"
        assert msg["reasoning_content"] == "计算 α+β=γ 🚀 "
        assert comp["usage"]["total_tokens"] == 21


def test_sse_oversized_incomplete_frame_emits_malformed_without_oom() -> None:
    parser = IncrementalSSEParser(max_frame_bytes=128)
    frames = list(parser.feed(b"data: " + b"x" * 200))
    assert any(f.kind == "malformed" and f.error == "sse_frame_too_large" for f in frames)


# ---------------------------------------------------------------------------
# 2. Observe-mode zero-mutation raw-byte identity (streaming + non-streaming)
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_observe_mode_forwards_exact_raw_request_bytes_unmutated(tmp_path: Path) -> None:
    captured_bodies: list[bytes] = []

    async def _handler(request: httpx.Request) -> httpx.Response:
        captured_bodies.append(request.content)
        body = json.loads(request.content.decode("utf-8"))
        if body.get("stream"):
            sse = b"".join(
                [
                    _sse_frame({"role": "assistant", "content": "ok"}, finish="stop"),
                    b"data: [DONE]\n\n",
                ]
            )
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse)
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-obs",
                "object": "chat.completion",
                "created": 1700000000,
                "model": "deepseek/deepseek-r1",
                "system_fingerprint": "fp_exact_99",
                "service_tier": "default",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "exact"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 11, "completion_tokens": 2, "total_tokens": 13},
            },
        )

    settings = RevLimSettings(
        mode="observe",
        offline_tier0=True,
        upstream_base_url="http://127.0.0.1:8000/v1",
        trace_dir=tmp_path / "traces",
    )
    app = create_app(
        settings=settings,
        upstream_transport=httpx.MockTransport(_handler),
        seatbelt_config=_minimal_seatbelt(),
    )

    # Deliberately unsorted keys, custom whitespace, and vendor fields.
    raw_nonstream = (
        b'{  "seed": 77, "stream": false, "logprobs": true, '
        b'"model": "deepseek/deepseek-r1", '
        b'"messages": [{"role": "user", "content": "hi"}]  }'
    )
    raw_stream = (
        b'{\n  "model": "deepseek/deepseek-r1",\n  "stream": true,\n'
        b'  "custom_vendor_flag": "keep_me",\n'
        b'  "messages": [{"role": "user", "content": "hi"}]\n}'
    )

    async with app.router.lifespan_context(app), httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:18789"
    ) as client:
        r1 = await client.post(
            "/v1/chat/completions",
            content=raw_nonstream,
            headers={"Content-Type": "application/json"},
        )
        assert r1.status_code == 200
        r1_json = r1.json()
        assert r1_json["system_fingerprint"] == "fp_exact_99"
        assert r1_json["service_tier"] == "default"

        r2 = await client.post(
            "/v1/chat/completions",
            content=raw_stream,
            headers={"Content-Type": "application/json"},
        )
        assert r2.status_code == 200

    assert captured_bodies == [raw_nonstream, raw_stream]


# ---------------------------------------------------------------------------
# 3. Non-streaming strict parity toggle (allow_non_streaming_upgrade=False)
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_active_mode_respects_allow_non_streaming_upgrade_false(tmp_path: Path) -> None:
    seen_streams: list[bool] = []

    async def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_streams.append(bool(body.get("stream", False)))
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-ns",
                "object": "chat.completion",
                "created": 1700000001,
                "model": "deepseek/deepseek-r1",
                "system_fingerprint": "fp_strict_ns",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "42"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14},
            },
        )

    settings = RevLimSettings(
        mode="active",
        allow_non_streaming_upgrade=False,
        offline_tier0=True,
        upstream_base_url="http://127.0.0.1:8000/v1",
        trace_dir=tmp_path / "traces",
    )
    app = create_app(
        settings=settings,
        upstream_transport=httpx.MockTransport(_handler),
        seatbelt_config=_minimal_seatbelt(),
    )

    async with app.router.lifespan_context(app), httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:18789"
    ) as client:
        resp = await client.post(
            "/v1/chat/completions",
            json={
                "model": "deepseek/deepseek-r1",
                "stream": False,
                "messages": [{"role": "user", "content": "6*7?"}],
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["system_fingerprint"] == "fp_strict_ns"
        assert data["choices"][0]["message"]["content"] == "42"

    assert seen_streams == [False]


# ---------------------------------------------------------------------------
# 4. Tool-call contract suite (multi-tool fragmented args, zero truncation)
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_multi_tool_call_preservation_and_active_disarm(tmp_path: Path) -> None:
    upstream_calls = 0

    async def _handler(_request: httpx.Request) -> httpx.Response:
        nonlocal upstream_calls
        upstream_calls += 1
        chunks = [
            _sse_frame({"role": "assistant", "reasoning_content": "Need two tool calls now.\n\n"}),
            _sse_frame(
                {
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "call_weather_1",
                            "type": "function",
                            "function": {"name": "get_weather", "arguments": '{"city":'},
                        }
                    ]
                }
            ),
            _sse_frame(
                {
                    "tool_calls": [
                        {"index": 0, "function": {"arguments": ' "Dubai", "unit": "C"}'}},
                        {
                            "index": 1,
                            "id": "call_time_2",
                            "type": "function",
                            "function": {"name": "get_time", "arguments": '{"tz": "Asia/Dubai"}'},
                        },
                    ]
                }
            ),
            _sse_frame(
                {},
                finish="tool_calls",
                usage={"prompt_tokens": 50, "completion_tokens": 30, "total_tokens": 80},
            ),
            b"data: [DONE]\n\n",
        ]
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, content=b"".join(chunks)
        )

    settings = RevLimSettings(
        mode="active",
        offline_tier0=True,
        upstream_base_url="http://127.0.0.1:8000/v1",
        trace_dir=tmp_path / "traces",
    )
    app = create_app(
        settings=settings,
        upstream_transport=httpx.MockTransport(_handler),
        seatbelt_config=_minimal_seatbelt(),
    )

    req_payload = {
        "model": "deepseek/deepseek-r1",
        "stream": False,
        "tools": [
            {"type": "function", "function": {"name": "get_weather", "parameters": {}}},
            {"type": "function", "function": {"name": "get_time", "parameters": {}}},
        ],
        "messages": [{"role": "user", "content": "Dubai weather and time"}],
    }

    async with app.router.lifespan_context(app), httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:18789"
    ) as client:
        resp = await client.post("/v1/chat/completions", json=req_payload)
        assert resp.status_code == 200
        comp = resp.json()

    assert upstream_calls == 1
    choice = comp["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    tcs = choice["message"]["tool_calls"]
    assert len(tcs) == 2
    assert tcs[0]["id"] == "call_weather_1"
    assert tcs[0]["function"]["name"] == "get_weather"
    assert json.loads(tcs[0]["function"]["arguments"]) == {"city": "Dubai", "unit": "C"}
    assert tcs[1]["id"] == "call_time_2"
    assert tcs[1]["function"]["name"] == "get_time"
    assert json.loads(tcs[1]["function"]["arguments"]) == {"tz": "Asia/Dubai"}


# ---------------------------------------------------------------------------
# 5. Safe Call-2 retry policy (retry 429/502 pre-first-byte; never retry 400)
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_safe_call2_retry_policy_pre_first_byte_and_no_400_retry(tmp_path: Path) -> None:
    loop_steps = [
        (
            "Let us solve 4x + 8 = 36. Subtract 8 from both sides to get 4x = 28, so x = 7. "
            "Wait, let me double-check 4*7 + 8 = 36 carefully to ensure no arithmetic error "
            "happened when subtracting 8 from 36 or dividing 28 by 4. Substituting x = 7 back "
            "gives 28 + 8 = 36, which matches the target cleanly. Final answer: 7. "
            "Let us keep reviewing this exact equation carefully.\n\n"
        ),
        (
            "Wait a second, let me double-check again: 4x + 8 = 36 gives 4x = 28, so x = 7. "
            "Let me verify 4*7 + 8 = 36 once more to be completely certain about subtracting 8 "
            "from 36 and dividing 28 by 4. Substituting x = 7 gives 28 + 8 = 36 again, which "
            "confirms the exact same solution with no new information. Final answer: 7. "
            "Checking the same arithmetic again still yields x = 7.\n\n"
        ),
        (
            "Hold on, let me verify this yet again: 4x + 8 = 36 gives 4x = 28, so x = 7. "
            "Let me double-check 4*7 + 8 = 36 another time just to be certain about subtracting 8 "
            "from 36 and dividing 28 by 4. Substituting x = 7 gives 28 + 8 = 36 again, which "
            "confirms the exact same solution with no new information. Final answer: 7. "
            "Repeating the exact same verification still yields x = 7.\n\n"
        ),
        (
            "Wait, let me check again: 4x + 8 = 36 implies 4x = 28 so x = 7. "
            "Let me verify 4*7 + 8 = 36 another time just to be certain about subtracting 8 "
            "from 36 and dividing 28 by 4. Substituting x = 7 gives 28 + 8 = 36 again, which "
            "confirms the exact same solution with no new information. Final answer: 7. "
            "Repeating this verification confirms x = 7 once more.\n\n"
        ),
        (
            "Let me double-check one more time: 4x + 8 = 36 gives 4x = 28, so x = 7. "
            "Let me verify 4*7 + 8 = 36 again just to be sure about subtracting 8 from 36 and "
            "dividing 28 by 4. Substituting x = 7 gives 28 + 8 = 36 again, which confirms the "
            "exact same solution with no new information. Final answer: 7. "
            "Repeating this check still yields x = 7.\n\n"
        ),
    ]

    scenario = {"mode": "retry_then_ok", "c2_hits": 0}

    async def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        is_c2 = any(
            isinstance(m, dict)
            and m.get("role") == "user"
            and "your reasoning has converged" in str(m.get("content", "")).lower()
            for m in body.get("messages", [])
        )
        if is_c2:
            scenario["c2_hits"] += 1
            if scenario["mode"] == "retry_then_ok":
                if scenario["c2_hits"] == 1:
                    return httpx.Response(429, json={"error": "rate_limited"})
                if scenario["c2_hits"] == 2:
                    return httpx.Response(502, json={"error": "bad_gateway"})
                return httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    content=b"".join(
                        [
                            _sse_frame({"role": "assistant"}),
                            _sse_frame(
                                {"content": "7"},
                                finish="stop",
                                usage={
                                    "prompt_tokens": 180,
                                    "completion_tokens": 5,
                                    "total_tokens": 185,
                                },
                            ),
                            b"data: [DONE]\n\n",
                        ]
                    ),
                )
            return httpx.Response(400, json={"error": "bad_request"})

        chunks = [_sse_frame({"role": "assistant"})]
        chunks.extend(_sse_frame({"reasoning_content": st}) for st in loop_steps)
        chunks.append(_sse_frame({"content": "7"}, finish="stop"))
        chunks.append(b"data: [DONE]\n\n")
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, content=b"".join(chunks)
        )

    settings = RevLimSettings(
        mode="active",
        offline_tier0=True,
        call2_max_retries=2,
        call2_retry_backoff_s=0.0,
        upstream_base_url="http://127.0.0.1:8000/v1",
        trace_dir=tmp_path / "traces",
    )
    app = create_app(
        settings=settings,
        upstream_transport=httpx.MockTransport(_handler),
        seatbelt_config=_minimal_seatbelt(),
    )

    async with app.router.lifespan_context(app), httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:18789"
    ) as client:
        # 1) Retryable 429 -> 502 -> 200 succeeds on attempt 3.
        r_ok = await client.post(
            "/v1/chat/completions",
            json={
                "model": "deepseek/deepseek-r1",
                "stream": True,
                "messages": [{"role": "user", "content": "Solve 4x + 8 = 36"}],
            },
        )
        assert r_ok.status_code == 200
        assert scenario["c2_hits"] == 3
        sc1 = [
            e
            for e in app.state.telemetry_hub.recent_events
            if e["event_type"] == "stream_complete"
        ][-1]["payload"]
        assert sc1["call2_attempts"] == 3
        assert sc1["intervention_stage"]["call2_retries"] == 2

        # 2) Non-retryable 400 fails immediately without extra retries.
        scenario["mode"] = "bad_400"
        scenario["c2_hits"] = 0
        r_400 = await client.post(
            "/v1/chat/completions",
            json={
                "model": "deepseek/deepseek-r1",
                "stream": True,
                "messages": [{"role": "user", "content": "Solve 4x + 8 = 36"}],
            },
        )
        assert r_400.status_code == 200
        assert scenario["c2_hits"] == 1


# ---------------------------------------------------------------------------
# 6. Client-disconnect cancellation load test (zero orphan upstream streams)
# ---------------------------------------------------------------------------


class _TrackedSlowStream(httpx.AsyncByteStream):
    """Mock upstream byte stream that counts open/close lifecycle accurately."""

    def __init__(
        self,
        tracker: dict[str, int],
        chunks: list[bytes],
        delay_s: float = 0.015,
    ) -> None:
        self._tracker = tracker
        self._chunks = chunks
        self._delay_s = delay_s
        self._closed = False
        self._tracker["opened"] += 1

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for chunk in self._chunks:
            yield chunk
            await asyncio.sleep(self._delay_s)

    async def aclose(self) -> None:
        if not self._closed:
            self._closed = True
            self._tracker["closed"] += 1


@pytest.mark.anyio
async def test_client_disconnect_load_closes_every_upstream_stream(tmp_path: Path) -> None:
    tracker = {"opened": 0, "closed": 0}
    long_chunks = [_sse_frame({"role": "assistant"})] + [
        _sse_frame({"reasoning_content": f"Step {i} checking boundary condition {i * 17}.\n\n"})
        for i in range(40)
    ]

    async def _handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=_TrackedSlowStream(tracker, long_chunks, delay_s=0.01),
        )

    settings = RevLimSettings(
        mode="observe",
        offline_tier0=True,
        upstream_base_url="http://127.0.0.1:8000/v1",
        trace_dir=tmp_path / "traces",
    )
    app = create_app(
        settings=settings,
        upstream_transport=httpx.MockTransport(_handler),
        seatbelt_config=_minimal_seatbelt(),
    )

    req_body = json.dumps(
        {
            "model": "deepseek/deepseek-r1",
            "stream": True,
            "messages": [{"role": "user", "content": "Stream long reasoning"}],
        }
    ).encode("utf-8")

    async with app.router.lifespan_context(app):
        results = await asyncio.gather(
            *[
                _invoke_asgi_stream(app, req_body, disconnect_after_body_chunks=2)
                for _ in range(16)
            ]
        )
        await asyncio.sleep(0.05)

    assert len(results) == 16
    assert all(status == 200 and len(ch) >= 2 for status, ch in results)
    assert tracker["opened"] == 16
    assert tracker["closed"] == 16
    assert app.state.orchestrator.active_requests == 0


# ---------------------------------------------------------------------------
# 7. Golden header allow/deny contract tests per adapter
# ---------------------------------------------------------------------------


def test_golden_header_allow_deny_per_adapter(tmp_path: Path) -> None:
    settings = RevLimSettings(offline_tier0=True, trace_dir=tmp_path / "traces")
    incoming = {
        "Authorization": "Bearer sk-test-token-1234",
        "Connection": "keep-alive, X-Custom-Hop",
        "Keep-Alive": "timeout=5",
        "Transfer-Encoding": "chunked",
        "Proxy-Authorization": "Basic abc",
        "TE": "trailers",
        "Upgrade": "websocket",
        "X-Custom-Hop": "must-strip",
        "Cookie": "session=secret",
        "Accept-Encoding": "gzip, br",
        "X-RevLim-Mode": "active",
        "X-RevLim-Token": "internal-token",
        "X-RevLim-Upstream": "https://openrouter.ai/api/v1",
        "X-Request-ID": "trace-abc-123",
    }

    for adapter in (
        _BaseOpenAIAdapter(),
        VLLMLlamaCppAdapter(ProviderKind.VLLM),
        VLLMLlamaCppAdapter(ProviderKind.LLAMACPP),
        OllamaAdapter(),
        OpenRouterAdapter(),
    ):
        out = adapter.build_upstream_headers(incoming, settings)
        lowered = {k.lower(): v for k, v in out.items()}
        assert lowered["authorization"] == "Bearer sk-test-token-1234"
        assert lowered["x-request-id"] == "trace-abc-123"
        assert lowered["accept-encoding"] == "identity"
        assert lowered["content-type"] == "application/json"

        for forbidden in (
            "connection",
            "keep-alive",
            "transfer-encoding",
            "proxy-authorization",
            "te",
            "upgrade",
            "x-custom-hop",
            "cookie",
            "x-revlim-mode",
            "x-revlim-token",
            "x-revlim-upstream",
        ):
            assert forbidden not in lowered

        if isinstance(adapter, OpenRouterAdapter):
            assert lowered["http-referer"] == "https://revlim.vercel.app"
            assert lowered["x-title"] == "RevLim"
        else:
            assert "http-referer" not in lowered


# ---------------------------------------------------------------------------
# 8. High-concurrency + slow-consumer backpressure & event-loop lag check
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_concurrent_slow_consumers_bound_queue_and_event_loop_lag(tmp_path: Path) -> None:
    reasoning_chunks = [_sse_frame({"role": "assistant"})] + [
        _sse_frame(
            {
                "reasoning_content": (
                    f"Reasoning step {i}: evaluating distinct prime factor {1000 + i * 37} "
                    f"against bound {5000 + i * 53} with intermediate var v_{i} = {i * 11}.\n\n"
                )
            }
        )
        for i in range(6)
    ] + [
        _sse_frame({"content": "done"}, finish="stop"),
        b"data: [DONE]\n\n",
    ]

    async def _handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=_TrackedSlowStream({"opened": 0, "closed": 0}, reasoning_chunks, delay_s=0.002),
        )

    settings = RevLimSettings(
        mode="observe",
        offline_tier0=True,
        telemetry_queue_maxsize=16,
        upstream_base_url="http://127.0.0.1:8000/v1",
        trace_dir=tmp_path / "traces",
    )
    app = create_app(
        settings=settings,
        upstream_transport=httpx.MockTransport(_handler),
        seatbelt_config=_minimal_seatbelt(),
    )

    req_body = json.dumps(
        {
            "model": "deepseek/deepseek-r1",
            "stream": True,
            "messages": [{"role": "user", "content": "Concurrent stress"}],
        }
    ).encode("utf-8")

    lag_samples_ms: list[float] = []
    stop_heartbeat = asyncio.Event()

    async def _heartbeat() -> None:
        interval = 0.01
        while not stop_heartbeat.is_set():
            t0 = time.perf_counter()
            await asyncio.sleep(interval)
            lag_ms = max(0.0, (time.perf_counter() - t0 - interval) * 1000.0)
            lag_samples_ms.append(lag_ms)

    async with app.router.lifespan_context(app):
        # Attach a completely stalled UI subscriber that never reads its queue.
        stalled_q = app.state.telemetry_hub.subscribe()
        hb_task = asyncio.create_task(_heartbeat())
        try:
            results = await asyncio.gather(
                *[_invoke_asgi_stream(app, req_body, per_chunk_delay_s=0.003) for _ in range(12)]
            )
        finally:
            stop_heartbeat.set()
            await hb_task
            q_size = stalled_q.qsize()
            app.state.telemetry_hub.unsubscribe(stalled_q)

    assert len(results) == 12
    assert all(status == 200 and len(chunks) >= 5 for status, chunks in results)
    assert app.state.orchestrator.active_requests == 0
    # Drop-oldest telemetry queue strictly bounded despite 12 concurrent streams.
    assert q_size <= settings.telemetry_queue_maxsize
    assert lag_samples_ms
    assert max(lag_samples_ms) < 250.0


# ---------------------------------------------------------------------------
# 9. F-10: Provider Capability Matrix contract & docs/PROVIDERS.md sync check
# ---------------------------------------------------------------------------


def test_provider_capability_matrix_contracts_and_docs_sync(tmp_path: Path) -> None:
    settings = RevLimSettings(offline_tier0=True, trace_dir=tmp_path / "traces")
    assert len(PROVIDER_CONTRACT_MATRIX) >= 8

    for row in PROVIDER_CONTRACT_MATRIX:
        detected = detect_provider(row.sample_upstream_url)
        assert detected == row.expected_provider, f"{row.entry_id}: provider mismatch"

        cap_active = classify_capability(
            provider=detected,
            model=row.sample_model,
            mode="active",
        )
        assert cap_active.capability_mode == row.expected_active_capability, (
            f"{row.entry_id}: expected {row.expected_active_capability}, "
            f"got {cap_active.capability_mode}"
        )

        cap_obs = classify_capability(
            provider=detected,
            model=row.sample_model,
            mode="observe",
        )
        assert cap_obs.capability_mode == CapabilityMode.WATCHDOG_ONLY
        assert cap_obs.allows_any_intervention is False

        adapter = get_adapter(detected)
        hdrs = adapter.build_upstream_headers({"Authorization": "Bearer test-key"}, settings)
        assert hdrs.get("Accept-Encoding") == "identity"

        if row.entry_id == "openrouter_visible_cot":
            hr = adapter.parse_headroom({"x-ratelimit-remaining-rpm": "1"})
            assert hr.allows_abort(min_rpm=2) is False
        if row.entry_id == "google_gemini":
            norm = adapter.extract_chunk(
                {
                    "choices": [
                        {
                            "delta": {
                                "thought_signature": "sig_abc_123",
                                "content": "answer",
                            }
                        }
                    ]
                }
            )
            assert norm.has_encrypted_reasoning is True

    # Ensure docs/PROVIDERS.md stays byte-for-byte synced with the contract matrix.
    repo_root = Path(__file__).resolve().parents[2]
    doc_text = (repo_root / "docs" / "PROVIDERS.md").read_text(encoding="utf-8")
    assert doc_text == render_providers_markdown()

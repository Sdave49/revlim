"""Offline unmocked integration and security tests for Phase 2 RevLim proxy."""

from __future__ import annotations

import asyncio
import io
import json
import logging
import logging.config
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

import anyio
import httpx
import jsonschema
import pytest
import uvicorn
from fastapi.testclient import TestClient
from starlette.requests import ClientDisconnect
from starlette.websockets import WebSocketDisconnect

from revlim import cli
from revlim.config import RevLimSettings
from revlim.detector import Embedder, RevLimDetector
from revlim.proxy import (
    OpenRouterAdapter,
    TelemetryHub,
    TraceStore,
    UpstreamSecurityError,
    create_app,
    validate_upstream_url,
)
from revlim.proxy.orchestrator import _join_chat_completions_url
from revlim.proxy.security import MaxBodySizeMiddleware

REPO_ROOT = Path(__file__).resolve().parents[2]
SCHEMA_PATH = REPO_ROOT / "docs" / "TELEMETRY_SCHEMA.json"

OSCILLATION_STEPS: tuple[str, ...] = (
    (
        r"First we analyze the linear equation 2x + 6 = 14: subtracting 6 gives 2x = 8, "
        r"dividing by 2 yields x = 4. The provisional answer is 4 and \boxed{4}. "
        + ("baseline " * 36)
        + "\n\n"
    ),
    (
        "Wait, let me double-check 2x + 6 = 14 with x = 4: evaluating 2 * 4 = 8 and "
        "8 + 6 = 14 confirms the equation holds without arithmetic error. " * 3
        + "\n\n"
    ),
    (
        "Hold on, let me verify 2x + 6 = 14 again with x = 4: dividing both sides by 2 "
        "gives x + 3 = 7 so x = 4 matches our earlier result cleanly. " * 3
        + "\n\n"
    ),
    (
        "Wait, let me double-check 2x + 6 = 14 with x = 4 once more: substituting x = 4 "
        "gives 8 + 6 = 14 consistently without discrepancy. " * 3
        + "\n\n"
    ),
    (
        "Hold on, re-checking 2x + 6 = 14 for x = 4 again: 2 * 4 + 6 = 14 still holds "
        "across the reduced relation without any sign issue. " * 3
        + "\n\n"
    ),
)

PIVOT_STEPS: tuple[str, ...] = (
    (
        r"Initial approach on linear baseline gives x = 4 and \boxed{4}. "
        + ("baseline " * 40)
        + "\n\n"
    ),
    (
        "Wait, let me verify that baseline calculation with x = 4 on the initial step. "
        + ("check " * 35)
        + "\n\n"
    ),
    (
        r"Actually I spotted coefficient 7/11 and matrix rank_9 = 53, changing the answer "
        r"to 53 and \boxed{53} across the updated system! " * 3
        + "\n\n"
    ),
    ("Finalizing the updated 53 manifold verification cleanly with determinant check.\n\n"),
)


def _load_validators() -> tuple[
    jsonschema.Draft202012Validator,
    jsonschema.Draft202012Validator,
]:
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    root_validator = jsonschema.Draft202012Validator(schema)
    step_subschema = {"$schema": schema["$schema"], **schema["$defs"]["step_metrics"]}
    step_validator = jsonschema.Draft202012Validator(step_subschema)
    return root_validator, step_validator


def _validate_telemetry_envelopes(envelopes: list[dict[str, Any]]) -> None:
    root_validator, step_validator = _load_validators()
    for env in envelopes:
        root_validator.validate(env)
        if env["event_type"] in (
            "step_evaluated",
            "pivot_protected",
            "exit_triggered",
            "fail_open",
        ):
            step_validator.validate(env["payload"])


def _sse_chunk_bytes(
    *,
    chunk_id: str = "chatcmpl-call1",
    created: int = 1700000100,
    model: str = "deepseek/deepseek-r1",
    delta: dict[str, Any] | None = None,
    finish_reason: str | None = None,
    usage: dict[str, Any] | None = None,
) -> bytes:
    payload: dict[str, Any] = {
        "id": chunk_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [
            {
                "index": 0,
                "delta": delta if delta is not None else {},
                "finish_reason": finish_reason,
            }
        ],
    }
    if usage is not None:
        payload["usage"] = usage
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode()


class _ScriptedByteStream(httpx.AsyncByteStream):
    """AsyncByteStream yielding raw byte slices and recording clean aclose()."""

    def __init__(
        self,
        chunks: list[bytes],
        *,
        on_yield: Callable[[int], None] | None = None,
        on_close: Callable[[], None] | None = None,
        delay_s: float = 0.0,
    ) -> None:
        self._chunks = chunks
        self._on_yield = on_yield
        self._on_close = on_close
        self._delay_s = delay_s
        self.closed = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for idx, chunk in enumerate(self._chunks):
            if self._delay_s > 0:
                await asyncio.sleep(self._delay_s)
            if self._on_yield is not None:
                self._on_yield(idx)
            yield chunk

    async def aclose(self) -> None:
        self.closed = True
        if self._on_close is not None:
            self._on_close()


def _parse_sse_events(raw_bytes: bytes) -> list[dict[str, Any]]:
    text = raw_bytes.decode("utf-8", errors="replace")
    events: list[dict[str, Any]] = []
    for block in text.split("\n\n"):
        stripped = block.strip()
        if not stripped or stripped.startswith(":"):
            continue
        if stripped == "data: [DONE]":
            events.append({"_done": True})
            continue
        if stripped.startswith("data: "):
            events.append(json.loads(stripped[6:]))
    return events


def _base_settings(tmp_path: Path, **overrides: Any) -> RevLimSettings:
    defaults: dict[str, Any] = {
        "offline_tier0": True,
        "upstream_base_url": "http://127.0.0.1:8000/v1",
        "call2_retry_backoff_s": 0.0,
        "trace_dir": tmp_path / "traces",
    }
    defaults.update(overrides)
    return RevLimSettings(**defaults)


@pytest.mark.anyio
async def test_lifespan_preloads_embedder_and_closes_shared_client(tmp_path: Path) -> None:
    """Lifespan preloads Embedder once, sets follow_redirects=False, and closes client cleanly."""
    app = create_app(_base_settings(tmp_path))
    async with app.router.lifespan_context(app):
        assert app.state.embedder.is_preloaded is True
        assert app.state.embedder.backend_mode == "tier0"
        http_client: httpx.AsyncClient = app.state.http_client
        assert http_client.follow_redirects is False
        assert http_client.is_closed is False
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://127.0.0.1:18789",
        ) as client:
            resp = await client.get("/health")
            assert resp.status_code == 200
            data = resp.json()
            assert data["status"] == "ok"
            assert data["embedder_backend"] == "tier0"
            assert app.state.settings.session_token not in resp.text

    assert app.state.http_client.is_closed is True


@pytest.mark.anyio
async def test_observe_vs_active_oscillation_cut_and_call2_stitching(tmp_path: Path) -> None:
    """Observe mode shadows without cutting; active mode closes Call 1 and stitches Call 2."""
    # 1) Observe mode: all Call-1 chunks stream untouched; zero Call-2 requests.
    obs_requests: list[httpx.Request] = []
    call1_chunks = [
        _sse_chunk_bytes(chunk_id="c1-obs", created=111, delta={"role": "assistant"}),
        *[
            _sse_chunk_bytes(chunk_id="c1-obs", created=111, delta={"reasoning_content": step})
            for step in OSCILLATION_STEPS
        ],
        _sse_chunk_bytes(
            chunk_id="c1-obs",
            created=111,
            delta={"content": "4"},
            finish_reason="stop",
            usage={"prompt_tokens": 10, "completion_tokens": 50, "total_tokens": 60},
        ),
        b"data: [DONE]\n\n",
    ]

    def obs_handler(request: httpx.Request) -> httpx.Response:
        obs_requests.append(request)
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=_ScriptedByteStream(call1_chunks),
        )

    obs_app = create_app(
        _base_settings(tmp_path, mode="observe"),
        upstream_transport=httpx.MockTransport(obs_handler),
    )
    async with (
        obs_app.router.lifespan_context(obs_app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=obs_app),
            base_url="http://127.0.0.1:18789",
        ) as client,
    ):
        resp = await client.post(
            "/v1/chat/completions",
            json={
                "model": "deepseek/deepseek-r1",
                "stream": True,
                "messages": [{"role": "user", "content": "Solve 2x+6=14"}],
            },
        )
        assert resp.status_code == 200
        parsed = _parse_sse_events(resp.content)

    assert len(obs_requests) == 1
    assert any(ev.get("choices", [{}])[0].get("delta", {}).get("content") == "4" for ev in parsed)
    assert parsed[-1] == {"_done": True}
    obs_envelopes = obs_app.state.telemetry_hub.recent_events
    _validate_telemetry_envelopes(obs_envelopes)
    assert any(e["event_type"] == "exit_triggered" for e in obs_envelopes)
    assert obs_envelopes[-1]["payload"]["intervened"] is False
    assert obs_envelopes[-1]["payload"]["outcome"] == "observe_exit"

    # 2) Active mode: cuts Call 1 early on oscillation, retries Call 2 on 429, stitches id/usage.
    act_requests: list[dict[str, Any]] = []
    call1_yielded: list[int] = []
    call1_closed_flag = {"closed": False}
    extra_osc = "Extra oscillation chunk that must never be reached. " * 6

    active_c1_chunks = [
        _sse_chunk_bytes(chunk_id="c1-act-777", created=222222, delta={"role": "assistant"}),
        *[
            _sse_chunk_bytes(
                chunk_id="c1-act-777",
                created=222222,
                delta={"reasoning_content": step},
            )
            for step in OSCILLATION_STEPS
        ],
        _sse_chunk_bytes(
            chunk_id="c1-act-777",
            created=222222,
            delta={"reasoning_content": extra_osc},
        ),
        _sse_chunk_bytes(
            chunk_id="c1-act-777",
            created=222222,
            delta={"content": "SHOULD_NOT_APPEAR_FROM_CALL1"},
            finish_reason="stop",
        ),
        b"data: [DONE]\n\n",
    ]
    call2_chunks = [
        _sse_chunk_bytes(
            chunk_id="c2-orig-999",
            created=999999,
            delta={"content": "The answer is 4."},
            finish_reason="stop",
            usage={"prompt_tokens": 120, "completion_tokens": 6, "total_tokens": 126},
        ),
        b"data: [DONE]\n\n",
    ]

    def active_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        act_requests.append(body)
        idx = len(act_requests)
        if idx == 1:
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=_ScriptedByteStream(
                    active_c1_chunks,
                    on_yield=call1_yielded.append,
                    on_close=lambda: call1_closed_flag.__setitem__("closed", True),
                ),
            )
        if idx == 2:
            return httpx.Response(429, json={"error": "rate_limited"})
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=_ScriptedByteStream(call2_chunks),
        )

    act_app = create_app(
        _base_settings(tmp_path, mode="active"),
        upstream_transport=httpx.MockTransport(active_handler),
    )
    async with (
        act_app.router.lifespan_context(act_app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=act_app),
            base_url="http://127.0.0.1:18789",
        ) as client,
    ):
        resp = await client.post(
            "/v1/chat/completions",
            json={
                "model": "deepseek/deepseek-r1",
                "stream": True,
                "messages": [{"role": "user", "content": "Solve 2x+6=14"}],
            },
        )
        assert resp.status_code == 200
        parsed = _parse_sse_events(resp.content)

    assert len(act_requests) == 3  # Call 1 + Call 2 (429 retry) + Call 2 (200)
    assert call1_closed_flag["closed"] is True
    assert len(call1_yielded) < len(active_c1_chunks)
    assert "SHOULD_NOT_APPEAR_FROM_CALL1" not in resp.text
    assert len([ev for ev in parsed if ev.get("_done")]) == 1

    stitched_content = [
        ev for ev in parsed if ev.get("choices", [{}])[0].get("delta", {}).get("content")
    ]
    assert len(stitched_content) == 1
    assert stitched_content[0]["id"] == "c1-act-777"
    assert stitched_content[0]["created"] == 222222
    assert stitched_content[0]["choices"][0]["delta"]["content"] == "The answer is 4."
    assert stitched_content[0]["usage"]["completion_tokens"] > 6
    assert stitched_content[0]["usage"]["completion_tokens_details"]["reasoning_tokens"] > 0

    act_envelopes = act_app.state.telemetry_hub.recent_events
    _validate_telemetry_envelopes(act_envelopes)
    assert act_envelopes[-1]["payload"]["intervened"] is True
    assert act_envelopes[-1]["payload"]["outcome"] == "active_exit"
    assert act_envelopes[-1]["payload"]["call2_attempts"] == 2


@pytest.mark.anyio
async def test_pivot_protected_stream_is_never_cut(tmp_path: Path) -> None:
    """Genuine course-correction pivot resets strikes and never cuts in active mode."""
    requests_seen = 0
    chunks = [
        *[
            _sse_chunk_bytes(chunk_id="c1-piv", created=100, delta={"reasoning_content": step})
            for step in PIVOT_STEPS
        ],
        _sse_chunk_bytes(
            chunk_id="c1-piv",
            created=100,
            delta={"content": "53"},
            finish_reason="stop",
        ),
        b"data: [DONE]\n\n",
    ]

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal requests_seen
        requests_seen += 1
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=_ScriptedByteStream(chunks),
        )

    app = create_app(
        _base_settings(tmp_path, mode="active"),
        upstream_transport=httpx.MockTransport(handler),
    )
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://127.0.0.1:18789",
        ) as client,
    ):
        resp = await client.post(
            "/v1/chat/completions",
            json={
                "model": "deepseek/deepseek-r1",
                "stream": True,
                "messages": [{"role": "user", "content": "Solve system"}],
            },
        )
        assert resp.status_code == 200
        parsed = _parse_sse_events(resp.content)

    assert requests_seen == 1
    assert any(ev.get("choices", [{}])[0].get("delta", {}).get("content") == "53" for ev in parsed)
    envelopes = app.state.telemetry_hub.recent_events
    _validate_telemetry_envelopes(envelopes)
    assert any(e["event_type"] == "pivot_protected" for e in envelopes)
    assert envelopes[-1]["payload"]["intervened"] is False


@pytest.mark.anyio
async def test_watchdog_only_and_midstream_encrypted_signature_downgrade(tmp_path: Path) -> None:
    """Restricted models and mid-stream encrypted signatures never run Active Early-Exit."""
    req_count = 0
    restricted_chunks = [
        *[
            _sse_chunk_bytes(chunk_id="c1-res", created=200, delta={"reasoning_content": step})
            for step in OSCILLATION_STEPS
        ],
        _sse_chunk_bytes(
            chunk_id="c1-res",
            created=200,
            delta={"content": "4"},
            finish_reason="stop",
        ),
        b"data: [DONE]\n\n",
    ]
    midstream_encrypted_chunks = [
        _sse_chunk_bytes(
            chunk_id="c1-enc",
            created=201,
            delta={
                "reasoning_details": [
                    {"type": "reasoning.encrypted", "signature": "sig_opaque_123"}
                ]
            },
        ),
        *[
            _sse_chunk_bytes(chunk_id="c1-enc", created=201, delta={"reasoning": step})
            for step in OSCILLATION_STEPS
        ],
        _sse_chunk_bytes(
            chunk_id="c1-enc",
            created=201,
            delta={"content": "4"},
            finish_reason="stop",
        ),
        b"data: [DONE]\n\n",
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal req_count
        req_count += 1
        body = json.loads(request.content.decode("utf-8"))
        chunks = restricted_chunks if "o3" in body["model"] else midstream_encrypted_chunks
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=_ScriptedByteStream(chunks),
        )

    app = create_app(
        _base_settings(tmp_path, mode="active"),
        upstream_transport=httpx.MockTransport(handler),
    )
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://127.0.0.1:18789",
        ) as client,
    ):
        r1 = await client.post(
            "/v1/chat/completions",
            json={
                "model": "openai/o3-mini",
                "stream": True,
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        assert r1.status_code == 200
        r2 = await client.post(
            "/v1/chat/completions",
            json={
                "model": "deepseek/deepseek-r1",
                "stream": True,
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        assert r2.status_code == 200

    assert req_count == 2  # Zero Call-2 interventions
    envelopes = app.state.telemetry_hub.recent_events
    _validate_telemetry_envelopes(envelopes)
    completes = [e for e in envelopes if e["event_type"] == "stream_complete"]
    assert all(c["payload"]["intervened"] is False for c in completes)
    assert all(c["payload"]["capability_mode"] == "WATCHDOG_ONLY" for c in completes)


@pytest.mark.anyio
async def test_openrouter_no_double_count_comments_and_headroom_gate(tmp_path: Path) -> None:
    """OpenRouter avoids dual-field double-count, skips comments, and respects headroom < 2."""
    step_text = OSCILLATION_STEPS[0]
    dual_chunks = [
        b": OPENROUTER PROCESSING\n\n",
        _sse_chunk_bytes(
            chunk_id="or-1",
            created=300,
            delta={
                "reasoning": step_text,
                "reasoning_details": [{"type": "reasoning.text", "text": step_text}],
            },
        ),
        *[
            _sse_chunk_bytes(chunk_id="or-1", created=300, delta={"reasoning": s})
            for s in OSCILLATION_STEPS[1:]
        ],
        _sse_chunk_bytes(
            chunk_id="or-1",
            created=300,
            delta={"content": "4"},
            finish_reason="stop",
        ),
        b"data: [DONE]\n\n",
    ]
    call_count = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        return httpx.Response(
            200,
            headers={
                "content-type": "text/event-stream",
                "x-ratelimit-remaining-rpm": "1",
                "x-ratelimit-remaining-rpd": "50",
            },
            stream=_ScriptedByteStream(dual_chunks),
        )

    app = create_app(
        _base_settings(
            tmp_path,
            mode="active",
            upstream_base_url="https://openrouter.ai/api/v1",
        ),
        upstream_transport=httpx.MockTransport(handler),
    )
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://127.0.0.1:18789",
        ) as client,
    ):
        resp = await client.post(
            "/v1/chat/completions",
            json={
                "model": "deepseek/deepseek-r1",
                "stream": True,
                "messages": [{"role": "user", "content": "Solve"}],
            },
        )
        assert resp.status_code == 200
        assert "4" in resp.text

    assert call_count == 1  # Blocked Call-2 abort because rpm == 1 < 2
    envelopes = app.state.telemetry_hub.recent_events
    _validate_telemetry_envelopes(envelopes)
    step_events = [e for e in envelopes if e["event_type"] in ("step_evaluated", "exit_triggered")]
    assert step_events[0]["payload"]["char_count"] < len(step_text) * 2
    assert envelopes[-1]["payload"]["headroom_blocked"] is True
    assert envelopes[-1]["payload"]["intervened"] is False


@pytest.mark.anyio
async def test_inline_think_split_close_short_answer_and_disarm_precedence(
    tmp_path: Path,
) -> None:
    """Short '42' passes immediately; split '</think>' and dual-field deltas disarm before exit."""
    req_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal req_calls
        req_calls += 1
        body = json.loads(request.content.decode("utf-8"))
        tag = body["messages"][0]["content"]
        if tag == "short42":
            chunks = [
                _sse_chunk_bytes(chunk_id="s42", created=1, delta={"content": "42"}),
                _sse_chunk_bytes(chunk_id="s42", created=1, delta={}, finish_reason="stop"),
                b"data: [DONE]\n\n",
            ]
        elif tag == "split_close":
            chunks = [
                _sse_chunk_bytes(chunk_id="sc", created=2, delta={"content": "  <th"}),
                _sse_chunk_bytes(chunk_id="sc", created=2, delta={"content": "ink>"}),
                *[
                    _sse_chunk_bytes(chunk_id="sc", created=2, delta={"content": s})
                    for s in OSCILLATION_STEPS[:-1]
                ],
                _sse_chunk_bytes(
                    chunk_id="sc",
                    created=2,
                    delta={"content": OSCILLATION_STEPS[-1][:40] + "</thi"},
                ),
                _sse_chunk_bytes(
                    chunk_id="sc",
                    created=2,
                    delta={"content": "nk>Final answer is 4."},
                    finish_reason="stop",
                ),
                b"data: [DONE]\n\n",
            ]
        else:
            # Disarm precedence: single chunk has BOTH final oscillation reasoning + content.
            chunks = [
                *[
                    _sse_chunk_bytes(chunk_id="dp", created=3, delta={"reasoning_content": s})
                    for s in OSCILLATION_STEPS[:-1]
                ],
                _sse_chunk_bytes(
                    chunk_id="dp",
                    created=3,
                    delta={
                        "reasoning_content": OSCILLATION_STEPS[-1],
                        "content": "Final answer 4.",
                    },
                    finish_reason="stop",
                ),
                b"data: [DONE]\n\n",
            ]
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=_ScriptedByteStream(chunks),
        )

    app = create_app(
        _base_settings(tmp_path, mode="active"),
        upstream_transport=httpx.MockTransport(handler),
    )
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://127.0.0.1:18789",
        ) as client,
    ):
        for prompt, expected in (
            ("short42", "42"),
            ("split_close", "Final answer is 4."),
            ("disarm_prec", "Final answer 4."),
        ):
            r = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "deepseek/deepseek-r1",
                    "stream": True,
                    "messages": [{"role": "user", "content": prompt}],
                },
            )
            assert r.status_code == 200
            assert expected in r.text

    assert req_calls == 3  # None of these three triggered Call 2
    _validate_telemetry_envelopes(app.state.telemetry_hub.recent_events)


@pytest.mark.anyio
async def test_arbitrary_utf8_crlf_splits_mid_chunk_fail_open_and_budget_overrun(
    tmp_path: Path,
) -> None:
    """Split UTF-8/CRLF parses cleanly; malformed mid-chunk & >25ms overrun fail open zero-drop."""
    # 1) Arbitrary 3-byte splits over UTF-8 multibyte + CRLF SSE frames.
    utf8_sse = (
        'data: {"id":"u1","created":1,"model":"m","choices":[{"index":0,'
        '"delta":{"reasoning_content":"Thinking € 🚀 思考 "},"finish_reason":null}]}\r\n\r\n'
        'data: {"id":"u1","created":1,"model":"m","choices":[{"index":0,'
        '"delta":{"content":"Done € 🚀"},"finish_reason":"stop"}]}\r\n\r\n'
        "data: [DONE]\r\n\r\n"
    ).encode()
    tiny_slices = [utf8_sse[i : i + 3] for i in range(0, len(utf8_sse), 3)]

    # 2) Mid-chunk fail-open: malformed frame + valid frame in SAME chunk + trailing chunk.
    combined_bad_and_good = (
        b"data: {broken_json\n\n"
        b'data: {"id":"m1","choices":[{"index":0,"delta":{"content":"tail-A"}}]}\n\n'
    )
    trailing_chunk = (
        b'data: {"id":"m1","choices":[{"index":0,"delta":{"content":"tail-B"},'
        b'"finish_reason":"stop"}]}\n\n'
        b"data: [DONE]\n\n"
    )

    scenario = {"mode": "utf8"}

    def handler(_request: httpx.Request) -> httpx.Response:
        if scenario["mode"] == "utf8":
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=_ScriptedByteStream(tiny_slices),
            )
        if scenario["mode"] == "malformed":
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=_ScriptedByteStream([combined_bad_and_good, trailing_chunk]),
            )
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=_ScriptedByteStream(
                [
                    *[
                        _sse_chunk_bytes(chunk_id="fo", created=5, delta={"reasoning_content": s})
                        for s in OSCILLATION_STEPS
                    ],
                    _sse_chunk_bytes(
                        chunk_id="fo",
                        created=5,
                        delta={"content": "safe-passthrough"},
                        finish_reason="stop",
                    ),
                    b"data: [DONE]\n\n",
                ]
            ),
        )

    app = create_app(
        _base_settings(tmp_path, mode="active"),
        upstream_transport=httpx.MockTransport(handler),
    )
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://127.0.0.1:18789",
        ) as client,
    ):
        r_utf8 = await client.post(
            "/v1/chat/completions",
            json={
                "model": "deepseek/deepseek-r1",
                "stream": True,
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        assert r_utf8.status_code == 200
        assert "Thinking € 🚀 思考" in r_utf8.text
        assert "Done € 🚀" in r_utf8.text

        scenario["mode"] = "malformed"
        r_mal = await client.post(
            "/v1/chat/completions",
            json={
                "model": "deepseek/deepseek-r1",
                "stream": True,
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        assert r_mal.status_code == 200
        assert r_mal.content == combined_bad_and_good + trailing_chunk

    # 3) >25ms hard budget overrun via injectable clock (real RevLimDetector math untouched)
    tick = {"val": 0.0}

    def slow_clock() -> float:
        current = tick["val"]
        tick["val"] += 0.030  # 30 ms per read -> exceeds 25 ms hard budget
        return current

    scenario["mode"] = "overrun"
    overrun_app = create_app(
        _base_settings(tmp_path, mode="active"),
        upstream_transport=httpx.MockTransport(handler),
        detector_factory=lambda cfg, emb: RevLimDetector(
            config=cfg,
            embedder=emb,
            clock=slow_clock,
        ),
    )
    async with (
        overrun_app.router.lifespan_context(overrun_app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=overrun_app),
            base_url="http://127.0.0.1:18789",
        ) as client,
    ):
        r_over = await client.post(
            "/v1/chat/completions",
            json={
                "model": "deepseek/deepseek-r1",
                "stream": True,
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        assert r_over.status_code == 200
        assert "safe-passthrough" in r_over.text

    over_envelopes = overrun_app.state.telemetry_hub.recent_events
    _validate_telemetry_envelopes(over_envelopes)
    assert any(e["event_type"] == "fail_open" for e in over_envelopes)

    # 4) Forced detector exception via faulty embedder (real RevLimDetector fail-open path)
    class _BrokenEmbedder(Embedder):
        def embed(self, text: str) -> Any:
            raise RuntimeError("forced embedder failure")

    exc_app = create_app(
        _base_settings(tmp_path, mode="active"),
        upstream_transport=httpx.MockTransport(handler),
        detector_factory=lambda cfg, _emb: RevLimDetector(
            config=cfg,
            embedder=_BrokenEmbedder(offline_tier0=True),
        ),
    )
    async with (
        exc_app.router.lifespan_context(exc_app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=exc_app),
            base_url="http://127.0.0.1:18789",
        ) as client,
    ):
        r_exc = await client.post(
            "/v1/chat/completions",
            json={
                "model": "deepseek/deepseek-r1",
                "stream": True,
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        assert r_exc.status_code == 200
        assert "safe-passthrough" in r_exc.text

    _validate_telemetry_envelopes(exc_app.state.telemetry_hub.recent_events)
    assert any(
        e["event_type"] == "fail_open" for e in exc_app.state.telemetry_hub.recent_events
    )


@pytest.mark.anyio
async def test_stream_false_upgrade_tool_calls_merging_and_observe_json(tmp_path: Path) -> None:
    """stream: false upgrades in active mode & merges tool_calls; observe forwards JSON."""
    seen_payloads: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_payloads.append(body)
        if not body.get("stream"):
            return httpx.Response(
                200,
                json={
                    "id": "obs-json-1",
                    "object": "chat.completion",
                    "created": 400,
                    "model": body["model"],
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "direct-json"},
                            "finish_reason": "stop",
                        }
                    ],
                },
            )
        tool_stream = [
            _sse_chunk_bytes(
                chunk_id="tc-1",
                created=500,
                delta={"reasoning_content": OSCILLATION_STEPS[0]},
            ),
            _sse_chunk_bytes(
                chunk_id="tc-1",
                created=500,
                delta={
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "call_abc",
                            "type": "function",
                            "function": {"name": "calc", "arguments": '{"x":'},
                        }
                    ]
                },
            ),
            _sse_chunk_bytes(
                chunk_id="tc-1",
                created=500,
                delta={
                    "tool_calls": [
                        {
                            "index": 0,
                            "function": {"arguments": " 4}"},
                        }
                    ]
                },
                finish_reason="tool_calls",
                usage={"prompt_tokens": 20, "completion_tokens": 12, "total_tokens": 32},
            ),
            b"data: [DONE]\n\n",
        ]
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=_ScriptedByteStream(tool_stream),
        )

    # Observe mode: stream: false stays non-streaming JSON
    obs_app = create_app(
        _base_settings(tmp_path, mode="observe"),
        upstream_transport=httpx.MockTransport(handler),
    )
    async with (
        obs_app.router.lifespan_context(obs_app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=obs_app),
            base_url="http://127.0.0.1:18789",
        ) as client,
    ):
        r_obs = await client.post(
            "/v1/chat/completions",
            json={
                "model": "deepseek/deepseek-r1",
                "stream": False,
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        assert r_obs.status_code == 200
        assert r_obs.json()["choices"][0]["message"]["content"] == "direct-json"
    assert seen_payloads[-1].get("stream") is False

    # Active mode: stream: false upgrades upstream to stream: true and merges tool_calls by index
    act_app = create_app(
        _base_settings(tmp_path, mode="active"),
        upstream_transport=httpx.MockTransport(handler),
    )
    async with (
        act_app.router.lifespan_context(act_app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=act_app),
            base_url="http://127.0.0.1:18789",
        ) as client,
    ):
        r_act = await client.post(
            "/v1/chat/completions",
            json={
                "model": "deepseek/deepseek-r1",
                "stream": False,
                "tools": [{"type": "function", "function": {"name": "calc"}}],
                "messages": [{"role": "user", "content": "calc"}],
            },
        )
        assert r_act.status_code == 200
        body = r_act.json()

    assert seen_payloads[-1]["stream"] is True
    assert body["choices"][0]["finish_reason"] == "tool_calls"
    merged_tc = body["choices"][0]["message"]["tool_calls"]
    assert len(merged_tc) == 1
    assert merged_tc[0]["id"] == "call_abc"
    assert merged_tc[0]["function"]["name"] == "calc"
    assert merged_tc[0]["function"]["arguments"] == '{"x": 4}'
    envelopes = act_app.state.telemetry_hub.recent_events
    _validate_telemetry_envelopes(envelopes)
    started = [e for e in envelopes if e["event_type"] == "request_started"][0]
    assert started["payload"]["tools_present"] is True
    assert started["payload"]["stream_upgraded"] is True


@pytest.mark.anyio
async def test_client_disconnect_closes_upstream_without_leaks(tmp_path: Path) -> None:
    """Breaking early on a streaming response closes upstream stream and resets active_requests."""
    upstream_closed = {"closed": False}
    many_chunks = [
        _sse_chunk_bytes(chunk_id="dc", created=10, delta={"reasoning_content": f"step {i} "})
        for i in range(40)
    ]

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=_ScriptedByteStream(
                many_chunks,
                on_close=lambda: upstream_closed.__setitem__("closed", True),
            ),
        )

    app = create_app(
        _base_settings(tmp_path, mode="observe"),
        upstream_transport=httpx.MockTransport(handler),
    )
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://127.0.0.1:18789",
        ) as client,
        client.stream(
            "POST",
            "/v1/chat/completions",
            json={
                "model": "deepseek/deepseek-r1",
                "stream": True,
                "messages": [{"role": "user", "content": "hi"}],
            },
        ) as resp,
    ):
        assert resp.status_code == 200
        async for _ in resp.aiter_bytes():
            break

    assert upstream_closed["closed"] is True
    assert app.state.orchestrator.active_requests == 0


@pytest.mark.anyio
async def test_security_host_cors_body_limit_ssrf_headers_and_redaction(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify Host, CORS, body limits, SSRF, redirects, header stripping, and secret scrubbing."""
    captured_upstream_headers: list[dict[str, str]] = []
    secret_api_key = "sk-or-v1-SUPERSECRET987654321"
    query_secret = "qs_secret_value_999"

    def handler(request: httpx.Request) -> httpx.Response:
        captured_upstream_headers.append(dict(request.headers))
        if "redirect" in request.url.path:
            return httpx.Response(
                302,
                headers={"Location": "http://169.254.169.254/latest/meta-data/"},
            )
        return httpx.Response(
            401,
            text=(
                f"Invalid key {secret_api_key}; Authorization: Bearer my-bearer-xyz; "
                f"https://127.0.0.1:18789/ws/telemetry?token={query_secret}"
            ),
        )

    settings = _base_settings(
        tmp_path,
        max_request_body_bytes=1024,
        record_traces=True,
    )
    app = create_app(settings, upstream_transport=httpx.MockTransport(handler))

    with caplog.at_level(logging.INFO):
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://127.0.0.1:18789",
            ) as client,
        ):
            # 1) LoopbackHostMiddleware: valid hosts incl. [::1]:18789 vs malformed/evil
            for ok_host in ("127.0.0.1:18789", "localhost:18789", "[::1]:18789", "[::1]"):
                r_ok = await client.get("/health", headers={"Host": ok_host})
                assert r_ok.status_code == 200
            for bad_host in ("evil.com", "[::1", "[::1]junk", "[::1]:99999", "127.0.0.1:0"):
                r_bad = await client.get("/health", headers={"Host": bad_host})
                assert r_bad.status_code == 400

            # 2) Strict localhost-only CORS (never wildcard or credentials)
            cors_ok = await client.options(
                "/v1/chat/completions",
                headers={
                    "Origin": "http://localhost:5173",
                    "Access-Control-Request-Method": "POST",
                },
            )
            assert cors_ok.headers.get("access-control-allow-origin") == "http://localhost:5173"
            assert cors_ok.headers.get("access-control-allow-credentials") != "true"

            for bad_origin in ("https://evil.com", "http://localhost.evil.com"):
                cors_bad = await client.options(
                    "/v1/chat/completions",
                    headers={
                        "Origin": bad_origin,
                        "Access-Control-Request-Method": "POST",
                    },
                )
                assert "access-control-allow-origin" not in cors_bad.headers

            # 3) MaxBodySizeMiddleware: Content-Length 413, malformed CL 400, chunked 413
            r_cl_413 = await client.post(
                "/v1/chat/completions",
                content=b"x" * 1200,
                headers={"Content-Type": "application/json"},
            )
            assert r_cl_413.status_code == 413

            r_cl_400 = await client.post(
                "/v1/chat/completions",
                content=b"{}",
                headers={"Content-Length": "-5"},
            )
            assert r_cl_400.status_code == 400

            async def oversized_stream() -> AsyncIterator[bytes]:
                yield b'{"model":"m","messages":[{"role":"user","content":"'
                yield b"a" * 1200
                yield b'"}]}'

            r_chunked_413 = await client.post(
                "/v1/chat/completions",
                content=oversized_stream(),
                headers={"Content-Type": "application/json"},
            )
            assert r_chunked_413.status_code == 413
            assert r_chunked_413.json()["detail"] == "Request body too large"

            # 4) SSRF rejections
            ssrf_urls = (
                "file:///etc/passwd",
                "https://evil.com/v1",
                "https://user:pass@openrouter.ai/api/v1",
                "http://169.254.169.254/latest/meta-data",
                "http://[fe80::1]/v1",
                "http://[::ffff:169.254.169.254]/v1",
                "http://2130706433/v1",
                "http://0177.0.0.1/v1",
                "http://0x7f000001/v1",
                "http://127.1/v1",
                "http://0.0.0.0:8000/v1",
                "http://[::]/v1",
                "http://openrouter.ai/api/v1",
            )
            for bad_url in ssrf_urls:
                r_ssrf = await client.post(
                    "/v1/chat/completions",
                    json={"model": "m", "messages": []},
                    headers={"X-RevLim-Upstream": bad_url},
                )
                assert r_ssrf.status_code in (400, 403), bad_url

            # 5) 302 redirect refusal (follow_redirects=False -> 502)
            r_redir = await client.post(
                "/v1/chat/completions",
                json={"model": "m", "messages": []},
                headers={"X-RevLim-Upstream": "http://127.0.0.1:8000/v1/redirect"},
            )
            assert r_redir.status_code == 502

            # 6) Secret redaction + hop-by-hop & internal header stripping
            r_err = await client.post(
                "/v1/chat/completions",
                json={"model": "m", "messages": []},
                headers={
                    "Authorization": f"Bearer {secret_api_key}",
                    "Proxy-Authorization": "Basic secret123",
                    "Connection": "x-custom-hop",
                    "x-custom-hop": "drop-me",
                    "X-RevLim-Token": settings.session_token,
                    "X-RevLim-Upstream": "http://127.0.0.1:8000/v1",
                },
            )
            assert r_err.status_code == 401
            err_text = r_err.text
            assert secret_api_key not in err_text
            assert "my-bearer-xyz" not in err_text
            assert query_secret not in err_text
            assert settings.session_token not in err_text

    # Verify outbound upstream headers stripped hop-by-hop + internal X-RevLim-*
    last_headers = {k.lower(): v for k, v in captured_upstream_headers[-1].items()}
    assert last_headers.get("accept-encoding") == "identity"
    assert "proxy-authorization" not in last_headers
    assert "x-custom-hop" not in last_headers
    assert "x-revlim-token" not in last_headers
    assert "x-revlim-upstream" not in last_headers

    # Verify telemetry, traces, JSONL disk file, and logs contain ZERO secrets
    trace_file = tmp_path / "traces" / "revlim_traces.jsonl"
    assert trace_file.is_file()
    trace_text = trace_file.read_text(encoding="utf-8")
    all_telemetry_text = json.dumps(app.state.telemetry_hub.recent_events)
    combined_artifacts = trace_text + "\n" + all_telemetry_text + "\n" + caplog.text
    assert secret_api_key not in combined_artifacts
    assert "my-bearer-xyz" not in combined_artifacts
    assert query_secret not in combined_artifacts
    assert settings.session_token not in combined_artifacts


def test_websocket_origin_token_non_blocking_drop_oldest_and_tracestore_cap(
    tmp_path: Path,
) -> None:
    """Verify WS Host/Origin/token auth, subscriber cleanup, drop-oldest queue, and 50MB cap."""
    settings = _base_settings(tmp_path, record_traces=False)
    app = create_app(settings)

    with TestClient(app, base_url="http://127.0.0.1:18789") as client:
        # Reject invalid Host on WebSocket
        with (
            pytest.raises(WebSocketDisconnect),
            client.websocket_connect(
                f"/ws/telemetry?token={settings.session_token}",
                headers={"Host": "evil.com", "Origin": "http://localhost:5173"},
            ),
        ):
            pass

        # Reject non-localhost Origin even with valid session_token and Host
        with (
            pytest.raises(WebSocketDisconnect),
            client.websocket_connect(
                f"/ws/telemetry?token={settings.session_token}",
                headers={"Host": "127.0.0.1:18789", "Origin": "https://evil.com"},
            ),
        ):
            pass

        # Reject invalid session_token even with valid localhost Origin and Host
        with (
            pytest.raises(WebSocketDisconnect),
            client.websocket_connect(
                "/ws/telemetry?token=wrong-token",
                headers={"Host": "127.0.0.1:18789", "Origin": "http://localhost:5173"},
            ),
        ):
            pass

        # Accept valid Host + Origin + session_token, receive session_status, clean unsubscribe
        with client.websocket_connect(
            f"/ws/telemetry?token={settings.session_token}",
            headers={"Host": "127.0.0.1:18789", "Origin": "http://localhost:5173"},
        ) as ws:
            msg = json.loads(ws.receive_text())
            _validate_telemetry_envelopes([msg])
            assert msg["event_type"] == "session_status"
            assert app.state.telemetry_hub.subscriber_count == 1

        assert app.state.telemetry_hub.subscriber_count == 0

        # /api/traces requires valid session_token
        r_unauth = client.get("/api/traces", headers={"Host": "127.0.0.1:18789"})
        assert r_unauth.status_code == 401
        r_auth = client.get(
            "/api/traces",
            headers={"Host": "127.0.0.1:18789", "X-RevLim-Token": settings.session_token},
        )
        assert r_auth.status_code == 200
        assert r_auth.json()["count"] == 0

        # /api/capabilities routes models accurately
        r_cap = client.get(
            "/api/capabilities",
            params={"model": "openai/o3-mini"},
            headers={"Host": "127.0.0.1:18789"},
        )
        assert r_cap.status_code == 200
        assert r_cap.json()["capability_mode"] == "WATCHDOG_ONLY"

    # Verify record_traces=False created zero disk trace files
    assert not (tmp_path / "traces").exists()

    # Slow subscriber drop-oldest on asyncio.Queue(maxsize=4)
    hub = TelemetryHub(queue_maxsize=4)
    slow_q = hub.subscribe()
    for idx in range(10):
        hub.emit({"seq": idx})
    drained = [slow_q.get_nowait()["seq"] for _ in range(4)]
    assert drained == [6, 7, 8, 9]

    # TraceStore RAM byte cap eviction
    capped_settings = _base_settings(tmp_path, trace_max_items=100, trace_max_bytes=1024)
    store = TraceStore(capped_settings)
    for i in range(10):
        store.add({"request_id": f"r-{i}", "blob": "x" * 220})
    assert store.total_bytes <= 1024
    assert len(store) < 10


@pytest.mark.anyio
async def test_loop_breaker_exit_and_call2_failure_clean_termination(tmp_path: Path) -> None:
    """LOOP_BREAKER_EXIT cuts runaway >=1200-token loops; Call-2 500 still emits clean [DONE]."""
    loop_step = (
        "Wait, let me re-check 2x + 6 = 14 at x = 4: evaluating two times four equals eight, "
        "adding six yields fourteen, so let me verify this same check once more carefully. " * 3
        + "\n\n"
    )
    call_idx = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal call_idx
        call_idx += 1
        if call_idx == 1:
            chunks = [
                *[
                    _sse_chunk_bytes(chunk_id="lb-1", created=777, delta={"reasoning": loop_step})
                    for _ in range(14)
                ],
                b"data: [DONE]\n\n",
            ]
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=_ScriptedByteStream(chunks),
            )
        return httpx.Response(500, json={"error": "call2_upstream_down"})

    app = create_app(
        _base_settings(tmp_path, mode="active"),
        upstream_transport=httpx.MockTransport(handler),
    )
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://127.0.0.1:18789",
        ) as client,
    ):
        resp = await client.post(
            "/v1/chat/completions",
            json={
                "model": "deepseek/deepseek-r1",
                "stream": True,
                "messages": [{"role": "user", "content": "Runaway"}],
            },
        )
        assert resp.status_code == 200
        parsed = _parse_sse_events(resp.content)

    assert call_idx == 2
    assert parsed[-1] == {"_done": True}
    assert any(ev.get("choices", [{}])[0].get("finish_reason") == "stop" for ev in parsed)
    envelopes = app.state.telemetry_hub.recent_events
    _validate_telemetry_envelopes(envelopes)
    assert any(
        e["event_type"] == "exit_triggered" and e["payload"]["decision"] == "LOOP_BREAKER_EXIT"
        for e in envelopes
    )


class _AsyncCheckpointCloseStream(httpx.AsyncByteStream):
    """Stream with an async checkpoint in aclose() to verify shielded cancellation cleanup."""

    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = chunks
        self.close_started = 0
        self.close_completed = 0

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for chunk in self._chunks:
            await asyncio.sleep(0)
            yield chunk

    async def aclose(self) -> None:
        self.close_started += 1
        await asyncio.sleep(0)
        self.close_completed += 1


@pytest.mark.anyio
async def test_shielded_cancellation_asgi24_never_started_and_idempotent_cleanup(
    tmp_path: Path,
) -> None:
    """Shielded cleanup closes Call-1/Call-2 once, emits 1 stream_complete, and zeroes active."""
    # 1) Outer anyio.CancelScope cancel mid-Call-1
    c1_stream = _AsyncCheckpointCloseStream(
        [
            _sse_chunk_bytes(chunk_id="sc1", created=1, delta={"reasoning_content": "part 1 "}),
            _sse_chunk_bytes(chunk_id="sc1", created=1, delta={"reasoning_content": "part 2 "}),
        ]
    )
    app1 = create_app(
        _base_settings(tmp_path, mode="observe"),
        upstream_transport=httpx.MockTransport(
            lambda _r: httpx.Response(
                200, headers={"content-type": "text/event-stream"}, stream=c1_stream
            )
        ),
    )
    async with app1.router.lifespan_context(app1):
        resp1 = await app1.state.orchestrator.handle_chat_completions(
            payload={
                "model": "deepseek/deepseek-r1",
                "stream": True,
                "messages": [{"role": "user", "content": "hi"}],
            },
            incoming_headers={},
        )
        with anyio.CancelScope() as cs:
            async for _ in resp1.body_iterator:
                cs.cancel()
        # Extra cleanup call must remain strictly idempotent
        await resp1.body_iterator.aclose()
        await resp1._lifecycle.cleanup()

    assert c1_stream.close_started == 1
    assert c1_stream.close_completed == 1
    assert app1.state.orchestrator.active_requests == 0
    completes1 = [
        e for e in app1.state.telemetry_hub.recent_events if e["event_type"] == "stream_complete"
    ]
    assert len(completes1) == 1
    assert completes1[0]["payload"]["outcome"] == "client_disconnected"
    assert len(app1.state.trace_store) == 1
    _validate_telemetry_envelopes(app1.state.telemetry_hub.recent_events)

    # 2) Outer anyio.CancelScope cancel mid-Call-2
    c2_c1 = _AsyncCheckpointCloseStream(
        [
            *[
                _sse_chunk_bytes(chunk_id="sc2", created=2, delta={"reasoning_content": step})
                for step in OSCILLATION_STEPS
            ],
            _sse_chunk_bytes(
                chunk_id="sc2",
                created=2,
                delta={"reasoning_content": "Extra oscillation tail. " * 6},
            ),
            b"data: [DONE]\n\n",
        ]
    )
    c2_c2 = _AsyncCheckpointCloseStream(
        [
            _sse_chunk_bytes(chunk_id="c2", created=2, delta={"content": "chunk-a "}),
            _sse_chunk_bytes(
                chunk_id="c2", created=2, delta={"content": "chunk-b"}, finish_reason="stop"
            ),
            b"data: [DONE]\n\n",
        ]
    )
    call_num = 0

    def c2_handler(_r: httpx.Request) -> httpx.Response:
        nonlocal call_num
        call_num += 1
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=c2_c1 if call_num == 1 else c2_c2,
        )

    app2 = create_app(
        _base_settings(tmp_path, mode="active"),
        upstream_transport=httpx.MockTransport(c2_handler),
    )
    async with app2.router.lifespan_context(app2):
        resp2 = await app2.state.orchestrator.handle_chat_completions(
            payload={
                "model": "deepseek/deepseek-r1",
                "stream": True,
                "messages": [{"role": "user", "content": "hi"}],
            },
            incoming_headers={},
        )
        with anyio.CancelScope() as cs:
            async for chunk in resp2.body_iterator:
                if b"chunk-a" in chunk:
                    cs.cancel()

    assert c2_c1.close_completed == 1
    assert c2_c2.close_started == 1
    assert c2_c2.close_completed == 1
    assert app2.state.orchestrator.active_requests == 0
    completes2 = [
        e for e in app2.state.telemetry_hub.recent_events if e["event_type"] == "stream_complete"
    ]
    assert len(completes2) == 1
    assert completes2[0]["payload"]["outcome"] == "client_disconnected"
    assert len(app2.state.trace_store) == 1
    _validate_telemetry_envelopes(app2.state.telemetry_hub.recent_events)

    # 3) ASGI 2.4 ClientDisconnect mid-stream AND disconnect during http.response.start
    for fail_on_start in (False, True):
        c3_stream = _AsyncCheckpointCloseStream(
            [
                _sse_chunk_bytes(chunk_id="asgi24", created=3, delta={"reasoning_content": "a"}),
                _sse_chunk_bytes(chunk_id="asgi24", created=3, delta={"reasoning_content": "b"}),
            ]
        )
        app3 = create_app(
            _base_settings(tmp_path, mode="observe"),
            upstream_transport=httpx.MockTransport(
                lambda _r, s=c3_stream: httpx.Response(
                    200, headers={"content-type": "text/event-stream"}, stream=s
                )
            ),
        )
        async with app3.router.lifespan_context(app3):
            scope = {
                "type": "http",
                "asgi": {"version": "3.0", "spec_version": "2.4"},
                "http_version": "1.1",
                "method": "POST",
                "path": "/v1/chat/completions",
                "raw_path": b"/v1/chat/completions",
                "headers": [
                    (b"host", b"127.0.0.1:18789"),
                    (b"content-type", b"application/json"),
                ],
                "query_string": b"",
            }
            req_body = json.dumps(
                {
                    "model": "deepseek/deepseek-r1",
                    "stream": True,
                    "messages": [{"role": "user", "content": "hi"}],
                }
            ).encode("utf-8")
            sent_body = False

            async def receive(body_bytes: bytes = req_body) -> dict[str, Any]:
                nonlocal sent_body
                if not sent_body:
                    sent_body = True
                    return {"type": "http.request", "body": body_bytes, "more_body": False}
                return {"type": "http.disconnect"}

            async def send(msg: dict[str, Any], *, on_start: bool = fail_on_start) -> None:
                if on_start and msg["type"] == "http.response.start":
                    raise ConnectionResetError("disconnect during response start")
                if not on_start and msg["type"] == "http.response.body":
                    raise ConnectionResetError("WinError 10054 mid-stream")

            with pytest.raises(ClientDisconnect):
                await app3(scope, receive, send)

        assert c3_stream.close_started == 1
        assert c3_stream.close_completed == 1
        assert app3.state.orchestrator.active_requests == 0
        completes3 = [
            e
            for e in app3.state.telemetry_hub.recent_events
            if e["event_type"] == "stream_complete"
        ]
        assert len(completes3) == 1
        assert completes3[0]["payload"]["outcome"] == "client_disconnected"
        assert len(app3.state.trace_store) == 1


@pytest.mark.anyio
async def test_prestream_runtime_error_and_non_dict_json_return_502_no_leak(
    tmp_path: Path,
) -> None:
    """Unexpected transport RuntimeError and 200 non-dict JSON return 502 with active_requests=0."""
    secret = "custom-bearer-secret-5566"
    mode = {"case": "crash"}

    def handler(_req: httpx.Request) -> httpx.Response:
        if mode["case"] == "crash":
            raise RuntimeError(f"transport exploded with {secret}")
        return httpx.Response(200, json=[1, 2, 3])

    app = create_app(
        _base_settings(tmp_path, mode="active"),
        upstream_transport=httpx.MockTransport(handler),
    )
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://127.0.0.1:18789",
        ) as client,
    ):
        r_crash = await client.post(
            "/v1/chat/completions",
            json={"model": "deepseek/deepseek-r1", "stream": True, "messages": []},
            headers={"Authorization": f"Bearer {secret}"},
        )
        assert r_crash.status_code == 502
        assert secret not in r_crash.text
        assert app.state.orchestrator.active_requests == 0

        # Direct non-streaming non-dict JSON [1, 2, 3]
        mode["case"] = "list_json"
        r_list_obs = await client.post(
            "/v1/chat/completions",
            json={"model": "deepseek/deepseek-r1", "stream": False, "messages": []},
            headers={"X-RevLim-Mode": "observe"},
        )
        assert r_list_obs.status_code == 502
        assert "non-object JSON" in r_list_obs.json()["detail"]
        assert app.state.orchestrator.active_requests == 0

        # Upgraded stream:false receiving unexpected 200 application/json [1, 2, 3]
        r_list_act = await client.post(
            "/v1/chat/completions",
            json={"model": "deepseek/deepseek-r1", "stream": False, "messages": []},
        )
        assert r_list_act.status_code == 502
        assert app.state.orchestrator.active_requests == 0

    _validate_telemetry_envelopes(app.state.telemetry_hub.recent_events)


@pytest.mark.anyio
async def test_upgraded_stream_false_content_type_multi_tool_calls_and_unexpected_json(
    tmp_path: Path,
) -> None:
    """Upgraded stream: false returns application/json, merges indices (0,1), ignores bool idx."""
    scenario = {"mode": "multi_tc"}

    def handler(_req: httpx.Request) -> httpx.Response:
        if scenario["mode"] == "multi_tc":
            chunks = [
                _sse_chunk_bytes(
                    chunk_id="mtc-1",
                    created=100,
                    delta={
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_0",
                                "type": "function",
                                "function": {"name": "alpha", "arguments": '{"a":'},
                            },
                            {
                                "index": True,
                                "id": "call_bool_ignored",
                                "type": "function",
                                "function": {"name": "bad", "arguments": "999"},
                            },
                            {
                                "index": -1,
                                "id": "call_neg_ignored",
                                "type": "function",
                                "function": {"name": "neg", "arguments": "0"},
                            },
                        ]
                    },
                ),
                _sse_chunk_bytes(
                    chunk_id="mtc-1",
                    created=100,
                    delta={
                        "tool_calls": [
                            {
                                "index": 1,
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "beta", "arguments": '{"b":'},
                            }
                        ]
                    },
                ),
                _sse_chunk_bytes(
                    chunk_id="mtc-1",
                    created=100,
                    delta={
                        "tool_calls": [
                            {"index": 0, "function": {"arguments": " 1}"}},
                            {"index": 1, "function": {"arguments": " 2}"}},
                        ]
                    },
                    finish_reason="tool_calls",
                ),
                b"data: [DONE]\n\n",
            ]
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream; charset=utf-8"},
                stream=_ScriptedByteStream(chunks),
            )
        return httpx.Response(
            200,
            headers={"content-type": "application/json"},
            json={
                "id": "direct-fallback",
                "object": "chat.completion",
                "created": 200,
                "model": "deepseek/deepseek-r1",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "direct-ok"},
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    app = create_app(
        _base_settings(tmp_path, mode="active"),
        upstream_transport=httpx.MockTransport(handler),
    )
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://127.0.0.1:18789",
        ) as client,
    ):
        r_tc = await client.post(
            "/v1/chat/completions",
            json={
                "model": "deepseek/deepseek-r1",
                "stream": False,
                "tools": [{"type": "function", "function": {"name": "alpha"}}],
                "messages": [{"role": "user", "content": "run"}],
            },
        )
        assert r_tc.status_code == 200
        assert r_tc.headers.get("content-type", "").startswith("application/json")
        tcs = r_tc.json()["choices"][0]["message"]["tool_calls"]
        assert [tc["id"] for tc in tcs] == ["call_0", "call_1"]
        assert tcs[0]["function"] == {"name": "alpha", "arguments": '{"a": 1}'}
        assert tcs[1]["function"] == {"name": "beta", "arguments": '{"b": 2}'}

        scenario["mode"] = "json_fallback"
        r_fb = await client.post(
            "/v1/chat/completions",
            json={
                "model": "deepseek/deepseek-r1",
                "stream": False,
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        assert r_fb.status_code == 200
        assert r_fb.headers.get("content-type", "").startswith("application/json")
        assert r_fb.json()["choices"][0]["message"]["content"] == "direct-ok"


@pytest.mark.anyio
async def test_single_chunk_fail_open_split_utf8_eof_trailing_and_eval_ms(
    tmp_path: Path,
) -> None:
    """Single-chunk fail-open, split UTF-8, EOF trailing data frame, and real fail_open eval_ms."""
    single_chunk = (
        _sse_chunk_bytes(chunk_id="sc", created=1, delta={"reasoning_content": "first "})
        + b"data: {broken_json\n\n"
        + _sse_chunk_bytes(
            chunk_id="sc", created=1, delta={"content": "after"}, finish_reason="stop"
        )
        + b"data: [DONE]\n\n"
    )
    split_utf8_chunks = [
        b'data: {"id":"u","choices":[{"index":0,"delta":{"content":"\xe2\x82',
        b'\xac"}}]}\n\ndata: {bad\n\n'
        b'data: {"id":"u","choices":[{"index":0,"delta":{"content":"\xf0\x9f',
        b'\x9a\x80"}}]}\n\ndata: [DONE]\n\n',
    ]
    eof_trailing_no_blank = (
        _sse_chunk_bytes(
            chunk_id="eof", created=9, delta={"reasoning_content": OSCILLATION_STEPS[0]}
        )
        + _sse_chunk_bytes(
            chunk_id="eof",
            created=9,
            delta={"reasoning_content": "trailing reasoning without blank line", "content": "99"},
            finish_reason="stop",
        )[:-2]
    )

    mode = {"v": "single"}

    def handler(_req: httpx.Request) -> httpx.Response:
        if mode["v"] == "single":
            stream_chunks = [single_chunk]
        elif mode["v"] == "utf8":
            stream_chunks = split_utf8_chunks
        else:
            stream_chunks = [eof_trailing_no_blank]
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=_ScriptedByteStream(stream_chunks),
        )

    app = create_app(
        _base_settings(tmp_path, mode="active"),
        upstream_transport=httpx.MockTransport(handler),
    )
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://127.0.0.1:18789",
        ) as client,
    ):
        r_single = await client.post(
            "/v1/chat/completions",
            json={"model": "deepseek/deepseek-r1", "stream": True, "messages": []},
        )
        assert r_single.content == single_chunk

        mode["v"] = "utf8"
        r_utf8 = await client.post(
            "/v1/chat/completions",
            json={"model": "deepseek/deepseek-r1", "stream": True, "messages": []},
        )
        assert r_utf8.content == b"".join(split_utf8_chunks)
        assert "\ufffd" not in r_utf8.text

        mode["v"] = "eof"
        r_eof_stream = await client.post(
            "/v1/chat/completions",
            json={"model": "deepseek/deepseek-r1", "stream": True, "messages": []},
        )
        assert r_eof_stream.status_code == 200
        assert "99" in r_eof_stream.text

        r_eof_upgraded = await client.post(
            "/v1/chat/completions",
            json={"model": "deepseek/deepseek-r1", "stream": False, "messages": []},
        )
        assert r_eof_upgraded.status_code == 200
        assert r_eof_upgraded.json()["choices"][0]["message"]["content"] == "99"
        assert r_eof_upgraded.json()["choices"][0]["finish_reason"] == "stop"

    envelopes = app.state.telemetry_hub.recent_events
    _validate_telemetry_envelopes(envelopes)
    fail_opens = [e for e in envelopes if e["event_type"] == "fail_open"]
    assert len(fail_opens) >= 2
    for fo in fail_opens:
        assert fo["payload"]["eval_ms"] >= 0.0
        assert "pca_2d" not in fo["payload"]
    completes = [e for e in envelopes if e["event_type"] == "stream_complete"]
    assert completes[-1]["payload"]["finish_reason"] == "stop"
    assert completes[-1]["payload"]["est_reasoning_tokens"] > 0


@pytest.mark.anyio
async def test_inline_think_edge_cases_call2_closer_and_multi_chunk_usage(
    tmp_path: Path,
) -> None:
    """Inline <think> edges, unclosed Call-2 </think> closer, and non-doubled Call-2 usage."""
    c2_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal c2_calls
        body = json.loads(request.content.decode("utf-8"))
        tag = body["messages"][0]["content"]
        if tag == "single_think":
            chunks = [
                _sse_chunk_bytes(
                    chunk_id="st",
                    created=1,
                    delta={"content": "<think>" + "".join(OSCILLATION_STEPS) + "</think>42"},
                ),
                _sse_chunk_bytes(chunk_id="st", created=1, delta={}, finish_reason="stop"),
                b"data: [DONE]\n\n",
            ]
        elif tag == "lead_ws":
            chunks = [
                _sse_chunk_bytes(
                    chunk_id="lw", created=2, delta={"content": "\n  <think>ok</think>7"}
                ),
                _sse_chunk_bytes(chunk_id="lw", created=2, delta={}, finish_reason="stop"),
                b"data: [DONE]\n\n",
            ]
        elif tag == "short_lt":
            chunks = [_sse_chunk_bytes(chunk_id="slt", created=3, delta={"content": "<"})]
        elif tag == "short_ltt":
            chunks = [_sse_chunk_bytes(chunk_id="sltt", created=4, delta={"content": "<t"})]
        elif tag == "dual_tool":
            chunks = [
                *[
                    _sse_chunk_bytes(chunk_id="dt", created=5, delta={"reasoning_content": s})
                    for s in OSCILLATION_STEPS[:-1]
                ],
                _sse_chunk_bytes(
                    chunk_id="dt",
                    created=5,
                    delta={
                        "reasoning_content": OSCILLATION_STEPS[-1],
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "tc_disarm",
                                "type": "function",
                                "function": {"name": "fn", "arguments": "{}"},
                            }
                        ],
                    },
                    finish_reason="tool_calls",
                ),
                b"data: [DONE]\n\n",
            ]
        else:
            c2_calls += 1
            if c2_calls == 1:
                first_chunk = {
                    "model": "m-unclosed",
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"content": "<think>"},
                            "finish_reason": None,
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 50,
                        "completion_tokens": 0,
                        "completion_tokens_details": {},
                    },
                }
                step_chunks = [
                    {
                        "model": "m-unclosed",
                        "choices": [{"index": 0, "delta": {"content": s}, "finish_reason": None}],
                        "usage": None,
                    }
                    for s in OSCILLATION_STEPS
                ]
                extra_chunk = {
                    "model": "m-unclosed",
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"content": "extra oscillation step. " * 6},
                            "finish_reason": None,
                        }
                    ],
                }
                chunks = [
                    f"data: {json.dumps(first_chunk)}\n\n".encode(),
                    *[f"data: {json.dumps(p)}\n\n".encode() for p in step_chunks],
                    f"data: {json.dumps(extra_chunk)}\n\n".encode(),
                    b"data: [DONE]\n\n",
                ]
            else:
                chunks = [
                    _sse_chunk_bytes(
                        chunk_id="c2-orig",
                        created=999,
                        model="m-unclosed",
                        delta={"content": "4"},
                        usage={"prompt_tokens": 500, "completion_tokens": 2, "total_tokens": 502},
                    ),
                    _sse_chunk_bytes(
                        chunk_id="c2-orig",
                        created=999,
                        model="m-unclosed",
                        delta={},
                        finish_reason="stop",
                        usage={"prompt_tokens": 500, "completion_tokens": 5, "total_tokens": 505},
                    ),
                    b"data: [DONE]\n\n",
                ]
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=_ScriptedByteStream(chunks),
        )

    app = create_app(
        _base_settings(tmp_path, mode="active"),
        upstream_transport=httpx.MockTransport(handler),
    )
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://127.0.0.1:18789",
        ) as client,
    ):
        for tag, expected in (
            ("single_think", "42"),
            ("lead_ws", "7"),
            ("short_lt", "<"),
            ("short_ltt", "<t"),
            ("dual_tool", "tc_disarm"),
        ):
            resp = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "deepseek/deepseek-r1",
                    "stream": True,
                    "messages": [{"role": "user", "content": tag}],
                },
            )
            assert resp.status_code == 200
            assert expected in resp.text
        assert c2_calls == 0

        r_cut = await client.post(
            "/v1/chat/completions",
            json={
                "model": "deepseek/deepseek-r1",
                "stream": True,
                "messages": [{"role": "user", "content": "unclosed_cut"}],
            },
        )
        assert r_cut.status_code == 200
        events = _parse_sse_events(r_cut.content)

    assert c2_calls == 2
    closer_chunks = [
        ev
        for ev in events
        if ev.get("choices", [{}])[0].get("delta", {}).get("content") == "</think>\n\n"
    ]
    assert len(closer_chunks) == 1
    assert closer_chunks[0]["id"].startswith("chatcmpl-revlim-")
    assert closer_chunks[0]["model"] == "m-unclosed"

    complete = [
        e for e in app.state.telemetry_hub.recent_events if e["event_type"] == "stream_complete"
    ][-1]
    est_r = complete["payload"]["est_reasoning_tokens"]
    final_usage = events[-2]["usage"]
    assert final_usage["prompt_tokens"] == 550
    assert final_usage["completion_tokens"] == est_r + 5
    assert final_usage["total_tokens"] == 550 + est_r + 5
    assert final_usage["completion_tokens_details"]["reasoning_tokens"] == est_r
    _validate_telemetry_envelopes(app.state.telemetry_hub.recent_events)


@pytest.mark.anyio
async def test_openrouter_headroom_edge_values_and_top_level_redacted_downgrade(
    tmp_path: Path,
) -> None:
    """Verify OpenRouter headroom ('0', '-1', 'garbage', absent) and top-level [REDACTED]."""
    or_adapter = OpenRouterAdapter()
    assert or_adapter.parse_headroom({"x-ratelimit-remaining-rpm": "0"}).allows_abort() is False
    assert or_adapter.parse_headroom({"x-ratelimit-remaining-rpm": "-1"}).allows_abort() is False
    assert or_adapter.parse_headroom({"x-ratelimit-remaining-rpm": "garbage"}).remaining_rpm is None
    assert or_adapter.parse_headroom({}).allows_abort() is True

    empty_r = or_adapter.extract_chunk(
        {
            "choices": [
                {
                    "delta": {
                        "reasoning": "",
                        "reasoning_details": [{"type": "reasoning.text", "text": "from-details"}],
                    }
                }
            ]
        }
    )
    assert empty_r.reasoning_text == "from-details"

    redacted_rc = or_adapter.extract_chunk(
        {"choices": [{"delta": {"reasoning_content": "[REDACTED]"}}]}
    )
    assert redacted_rc.has_encrypted_reasoning is True

    # Top-level [REDACTED] must downgrade to WATCHDOG_ONLY before cutting
    calls = 0

    def handler(_req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        chunks = [
            _sse_chunk_bytes(chunk_id="red", created=1, delta={"reasoning": "[REDACTED]"}),
            *[
                _sse_chunk_bytes(chunk_id="red", created=1, delta={"reasoning": s})
                for s in OSCILLATION_STEPS
            ],
            _sse_chunk_bytes(
                chunk_id="red", created=1, delta={"content": "4"}, finish_reason="stop"
            ),
            b"data: [DONE]\n\n",
        ]
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=_ScriptedByteStream(chunks),
        )

    app = create_app(
        _base_settings(tmp_path, mode="active", upstream_base_url="https://openrouter.ai/api/v1"),
        upstream_transport=httpx.MockTransport(handler),
    )
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://127.0.0.1:18789",
        ) as client,
    ):
        resp = await client.post(
            "/v1/chat/completions",
            json={"model": "deepseek/deepseek-r1", "stream": True, "messages": []},
        )
        assert resp.status_code == 200
        assert "4" in resp.text

    assert calls == 1
    complete = app.state.telemetry_hub.recent_events[-1]
    assert complete["payload"]["capability_mode"] == "WATCHDOG_ONLY"
    assert complete["payload"]["intervened"] is False


@pytest.mark.anyio
async def test_hardened_security_middleware_redaction_origin_urls_and_cli_logging(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify middleware order, Cookie/CE strip, caller secret redaction, Origin, URLs, and CLI."""
    captured_headers: list[dict[str, str]] = []
    non_sk_bearer = "custom-vllm-token-998877"
    short_api_key = "k99887"
    cookie_secret = "session_cookie_secret_xyz"

    def handler(request: httpx.Request) -> httpx.Response:
        captured_headers.append(dict(request.headers))
        return httpx.Response(
            401,
            text=(
                f"Rejected {non_sk_bearer} and {short_api_key} and "
                f"cookie={cookie_secret} and enc=custom%2Dvllm%2Dtoken%2D998877"
            ),
        )

    app = create_app(
        _base_settings(
            tmp_path,
            mode="observe",
            max_request_body_bytes=1024,
            record_traces=True,
        ),
        upstream_transport=httpx.MockTransport(handler),
    )
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://127.0.0.1:18789",
        ) as client,
    ):
        # 1) Middleware order: evil Host + oversized -> 400 (not 413)
        r_order = await client.post(
            "/v1/chat/completions",
            content=b"x" * 1200,
            headers={"Host": "evil.com", "Content-Type": "application/json"},
        )
        assert r_order.status_code == 400
        assert r_order.json()["detail"] == "Invalid host header"

        # 2) Valid Host + localhost Origin + chunked oversized -> 413 WITH CORS header
        async def over_stream() -> AsyncIterator[bytes]:
            yield b'{"model":"m","messages":[{"role":"user","content":"'
            yield b"a" * 1200
            yield b'"}]}'

        r_cors_413 = await client.post(
            "/v1/chat/completions",
            content=over_stream(),
            headers={
                "Host": "127.0.0.1:18789",
                "Origin": "http://localhost:5173",
                "Content-Type": "application/json",
            },
        )
        assert r_cors_413.status_code == 413
        assert r_cors_413.headers.get("access-control-allow-origin") == "http://localhost:5173"

        # 3) Outbound Cookie & Content-Encoding stripped + non-sk caller secrets scrubbed
        #    while short cookie v=1 does NOT mangle JSON "1"
        r_err = await client.post(
            "/v1/chat/completions",
            json={"model": "m", "stream": True, "messages": [{"role": "user", "content": "1"}]},
            headers={
                "Authorization": f"Bearer {non_sk_bearer}",
                "x-api-key": short_api_key,
                "Cookie": f"v=1; sid={cookie_secret}",
                "Content-Encoding": "gzip",
            },
        )
        assert r_err.status_code == 401
        for leaked in (
            non_sk_bearer,
            short_api_key,
            cookie_secret,
            "custom%2Dvllm%2Dtoken%2D998877",
        ):
            assert leaked not in r_err.text
        out_hdrs = {k.lower(): v for k, v in captured_headers[-1].items()}
        assert "cookie" not in out_hdrs
        assert "content-encoding" not in out_hdrs

        # Verify short cookie v=1 did NOT turn "1" into "[REDACTED]" in trace JSON
        trace_text = (tmp_path / "traces" / "revlim_traces.jsonl").read_text(encoding="utf-8")
        assert '"schema_version": "2.0.0"' in trace_text
        for leaked in (non_sk_bearer, short_api_key, cookie_secret):
            assert leaked not in trace_text

        # 4) /api/traces Origin enforcement (bad Origin -> 403, absent Origin -> 200)
        tok = app.state.settings.session_token
        for bad_origin in ("http://localhost.evil.com", "https://evil.com", "null", ""):
            r_tr_bad = await client.get(
                "/api/traces",
                params={"token": tok},
                headers={"Origin": bad_origin},
            )
            assert r_tr_bad.status_code == 403, bad_origin

        r_tr_cli = await client.get("/api/traces", params={"token": tok})
        assert r_tr_cli.status_code == 200

        # 5) /api/capabilities model param secret scrubbing
        r_cap = await client.get(
            "/api/capabilities",
            params={"model": "sk-or-v1-LEAKEDCAP987654"},
        )
        assert r_cap.status_code == 200
        assert "sk-or-v1-LEAKEDCAP987654" not in r_cap.text

    # 6) /ws/telemetry rejects Origin: null
    with (
        TestClient(app, base_url="http://127.0.0.1:18789") as tc,
        pytest.raises(WebSocketDisconnect),
        tc.websocket_connect(
            f"/ws/telemetry?token={app.state.settings.session_token}",
            headers={"Host": "127.0.0.1:18789", "Origin": "null"},
        ),
    ):
        pass

    # 7) MaxBodySizeMiddleware post-start safety (never raises 413 after http.response.start)
    async def dummy_app(_scope: Any, receive: Any, send: Any) -> None:
        await send({"type": "http.response.start", "status": 200, "headers": []})
        msg = await receive()
        assert msg["type"] == "http.request"
        await send({"type": "http.response.body", "body": b"ok", "more_body": False})

    mw = MaxBodySizeMiddleware(dummy_app, max_bytes=10)
    rec_msgs = iter(
        [
            {"type": "http.request", "body": b"x" * 100, "more_body": False},
        ]
    )
    sent_events: list[dict[str, Any]] = []
    await mw(
        {"type": "http", "headers": []},
        lambda: asyncio.sleep(0, result=next(rec_msgs)),
        lambda m: asyncio.sleep(0, result=sent_events.append(m)),
    )
    assert sent_events[0]["status"] == 200

    # 8) Hardened URL validator + _join_chat_completions_url
    cfg = _base_settings(tmp_path)
    for bad_url in (
        "https://openrouter.ai/api/v1/%2e%2e/secret",
        "https://openrouter.ai/api/v1/%252e%252e/secret",
        "https://openrouter.ai../api/v1",
        "https://openrouter.ai/api/v1?x=1",
        "https://openrouter.ai/api/v1/%5c/evil",
    ):
        with pytest.raises(UpstreamSecurityError):
            validate_upstream_url(bad_url, cfg)
    assert (
        _join_chat_completions_url("https://openrouter.ai/api/v1")
        == "https://openrouter.ai/api/v1/chat/completions"
    )

    # 9) CLI access_log=False, dictConfig filter survival, and %20 formatting safety
    captured_uvicorn: dict[str, Any] = {}
    monkeypatch.setattr(uvicorn, "run", lambda *a, **kw: captured_uvicorn.update(kw))
    rc = cli.main(["serve", "--offline-tier0"])
    assert rc == 0
    assert captured_uvicorn["access_log"] is False
    log_cfg = captured_uvicorn["log_config"]
    assert "revlim_secret_redact" in log_cfg["filters"]
    logging.config.dictConfig(log_cfg)

    buf = io.StringIO()
    sh = logging.StreamHandler(buf)
    sh.setFormatter(logging.Formatter("%(message)s"))
    filt = cli.SecretRedactingFilter(extra_secrets=("tok_secret_value_123",))
    sh.addFilter(filt)
    rec = logging.LogRecord(
        "uvicorn.access",
        logging.INFO,
        "",
        0,
        '%s - "%s %s HTTP/%s" %d',
        ("127.0.0.1:5000", "GET", "/ws/telemetry?token=tok_secret_value_123&q=a%20b", "1.1", 101),
        None,
    )
    sh.handle(rec)
    logged = buf.getvalue()
    assert "tok_secret_value_123" not in logged
    assert "a%20b" in logged

    # 10) TelemetryHub(maxsize=64) drop-oldest with >= 65 unread events
    hub64 = TelemetryHub(queue_maxsize=64)
    q64 = hub64.subscribe()
    for idx in range(68):
        hub64.emit({"seq": idx})
    seqs = [q64.get_nowait()["seq"] for _ in range(64)]
    assert seqs[0] == 4
    assert seqs[-1] == 67



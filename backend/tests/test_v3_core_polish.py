from __future__ import annotations

import json
import threading
from collections.abc import AsyncIterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
from fastapi.testclient import TestClient

from revlim.config import RevLimSettings
from revlim.context.noise_filter import NoiseFilter
from revlim.core.envelope import ProtocolKind, normalize_request
from revlim.core.pricing import PricingCatalog
from revlim.core.receipts import ReceiptSummary, format_cli_receipt
from revlim.detector.output_guard import OutputGuard
from revlim.proxy.app import create_app
from revlim.proxy.seatbelt import SeatbeltConfig, SeatbeltPipeline
from revlim.proxy.seatbelt_routes import _StreamUsageTap
from revlim.proxy.sse import (
    build_anthropic_graceful_stop_sse,
    build_responses_graceful_stop_sse,
    extract_anthropic_thinking_delta,
    extract_chat_reasoning_delta,
    extract_responses_reasoning_delta,
)


class _ChunkStream(httpx.AsyncByteStream):
    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = chunks
        self.consumed = 0

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for ch in self._chunks:
            self.consumed += 1
            yield ch

    async def aclose(self) -> None:
        return


def test_chat_completions_zero_touch_raw_byte_identity() -> None:
    captured: list[bytes] = []

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("content-length", "0"))
            raw = self.rfile.read(length)
            captured.append(raw)
            parsed = json.loads(raw.decode("utf-8"))
            if parsed.get("stream"):
                sse = (
                    b'data: {"id":"chatcmpl-s","object":"chat.completion.chunk",'
                    b'"model":"gpt-4o-mini","choices":[{"index":0,'
                    b'"delta":{"role":"assistant","content":"ok"},"finish_reason":null}]}\n\n'
                    b'data: {"id":"chatcmpl-s","object":"chat.completion.chunk",'
                    b'"model":"gpt-4o-mini","choices":[{"index":0,'
                    b'"delta":{},"finish_reason":"stop"}]}\n\n'
                    b"data: [DONE]\n\n"
                )
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(sse)))
                self.end_headers()
                self.wfile.write(sse)
                return

            out = json.dumps(
                {
                    "id": "chatcmpl-raw",
                    "object": "chat.completion",
                    "model": "gpt-4o-mini",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "ok"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6},
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def log_message(self, format: str, *args: object) -> None:
            return

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = int(srv.server_address[1])
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        app = create_app(
            RevLimSettings(offline_tier0=True, upstream_base_url=f"http://127.0.0.1:{port}")
        )
        with TestClient(app, base_url="http://127.0.0.1:18789") as client:
            unusual_stream = (
                b'{   "messages":[ {"role":"user","content":"hi"} ],'
                b'  "stream":  true,   "model":"gpt-4o-mini" }'
            )
            r1 = client.post(
                "/v1/chat/completions",
                content=unusual_stream,
                headers={"content-type": "application/json", "authorization": "Bearer sk-test"},
            )
            assert r1.status_code == 200
            assert captured[-1] == unusual_stream

            unusual_nonstream = (
                b'{   "messages":[ {"role":"user","content":"hi"} ],'
                b'  "stream":  false,   "model":"gpt-4o-mini" }'
            )
            r2 = client.post(
                "/v1/chat/completions",
                content=unusual_nonstream,
                headers={
                    "content-type": "application/json",
                    "authorization": "Bearer sk-test",
                    "x-revlim-mode": "observe",
                },
            )
            assert r2.status_code == 200
            assert captured[-1] == unusual_nonstream
    finally:
        srv.shutdown()
        srv.server_close()


def test_cross_provider_reasoning_extraction_and_no_double_counting() -> None:
    assert (
        extract_chat_reasoning_delta(
            {"reasoning_content": "primary", "reasoning": "dup", "thinking": "dup2"}
        )
        == "primary"
    )
    assert extract_chat_reasoning_delta({"reasoning": "or-text"}) == "or-text"
    assert extract_chat_reasoning_delta({"thinking": "alt-text"}) == "alt-text"
    assert (
        extract_chat_reasoning_delta(
            {
                "reasoning_details": [
                    {"type": "reasoning.text", "text": "step1 "},
                    {"type": "reasoning.summary", "summary": "sum2"},
                ]
            }
        )
        == "step1 sum2"
    )

    assert (
        extract_anthropic_thinking_delta(
            {"type": "content_block_delta", "delta": {"type": "thinking_delta", "thinking": "hmm"}}
        )
        == "hmm"
    )
    assert (
        extract_anthropic_thinking_delta(
            {
                "type": "content_block_delta",
                "delta": {"type": "signature_delta", "signature": "sig123"},
            }
        )
        == ""
    )
    assert (
        extract_responses_reasoning_delta(
            {"type": "response.reasoning_summary_text.delta", "delta": "checking"}
        )
        == "checking"
    )
    assert (
        extract_responses_reasoning_delta(
            {"type": "response.reasoning_text.delta", "delta": "deriving"}
        )
        == "deriving"
    )


def test_stream_usage_tap_across_all_three_protocols() -> None:
    tap_ant = _StreamUsageTap(ProtocolKind.ANTHROPIC_MESSAGES)
    tap_ant.feed_bytes(
        b'data: {"type":"content_block_start","index":1,'
        b'"content_block":{"type":"thinking","thinking":""}}\n\n'
        b'data: {"type":"content_block_delta","delta":{"type":"thinking_delta",'
        b'"thinking":"abc"}}\n\n'
        b'data: {"type":"content_block_delta","delta":{"type":"signature_delta",'
        b'"signature":"ignoreme"}}\n\n'
        b'data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"hi"}}\n\n'
    )
    assert tap_ant.reasoning_chars == 3
    assert tap_ant.content_chars == 2
    assert tap_ant.thinking_deltas == 1
    assert tap_ant.active_block_index == 1
    assert tap_ant.block_open is True
    assert tap_ant.last_content_delta == "hi"
    assert tap_ant.last_reasoning_delta == "abc"

    tap_res = _StreamUsageTap(ProtocolKind.OPENAI_RESPONSES)
    tap_res.feed_bytes(
        b'data: {"type":"response.created","response":{"id":"resp_abc","model":"o4-mini"}}\n\n'
        b'data: {"type":"response.reasoning_summary_text.delta","delta":"plan"}\n\n'
        b'data: {"type":"response.output_text.delta","delta":"done"}\n\n'
        b'data: {"type":"response.incomplete","response":{"usage":{"output_tokens":9}}}\n\n'
    )
    assert tap_res.response_id == "resp_abc"
    assert tap_res.response_model == "o4-mini"
    assert tap_res.reasoning_chars == 4
    assert tap_res.content_chars == 4
    assert tap_res.usage["output_tokens"] == 9

    tap_chat = _StreamUsageTap(ProtocolKind.OPENAI_CHAT)
    tap_chat.feed_bytes(
        b'data: {"choices":[{"delta":{"reasoning_details":'
        b'[{"type":"reasoning.text","text":"think"}]}}]}\n\n'
        b'data: {"choices":[{"delta":{"content":"ans"}}]}\n\n'
    )
    assert tap_chat.reasoning_chars == 5
    assert tap_chat.content_chars == 3


def test_graceful_terminal_sse_builders() -> None:
    ant = build_anthropic_graceful_stop_sse(content_block_index=2, output_tokens=77).decode()
    assert "event: content_block_stop" in ant
    assert '"stop_reason": "end_turn"' in ant
    assert '"output_tokens": 77' in ant
    assert "event: message_stop" in ant

    res = build_responses_graceful_stop_sse(
        response_id="resp_1", model="o4-mini", output_tokens=55
    ).decode()
    assert "event: response.incomplete" in res
    assert '"status": "incomplete"' in res
    assert '"reason": "revlim_loop_stop"' in res
    assert '"output_tokens": 55' in res


def test_anthropic_and_responses_active_vs_shadow_graceful_loop_stop() -> None:
    loop_line = "I am repeating the exact same verification step again without progress.\n"

    def _make_anthropic_chunks() -> list[bytes]:
        chunks = [
            b'event: message_start\ndata: {"type":"message_start",'
            b'"message":{"id":"msg_1","usage":{"input_tokens":10}}}\n\n',
            b'event: content_block_start\ndata: {"type":"content_block_start",'
            b'"index":0,"content_block":{"type":"text","text":""}}\n\n',
        ]
        for _ in range(25):
            ev = json.dumps(
                {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "text_delta", "text": loop_line},
                }
            )
            chunks.append(f"event: content_block_delta\ndata: {ev}\n\n".encode())
        chunks.append(b'event: message_stop\ndata: {"type":"message_stop"}\n\n')
        return chunks

    def _make_responses_chunks() -> list[bytes]:
        chunks = [
            b'event: response.created\ndata: {"type":"response.created",'
            b'"response":{"id":"resp_loop_1","model":"o4-mini"}}\n\n',
        ]
        for _ in range(25):
            ev = json.dumps(
                {"type": "response.output_text.delta", "delta": loop_line}
            )
            chunks.append(f"event: response.output_text.delta\ndata: {ev}\n\n".encode())
        chunks.append(
            b'event: response.completed\ndata: {"type":"response.completed",'
            b'"response":{"usage":{"output_tokens":500}}}\n\n'
        )
        return chunks

    streams: list[_ChunkStream] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/messages"):
            s = _ChunkStream(_make_anthropic_chunks())
        else:
            s = _ChunkStream(_make_responses_chunks())
        streams.append(s)
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=s)

    # Active mode: must terminate both streams gracefully before all 25 chunks arrive
    app_active = create_app(
        RevLimSettings(offline_tier0=True, mode="active"),
        upstream_transport=httpx.MockTransport(_handler),
        seatbelt_config=SeatbeltConfig(default_mode="active"),
    )
    with TestClient(app_active, base_url="http://127.0.0.1:18789") as client:
        r_ant = client.post(
            "/v1/messages",
            json={
                "model": "claude-sonnet-4-5",
                "max_tokens": 512,
                "stream": True,
                "messages": [{"role": "user", "content": "hi"}],
            },
            headers={"x-api-key": "sk-ant-test"},
        )
        assert r_ant.status_code == 200
        assert "event: content_block_stop" in r_ant.text
        assert '"stop_reason": "end_turn"' in r_ant.text
        assert "event: message_stop" in r_ant.text
        assert streams[-1].consumed < 25

        r_res = client.post(
            "/v1/responses",
            json={"model": "o4-mini", "stream": True, "input": "hi"},
            headers={"authorization": "Bearer sk-test"},
        )
        assert r_res.status_code == 200
        assert "event: response.incomplete" in r_res.text
        assert '"reason": "revlim_loop_stop"' in r_res.text
        assert '"id": "resp_loop_1"' in r_res.text
        assert streams[-1].consumed < 25

        summary = app_active.state.seatbelt.receipt_summary(window="all_time")
        assert summary.output_loops_caught == 2

    # Shadow mode: must NOT cut the stream early, but still record detection in receipt
    app_shadow = create_app(
        RevLimSettings(offline_tier0=True, mode="observe"),
        upstream_transport=httpx.MockTransport(_handler),
        seatbelt_config=SeatbeltConfig(default_mode="shadow"),
    )
    with TestClient(app_shadow, base_url="http://127.0.0.1:18789") as client:
        r_sh = client.post(
            "/v1/messages",
            json={
                "model": "claude-sonnet-4-5",
                "max_tokens": 512,
                "stream": True,
                "messages": [{"role": "user", "content": "hi"}],
            },
            headers={"x-api-key": "sk-ant-test"},
        )
        assert r_sh.status_code == 200
        assert streams[-1].consumed == 28
        sh_summary = app_shadow.state.seatbelt.receipt_summary(window="all_time")
        assert sh_summary.output_loops_caught == 1


def test_anti_false_positive_json_code_and_parallel_tools() -> None:
    # 1. Realistic structured JSON array with repeating keys must not false-positive
    guard_json = OutputGuard()
    records = [
        {
            "id": idx,
            "service": f"svc-{idx:02d}",
            "region": "us-east-1" if idx % 2 == 0 else "eu-west-1",
            "status": "healthy",
            "latency_ms": 12 + idx * 3,
        }
        for idx in range(1, 25)
    ]
    json_payload = json.dumps(records, indent=2)
    for i in range(0, len(json_payload), 64):
        ev = guard_json.feed(json_payload[i : i + 64])
        assert not ev.should_stop, f"False positive on structured JSON: {ev.detail}"

    # 2. Realistic fenced Python test boilerplate must not false-positive
    guard_code = OutputGuard()
    code_lines = ["```python", "def test_matrix():"]
    for idx in range(1, 16):
        code_lines.append(f"    assert compute_metric(row={idx}, scale=2) == {idx * 2}")
    code_lines.append("```")
    code_block = "\n".join(code_lines)
    for i in range(0, len(code_block), 48):
        ev = guard_code.feed(code_block[i : i + 48])
        assert not ev.should_stop, f"False positive on fenced code: {ev.detail}"

    # 3. Tool-call JSON deltas set has_tool_call_delta so stream guard never aborts tool calls
    tap_tool = _StreamUsageTap(ProtocolKind.ANTHROPIC_MESSAGES)
    tap_tool.feed_bytes(
        b'data: {"type":"content_block_start","index":0,'
        b'"content_block":{"type":"tool_use","id":"toolu_1","name":"read_file"}}\n\n'
        b'data: {"type":"content_block_delta","index":0,'
        b'"delta":{"type":"input_json_delta","partial_json":"{\\"path\\":\\"a.py\\"}"}}\n\n'
    )
    assert tap_tool.has_tool_call_delta is True

    # 4. Parallel read-only tool calls across distinct targets must not trigger agent doom loop
    sb = SeatbeltPipeline(SeatbeltConfig(default_mode="active"))
    try:
        parallel_payload = {
            "model": "gpt-4o-mini",
            "messages": [
                {"role": "user", "content": "Inspect all 4 files"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": f"call_{idx}",
                            "type": "function",
                            "function": {
                                "name": "read_file",
                                "arguments": json.dumps({"path": f"src/mod_{idx}.py"}),
                            },
                        }
                        for idx in range(4)
                    ],
                },
                *[
                    {"role": "tool", "tool_call_id": f"call_{idx}", "content": f"module {idx} ok"}
                    for idx in range(4)
                ],
            ],
        }
        pf = sb.preflight(parallel_payload, path="/v1/chat/completions", headers={})
        assert pf.short_circuit is False
    finally:
        sb.close()


def test_pricing_free_or_local_and_free_tier_receipt_metrics() -> None:
    cat = PricingCatalog()
    assert cat.is_free_or_local("nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free")
    assert cat.is_free_or_local("openrouter/free")
    assert cat.is_free_or_local("lmstudio/qwen3")
    assert cat.is_free_or_local("ollama/llama3")
    assert not cat.is_free_or_local("claude-sonnet-4-5")

    summary = ReceiptSummary(
        window_label="session",
        requests_total=4,
        shadow_requests=4,
        active_requests=0,
        actual_spend_usd=0.0,
        saved_usd=0.0,
        shadow_would_save_usd=0.0,
        saved_tokens=0,
        shadow_would_save_tokens=1450,
        saved_ms=0.0,
        shadow_would_save_ms=12000.0,
        reasoning_loops_caught=2,
        output_loops_caught=0,
        agent_doom_loops_caught=0,
        noise_chars_trimmed=0,
        cache_hits=3,
        cache_busts=0,
        failovers=0,
        budget_blocks=0,
    )
    rendered = format_cli_receipt(summary)
    assert "1,450 tok" in rendered
    assert "free/local run" in rendered
    assert "Tip:" in rendered


def test_noise_filter_skips_blocks_behind_cache_control_breakpoint() -> None:
    huge_log = "\n".join(f"[INFO] noisy line {i} payload=abcdef012345" for i in range(400))
    payload = {
        "model": "claude-sonnet-4-5",
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "t1",
                        "content": huge_log,
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
            },
            {"role": "assistant", "content": [{"type": "text", "text": "noted"}]},
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "next",
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
            },
        ],
    }
    env = normalize_request(payload, path="/v1/messages")
    nf = NoiseFilter()
    res = nf.apply(payload, env, session=None, shadow_mode=False)
    assert res.blocks_skipped_cache_guard >= 1
    assert res.chars_saved == 0

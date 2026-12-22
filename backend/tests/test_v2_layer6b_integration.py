"""Milestone 6B full-stack integration tests for FastAPI, CLI & failover."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
from fastapi.testclient import TestClient

from revlim import cli
from revlim.config import RevLimSettings
from revlim.core.envelope import ProtocolKind
from revlim.proxy.app import create_app
from revlim.proxy.seatbelt import SeatbeltConfig
from revlim.routing import FailoverRouter, FailoverTarget, SpendConfig


def _client(app: Any) -> TestClient:
    return TestClient(app, base_url="http://127.0.0.1:18789")


def _make_settings(token: str = "tok-" + "a" * 32) -> RevLimSettings:
    return RevLimSettings(
        host="127.0.0.1",
        port=18789,
        session_token=token,
        offline_tier0=True,
        upstream_base_url="http://127.0.0.1:9991",
    )


def _anthropic_doom_payload(*, stream: bool = False) -> dict[str, Any]:
    msgs: list[dict[str, Any]] = [{"role": "user", "content": "Fix tests"}]
    for i in range(3):
        msgs.append(
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": f"c{i}",
                        "name": "bash",
                        "input": {"command": "pytest"},
                    }
                ],
            }
        )
        msgs.append(
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": f"c{i}",
                        "content": "AssertionError: boom\n1 failed",
                        "is_error": True,
                    }
                ],
            }
        )
    return {
        "model": "claude-sonnet-4-6",
        "max_tokens": 256,
        "stream": stream,
        "messages": msgs,
    }


def test_v2_control_endpoints_auth_and_validation() -> None:
    cfg = _make_settings()
    app = create_app(cfg, seatbelt_config=SeatbeltConfig(default_mode="shadow"))
    with _client(app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["seatbelt_enabled"] is True
        assert h.json()["seatbelt_mode"] == "shadow"

        # Unauthorized without token
        assert client.get("/api/v2/receipt").status_code == 401
        assert client.get("/api/v2/seatbelt/status").status_code == 401

        # Forbidden disallowed Origin
        bad = client.get(
            "/api/v2/receipt",
            headers={
                "Origin": "https://evil.example",
                "X-RevLim-Token": cfg.session_token,
            },
        )
        assert bad.status_code == 403

        # Valid token succeeds and validates window parameter
        auth = {"X-RevLim-Token": cfg.session_token}
        bad_win = client.get("/api/v2/receipt?window=nope", headers=auth)
        assert bad_win.status_code == 400
        rec = client.get("/api/v2/receipt?window=today", headers=auth)
        assert rec.status_code == 200
        assert rec.json()["window_label"] == "today"
        assert "formatted" in rec.json()
        assert client.get("/api/v2/seatbelt/status", headers=auth).status_code == 200
        assert client.get("/api/v2/receipt/recent", headers=auth).status_code == 200


def test_anthropic_messages_streaming_usage_doom_breaker_and_cap(
    tmp_path: Path,
) -> None:
    cfg = _make_settings()
    upstream_calls = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal upstream_calls
        upstream_calls += 1
        assert req.url.path == "/v1/messages"
        body = json.loads(req.content.decode("utf-8"))
        if body.get("stream"):
            sse = (
                "event: message_start\n"
                'data: {"type":"message_start","message":{"usage":'
                '{"input_tokens":200,"cache_read_input_tokens":1000,'
                '"cache_creation_input_tokens":0}}}\n\n'
                "event: content_block_delta\n"
                'data: {"type":"content_block_delta","index":0,'
                '"delta":{"type":"text_delta","text":"All good."}}\n\n'
                "event: message_delta\n"
                'data: {"type":"message_delta","usage":{"output_tokens":50}}\n\n'
                'event: message_stop\ndata: {"type":"message_stop"}\n\n'
            )
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=sse.encode("utf-8"),
            )
        return httpx.Response(
            200,
            json={
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-4-6",
                "content": [{"type": "text", "text": "Done"}],
                "usage": {
                    "input_tokens": 500,
                    "output_tokens": 100,
                    "cache_read_input_tokens": 2000,
                },
            },
        )

    sb_cfg = SeatbeltConfig(
        default_mode="active",
        db_path=tmp_path / "m6b.sqlite3",
        spend=SpendConfig(session_cap_usd=0.05),
    )
    app = create_app(
        cfg,
        upstream_transport=httpx.MockTransport(handler),
        seatbelt_config=sb_cfg,
    )
    with _client(app) as client:
        # 1. Streaming Anthropic call parses split message_start/message_delta usage
        r_sse = client.post(
            "/v1/messages",
            headers={"X-RevLim-Session": "an_stream"},
            json={
                "model": "claude-sonnet-4-6",
                "max_tokens": 128,
                "stream": True,
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        assert r_sse.status_code == 200
        assert r_sse.headers["x-revlim-mode"] == "active"
        assert "All good." in r_sse.text
        assert upstream_calls == 1

        # 2. Streaming doom loop short-circuits as Anthropic SSE (no upstream call)
        r_cb = client.post(
            "/v1/messages",
            headers={"X-RevLim-Session": "an_loop"},
            json=_anthropic_doom_payload(stream=True),
        )
        assert r_cb.status_code == 200
        assert "Circuit Breaker" in r_cb.text
        assert "event: message_stop" in r_cb.text
        assert upstream_calls == 1

        # 3. Spend cap blocks next paid call with Anthropic 429 error shape
        sess = app.state.seatbelt.sessions.get_or_create("sid:an_cap")
        app.state.seatbelt.spend_guard.record_spend(
            "sid:an_cap", 0.06, session=sess
        )
        r_cap = client.post(
            "/v1/messages",
            headers={"X-RevLim-Session": "an_cap"},
            json={
                "model": "claude-sonnet-4-6",
                "max_tokens": 64,
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        assert r_cap.status_code == 429
        assert r_cap.json()["error"]["type"] == "rate_limit_error"

        rec = client.get(
            "/api/v2/receipt?window=today",
            headers={"X-RevLim-Token": cfg.session_token},
        ).json()
        assert rec["cache_hits"] == 1
        assert rec["agent_doom_loops_caught"] == 1
        assert rec["budget_blocks"] == 1


def test_openai_responses_and_pre_first_byte_failover_route() -> None:
    cfg = _make_settings()
    seen_hosts: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen_hosts.append(f"{req.url.host}:{req.url.port}")
        if req.url.port == 9991:
            return httpx.Response(503, text="overloaded")
        return httpx.Response(
            200,
            json={
                "id": "resp_ok",
                "object": "response",
                "output": [],
                "usage": {
                    "input_tokens": 300,
                    "output_tokens": 80,
                    "total_tokens": 380,
                },
            },
        )

    router = FailoverRouter(
        [
            FailoverTarget(
                name="primary",
                base_url="http://127.0.0.1:9991",
                protocols=frozenset({ProtocolKind.OPENAI_RESPONSES}),
                priority=1,
            ),
            FailoverTarget(
                name="backup",
                base_url="http://127.0.0.1:9992",
                protocols=frozenset({ProtocolKind.OPENAI_RESPONSES}),
                priority=2,
            ),
        ]
    )
    app = create_app(
        cfg,
        upstream_transport=httpx.MockTransport(handler),
        seatbelt_config=SeatbeltConfig(default_mode="shadow"),
        failover_router=router,
    )
    with _client(app) as client:
        # Stateless /v1/responses fails over 9991 -> 9992 cleanly
        r_ok = client.post(
            "/v1/responses",
            json={"model": "gpt-5", "store": False, "input": "hello"},
        )
        assert r_ok.status_code == 200
        assert r_ok.headers["x-revlim-failover"] == "true"
        assert seen_hosts == ["127.0.0.1:9991", "127.0.0.1:9992"]

        # Stateful previous_response_id MUST NOT fail over
        seen_hosts.clear()
        r_st = client.post(
            "/v1/responses",
            json={
                "model": "gpt-5",
                "previous_response_id": "resp_prev",
                "input": "continue",
            },
        )
        assert r_st.status_code == 503
        assert len(seen_hosts) == 1


def test_chat_completions_shadow_passthrough_records_receipt() -> None:
    cfg = _make_settings()

    def handler(req: httpx.Request) -> httpx.Response:
        sse = (
            'data: {"id":"c1","object":"chat.completion.chunk","created":1,'
            '"model":"gpt-4o-mini","choices":[{"index":0,'
            '"delta":{"content":"Hi!"},"finish_reason":"stop"}],'
            '"usage":{"prompt_tokens":100,"completion_tokens":10,'
            '"total_tokens":110}}\n\n'
            "data: [DONE]\n\n"
        )
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=sse.encode("utf-8"),
        )

    app = create_app(
        cfg,
        upstream_transport=httpx.MockTransport(handler),
        seatbelt_config=SeatbeltConfig(default_mode="shadow"),
    )
    with _client(app) as client:
        r = client.post(
            "/v1/chat/completions",
            headers={"X-RevLim-Session": "chat_v2_test"},
            json={
                "model": "gpt-4o-mini",
                "stream": True,
                "messages": [{"role": "user", "content": "Say hi"}],
            },
        )
        assert r.status_code == 200
        assert r.headers["x-revlim-mode"] == "shadow"
        assert r.headers["x-revlim-session"] == "sid:chat_v2_test"
        rec = client.get(
            "/api/v2/receipt?window=today&session_id=sid:chat_v2_test",
            headers={"X-RevLim-Token": cfg.session_token},
        ).json()
        assert rec["requests_total"] == 1
        assert rec["shadow_requests"] == 1


def test_cli_init_and_receipt_commands(tmp_path: Path, capsys) -> None:
    home = tmp_path / "home"
    claude = home / ".claude" / "settings.json"
    claude.parent.mkdir(parents=True)
    claude.write_text('{"env": {}}', encoding="utf-8")

    # Dry-run via CLI
    assert cli.main(["init", "--home-dir", str(home), "--tools", "claude_code"]) == 0
    assert json.loads(claude.read_text(encoding="utf-8")) == {"env": {}}
    out_dry = capsys.readouterr().out
    assert "127.0.0.1:18789" in out_dry

    # Apply + rollback via CLI
    assert (
        cli.main(
            [
                "init",
                "--home-dir",
                str(home),
                "--tools",
                "claude_code",
                "--apply",
                "--json",
            ]
        )
        == 0
    )
    applied_json = json.loads(capsys.readouterr().out)
    assert applied_json["applied_tools"] == ["claude_code"]
    assert (
        json.loads(claude.read_text(encoding="utf-8"))["env"]["ANTHROPIC_BASE_URL"]
        == "http://127.0.0.1:18789"
    )
    assert cli.main(["init", "--home-dir", str(home), "--rollback"]) == 0
    capsys.readouterr()
    assert json.loads(claude.read_text(encoding="utf-8")) == {"env": {}}

    # Receipt CLI handles missing DB gracefully
    missing_db = tmp_path / "missing.sqlite3"
    assert cli.main(["receipt", "--db-path", str(missing_db), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["requests_total"] == 0

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest
from fastapi.testclient import TestClient

from revlim.config import RevLimSettings, scrub_secrets
from revlim.proxy.app import create_app
from revlim.proxy.providers import (
    BUILTIN_PROVIDERS,
    infer_upstream_base_url,
    join_provider_url,
    resolve_provider_prefix,
)
from revlim.proxy.security import UpstreamSecurityError, validate_upstream_url


def test_provider_registry_and_no_double_v1_joining() -> None:
    assert resolve_provider_prefix("gemini") is not None
    assert resolve_provider_prefix("google") == resolve_provider_prefix("gemini")
    assert resolve_provider_prefix("unknown_xyz") is None

    assert (
        join_provider_url(
            "https://generativelanguage.googleapis.com/v1beta/openai",
            "v1/chat/completions",
        )
        == "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
    )
    assert (
        join_provider_url(
            "https://generativelanguage.googleapis.com/v1beta/openai",
            "v1/models",
        )
        == "https://generativelanguage.googleapis.com/v1beta/openai/models"
    )
    assert (
        join_provider_url("https://api.groq.com/openai/v1", "v1/chat/completions")
        == "https://api.groq.com/openai/v1/chat/completions"
    )
    assert (
        join_provider_url("https://api.anthropic.com", "messages")
        == "https://api.anthropic.com/v1/messages"
    )
    assert (
        join_provider_url("https://api.perplexity.ai", "v1/chat/completions")
        == "https://api.perplexity.ai/chat/completions"
    )
    assert (
        join_provider_url("http://127.0.0.1:19999", "chat/completions")
        == "http://127.0.0.1:19999/v1/chat/completions"
    )

    settings = RevLimSettings(offline_tier0=True)
    for spec in BUILTIN_PROVIDERS:
        assert validate_upstream_url(spec.api_root, settings) == spec.api_root.rstrip("/")


def test_smart_auto_routing_and_explicit_precedence() -> None:
    default_settings = RevLimSettings(offline_tier0=True)
    assert (
        infer_upstream_base_url(
            headers={"authorization": "Bearer AIzaSyDummyKey1234567890123456"},
            settings=default_settings,
            model="gemini-2.5-flash",
        )
        == "https://generativelanguage.googleapis.com/v1beta/openai"
    )
    assert (
        infer_upstream_base_url(
            headers={"authorization": "Bearer gsk_DummyGroqKey1234567890"},
            settings=default_settings,
            model="llama-3.3-70b-versatile",
        )
        == "https://api.groq.com/openai/v1"
    )
    assert (
        infer_upstream_base_url(
            headers={"authorization": "Bearer sk-or-v1-dummy"},
            settings=default_settings,
            model="deepseek/deepseek-r1:free",
        )
        == "https://openrouter.ai/api/v1"
    )
    assert (
        infer_upstream_base_url(
            headers={},
            settings=default_settings,
            model="deepseek-reasoner",
        )
        == "https://api.deepseek.com/v1"
    )

    pinned = RevLimSettings(
        offline_tier0=True, upstream_base_url="http://127.0.0.1:19999"
    )
    assert (
        infer_upstream_base_url(
            headers={"authorization": "Bearer AIzaSyDummyKey1234567890123456"},
            settings=pinned,
            model="gemini-2.5-flash",
        )
        == "http://127.0.0.1:19999"
    )


def test_extra_upstream_hosts_and_ssrf_guard() -> None:
    settings = RevLimSettings(
        offline_tier0=True,
        extra_upstream_hosts="coarena.ai, gateway.example.com",
    )
    assert (
        validate_upstream_url("https://coarena.ai/api/v1", settings)
        == "https://coarena.ai/api/v1"
    )
    with pytest.raises(UpstreamSecurityError):
        validate_upstream_url("http://169.254.169.254/latest/meta-data", settings)


def test_secret_scrubber_covers_all_provider_keys() -> None:
    sample = (
        "gemini=AIzaSyAbCdEfGhIjKlMnOpQrStUvWxYz123 "
        "groq=gsk_1234567890abcdef1234 "
        "xai=xai-abcdef1234567890abcd "
        "pplx=pplx-abcdef1234567890abcd "
        "x-goog-api-key: supersecretgoogkey"
    )
    cleaned = scrub_secrets(sample)
    assert "AIzaSy" not in cleaned
    assert "gsk_1234" not in cleaned
    assert "xai-abcdef" not in cleaned
    assert "pplx-abcdef" not in cleaned
    assert "supersecretgoogkey" not in cleaned


def test_zero_touch_byte_identity_and_transparent_passthrough() -> None:
    captured: list[dict[str, Any]] = []

    class _Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            captured.append({"method": "GET", "path": self.path})
            payload = json.dumps({"object": "list", "data": [{"id": "m1"}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_POST(self) -> None:
            length = int(self.headers.get("content-length", "0"))
            raw = self.rfile.read(length)
            captured.append(
                {
                    "method": "POST",
                    "path": self.path,
                    "raw": raw,
                    "accept_encoding": self.headers.get("accept-encoding"),
                }
            )
            if self.path.endswith("/messages/count_tokens"):
                out = json.dumps({"input_tokens": 42}).encode()
            elif self.path.endswith("/messages"):
                out = json.dumps(
                    {
                        "id": "msg_1",
                        "type": "message",
                        "role": "assistant",
                        "model": "claude-sonnet-4-5",
                        "content": [{"type": "text", "text": "ok"}],
                        "stop_reason": "end_turn",
                        "usage": {"input_tokens": 10, "output_tokens": 2},
                    }
                ).encode()
            else:
                out = json.dumps({"ok": True}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def log_message(self, format: str, *args: object) -> None:
            return

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        settings = RevLimSettings(
            offline_tier0=True,
            upstream_base_url=f"http://127.0.0.1:{port}",
        )
        app = create_app(settings)
        with TestClient(app, base_url="http://127.0.0.1:18789") as client:
            unusual_raw = (
                b'{  "messages": [ {"role":"user","content":"hello"} ], '
                b'"max_tokens": 16,   "model": "claude-sonnet-4-5" }'
            )
            r_msg = client.post(
                "/v1/messages",
                content=unusual_raw,
                headers={"content-type": "application/json", "x-api-key": "test"},
            )
            assert r_msg.status_code == 200
            assert captured[-1]["raw"] == unusual_raw

            r_models = client.get("/v1/models?limit=5")
            assert r_models.status_code == 200
            assert r_models.json()["data"][0]["id"] == "m1"
            assert captured[-1]["path"] == "/v1/models?limit=5"

            r_count = client.post(
                "/v1/messages/count_tokens",
                json={"model": "claude-sonnet-4-5", "messages": []},
            )
            assert r_count.status_code == 200
            assert r_count.json()["input_tokens"] == 42

            r_404 = client.get("/not_a_provider/v1/models")
            assert r_404.status_code == 404
    finally:
        srv.shutdown()
        srv.server_close()


def test_post_header_sse_keepalive_and_429_retry_after_passthrough() -> None:
    class _SlowHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("content-length", "0"))
            _ = self.rfile.read(length)
            if self.headers.get("x-test-429") == "1":
                err = json.dumps({"error": "rate limited"}).encode()
                self.send_response(429)
                self.send_header("Content-Type", "application/json")
                self.send_header("Retry-After", "7")
                self.send_header("Content-Length", str(len(err)))
                self.end_headers()
                self.wfile.write(err)
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            time.sleep(0.18)
            chunk = b'event: message_stop\ndata: {"type":"message_stop"}\n\n'
            self.wfile.write(chunk)
            self.wfile.flush()

        def log_message(self, format: str, *args: object) -> None:
            return

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _SlowHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        settings = RevLimSettings(
            offline_tier0=True,
            upstream_base_url=f"http://127.0.0.1:{port}",
            sse_keepalive_interval_s=0.05,
        )
        app = create_app(settings)
        with TestClient(app, base_url="http://127.0.0.1:18789") as client:
            r_429 = client.post(
                "/v1/messages",
                headers={"x-test-429": "1"},
                json={
                    "model": "claude-sonnet-4-5",
                    "stream": True,
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )
            assert r_429.status_code == 429
            assert r_429.headers.get("retry-after") == "7"

            r_sse = client.post(
                "/v1/messages",
                json={
                    "model": "claude-sonnet-4-5",
                    "stream": True,
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )
            assert r_sse.status_code == 200
            assert ": keepalive" in r_sse.text
            assert "message_stop" in r_sse.text
    finally:
        srv.shutdown()
        srv.server_close()


def test_fail_open_on_seatbelt_preflight_exception(monkeypatch: pytest.MonkeyPatch) -> None:
    class _OkHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("content-length", "0"))
            _ = self.rfile.read(length)
            out = json.dumps(
                {
                    "id": "msg_ok",
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "text", "text": "survived"}],
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def log_message(self, format: str, *args: object) -> None:
            return

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _OkHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        settings = RevLimSettings(
            offline_tier0=True,
            upstream_base_url=f"http://127.0.0.1:{port}",
        )
        app = create_app(settings)
        with TestClient(app, base_url="http://127.0.0.1:18789") as client:
            def _boom(*args: object, **kwargs: object) -> object:
                raise RuntimeError("simulated internal seatbelt fault")

            monkeypatch.setattr(app.state.seatbelt, "preflight", _boom)
            resp = client.post(
                "/v1/messages",
                json={
                    "model": "claude-sonnet-4-5",
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )
            assert resp.status_code == 200
            assert resp.headers.get("x-revlim-fail-open") == "preflight"
            assert resp.json()["id"] == "msg_ok"
    finally:
        srv.shutdown()
        srv.server_close()

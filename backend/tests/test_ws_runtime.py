"""Loopback TCP WebSocket runtime readiness tests for `revlim serve` + pure-Python `wsproto`."""

from __future__ import annotations

import contextlib
import json
import socket
import threading
import time
import tomllib
from pathlib import Path
from typing import Any

import jsonschema
import pytest
import uvicorn
import wsproto
from wsproto.events import (
    AcceptConnection,
    CloseConnection,
    RejectConnection,
    Request,
    TextMessage,
)

from revlim import cli
from revlim.config import RevLimSettings
from revlim.proxy import create_app

REPO_ROOT = Path(__file__).resolve().parents[2]
PYPROJECT_PATH = REPO_ROOT / "pyproject.toml"
SCHEMA_PATH = REPO_ROOT / "docs" / "TELEMETRY_SCHEMA.json"


def _ws_handshake_and_first_frame(
    *,
    port: int,
    target: str,
    origin: str,
    timeout_s: float = 5.0,
) -> tuple[str, Any]:
    """Perform a raw TCP wsproto handshake and read either first text message or rejection."""
    conn = wsproto.WSConnection(wsproto.ConnectionType.CLIENT)
    with socket.create_connection(("127.0.0.1", port), timeout=timeout_s) as sock:
        sock.settimeout(timeout_s)
        req_bytes = conn.send(
            Request(
                host=f"127.0.0.1:{port}",
                target=target,
                extra_headers=[(b"Origin", origin.encode("ascii"))],
            )
        )
        sock.sendall(req_bytes)

        accepted = False
        text_chunks: list[str] = []
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            try:
                data = sock.recv(4096)
            except TimeoutError:
                break
            conn.receive_data(data if data else None)
            for event in conn.events():
                if isinstance(event, AcceptConnection):
                    accepted = True
                elif isinstance(event, RejectConnection):
                    return ("rejected", event.status_code)
                elif isinstance(event, CloseConnection):
                    return ("rejected" if not accepted else "closed", event.code)
                elif isinstance(event, TextMessage):
                    text_chunks.append(event.data)
                    if event.message_finished:
                        payload = json.loads("".join(text_chunks))
                        with contextlib.suppress(OSError):
                            sock.sendall(conn.send(CloseConnection(code=1000, reason="done")))
                        return ("accepted", payload)
            if not data:
                break
    return ("timeout", None)


def test_wsproto_packaging_and_cli_serve_wiring(monkeypatch: pytest.MonkeyPatch) -> None:
    """pyproject.toml includes pure-Python wsproto and `revlim serve` selects ws='wsproto'."""
    pyproject_text = PYPROJECT_PATH.read_text(encoding="utf-8")
    pyproject = tomllib.loads(pyproject_text)
    deps = [str(dep).lower() for dep in pyproject["project"]["dependencies"]]

    assert any(dep.startswith("wsproto") for dep in deps)
    lowered = pyproject_text.lower()
    assert "uvloop" not in lowered
    assert "httptools" not in lowered
    assert "uvicorn[standard]" not in lowered

    captured: dict[str, Any] = {}
    monkeypatch.setattr(uvicorn, "run", lambda *a, **kw: captured.update(kw))
    rc = cli.main(["serve", "--offline-tier0"])
    assert rc == 0
    assert captured["http"] == "h11"
    assert captured["ws"] == "wsproto"
    assert captured["access_log"] is False


def test_loopback_tcp_wsproto_telemetry_handshake_and_auth(tmp_path: Path) -> None:
    """Real loopback Uvicorn(http='h11', ws='wsproto') accepts valid WS and rejects bad auth."""
    settings = RevLimSettings(
        offline_tier0=True,
        upstream_base_url="http://127.0.0.1:8000/v1",
        trace_dir=tmp_path / "traces",
    )
    app = create_app(settings)
    config = uvicorn.Config(
        app,
        host="127.0.0.1",
        port=0,
        http="h11",
        ws="wsproto",
        log_level="warning",
        access_log=False,
        log_config=cli._build_uvicorn_log_config(settings.session_token),
    )
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    try:
        deadline = time.monotonic() + 8.0
        while time.monotonic() < deadline:
            if server.started and server.servers and server.servers[0].sockets:
                break
            time.sleep(0.02)
        assert server.started, "Uvicorn server failed to start within timeout"
        port = int(server.servers[0].sockets[0].getsockname()[1])
        assert port > 0

        schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
        validator = jsonschema.Draft202012Validator(schema)

        status, msg = _ws_handshake_and_first_frame(
            port=port,
            target=f"/ws/telemetry?token={settings.session_token}",
            origin="http://localhost:5173",
        )
        assert status == "accepted"
        assert isinstance(msg, dict)
        validator.validate(msg)
        assert msg["event_type"] == "session_status"
        assert msg["payload"]["demo_mode"] is False
        assert msg["payload"]["embedder_backend"] == "tier0"

        bad_origin_status, bad_origin_code = _ws_handshake_and_first_frame(
            port=port,
            target=f"/ws/telemetry?token={settings.session_token}",
            origin="https://evil.com",
        )
        assert bad_origin_status == "rejected"
        assert bad_origin_code in (403, 1008)

        bad_token_status, bad_token_code = _ws_handshake_and_first_frame(
            port=port,
            target="/ws/telemetry?token=wrong-token",
            origin="http://127.0.0.1:5173",
        )
        assert bad_token_status == "rejected"
        assert bad_token_code in (403, 1008)
    finally:
        server.should_exit = True
        thread.join(timeout=5.0)
        assert not thread.is_alive(), "Uvicorn background thread did not exit cleanly"

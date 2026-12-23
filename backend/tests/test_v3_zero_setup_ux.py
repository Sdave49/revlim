from __future__ import annotations

import asyncio
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from fastapi.testclient import TestClient

import revlim
from revlim.cli import collect_doctor_report
from revlim.cli_init import detect_shell_env_conflicts, plan_init
from revlim.config import RevLimSettings
from revlim.proxy import create_app
from revlim.runtime import build_child_env, is_revlim_healthy, run_wrapped_command


def _start_mock_openai_server() -> tuple[ThreadingHTTPServer, int]:
    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("content-length", "0"))
            _ = self.rfile.read(length)
            body = json.dumps(
                {
                    "id": "chatcmpl-test",
                    "object": "chat.completion",
                    "model": "gpt-4o-mini",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "pong"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 12,
                        "completion_tokens": 3,
                        "total_tokens": 15,
                    },
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            return

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = int(srv.server_address[1])
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, port


def test_build_child_env_bypasses_system_proxy_for_loopback() -> None:
    env = build_child_env(
        "http://127.0.0.1:19991",
        {"HTTP_PROXY": "http://corp.proxy:8080", "NO_PROXY": "internal.local"},
    )
    assert env["OPENAI_BASE_URL"] == "http://127.0.0.1:19991/v1"
    assert env["OPENAI_API_BASE"] == "http://127.0.0.1:19991/v1"
    assert env["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:19991"
    assert env["OPENROUTER_BASE_URL"] == "http://127.0.0.1:19991/openrouter/v1"
    assert "127.0.0.1" in env["NO_PROXY"]
    assert "localhost" in env["NO_PROXY"]
    assert "internal.local" in env["NO_PROXY"]


def test_attach_works_inside_running_asyncio_loop_and_restores_env(tmp_path: Path) -> None:
    srv, mock_port = _start_mock_openai_server()
    db_file = tmp_path / "attach.sqlite3"
    prev_openai = os.environ.get("OPENAI_BASE_URL")
    try:
        async def _inside_loop() -> None:
            handle = revlim.attach(
                mode="observe",
                upstream=f"http://127.0.0.1:{mock_port}",
                db_path=db_file,
                print_receipt=False,
            )
            try:
                assert handle.running
                assert is_revlim_healthy("127.0.0.1", handle.port)
                assert os.environ.get("OPENAI_BASE_URL") == f"{handle.url}/v1"
                handle2 = revlim.attach(db_path=db_file, print_receipt=False)
                assert handle2 is handle
            finally:
                handle.detach()

        asyncio.run(_inside_loop())
        assert os.environ.get("OPENAI_BASE_URL") == prev_openai
    finally:
        srv.shutdown()
        srv.server_close()


def test_run_wrapped_command_roundtrip_and_exit_code(tmp_path: Path) -> None:
    srv, mock_port = _start_mock_openai_server()
    db_file = tmp_path / "run.sqlite3"
    child_code = (
        "import json, os, urllib.request; "
        "req = urllib.request.Request("
        "os.environ['OPENAI_BASE_URL'] + '/chat/completions', "
        "data=json.dumps({'model':'gpt-4o-mini','stream':False,"
        "'messages':[{'role':'user','content':'ping'}]}).encode(), "
        "headers={'Content-Type':'application/json','Authorization':'Bearer test'}); "
        "resp = json.loads(urllib.request.urlopen(req, timeout=10).read().decode()); "
        "assert resp['choices'][0]['message']['content'] == 'pong'"
    )
    try:
        rc = run_wrapped_command(
            [sys.executable, "-c", child_code],
            mode="observe",
            upstream=f"http://127.0.0.1:{mock_port}",
            db_path=db_file,
            print_receipt=False,
        )
        assert rc == 0
        assert db_file.is_file()

        rc_miss = run_wrapped_command(
            ["revlim_nonexistent_binary_xyz_123"],
            db_path=db_file,
            print_receipt=False,
        )
        assert rc_miss == 127
    finally:
        srv.shutdown()
        srv.server_close()


def test_app_serves_ui_dist_safely_with_referrer_policy(tmp_path: Path) -> None:
    ui = tmp_path / "dist"
    assets = ui / "assets"
    assets.mkdir(parents=True)
    (ui / "index.html").write_text("<html><body>RevLim UI OK</body></html>", encoding="utf-8")
    (assets / "app.js").write_text("console.log('ok');", encoding="utf-8")
    (ui / "favicon.svg").write_text("<svg></svg>", encoding="utf-8")

    app = create_app(RevLimSettings(offline_tier0=True), ui_dist_dir=ui)
    with TestClient(app, base_url="http://127.0.0.1:18789") as client:
        r_idx = client.get("/")
        assert r_idx.status_code == 200
        assert "RevLim UI OK" in r_idx.text
        assert r_idx.headers.get("referrer-policy") == "no-referrer"
        assert r_idx.headers.get("cache-control") == "no-store"

        r_js = client.get("/assets/app.js")
        assert r_js.status_code == 200
        assert "console.log" in r_js.text

        r_fav = client.get("/favicon.svg")
        assert r_fav.status_code == 200

        r_block = client.get("/secret.env")
        assert r_block.status_code == 404


def test_codex_custom_provider_and_env_conflict_diagnostics(tmp_path: Path) -> None:
    codex_dir = tmp_path / ".codex"
    codex_dir.mkdir(parents=True)
    cfg = codex_dir / "config.toml"

    # Case 1: Custom third-party provider + deprecated wire_api="chat"
    cfg.write_text(
        'model_provider = "coarena"\n\n'
        '[model_providers.coarena]\n'
        'base_url = "https://coarena.ai/api/v1"\n'
        'wire_api = "chat"\n',
        encoding="utf-8",
    )
    items = plan_init("http://127.0.0.1:18789", tools=["codex"], home_dir=tmp_path)
    assert len(items) == 1
    assert not items[0].changed
    assert any('wire_api="chat"' in w for w in items[0].warnings)
    assert any("REVLIM_EXTRA_UPSTREAM_HOSTS=coarena.ai" in w for w in items[0].warnings)

    # Case 2: Built-in host wrapped inside custom provider -> rewritten to prefix route
    cfg.write_text(
        'model_provider = "my_or"\n\n'
        '[model_providers.my_or]\n'
        'base_url = "https://openrouter.ai/api/v1"\n'
        'wire_api = "responses"\n',
        encoding="utf-8",
    )
    items2 = plan_init("http://127.0.0.1:18789", tools=["codex"], home_dir=tmp_path)
    assert items2[0].changed
    assert 'base_url = "http://127.0.0.1:18789/openrouter/v1"' in items2[0].diff

    # Env conflict warnings
    warns = detect_shell_env_conflicts(
        {
            "ANTHROPIC_BASE_URL": "https://api.anthropic.com",
            "HTTPS_PROXY": "http://proxy.corp:3128",
        }
    )
    assert len(warns) == 2

    report = collect_doctor_report()
    assert report["python_supported"] is True
    assert "ui_dist_available" in report
    assert "env_warnings" in report

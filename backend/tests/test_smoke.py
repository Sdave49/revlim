"""Phase 0 smoke tests for RevLim runtime invariants, schema, and secret hygiene."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tomllib
from pathlib import Path

import jsonschema
import pytest
import starlette
from pydantic import ValidationError
from starlette.middleware.trustedhost import TrustedHostMiddleware

from revlim.config import RevLimSettings, scrub_headers, scrub_secrets

REPO_ROOT = Path(__file__).resolve().parents[2]
PYPROJECT_PATH = REPO_ROOT / "pyproject.toml"
SCHEMA_PATH = REPO_ROOT / "docs" / "TELEMETRY_SCHEMA.json"


def _parse_version(raw: str) -> tuple[int, ...]:
    parts: list[int] = []
    for piece in raw.split("."):
        digits = "".join(ch for ch in piece if ch.isdigit())
        if not digits:
            break
        parts.append(int(digits))
    return tuple(parts)


def test_python_313_with_gil_enabled() -> None:
    """RevLim requires standard GIL-enabled Python 3.13."""
    assert sys.version_info[:2] == (3, 13)
    assert hasattr(sys, "_is_gil_enabled")
    assert sys._is_gil_enabled() is True


def test_packaging_and_runtime_invariants() -> None:
    """Verify pyproject.toml and Starlette >= 0.50.0 IPv6 TrustedHostMiddleware support."""
    pyproject_text = PYPROJECT_PATH.read_text(encoding="utf-8")
    pyproject = tomllib.loads(pyproject_text)

    assert pyproject["project"]["requires-python"] == ">=3.13,<3.14"
    assert pyproject["tool"]["hatch"]["build"]["targets"]["wheel"]["packages"] == [
        "backend/revlim"
    ]
    deps = pyproject["project"]["dependencies"]
    assert any(dep.startswith("starlette>=0.50.0") for dep in deps)

    lowered = pyproject_text.lower()
    assert "uvicorn[standard]" not in lowered
    assert "uvloop" not in lowered
    assert "httptools" not in lowered

    assert _parse_version(starlette.__version__) >= (0, 50, 0)

    async def dummy_app(scope, receive, send) -> None:
        return None

    middleware = TrustedHostMiddleware(
        dummy_app,
        allowed_hosts=["127.0.0.1", "localhost", "[::1]"],
    )
    assert "[::1]" in middleware.allowed_hosts


def test_config_defaults_and_loopback_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    """Config defaults to 127.0.0.1:18789, 256-bit token, and rejects 0.0.0.0."""
    monkeypatch.delenv("REVLIM_HOST", raising=False)
    monkeypatch.delenv("REVLIM_PORT", raising=False)
    monkeypatch.delenv("REVLIM_ALLOW_NON_LOOPBACK", raising=False)
    monkeypatch.delenv("REVLIM_SESSION_TOKEN", raising=False)

    cfg = RevLimSettings()
    assert cfg.host == "127.0.0.1"
    assert cfg.port == 18789
    assert cfg.allow_non_loopback is False
    assert cfg.uvicorn_http == "h11"
    assert len(bytes.fromhex(cfg.session_token)) == 32

    cfg_two = RevLimSettings()
    assert cfg_two.session_token != cfg.session_token

    for non_loopback in ("0.0.0.0", "::", "[::]", "192.168.1.10", "example.com"):
        with pytest.raises(ValidationError):
            RevLimSettings(host=non_loopback)

    allowed_override = RevLimSettings(host="0.0.0.0", allow_non_loopback=True)
    assert allowed_override.host == "0.0.0.0"

    for loopback in ("127.0.0.1", "localhost", "::1", "[::1]"):
        valid = RevLimSettings(host=loopback)
        assert valid.host == loopback


def test_telemetry_schema_valid_and_rejects_invalid() -> None:
    """docs/TELEMETRY_SCHEMA.json must be valid Draft 2020-12 and reject bad envelopes."""
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    jsonschema.Draft202012Validator.check_schema(schema)
    validator = jsonschema.Draft202012Validator(schema)

    valid_envelope = {
        "schema_version": "1.0.0",
        "event_type": "step_evaluated",
        "request_id": "req-smoke-001",
        "timestamp_ms": 1700000000000,
        "payload": {"step_index": 0, "decision": "CONTINUE"},
    }
    validator.validate(valid_envelope)

    invalid_missing_id = {
        "schema_version": "1.0.0",
        "event_type": "step_evaluated",
        "timestamp_ms": 1700000000000,
        "payload": {},
    }
    with pytest.raises(jsonschema.ValidationError):
        validator.validate(invalid_missing_id)

    invalid_extra_prop = {
        **valid_envelope,
        "unexpected_field": True,
    }
    with pytest.raises(jsonschema.ValidationError):
        validator.validate(invalid_extra_prop)


def test_doctor_cli_never_leaks_openrouter_secret() -> None:
    """revlim doctor and doctor --json never print OPENROUTER_API_KEY in stdout or stderr."""
    secret_key = "sk-or-v1-TESTSECRET123456"
    sub_env = {
        **os.environ,
        "OPENROUTER_API_KEY": secret_key,
        "PYTHONUTF8": "1",
        "REVLIM_OFFLINE_TIER0": "1",
    }

    scripts_dir = Path(sys.executable).parent
    exe_name = "revlim.exe" if sys.platform == "win32" else "revlim"
    revlim_exe = scripts_dir / exe_name
    base_cmd = [str(revlim_exe)] if revlim_exe.is_file() else [sys.executable, "-m", "revlim.cli"]

    text_proc = subprocess.run(
        [*base_cmd, "doctor"],
        cwd=REPO_ROOT,
        env=sub_env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=15,
    )
    assert text_proc.returncode == 0, text_proc.stderr
    assert secret_key not in text_proc.stdout
    assert secret_key not in text_proc.stderr
    assert "sk-or-v1-" not in text_proc.stdout
    assert "sk-or-v1-" not in text_proc.stderr

    json_proc = subprocess.run(
        [*base_cmd, "doctor", "--json"],
        cwd=REPO_ROOT,
        env=sub_env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=15,
    )
    assert json_proc.returncode == 0, json_proc.stderr
    assert secret_key not in json_proc.stdout
    assert secret_key not in json_proc.stderr
    assert "sk-or-v1-" not in json_proc.stdout
    assert "sk-or-v1-" not in json_proc.stderr

    payload = json.loads(json_proc.stdout)
    assert payload["status"] == "ok"
    assert payload["python_313"] is True
    assert payload["gil_enabled"] is True
    assert payload["host"] == "127.0.0.1"
    assert payload["port"] == 18789
    assert payload["session_token_bits"] == 256
    assert payload["openrouter_api_key_present"] is True
    assert payload["telemetry_schema_valid"] is True


def test_scrub_secrets_redacts_keys_and_headers() -> None:
    """Secret scrubber removes OpenRouter keys, Bearer tokens, and auth headers."""
    sample = (
        "Authorization: Bearer abc.def.ghi\n"
        "x-api-key: sk-or-v1-TESTSECRET123456\n"
        "Cookie: session=supersecret\n"
        "Proxy-Authorization: Basic dXNlcjpwYXNz\n"
    )
    cleaned = scrub_secrets(sample)
    assert "abc.def.ghi" not in cleaned
    assert "sk-or-v1-TESTSECRET123456" not in cleaned
    assert "supersecret" not in cleaned
    assert "dXNlcjpwYXNz" not in cleaned

    headers = scrub_headers(
        {
            "Authorization": "Bearer secret-jwt",
            "x-api-key": "sk-or-v1-TESTSECRET123456",
            "Cookie": "sid=123",
            "Proxy-Authorization": "Basic xyz",
            "Content-Type": "application/json",
        }
    )
    assert headers["Authorization"] == "[REDACTED]"
    assert headers["x-api-key"] == "[REDACTED]"
    assert headers["Cookie"] == "[REDACTED]"
    assert headers["Proxy-Authorization"] == "[REDACTED]"
    assert headers["Content-Type"] == "application/json"

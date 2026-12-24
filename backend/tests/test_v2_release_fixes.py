from __future__ import annotations

import tomllib

from revlim.cli_init import _render_codex_update
from revlim.config import RevLimSettings
from revlim.core import ProtocolKind
from revlim.proxy.seatbelt_routes import _resolve_protocol_base_url
from revlim.proxy.security import validate_upstream_url


def test_codex_toml_inserts_base_url_at_root_before_sections() -> None:
    original = 'model = "o3"\n\n[windows]\nsandbox = "elevated"\n'
    updated = _render_codex_update(original, "http://127.0.0.1:18789")
    parsed = tomllib.loads(updated)
    assert parsed["openai_base_url"] == "http://127.0.0.1:18789/v1"
    assert parsed["windows"] == {"sandbox": "elevated"}
    assert "openai_base_url" not in parsed["windows"]


def test_codex_toml_inserts_at_top_when_file_starts_with_section() -> None:
    original = '[windows]\nsandbox = "elevated"\n'
    updated = _render_codex_update(original, "http://127.0.0.1:18789")
    parsed = tomllib.loads(updated)
    assert parsed["openai_base_url"] == "http://127.0.0.1:18789/v1"
    assert parsed["windows"] == {"sandbox": "elevated"}


def test_protocol_native_upstreams_and_anthropic_allowlist() -> None:
    settings = RevLimSettings(offline_tier0=True)
    assert "api.anthropic.com" in settings.allowed_upstream_hosts
    anthropic_url = _resolve_protocol_base_url(
        ProtocolKind.ANTHROPIC_MESSAGES, settings, ""
    )
    openai_url = _resolve_protocol_base_url(
        ProtocolKind.OPENAI_RESPONSES, settings, ""
    )
    assert anthropic_url == "https://api.anthropic.com"
    assert openai_url == "https://api.openai.com/v1"
    assert validate_upstream_url(anthropic_url, settings) == anthropic_url
    assert validate_upstream_url(openai_url, settings) == openai_url

    custom = RevLimSettings(
        offline_tier0=True, upstream_base_url="http://127.0.0.1:19999"
    )
    assert (
        _resolve_protocol_base_url(ProtocolKind.ANTHROPIC_MESSAGES, custom, "")
        == "http://127.0.0.1:19999"
    )
    assert (
        _resolve_protocol_base_url(
            ProtocolKind.ANTHROPIC_MESSAGES,
            settings,
            "http://127.0.0.1:19998",
        )
        == "http://127.0.0.1:19998"
    )

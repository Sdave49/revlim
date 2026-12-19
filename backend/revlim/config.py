"""Configuration, loopback binding guard, and secret-scrubbing helpers."""

from __future__ import annotations

import ipaddress
import os
import re
import secrets
from collections.abc import Mapping
from typing import Literal

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 18789
DEFAULT_ALLOWED_HOSTS: tuple[str, ...] = ("127.0.0.1", "localhost", "[::1]")
SENSITIVE_HEADERS: frozenset[str] = frozenset(
    {"authorization", "x-api-key", "cookie", "proxy-authorization"}
)
SENSITIVE_ENV_VARS: tuple[str, ...] = (
    "OPENROUTER_API_KEY",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "REVLIM_SESSION_TOKEN",
)

_OPENROUTER_KEY_RE = re.compile(r"sk-or-v1-[A-Za-z0-9._-]+")
_BEARER_TOKEN_RE = re.compile(r"(?i)(Bearer\s+)[A-Za-z0-9._~+/-]+=*")
_HEADER_SECRET_RE = re.compile(
    r"(?im)\b(Authorization|x-api-key|Cookie|Proxy-Authorization)\s*([:=])\s*([^\r\n]+)"
)


def generate_session_token() -> str:
    """Return a cryptographically random 256-bit (32-byte) hex session token."""
    return secrets.token_hex(32)


def is_loopback_host(host: str) -> bool:
    """Return True only if host resolves to localhost or a loopback IP address."""
    candidate = host.strip()
    if candidate.startswith("[") and candidate.endswith("]"):
        candidate = candidate[1:-1]
    if not candidate:
        return False
    if candidate.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(candidate).is_loopback
    except ValueError:
        return False


def scrub_secrets(text: str, env: Mapping[str, str] | None = None) -> str:
    """Redact API keys, bearer tokens, sensitive headers, and env secrets from text."""
    redacted = _OPENROUTER_KEY_RE.sub("[REDACTED_OPENROUTER_KEY]", text)
    redacted = _BEARER_TOKEN_RE.sub(r"\1[REDACTED]", redacted)
    redacted = _HEADER_SECRET_RE.sub(r"\1\2 [REDACTED]", redacted)

    source_env = os.environ if env is None else env
    for key in SENSITIVE_ENV_VARS:
        secret_value = source_env.get(key, "")
        if secret_value and len(secret_value) >= 8 and secret_value in redacted:
            redacted = redacted.replace(secret_value, "[REDACTED]")
    return redacted


def scrub_headers(headers: Mapping[str, str]) -> dict[str, str]:
    """Return a copy of headers with sensitive authentication values redacted."""
    cleaned: dict[str, str] = {}
    for name, value in headers.items():
        if name.lower() in SENSITIVE_HEADERS:
            cleaned[name] = "[REDACTED]"
        else:
            cleaned[name] = scrub_secrets(value)
    return cleaned


class RevLimSettings(BaseSettings):
    """Runtime settings for RevLim local proxy and Control Room."""

    model_config = SettingsConfigDict(env_prefix="REVLIM_", extra="ignore")

    host: str = DEFAULT_HOST
    port: int = Field(default=DEFAULT_PORT, ge=1, le=65535)
    allow_non_loopback: bool = False
    session_token: str = Field(default_factory=generate_session_token, repr=False)
    offline_tier0: bool = False
    record_traces: bool = False
    uvicorn_http: Literal["h11"] = "h11"
    allowed_hosts: tuple[str, ...] = DEFAULT_ALLOWED_HOSTS

    @field_validator("host")
    @classmethod
    def _validate_host_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("host must not be empty")
        return cleaned

    @field_validator("session_token")
    @classmethod
    def _validate_session_token(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("session_token must not be empty")
        return cleaned

    @model_validator(mode="after")
    def _enforce_loopback_guard(self) -> RevLimSettings:
        if not self.allow_non_loopback and not is_loopback_host(self.host):
            raise ValueError(
                f"Refusing to bind non-loopback host {self.host!r}; "
                "set allow_non_loopback=True only when explicitly intended."
            )
        return self


def get_settings() -> RevLimSettings:
    """Instantiate and validate RevLimSettings from environment defaults."""
    return RevLimSettings()

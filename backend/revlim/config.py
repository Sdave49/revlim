"""Configuration, loopback binding guard, and secret-scrubbing helpers."""

from __future__ import annotations

import ipaddress
import json
import os
import re
import secrets
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BeforeValidator, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 18789
DEFAULT_ALLOWED_HOSTS: tuple[str, ...] = ("127.0.0.1", "localhost", "[::1]")
DEFAULT_UPSTREAM_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_ALLOWED_UPSTREAM_HOSTS: tuple[str, ...] = (
    "openrouter.ai",
    "api.openai.com",
    "api.anthropic.com",
    "generativelanguage.googleapis.com",
    "api.groq.com",
    "api.deepseek.com",
    "api.mistral.ai",
    "api.x.ai",
    "api.together.xyz",
    "api.together.ai",
    "api.moonshot.ai",
    "api.fireworks.ai",
    "api.perplexity.ai",
    "localhost",
    "127.0.0.1",
    "::1",
)
DEFAULT_CORS_ALLOWED_ORIGINS: tuple[str, ...] = (
    "http://127.0.0.1:5173",
    "http://localhost:5173",
    "http://127.0.0.1:4173",
    "http://localhost:4173",
    "http://127.0.0.1:18789",
    "http://localhost:18789",
)
DEFAULT_CORS_ORIGIN_REGEX = r"^https?://(127\.0\.0\.1|localhost|\[::1\])(:\d{1,5})?$"

SENSITIVE_HEADERS: frozenset[str] = frozenset(
    {
        "authorization",
        "x-api-key",
        "x-goog-api-key",
        "cookie",
        "proxy-authorization",
        "x-revlim-token",
    }
)
SENSITIVE_ENV_VARS: tuple[str, ...] = (
    "OPENROUTER_API_KEY",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "GROQ_API_KEY",
    "DEEPSEEK_API_KEY",
    "MISTRAL_API_KEY",
    "XAI_API_KEY",
    "TOGETHER_API_KEY",
    "REVLIM_SESSION_TOKEN",
)

_OPENROUTER_KEY_RE = re.compile(r"sk-or-v1-[A-Za-z0-9._-]+")
_GENERIC_SK_KEY_RE = re.compile(r"\bsk-[A-Za-z0-9._-]{12,}")
_GEMINI_KEY_RE = re.compile(r"\bAIza[0-9A-Za-z_-]{20,}")
_GROQ_KEY_RE = re.compile(r"\bgsk_[A-Za-z0-9]{16,}")
_XAI_KEY_RE = re.compile(r"\bxai-[A-Za-z0-9_-]{16,}")
_PPLX_KEY_RE = re.compile(r"\bpplx-[A-Za-z0-9_-]{16,}")
_BEARER_TOKEN_RE = re.compile(r"(?i)(Bearer\s+)[A-Za-z0-9._~+/-]+=*")
_HEADER_SECRET_RE = re.compile(
    r"(?im)\b(Authorization|x-api-key|x-goog-api-key|Cookie|Proxy-Authorization|x-revlim-token)\s*([:=])\s*([^\r\n]+)"
)
_QUERY_TOKEN_RE = re.compile(
    r"(?i)([?&](?:token|api_key|key|access_token|session_token)=)([^&\s\"'#]+)"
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


def scrub_secrets(
    text: str,
    env: Mapping[str, str] | None = None,
    extra_secrets: Iterable[str] = (),
) -> str:
    """Redact API keys, bearer tokens, query tokens, sensitive headers, and env secrets."""
    redacted = _OPENROUTER_KEY_RE.sub("[REDACTED_OPENROUTER_KEY]", text)
    redacted = _GENERIC_SK_KEY_RE.sub("[REDACTED_API_KEY]", redacted)
    redacted = _GEMINI_KEY_RE.sub("[REDACTED_GEMINI_KEY]", redacted)
    redacted = _GROQ_KEY_RE.sub("[REDACTED_GROQ_KEY]", redacted)
    redacted = _XAI_KEY_RE.sub("[REDACTED_XAI_KEY]", redacted)
    redacted = _PPLX_KEY_RE.sub("[REDACTED_PPLX_KEY]", redacted)
    redacted = _BEARER_TOKEN_RE.sub(r"\1[REDACTED]", redacted)
    redacted = _HEADER_SECRET_RE.sub(r"\1\2 [REDACTED]", redacted)
    redacted = _QUERY_TOKEN_RE.sub(r"\1[REDACTED]", redacted)

    source_env = os.environ if env is None else env
    for key in SENSITIVE_ENV_VARS:
        secret_value = source_env.get(key, "")
        if secret_value and len(secret_value) >= 8 and secret_value in redacted:
            redacted = redacted.replace(secret_value, "[REDACTED]")
    for secret_value in extra_secrets:
        if secret_value and len(secret_value) >= 8 and secret_value in redacted:
            redacted = redacted.replace(secret_value, "[REDACTED]")
    return redacted


def scrub_headers(
    headers: Mapping[str, str],
    extra_secrets: Iterable[str] = (),
) -> dict[str, str]:
    """Return a copy of headers with sensitive authentication values redacted."""
    cleaned: dict[str, str] = {}
    for name, value in headers.items():
        if name.lower() in SENSITIVE_HEADERS:
            cleaned[name] = "[REDACTED]"
        else:
            cleaned[name] = scrub_secrets(value, extra_secrets=extra_secrets)
    return cleaned



def _parse_extra_hosts(value: Any) -> Any:
    if value is None:
        return ()
    if isinstance(value, str):
        raw = value.strip()
        if not raw:
            return ()
        if raw.startswith("["):
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, list):
                    items = [str(x).strip().lower() for x in parsed if str(x).strip()]
                    return tuple(items)
            except json.JSONDecodeError:
                pass
        items = [part.strip().lower() for part in raw.split(",") if part.strip()]
        return tuple(items)
    if isinstance(value, (list, tuple, set)):
        joined = ",".join(str(x) for x in value).strip()
        if joined.startswith("[") and joined.endswith("]"):
            try:
                parsed = json.loads(joined)
                if isinstance(parsed, list):
                    items = [str(x).strip().lower() for x in parsed if str(x).strip()]
                    return tuple(items) if isinstance(value, tuple) else items
            except json.JSONDecodeError:
                pass
        items = [str(x).strip().lower() for x in value if str(x).strip()]
        return tuple(items)
    return value


_ExtraHostsType = Annotated[tuple[str, ...], NoDecode, BeforeValidator(_parse_extra_hosts)]


class RevLimSettings(BaseSettings):
    """Runtime settings for RevLim local proxy and Control Room."""

    model_config = SettingsConfigDict(env_prefix="REVLIM_", extra="ignore")

    host: str = DEFAULT_HOST
    port: int = Field(default=DEFAULT_PORT, ge=1, le=65535)
    allow_non_loopback: bool = False
    session_token: str = Field(default_factory=generate_session_token, repr=False)
    offline_tier0: bool = False
    embedder: Literal["auto", "tier0", "semantic"] = "auto"
    record_traces: bool = False
    uvicorn_http: Literal["h11"] = "h11"
    allowed_hosts: tuple[str, ...] = DEFAULT_ALLOWED_HOSTS

    mode: Literal["observe", "active"] = "active"
    intervention_policy: Literal["observe", "handoff", "runtime_native"] = "handoff"
    abstain_on_fallback_embedder: bool = True
    abstain_on_uncalibrated_format: bool = True
    enforce_breakeven_gate: bool = False
    require_verified_model_profile: bool = False
    allow_non_streaming_upgrade: bool = True
    upstream_base_url: str = DEFAULT_UPSTREAM_BASE_URL
    allowed_upstream_hosts: tuple[str, ...] = DEFAULT_ALLOWED_UPSTREAM_HOSTS
    extra_upstream_hosts: _ExtraHostsType = ()
    allow_insecure_http_non_loopback: bool = False
    max_request_body_bytes: int = Field(default=50 * 1024 * 1024, ge=1024)
    cors_allowed_origins: tuple[str, ...] = DEFAULT_CORS_ALLOWED_ORIGINS
    cors_origin_regex: str = DEFAULT_CORS_ORIGIN_REGEX
    upstream_connect_timeout_s: float = Field(default=10.0, gt=0.0)
    upstream_read_timeout_s: float = Field(default=300.0, gt=0.0)
    upstream_write_timeout_s: float = Field(default=10.0, gt=0.0)
    sse_keepalive_interval_s: float = Field(default=15.0, gt=0.0)
    call2_max_retries: int = Field(default=2, ge=0, le=5)
    call2_retry_backoff_s: float = Field(default=0.25, ge=0.0)
    call2_max_reasoning_chars: int = Field(default=4000, ge=200)
    openrouter_min_rpm_headroom: int = Field(default=2, ge=0)
    openrouter_min_rpd_headroom: int = Field(default=2, ge=0)
    telemetry_queue_maxsize: int = Field(default=64, ge=1)
    trace_max_items: int = Field(default=100, ge=1)
    trace_max_bytes: int = Field(default=50 * 1024 * 1024, ge=1024)
    trace_dir: Path = Path("traces")

    @field_validator("extra_upstream_hosts", mode="before")
    @classmethod
    def _parse_extra_hosts(cls, value: object) -> tuple[str, ...]:
        if value is None or value == "":
            return ()
        if isinstance(value, str):
            return tuple(h.strip() for h in value.split(",") if h.strip())
        if isinstance(value, (list, tuple, set)):
            return tuple(str(h).strip() for h in value if str(h).strip())
        return ()

    @field_validator("embedder", mode="before")
    @classmethod
    def _validate_embedder_pref(cls, value: object) -> str:
        if value is None or value == "":
            return "auto"
        clean = str(value).strip().lower()
        if clean == "model2vec":
            return "semantic"
        if clean not in {"auto", "tier0", "semantic"}:
            raise ValueError(
                f"Invalid embedder preference {value!r}; "
                "expected auto, tier0, or semantic"
            )
        return clean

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

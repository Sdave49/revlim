"""Universal provider registry, path-safe URL joining, and smart auto-routing."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from revlim.config import RevLimSettings


@dataclass(frozen=True, slots=True)
class ProviderSpec:
    """Declarative specification for a supported upstream LLM provider."""

    name: str
    api_root: str
    hosts: tuple[str, ...]
    aliases: tuple[str, ...] = ()
    strip_v1_prefix: bool = False
    bare_root_openai: bool = False


BUILTIN_PROVIDERS: tuple[ProviderSpec, ...] = (
    ProviderSpec(
        name="openai",
        api_root="https://api.openai.com/v1",
        hosts=("api.openai.com",),
        strip_v1_prefix=True,
    ),
    ProviderSpec(
        name="anthropic",
        api_root="https://api.anthropic.com",
        hosts=("api.anthropic.com",),
        aliases=("claude",),
        strip_v1_prefix=False,
    ),
    ProviderSpec(
        name="gemini",
        api_root="https://generativelanguage.googleapis.com/v1beta/openai",
        hosts=("generativelanguage.googleapis.com",),
        aliases=("google",),
        strip_v1_prefix=True,
    ),
    ProviderSpec(
        name="openrouter",
        api_root="https://openrouter.ai/api/v1",
        hosts=("openrouter.ai",),
        aliases=("or",),
        strip_v1_prefix=True,
    ),
    ProviderSpec(
        name="groq",
        api_root="https://api.groq.com/openai/v1",
        hosts=("api.groq.com",),
        strip_v1_prefix=True,
    ),
    ProviderSpec(
        name="deepseek",
        api_root="https://api.deepseek.com/v1",
        hosts=("api.deepseek.com",),
        strip_v1_prefix=True,
    ),
    ProviderSpec(
        name="mistral",
        api_root="https://api.mistral.ai/v1",
        hosts=("api.mistral.ai",),
        strip_v1_prefix=True,
    ),
    ProviderSpec(
        name="xai",
        api_root="https://api.x.ai/v1",
        hosts=("api.x.ai",),
        aliases=("grok",),
        strip_v1_prefix=True,
    ),
    ProviderSpec(
        name="together",
        api_root="https://api.together.xyz/v1",
        hosts=("api.together.xyz", "api.together.ai"),
        strip_v1_prefix=True,
    ),
    ProviderSpec(
        name="moonshot",
        api_root="https://api.moonshot.ai/v1",
        hosts=("api.moonshot.ai",),
        aliases=("kimi",),
        strip_v1_prefix=True,
    ),
    ProviderSpec(
        name="fireworks",
        api_root="https://api.fireworks.ai/inference/v1",
        hosts=("api.fireworks.ai",),
        strip_v1_prefix=True,
    ),
    ProviderSpec(
        name="perplexity",
        api_root="https://api.perplexity.ai",
        hosts=("api.perplexity.ai",),
        aliases=("pplx",),
        strip_v1_prefix=True,
        bare_root_openai=True,
    ),
    ProviderSpec(
        name="ollama",
        api_root="http://127.0.0.1:11434/v1",
        hosts=("127.0.0.1", "localhost"),
        strip_v1_prefix=True,
    ),
    ProviderSpec(
        name="lmstudio",
        api_root="http://127.0.0.1:1234/v1",
        hosts=("127.0.0.1", "localhost"),
        aliases=("lm-studio",),
        strip_v1_prefix=True,
    ),
)

_PROVIDER_BY_KEY: dict[str, ProviderSpec] = {}
for _spec in BUILTIN_PROVIDERS:
    _PROVIDER_BY_KEY[_spec.name] = _spec
    for _alias in _spec.aliases:
        _PROVIDER_BY_KEY[_alias] = _spec

BUILTIN_UPSTREAM_HOSTS: tuple[str, ...] = tuple(
    dict.fromkeys(
        host
        for spec in BUILTIN_PROVIDERS
        for host in spec.hosts
    )
) + ("::1",)


def resolve_provider_prefix(prefix: str) -> ProviderSpec | None:
    """Resolve a URL prefix segment (e.g. 'gemini', 'groq', 'ollama') to its ProviderSpec."""
    cleaned = prefix.strip().lower()
    if not cleaned:
        return None
    return _PROVIDER_BY_KEY.get(cleaned)


def join_provider_url(base_url: str, subpath: str) -> str:
    """Join a provider base URL and endpoint subpath without double-/v1 corruption.

    Examples:
        - https://generativelanguage.googleapis.com/v1beta/openai + v1/chat/completions
          -> https://generativelanguage.googleapis.com/v1beta/openai/chat/completions
        - https://api.groq.com/openai/v1 + v1/chat/completions
          -> https://api.groq.com/openai/v1/chat/completions
        - https://api.anthropic.com + messages
          -> https://api.anthropic.com/v1/messages
        - http://127.0.0.1:19999 + chat/completions
          -> http://127.0.0.1:19999/v1/chat/completions
    """
    clean_base = base_url.strip().rstrip("/")
    clean_sub = subpath.strip().lstrip("/")
    if not clean_sub:
        return clean_base

    # Already includes the exact target endpoint
    if clean_base.endswith("/" + clean_sub):
        return clean_base
    if clean_sub.startswith("v1/") and clean_base.endswith("/" + clean_sub[3:]):
        return clean_base

    # Perplexity serves /chat/completions directly at root without /v1
    if clean_base.endswith("://api.perplexity.ai"):
        tail = clean_sub[3:] if clean_sub.startswith("v1/") else clean_sub
        return f"{clean_base}/{tail}"

    # Base URLs that already include a version/compat root (/v1, /openai, /v1beta/openai)
    base_lower = clean_base.lower()
    has_compat_root = (
        base_lower.endswith("/v1")
        or base_lower.endswith("/openai")
        or base_lower.endswith("/v1beta")
    )
    if has_compat_root:
        if clean_sub.startswith("v1/"):
            clean_sub = clean_sub[3:]
        return f"{clean_base}/{clean_sub}"

    # Base URL is bare host (e.g. https://api.anthropic.com or http://127.0.0.1:19999)
    if clean_sub.startswith(("v1/", "v1beta/", "api/")):
        return f"{clean_base}/{clean_sub}"
    if clean_sub in ("chat/completions", "messages", "responses", "models", "embeddings"):
        return f"{clean_base}/v1/{clean_sub}"
    return f"{clean_base}/{clean_sub}"


def _extract_raw_api_key(headers: Mapping[str, str]) -> str:
    auth = headers.get("authorization", "").strip()
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    for hdr in ("x-api-key", "x-goog-api-key"):
        val = headers.get(hdr, "").strip()
        if val:
            return val
    return ""


def infer_upstream_base_url(
    *,
    headers: Mapping[str, str],
    settings: RevLimSettings,
    model: str = "",
    path: str = "/v1/chat/completions",
    explicit_override: str | None = None,
) -> str:
    """Resolve upstream base URL cleanly with explicit precedence and safe auto-routing.

    Precedence:
      1. Explicit override (e.g. from /{provider}/... URL prefix)
      2. Explicit x-revlim-upstream header
      3. Non-default REVLIM_UPSTREAM_BASE_URL (user or test explicitly pinned upstream)
      4. Protocol-native defaults for /v1/messages & /v1/responses
      5. Key-prefix & model-prefix auto-routing for default OpenRouter config
      6. Default settings.upstream_base_url
    """
    if explicit_override:
        return explicit_override

    header_up = headers.get("x-revlim-upstream", "").strip()
    if header_up:
        return header_up

    default_base = type(settings).model_fields["upstream_base_url"].default
    if settings.upstream_base_url != default_base:
        return settings.upstream_base_url

    # Protocol-native endpoints
    if path.endswith("/messages"):
        return "https://api.anthropic.com"
    if path.endswith("/responses"):
        key = _extract_raw_api_key(headers)
        if key.startswith("sk-or-"):
            return "https://openrouter.ai/api/v1"
        return "https://api.openai.com/v1"

    # Explicit x-revlim-provider hint when using default upstream
    hint = headers.get("x-revlim-provider", "").strip().lower()
    if hint:
        spec = resolve_provider_prefix(hint)
        if spec is not None:
            return spec.api_root

    # Key-prefix auto-routing (unambiguous prefixes only)
    api_key = _extract_raw_api_key(headers)
    if api_key.startswith("sk-or-"):
        return "https://openrouter.ai/api/v1"
    if api_key.startswith("AIza"):
        return "https://generativelanguage.googleapis.com/v1beta/openai"
    if api_key.startswith("gsk_"):
        return "https://api.groq.com/openai/v1"
    if api_key.startswith("sk-ant-"):
        return "https://api.anthropic.com/v1"
    if api_key.startswith("xai-"):
        return "https://api.x.ai/v1"
    if api_key.startswith("fw_"):
        return "https://api.fireworks.ai/inference/v1"
    if api_key.startswith("pplx-"):
        return "https://api.perplexity.ai"
    if api_key.startswith("sk-proj-"):
        return "https://api.openai.com/v1"

    # Model-prefix auto-routing (skip vendor/model OpenRouter slugs containing '/')
    clean_model = model.strip().lower()
    if clean_model and "/" not in clean_model:
        if clean_model.startswith("gemini-"):
            return "https://generativelanguage.googleapis.com/v1beta/openai"
        if clean_model.startswith("claude-"):
            return "https://api.anthropic.com/v1"
        if clean_model.startswith("deepseek-"):
            return "https://api.deepseek.com/v1"
        if clean_model.startswith("grok-"):
            return "https://api.x.ai/v1"
        if clean_model.startswith(("mistral-", "codestral-", "pixtral-", "ministral-")):
            return "https://api.mistral.ai/v1"
        if clean_model.startswith(("moonshot-", "kimi-")):
            return "https://api.moonshot.ai/v1"
        if clean_model.startswith(("gpt-", "o1", "o3", "o4", "chatgpt-")):
            return "https://api.openai.com/v1"

    return settings.upstream_base_url

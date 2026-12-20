"""Capability classification and rate-limit headroom routing for Dual-Mode Honesty."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Literal
from urllib.parse import urlsplit

from revlim.config import is_loopback_host


class CapabilityMode(StrEnum):
    """Capability modes matching docs/TELEMETRY_SCHEMA.json ($defs.capability_mode)."""

    FULL_ACTIVE = "FULL_ACTIVE"
    GATED_ACTIVE = "GATED_ACTIVE"
    WATCHDOG_LOOP_BREAKER = "WATCHDOG_LOOP_BREAKER"
    WATCHDOG_ONLY = "WATCHDOG_ONLY"


class ProviderKind(StrEnum):
    """Supported upstream inference provider adapters."""

    OPENROUTER = "openrouter"
    VLLM = "vllm"
    LLAMACPP = "llamacpp"
    OLLAMA = "ollama"
    OPENAI_COMPATIBLE = "openai_compatible"


_RESTRICTED_MODEL_RE = re.compile(
    r"(?:^|/)(?:"
    r"o1|o3|o4|gpt-5|"
    r"claude-(?:3[\.-]7|4|sonnet-4|opus-4|haiku-4)|"
    r"gemini-(?:2\.5|3)|"
    r".*-encrypted"
    r")(?:$|[-.:/@])",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class HeadroomStatus:
    """Parsed upstream rate-limit headroom for OpenRouter Gated Active Early-Exit."""

    remaining_rpm: int | None = None
    remaining_rpd: int | None = None

    def allows_abort(self, *, min_rpm: int = 2, min_rpd: int = 2) -> bool:
        """Return True unless known RPM or RPD headroom falls below required minimums."""
        if self.remaining_rpm is not None and self.remaining_rpm < min_rpm:
            return False
        return not (self.remaining_rpd is not None and self.remaining_rpd < min_rpd)


@dataclass(frozen=True, slots=True)
class CapabilityDecision:
    """Resolved runtime capability policy for a single request."""

    provider: ProviderKind
    model: str
    capability_mode: CapabilityMode
    can_intervene_converged: bool
    can_intervene_loop_breaker: bool
    reason: str

    @property
    def allows_any_intervention(self) -> bool:
        """Return True if Active Early-Exit is allowed for at least one exit trigger."""
        return self.can_intervene_converged or self.can_intervene_loop_breaker


def detect_provider(
    upstream_url: str,
    headers: Mapping[str, str] | None = None,
) -> ProviderKind:
    """Infer concrete provider kind from explicit hint header, host, or local port."""
    if headers:
        explicit = headers.get("x-revlim-provider", "").strip().lower()
        if explicit in ("openrouter",):
            return ProviderKind.OPENROUTER
        if explicit in ("vllm",):
            return ProviderKind.VLLM
        if explicit in ("llamacpp", "llama.cpp", "llama-cpp"):
            return ProviderKind.LLAMACPP
        if explicit in ("ollama",):
            return ProviderKind.OLLAMA
        if explicit in ("openai", "openai_compatible"):
            return ProviderKind.OPENAI_COMPATIBLE

    parsed = urlsplit(upstream_url)
    host = (parsed.hostname or "").rstrip(".").lower()
    port = parsed.port

    if host == "openrouter.ai" or host.endswith(".openrouter.ai"):
        return ProviderKind.OPENROUTER
    if host == "api.openai.com":
        return ProviderKind.OPENAI_COMPATIBLE
    if is_loopback_host(host):
        if port == 11434:
            return ProviderKind.OLLAMA
        if port == 8080:
            return ProviderKind.LLAMACPP
        return ProviderKind.VLLM
    return ProviderKind.OPENAI_COMPATIBLE


def is_restricted_or_encrypted_model(
    model: str,
    request_payload: Mapping[str, Any] | None = None,
) -> bool:
    """Return True for encrypted/signed/non-cancellable models requiring WATCHDOG_ONLY."""
    cleaned_model = (model or "").strip()
    if not cleaned_model:
        return True
    if _RESTRICTED_MODEL_RE.search(cleaned_model):
        return True

    if request_payload:
        reasoning_cfg = request_payload.get("reasoning")
        if isinstance(reasoning_cfg, Mapping) and reasoning_cfg.get("encrypted_content"):
            return True
        include = request_payload.get("include")
        if isinstance(include, list) and any(
            isinstance(item, str) and "encrypted" in item.lower() for item in include
        ):
            return True
    return False


def classify_capability(
    *,
    provider: ProviderKind,
    model: str,
    mode: Literal["observe", "active"],
    request_payload: Mapping[str, Any] | None = None,
) -> CapabilityDecision:
    """Classify request capability strictly enforcing Dual-Mode Honesty."""
    if mode == "observe":
        return CapabilityDecision(
            provider=provider,
            model=model,
            capability_mode=CapabilityMode.WATCHDOG_ONLY,
            can_intervene_converged=False,
            can_intervene_loop_breaker=False,
            reason="observe_mode",
        )

    if is_restricted_or_encrypted_model(model, request_payload):
        return CapabilityDecision(
            provider=provider,
            model=model,
            capability_mode=CapabilityMode.WATCHDOG_ONLY,
            can_intervene_converged=False,
            can_intervene_loop_breaker=False,
            reason="restricted_or_encrypted_model",
        )

    if provider in (ProviderKind.VLLM, ProviderKind.LLAMACPP, ProviderKind.OLLAMA):
        return CapabilityDecision(
            provider=provider,
            model=model,
            capability_mode=CapabilityMode.FULL_ACTIVE,
            can_intervene_converged=True,
            can_intervene_loop_breaker=True,
            reason="local_cancellable_provider",
        )

    if provider == ProviderKind.OPENROUTER:
        return CapabilityDecision(
            provider=provider,
            model=model,
            capability_mode=CapabilityMode.GATED_ACTIVE,
            can_intervene_converged=True,
            can_intervene_loop_breaker=True,
            reason="openrouter_headroom_gated",
        )

    return CapabilityDecision(
        provider=provider,
        model=model,
        capability_mode=CapabilityMode.WATCHDOG_LOOP_BREAKER,
        can_intervene_converged=False,
        can_intervene_loop_breaker=True,
        reason="generic_openai_watchdog_loop_breaker",
    )

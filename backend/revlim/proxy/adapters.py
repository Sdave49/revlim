"""Provider adapter contract and concrete OpenAI-compatible reasoning adapters."""

from __future__ import annotations

import copy
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from revlim.config import RevLimSettings
from revlim.core.usage import aggregate_logical_usage
from revlim.proxy.capabilities import HeadroomStatus, ProviderKind
from revlim.proxy.security import strip_hop_by_hop_headers


@dataclass(frozen=True, slots=True)
class NormalizedChunk:
    """Normalized reasoning, content, encryption, tool-call, and metadata view of a chunk."""

    chunk_id: str | None
    created: int | None
    model: str | None
    reasoning_text: str
    content_text: str
    has_tool_calls: bool
    has_encrypted_reasoning: bool
    finish_reason: str | None
    usage: dict[str, Any] | None


def request_has_tools(payload: Mapping[str, Any]) -> bool:
    """Return True if inbound OpenAI-style request declares tools or functions."""
    tools = payload.get("tools")
    if isinstance(tools, list) and len(tools) > 0:
        return True
    functions = payload.get("functions")
    if isinstance(functions, list) and len(functions) > 0:
        return True
    tool_choice = payload.get("tool_choice")
    return tool_choice is not None and tool_choice != "none"


def _scan_encrypted_reasoning_details(details: Any) -> bool:
    """Detect encrypted, signed, or redacted reasoning entries on any chunk."""
    if not isinstance(details, list):
        return False
    for item in details:
        if not isinstance(item, Mapping):
            continue
        item_type = str(item.get("type", "")).strip().lower()
        if item_type == "reasoning.encrypted" or "encrypted" in item_type:
            return True
        if item.get("signature") or item.get("thought_signature"):
            return True
        for field_name in ("text", "summary"):
            val = item.get(field_name)
            if isinstance(val, str) and val.strip() == "[REDACTED]":
                return True
    return False


def _extract_reasoning_details_text(details: Any) -> str:
    """Extract plaintext or summary text from reasoning_details when top-level fields are empty."""
    if not isinstance(details, list):
        return ""
    parts: list[str] = []
    for item in details:
        if not isinstance(item, Mapping):
            continue
        item_type = str(item.get("type", "")).strip().lower()
        if item_type == "reasoning.encrypted" or "encrypted" in item_type:
            continue
        for field_name in ("text", "summary"):
            val = item.get(field_name)
            if isinstance(val, str) and val and val.strip() != "[REDACTED]":
                parts.append(val)
                break
    return "".join(parts)


def _merge_usage(
    call1_usage: Mapping[str, Any] | None,
    call2_usage: Mapping[str, Any] | None,
    *,
    est_call1_reasoning_tokens: int,
    retries: Sequence[Mapping[str, Any]] = (),
    call1_aborted: bool | None = None,
) -> dict[str, Any] | None:
    """Sum Call-1, Call-2, and retry usage across all upstream attempts."""
    aborted = (call2_usage is not None) if call1_aborted is None else call1_aborted
    ledger = aggregate_logical_usage(
        call1_usage,
        call2_usage,
        retries=retries,
        est_call1_reasoning_tokens=est_call1_reasoning_tokens,
        call1_aborted=aborted,
    )
    return ledger.to_wire_usage()


class ProviderAdapter(ABC):
    """Abstract adapter normalizing upstream inference providers."""

    provider: ProviderKind

    @abstractmethod
    def build_upstream_headers(
        self,
        incoming_headers: Mapping[str, str],
        settings: RevLimSettings,
    ) -> dict[str, str]:
        """Build sanitized upstream HTTP headers with Accept-Encoding: identity."""

    @abstractmethod
    def build_upstream_payload(
        self,
        request_payload: Mapping[str, Any],
        *,
        upgrade_to_stream: bool,
    ) -> dict[str, Any]:
        """Prepare Call-1 JSON payload for upstream."""

    @abstractmethod
    def build_call2_payload(
        self,
        original_payload: Mapping[str, Any],
        reasoning_summary: str,
        *,
        used_inline_think: bool,
        max_reasoning_chars: int,
    ) -> dict[str, Any]:
        """Construct bounded Call-2 answer-continuation payload."""

    @abstractmethod
    def extract_chunk(self, chunk_json: Mapping[str, Any]) -> NormalizedChunk:
        """Normalize a single streaming SSE chunk or non-streaming message payload."""

    @abstractmethod
    def rewrite_call2_chunk(
        self,
        chunk_json: Mapping[str, Any],
        *,
        call1_id: str,
        call1_created: int,
        call1_usage: Mapping[str, Any] | None,
        est_call1_reasoning_tokens: int,
    ) -> dict[str, Any]:
        """Rewrite Call-2 chunk metadata to match Call 1 and merge usage counts."""

    @abstractmethod
    def parse_headroom(self, response_headers: Mapping[str, str]) -> HeadroomStatus:
        """Extract provider rate-limit headroom headers."""

    @abstractmethod
    def should_retry_call2(self, status_code: int, attempt_index: int, max_retries: int) -> bool:
        """Return True if Call-2 HTTP failure should be retried."""


class _BaseOpenAIAdapter(ProviderAdapter):
    """Shared implementation for OpenAI-compatible reasoning SSE/JSON providers."""

    provider = ProviderKind.OPENAI_COMPATIBLE

    def build_upstream_headers(
        self,
        incoming_headers: Mapping[str, str],
        settings: RevLimSettings,
    ) -> dict[str, str]:
        headers = strip_hop_by_hop_headers(
            incoming_headers,
            extra_strip=("accept-encoding", "cookie", "content-encoding"),
            strip_revlim_internal=True,
        )
        headers["Accept-Encoding"] = "identity"
        if "content-type" not in {k.lower() for k in headers}:
            headers["Content-Type"] = "application/json"
        return headers

    def build_upstream_payload(
        self,
        request_payload: Mapping[str, Any],
        *,
        upgrade_to_stream: bool,
    ) -> dict[str, Any]:
        payload = copy.deepcopy(dict(request_payload))
        if upgrade_to_stream:
            payload["stream"] = True
        return payload

    def build_call2_payload(
        self,
        original_payload: Mapping[str, Any],
        reasoning_summary: str,
        *,
        used_inline_think: bool,
        max_reasoning_chars: int,
    ) -> dict[str, Any]:
        payload = copy.deepcopy(dict(original_payload))
        payload["stream"] = True
        messages = list(payload.get("messages") or [])

        capped_reasoning = reasoning_summary.strip()
        if len(capped_reasoning) > max_reasoning_chars:
            capped_reasoning = capped_reasoning[-max_reasoning_chars:]

        if capped_reasoning:
            assistant_text = (
                f"<think>\n{capped_reasoning}\n</think>"
                if used_inline_think
                else capped_reasoning
            )
            messages.append({"role": "assistant", "content": assistant_text})

        messages.append(
            {
                "role": "user",
                "content": (
                    "Your reasoning has converged. Provide only the concise, direct final "
                    "answer based on the reasoning above without further verification."
                ),
            }
        )
        payload["messages"] = messages
        return payload

    def extract_chunk(self, chunk_json: Mapping[str, Any]) -> NormalizedChunk:
        chunk_id = chunk_json.get("id")
        created = chunk_json.get("created")
        model = chunk_json.get("model")
        usage = chunk_json.get("usage")
        usage_dict = dict(usage) if isinstance(usage, Mapping) else None

        choices = chunk_json.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], Mapping):
            return NormalizedChunk(
                chunk_id=chunk_id if isinstance(chunk_id, str) else None,
                created=created if isinstance(created, int) else None,
                model=model if isinstance(model, str) else None,
                reasoning_text="",
                content_text="",
                has_tool_calls=False,
                has_encrypted_reasoning=False,
                finish_reason=None,
                usage=usage_dict,
            )

        choice = choices[0]
        finish_reason = choice.get("finish_reason")
        container = choice.get("delta")
        if not isinstance(container, Mapping):
            msg = choice.get("message")
            container = msg if isinstance(msg, Mapping) else {}

        details = container.get("reasoning_details")
        has_encrypted = _scan_encrypted_reasoning_details(details)
        if (
            container.get("signature")
            or container.get("thought_signature")
            or container.get("reasoning_opaque")
        ):
            has_encrypted = True

        # Strict single-source priority: reasoning_content -> reasoning -> reasoning_details.
        reasoning_text = ""
        rc = container.get("reasoning_content")
        r = container.get("reasoning")
        if isinstance(rc, str) and "[REDACTED]" in rc:
            has_encrypted = True
        if isinstance(r, str) and "[REDACTED]" in r:
            has_encrypted = True

        if isinstance(rc, str) and rc and rc.strip() != "[REDACTED]":
            reasoning_text = rc
        elif isinstance(r, str) and r and r.strip() != "[REDACTED]":
            reasoning_text = r
        else:
            reasoning_text = _extract_reasoning_details_text(details)

        content_raw = container.get("content")
        content_text = content_raw if isinstance(content_raw, str) else ""

        tool_calls = container.get("tool_calls")
        function_call = container.get("function_call")
        has_tool_calls = (
            (isinstance(tool_calls, list) and len(tool_calls) > 0)
            or isinstance(function_call, Mapping)
            or finish_reason == "tool_calls"
        )

        return NormalizedChunk(
            chunk_id=chunk_id if isinstance(chunk_id, str) else None,
            created=created if isinstance(created, int) else None,
            model=model if isinstance(model, str) else None,
            reasoning_text=reasoning_text,
            content_text=content_text,
            has_tool_calls=has_tool_calls,
            has_encrypted_reasoning=has_encrypted,
            finish_reason=finish_reason if isinstance(finish_reason, str) else None,
            usage=usage_dict,
        )

    def rewrite_call2_chunk(
        self,
        chunk_json: Mapping[str, Any],
        *,
        call1_id: str,
        call1_created: int,
        call1_usage: Mapping[str, Any] | None,
        est_call1_reasoning_tokens: int,
    ) -> dict[str, Any]:
        rewritten = copy.deepcopy(dict(chunk_json))
        rewritten["id"] = call1_id
        rewritten["created"] = call1_created
        if "usage" in rewritten and rewritten["usage"] is not None:
            raw_c2_usage = rewritten["usage"]
            c2_usage = raw_c2_usage if isinstance(raw_c2_usage, Mapping) else None
            rewritten["usage"] = _merge_usage(
                call1_usage,
                c2_usage,
                est_call1_reasoning_tokens=est_call1_reasoning_tokens,
            )
        return rewritten

    def parse_headroom(self, response_headers: Mapping[str, str]) -> HeadroomStatus:
        return HeadroomStatus()

    def should_retry_call2(self, status_code: int, attempt_index: int, max_retries: int) -> bool:
        return status_code in (429, 502) and attempt_index < max_retries


class VLLMLlamaCppAdapter(_BaseOpenAIAdapter):
    """Adapter for local vLLM and llama.cpp OpenAI-compatible servers."""

    def __init__(self, provider: ProviderKind = ProviderKind.VLLM) -> None:
        self.provider = provider


class OllamaAdapter(_BaseOpenAIAdapter):
    """Adapter for local Ollama /v1/chat/completions endpoint."""

    provider = ProviderKind.OLLAMA


class OpenRouterAdapter(_BaseOpenAIAdapter):
    """Adapter for OpenRouter with headroom parsing, encrypted reasoning check, and retries."""

    provider = ProviderKind.OPENROUTER

    def build_upstream_headers(
        self,
        incoming_headers: Mapping[str, str],
        settings: RevLimSettings,
    ) -> dict[str, str]:
        headers = super().build_upstream_headers(incoming_headers, settings)
        lowered = {k.lower() for k in headers}
        if "http-referer" not in lowered:
            headers["HTTP-Referer"] = "https://revlim.vercel.app"
        if "x-title" not in lowered:
            headers["X-Title"] = "RevLim"
        return headers

    def parse_headroom(self, response_headers: Mapping[str, str]) -> HeadroomStatus:
        lowered = {k.lower(): v for k, v in response_headers.items()}
        rpm: int | None = None
        rpd: int | None = None

        for key in (
            "x-ratelimit-remaining-rpm",
            "x-ratelimit-remaining-requests",
            "x-ratelimit-remaining",
        ):
            raw = lowered.get(key)
            if raw is not None:
                try:
                    rpm = int(raw.strip())
                    break
                except ValueError:
                    continue

        for key in ("x-ratelimit-remaining-rpd", "x-ratelimit-remaining-requests-day"):
            raw = lowered.get(key)
            if raw is not None:
                try:
                    rpd = int(raw.strip())
                    break
                except ValueError:
                    continue

        return HeadroomStatus(remaining_rpm=rpm, remaining_rpd=rpd)


def get_adapter(provider: ProviderKind) -> ProviderAdapter:
    """Instantiate concrete ProviderAdapter matching resolved ProviderKind."""
    if provider == ProviderKind.OPENROUTER:
        return OpenRouterAdapter()
    if provider == ProviderKind.OLLAMA:
        return OllamaAdapter()
    if provider in (ProviderKind.VLLM, ProviderKind.LLAMACPP):
        return VLLMLlamaCppAdapter(provider=provider)
    return _BaseOpenAIAdapter()

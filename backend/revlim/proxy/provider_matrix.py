"""Versioned, contract-tested provider capability matrix (F-10)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from revlim.proxy.capabilities import CapabilityMode, ProviderKind

SupportStatus = Literal[
    "supported",
    "degraded",
    "watchdog-only",
    "observe-only",
    "unsupported",
]


@dataclass(frozen=True, slots=True)
class ProviderContractRow:
    """One contract-tested provider/runtime entry in docs/PROVIDERS.md."""

    entry_id: str
    provider_label: str
    runtime_or_api_version: str
    sample_upstream_url: str
    sample_model: str
    expected_provider: ProviderKind
    expected_active_capability: CapabilityMode
    sse_passthrough: SupportStatus
    visible_reasoning: SupportStatus
    active_early_exit: SupportStatus
    tool_calls: SupportStatus
    non_streaming_parity: SupportStatus
    usage_accuracy: SupportStatus
    cancel_and_retries: SupportStatus
    known_quirks: str


PROVIDER_CONTRACT_MATRIX: tuple[ProviderContractRow, ...] = (
    ProviderContractRow(
        entry_id="vllm_local",
        provider_label="vLLM (Local Open-Weight)",
        runtime_or_api_version="vLLM OpenAI-compatible /v1 (0.6+)",
        sample_upstream_url="http://127.0.0.1:8000/v1",
        sample_model="deepseek-ai/DeepSeek-R1-Distill-Qwen-32B",
        expected_provider=ProviderKind.VLLM,
        expected_active_capability=CapabilityMode.FULL_ACTIVE,
        sse_passthrough="supported",
        visible_reasoning="supported",
        active_early_exit="supported",
        tool_calls="supported",
        non_streaming_parity="supported",
        usage_accuracy="degraded",
        cancel_and_retries="supported",
        known_quirks=(
            "Requires --enable-reasoning / reasoning parser for reasoning_content; "
            "aborted Call-1 streams omit final usage (flagged estimated_aborted_stream)."
        ),
    ),
    ProviderContractRow(
        entry_id="llamacpp_local",
        provider_label="llama.cpp Server (Local)",
        runtime_or_api_version="llama-server /v1 (b4500+)",
        sample_upstream_url="http://127.0.0.1:8080/v1",
        sample_model="qwen3-32b-q4_k_m",
        expected_provider=ProviderKind.LLAMACPP,
        expected_active_capability=CapabilityMode.FULL_ACTIVE,
        sse_passthrough="supported",
        visible_reasoning="supported",
        active_early_exit="supported",
        tool_calls="supported",
        non_streaming_parity="supported",
        usage_accuracy="degraded",
        cancel_and_retries="supported",
        known_quirks=(
            "Supports both reasoning_content and inline <think> tags; "
            "aborted Call-1 usage is estimated via ceil(chars/4) when absent."
        ),
    ),
    ProviderContractRow(
        entry_id="ollama_local",
        provider_label="Ollama (Local)",
        runtime_or_api_version="Ollama /v1 (0.6+)",
        sample_upstream_url="http://127.0.0.1:11434/v1",
        sample_model="deepseek-r1:14b",
        expected_provider=ProviderKind.OLLAMA,
        expected_active_capability=CapabilityMode.FULL_ACTIVE,
        sse_passthrough="supported",
        visible_reasoning="supported",
        active_early_exit="supported",
        tool_calls="supported",
        non_streaming_parity="supported",
        usage_accuracy="degraded",
        cancel_and_retries="supported",
        known_quirks=(
            "Many models emit inline <think>...</think> in content; "
            "Call-2 may relapse into re-thinking unless model honors concise prompt."
        ),
    ),
    ProviderContractRow(
        entry_id="openrouter_visible_cot",
        provider_label="OpenRouter (Visible CoT Open-Weight)",
        runtime_or_api_version="OpenRouter /api/v1 (2026)",
        sample_upstream_url="https://openrouter.ai/api/v1",
        sample_model="deepseek/deepseek-r1",
        expected_provider=ProviderKind.OPENROUTER,
        expected_active_capability=CapabilityMode.GATED_ACTIVE,
        sse_passthrough="supported",
        visible_reasoning="supported",
        active_early_exit="degraded",
        tool_calls="supported",
        non_streaming_parity="supported",
        usage_accuracy="degraded",
        cancel_and_retries="supported",
        known_quirks=(
            "Gated by RPM/RPD rate-limit headroom headers; Call-2 re-prefill billed "
            "separately (summed in usage_ledger); provider abort billing may still apply."
        ),
    ),
    ProviderContractRow(
        entry_id="openrouter_encrypted",
        provider_label="OpenRouter (Encrypted / Hidden CoT)",
        runtime_or_api_version="OpenRouter /api/v1 (2026)",
        sample_upstream_url="https://openrouter.ai/api/v1",
        sample_model="openai/o3-mini",
        expected_provider=ProviderKind.OPENROUTER,
        expected_active_capability=CapabilityMode.WATCHDOG_ONLY,
        sse_passthrough="supported",
        visible_reasoning="unsupported",
        active_early_exit="unsupported",
        tool_calls="supported",
        non_streaming_parity="supported",
        usage_accuracy="supported",
        cancel_and_retries="observe-only",
        known_quirks=(
            "Automatically downgraded to WATCHDOG_ONLY; reasoning tokens are hidden, "
            "encrypted, or redacted and cannot be inspected or early-exited."
        ),
    ),
    ProviderContractRow(
        entry_id="openai_hidden_reasoning",
        provider_label="OpenAI (o1 / o3 / o4 / gpt-5)",
        runtime_or_api_version="OpenAI Chat Completions /v1 (2026)",
        sample_upstream_url="https://api.openai.com/v1",
        sample_model="o3-mini",
        expected_provider=ProviderKind.OPENAI_COMPATIBLE,
        expected_active_capability=CapabilityMode.WATCHDOG_ONLY,
        sse_passthrough="supported",
        visible_reasoning="unsupported",
        active_early_exit="unsupported",
        tool_calls="supported",
        non_streaming_parity="supported",
        usage_accuracy="supported",
        cancel_and_retries="observe-only",
        known_quirks=(
            "Chain-of-thought is not exposed on Chat Completions; RevLim stays "
            "strictly WATCHDOG_ONLY with zero mutation in observe mode."
        ),
    ),
    ProviderContractRow(
        entry_id="anthropic_claude",
        provider_label="Anthropic (Claude 3.7+ / 4)",
        runtime_or_api_version="Anthropic Messages /v1 (2026)",
        sample_upstream_url="https://api.anthropic.com",
        sample_model="claude-sonnet-4-20250514",
        expected_provider=ProviderKind.OPENAI_COMPATIBLE,
        expected_active_capability=CapabilityMode.WATCHDOG_ONLY,
        sse_passthrough="supported",
        visible_reasoning="observe-only",
        active_early_exit="unsupported",
        tool_calls="supported",
        non_streaming_parity="supported",
        usage_accuracy="supported",
        cancel_and_retries="observe-only",
        known_quirks=(
            "Thinking blocks carry cryptographic signatures; truncating or splicing "
            "invalidates multi-turn verification, so RevLim forces WATCHDOG_ONLY."
        ),
    ),
    ProviderContractRow(
        entry_id="google_gemini",
        provider_label="Google Gemini (2.5 / 3 OpenAI Compat)",
        runtime_or_api_version="Gemini v1beta/openai (2026)",
        sample_upstream_url="https://generativelanguage.googleapis.com/v1beta/openai",
        sample_model="gemini-2.5-flash",
        expected_provider=ProviderKind.OPENAI_COMPATIBLE,
        expected_active_capability=CapabilityMode.WATCHDOG_ONLY,
        sse_passthrough="supported",
        visible_reasoning="observe-only",
        active_early_exit="unsupported",
        tool_calls="degraded",
        non_streaming_parity="supported",
        usage_accuracy="supported",
        cancel_and_retries="observe-only",
        known_quirks=(
            "Signed thought_signature fields are required on multi-turn tool histories; "
            "RevLim enforces WATCHDOG_ONLY and never strips thought signatures."
        ),
    ),
    ProviderContractRow(
        entry_id="generic_openai_compat",
        provider_label="Generic Hosted OpenAI-Compatible",
        runtime_or_api_version="Third-party /v1 (DeepSeek, Groq, Together, etc.)",
        sample_upstream_url="https://api.deepseek.com/v1",
        sample_model="deepseek-reasoner",
        expected_provider=ProviderKind.OPENAI_COMPATIBLE,
        expected_active_capability=CapabilityMode.WATCHDOG_LOOP_BREAKER,
        sse_passthrough="supported",
        visible_reasoning="degraded",
        active_early_exit="watchdog-only",
        tool_calls="supported",
        non_streaming_parity="supported",
        usage_accuracy="degraded",
        cancel_and_retries="degraded",
        known_quirks=(
            "Default posture is WATCHDOG_LOOP_BREAKER (converged early exit disabled) "
            "until the specific runtime/model is contract-tested and calibrated."
        ),
    ),
)


def render_providers_markdown() -> str:
    """Render docs/PROVIDERS.md deterministically from PROVIDER_CONTRACT_MATRIX."""
    lines = [
        "# RevLim Provider & Runtime Compatibility Matrix",
        "",
        "Every row in this matrix is verified by automated contract tests in "
        "`backend/tests/test_v4_phase3_proxy_reliability.py` against "
        "`backend/revlim/proxy/provider_matrix.py`.",
        "",
        "## Status Definitions",
        "",
        "- **supported**: Contract-tested end-to-end with verified parser/adapter behavior.",
        "- **degraded**: Works with documented caveats (e.g., aborted Call-1 usage estimates, "
        "headroom gating, or provider-specific quirks).",
        "- **watchdog-only**: Observes reasoning and only arms emergency loop-breaker rules "
        "(converged early exit disabled).",
        "- **observe-only**: Strictly passive telemetry and passthrough; zero active cutting.",
        "- **unsupported**: Provider hides, encrypts, or cryptographically signs reasoning; "
        "RevLim refuses active early exit and stays `WATCHDOG_ONLY`.",
        "",
        "## Verified Matrix",
        "",
        "| Provider / Runtime | API / Build | Active Mode | SSE | Visible CoT | Active Exit "
        "| Tools | Non-Stream Parity | Usage Accounting | Cancel/Retries | Known Quirks |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for row in PROVIDER_CONTRACT_MATRIX:
        lines.append(
            f"| **{row.provider_label}** (`{row.sample_model}`) "
            f"| {row.runtime_or_api_version} "
            f"| `{row.expected_active_capability.value}` "
            f"| {row.sse_passthrough} "
            f"| {row.visible_reasoning} "
            f"| {row.active_early_exit} "
            f"| {row.tool_calls} "
            f"| {row.non_streaming_parity} "
            f"| {row.usage_accuracy} "
            f"| {row.cancel_and_retries} "
            f"| {row.known_quirks} |"
        )
    lines.extend(
        [
            "",
            "## Mode & Mutation Guarantees",
            "",
            "- **`observe` mode (recommended default for onboarding):** Zero request-body "
            "mutation (raw incoming bytes are forwarded verbatim), no non-streaming stream "
            "upgrades, and no Call-2 hand-offs.",
            "- **`active` mode:** Opt-in per deployment or via `X-RevLim-Mode: active`. "
            "Automatically abstains on hidden/encrypted reasoning, silent embedder fallbacks, "
            "prompt-injection cues, uncalibrated languages, or negative break-even ROI (when "
            "`REVLIM_ENFORCE_BREAKEVEN_GATE=1`).",
            "- **Non-streaming strict parity:** Set `REVLIM_ALLOW_NON_STREAMING_UPGRADE=0` "
            "to guarantee `stream: false` requests are never upgraded to SSE even in `active` "
            "mode.",
            "",
        ]
    )
    return "\n".join(lines)

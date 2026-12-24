# RevLim Provider & Runtime Compatibility Matrix

Every row in this matrix is verified by automated contract tests in `backend/tests/test_v4_phase3_proxy_reliability.py` against `backend/revlim/proxy/provider_matrix.py`.

## Status Definitions

- **supported**: Contract-tested end-to-end with verified parser/adapter behavior.
- **degraded**: Works with documented caveats (e.g., aborted Call-1 usage estimates, headroom gating, or provider-specific quirks).
- **watchdog-only**: Observes reasoning and only arms emergency loop-breaker rules (converged early exit disabled).
- **observe-only**: Strictly passive telemetry and passthrough; zero active cutting.
- **unsupported**: Provider hides, encrypts, or cryptographically signs reasoning; RevLim refuses active early exit and stays `WATCHDOG_ONLY`.

## Verified Matrix

| Provider / Runtime | API / Build | Active Mode | SSE | Visible CoT | Active Exit | Tools | Non-Stream Parity | Usage Accounting | Cancel/Retries | Known Quirks |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **vLLM (Local Open-Weight)** (`deepseek-ai/DeepSeek-R1-Distill-Qwen-32B`) | vLLM OpenAI-compatible /v1 (0.6+) | `FULL_ACTIVE` | supported | supported | supported | supported | supported | degraded | supported | Requires --enable-reasoning / reasoning parser for reasoning_content; aborted Call-1 streams omit final usage (flagged estimated_aborted_stream). |
| **llama.cpp Server (Local)** (`qwen3-32b-q4_k_m`) | llama-server /v1 (b4500+) | `FULL_ACTIVE` | supported | supported | supported | supported | supported | degraded | supported | Supports both reasoning_content and inline <think> tags; aborted Call-1 usage is estimated via ceil(chars/4) when absent. |
| **Ollama (Local)** (`deepseek-r1:14b`) | Ollama /v1 (0.6+) | `FULL_ACTIVE` | supported | supported | supported | supported | supported | degraded | supported | Many models emit inline <think>...</think> in content; Call-2 may relapse into re-thinking unless model honors concise prompt. |
| **OpenRouter (Visible CoT Open-Weight)** (`deepseek/deepseek-r1`) | OpenRouter /api/v1 (2026) | `GATED_ACTIVE` | supported | supported | degraded | supported | supported | degraded | supported | Gated by RPM/RPD rate-limit headroom headers; Call-2 re-prefill billed separately (summed in usage_ledger); provider abort billing may still apply. |
| **OpenRouter (Encrypted / Hidden CoT)** (`openai/o3-mini`) | OpenRouter /api/v1 (2026) | `WATCHDOG_ONLY` | supported | unsupported | unsupported | supported | supported | supported | observe-only | Automatically downgraded to WATCHDOG_ONLY; reasoning tokens are hidden, encrypted, or redacted and cannot be inspected or early-exited. |
| **OpenAI (o1 / o3 / o4 / gpt-5)** (`o3-mini`) | OpenAI Chat Completions /v1 (2026) | `WATCHDOG_ONLY` | supported | unsupported | unsupported | supported | supported | supported | observe-only | Chain-of-thought is not exposed on Chat Completions; RevLim stays strictly WATCHDOG_ONLY with zero mutation in observe mode. |
| **Anthropic (Claude 3.7+ / 4)** (`claude-sonnet-4-20250514`) | Anthropic Messages /v1 (2026) | `WATCHDOG_ONLY` | supported | observe-only | unsupported | supported | supported | supported | observe-only | Thinking blocks carry cryptographic signatures; truncating or splicing invalidates multi-turn verification, so RevLim forces WATCHDOG_ONLY. |
| **Google Gemini (2.5 / 3 OpenAI Compat)** (`gemini-2.5-flash`) | Gemini v1beta/openai (2026) | `WATCHDOG_ONLY` | supported | observe-only | unsupported | degraded | supported | supported | observe-only | Signed thought_signature fields are required on multi-turn tool histories; RevLim enforces WATCHDOG_ONLY and never strips thought signatures. |
| **Generic Hosted OpenAI-Compatible** (`deepseek-reasoner`) | Third-party /v1 (DeepSeek, Groq, Together, etc.) | `WATCHDOG_LOOP_BREAKER` | supported | degraded | watchdog-only | supported | supported | degraded | degraded | Default posture is WATCHDOG_LOOP_BREAKER (converged early exit disabled) until the specific runtime/model is contract-tested and calibrated. |

## Mode & Mutation Guarantees

- **`observe` mode (recommended default for onboarding):** Zero request-body mutation (raw incoming bytes are forwarded verbatim), no non-streaming stream upgrades, and no Call-2 hand-offs.
- **`active` mode:** Opt-in per deployment or via `X-RevLim-Mode: active`. Automatically abstains on hidden/encrypted reasoning, silent embedder fallbacks, prompt-injection cues, uncalibrated languages, or negative break-even ROI (when `REVLIM_ENFORCE_BREAKEVEN_GATE=1`).
- **Non-streaming strict parity:** Set `REVLIM_ALLOW_NON_STREAMING_UPGRADE=0` to guarantee `stream: false` requests are never upgraded to SSE even in `active` mode.

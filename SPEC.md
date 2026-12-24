# RevLim v1 - Technical Specification

## 1. Identity & Runtime
- **Name:** `RevLim` - "The rev limiter for overthinking AI."
- **OS & Python:** Windows 11 CPU-only primary target (CI on `ubuntu-latest` + `windows-latest`), standard GIL Python 3.13 (`3.13.17` verified), FastAPI, Starlette (`>=0.50` for IPv6 bracket `TrustedHostMiddleware`), Uvicorn (`http="h11"`), `httpx`, `pydantic-settings`, `numpy`, `model2vec` (`minishlab/blink-8M`).
- **Frontend:** Node 24/26 LTS, React, TypeScript, Vite, Vitest; dual builds (`live` and `--mode demo` for Vercel).
- **Bind:** `127.0.0.1:18789`.

## 2. Detection Engine: RevLim-GSR (Single-Step CPU Budget: 15 ms soft / 25 ms hard; <5 ms is an aspirational target)
1. **Segmenter:** Emit on `\n\n` at `>=200` chars or force-split at sentence boundary before `1,000` chars; merge `<200` char fragments.
2. **Grace & Provisional-Answer Gate:** Disarmed until `est_tokens >= 256` (`512` with `tools`), `completed_steps >= 3`, and `provisional_answer_seen == True`.
3. **Signals:** 4-class reflection lexicon + plaintext `RPDI_lex` + char 4-gram Jaccard (`6`-step window), `model2vec` (`blink-8M`, L2-normalized, preloaded in `lifespan`, Tier-0 fallback), and NumPy unit-sphere geometry (`Q_t`, `K_rev`, `phi_t` over `W_g = 4`).
4. **Pivot Protection:** Reset `consecutive_strikes = 0` and emit `pivot_protected` if `NER_t >= 0.35` or candidate answer changes.
5. **Triggers:** `CONVERGED_EXIT` at 2 strikes (`3` with `tools`); `LOOP_BREAKER_EXIT` armed at `1,200` reasoning tokens.

## 3. Wire Protocol, Router & Fail-Open Safety
- **FSM:** `INIT -> THINKING -> ANSWERING_OR_TOOLING -> DONE` with 32-char inline `<think>` lookahead.
- **Stitching:** Rewrite Call-2 chunk `id`/`created` to match Call 1; suppress Call 1 `[DONE]`; merge usage counts.
- **Headroom Gate:** Require `remaining_rpm >= 2` and `remaining_rpd >= 2` before OpenRouter abort; retry Call 2 up to 2 times on 429/502.
- **Non-Streaming:** Upgrade `stream: false` to streaming upstream when Active Early-Exit is enabled, then reassemble JSON.
- **Capabilities:** Full Active on `vLLM`/`llama.cpp`, Active on `Ollama`, Gated/Watchdog on `OpenRouter`, Watchdog-Only on restricted/encrypted models.
- **Cleanup:** `httpx` timeouts `connect=10.0, read=45.0, write=10.0`; re-raise `CancelledError`; `aclose()` in `finally`; ignore `: OPENROUTER PROCESSING`; swallow `WinError 10054` / `RemoteProtocolError` on abort.

## 4. Security & Telemetry
- `TrustedHostMiddleware(["127.0.0.1", "localhost", "[::1]"])`, strict localhost CORS, WebSocket `Origin` + 256-bit `session_token`, `asyncio.Queue(maxsize=64)` with `put_nowait()`.

## 5. Benchmark Protocol
- Calibration (30) -> Tier-1 (60) -> Full Core Suite (150) -> Phase A Replay + Call 2s -> Iso-Budget Fixed Cap (`B`) LAST -> Phase B Live (30).
- Windows-safe `subprocess.run(..., timeout=5)` code grading; SQLite checkpoint-resume; `revlim-bench --verify-recorded`.
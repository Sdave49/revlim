# RevLim - Master Engineering & Agent Rules

You are building **RevLim**, a CPU-only local streaming proxy, live visual Control Room, and reproducible benchmark that detects and safely interrupts reasoning LLM overthinking loops.

## Source of Truth
- Read `SPEC.md` for architecture, RevLim-GSR detection, capability routing, and benchmark rules.
- Read `PROGRESS.md` for current phase status, verification commands, and handoff notes.
- Read `docs/TELEMETRY_SCHEMA.json` before changing any telemetry event in Python or TypeScript.

## Mandatory Working Protocol
1. **Plan First:** Present a concise Implementation Plan listing files to create/modify and tests to run; wait for approval before editing code.
2. **Test-First & Green Exit:** Add/update automated tests for every slice and run them in the terminal (`pytest` and `vitest`). Never finish with failing or skipped tests.
3. **Zero Silent Shortcuts:** Never fabricate benchmark numbers, never weaken assertions, and never modify `backend/tests/fixtures/` without explicit approval.
4. **Update Baton:** Update `PROGRESS.md` after every completed slice with exact test results and the next unchecked task.

## Non-Negotiable Invariants
- **Strict Fail-Open:** Detector runs under 15 ms soft / 25 ms hard budgets. Any exception or timeout flips `passthrough_only = True` and relays raw upstream bytes untouched.
- **Disarm-on-Content:** Detection runs ONLY in `THINKING`. After the 32-char `<think>` lookahead, any non-empty `delta.content` or `delta.tool_calls` permanently disarms intervention.
- **Pure ASGI Only:** Never use `@app.middleware("http")` or Starlette `BaseHTTPMiddleware`. Use pure ASGI middleware plus `TrustedHostMiddleware` and `CORSMiddleware`.
- **Windows 11 + GIL Python 3.13:** Enforce `sys._is_gil_enabled() == True`, `encoding="utf-8"`, `pathlib.Path`, Uvicorn `http="h11"` (no `uvloop`/`httptools`), and `subprocess.run(..., timeout=...)` (no `signal.SIGALRM`).
- **Localhost Security:** Bind strictly to `127.0.0.1:18789` (never `0.0.0.0`). Scrub `Authorization`, `x-api-key`, `Cookie`, `Proxy-Authorization`, and `sk-or-v1-*` from logs and traces. Traces stay in RAM (`deque(maxlen=100)`, 50 MB cap) unless `--record-traces` is set.
- **Dual-Mode Honesty:** Route every model through `capabilities.py`. Never run Active Early-Exit on encrypted/signed or non-cancellable models.
---
name: audit-slice
description: Adversarial code, security, and Windows 11 reliability audit after completing any RevLim slice.
---

# RevLim Adversarial Slice Audit
1. Check against `SPEC.md` and `AGENTS.md`: no `BaseHTTPMiddleware`, `uvloop`, `httptools`, `signal.SIGALRM`, `0.0.0.0`, missing `encoding="utf-8"`, or leaked `httpx` streams.
2. Check `: OPENROUTER PROCESSING`, split UTF-8, `WinError 10054`, secret scrubbing, WebSocket `Origin`/`session_token`, and schema sync.
3. Verify no golden fixtures were weakened.
4. Run `revlim doctor`, `ruff`, `pytest`, `vitest`, and both Vite builds; update `PROGRESS.md`.
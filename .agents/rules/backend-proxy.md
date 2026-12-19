---
trigger: glob
description: Enforces RevLim Python 3.13, pure ASGI streaming, Windows 11 safety, and fail-open proxy invariants.
globs: "backend/**/*.py, benchmark/**/*.py"
---

# Backend & Benchmark Invariants
1. No `BaseHTTPMiddleware` or `@app.middleware("http")`; use pure ASGI classes + `TrustedHostMiddleware` + `CORSMiddleware`.
2. Enforce GIL Python 3.13, `encoding="utf-8"`, `pathlib.Path`, Uvicorn `http="h11"`, no `uvloop`/`httptools`/`signal.SIGALRM`, and `subprocess.run(..., timeout=5)` for code grading.
3. Incremental UTF-8 decode, skip `: ` SSE comments, `aclose()` in `finally` with `CancelledError` re-raise, swallow `WinError 10054`, and bounded `asyncio.Queue(maxsize=64)` with `put_nowait()`.
4. Strip auth headers before logging; scrub `sk-or-v1-*` and `Bearer` tokens.
5. Preload `minishlab/blink-8M` in `lifespan`; support `REVLIM_OFFLINE_TIER0=1`.
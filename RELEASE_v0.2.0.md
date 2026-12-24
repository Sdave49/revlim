# RevLim v0.2.0 (Seatbelt)

## Release Summary
- Branch: `feat/v0.2-seatbelt`
- Frozen baseline reference: `C:\dev\revlim` pinned at `86a9d81` (unmodified)
- Version synchronized to `0.2.0` across `pyproject.toml`, `backend/revlim/__init__.py`, `backend/revlim/proxy/app.py`, and `frontend/package.json`

## Verified Release Gates
- Lint: `ruff check backend` â€” All checks passed
- Tier-0 P99 latency: `test_tier0_p99_cpu_latency_under_1ms` â€” 3/3 consecutive passes (< 1.0 ms P99) after hot-path optimizations in `embedder.py`, `lexical.py`, and `geometry.py`
- Backend tests: `pytest backend/tests` â€” 194/194 passed
- Test DB isolation: `backend/tests/conftest.py` isolates `REVLIM_SEATBELT_DB_PATH` and `REVLIM_SEATBELT_SPILL_DIR` (verified zero writes to `~/.revlim/receipts.sqlite3`)
- Runtime doctor: `revlim doctor --json` â€” status `ok`, loopback-only `127.0.0.1:18789`, 256-bit session token, telemetry schema valid
- Frontend tests: `vitest --run` â€” 20/20 passed across 6 files (including zero-network Demo isolation and Live auth security)
- Frontend builds: `dist/` (50 modules) and `dist-demo/` (42 modules) built cleanly with TypeScript `--noEmit`
- Live v2 API audit: verified `HTTP 401` unauthenticated rejection and `HTTP 200` + CORS (`http://127.0.0.1:5173`) on `/api/v2/seatbelt/status`, `/api/v2/receipt`, and `/api/v2/receipt/recent`

## Default Runtime Posture
- Bind: `127.0.0.1:18789` (loopback only)
- Seatbelt mode: `shadow` (`$5.00`/day cap configurable via `REVLIM_SEATBELT_DAILY_CAP_USD`)
- Storage: SQLite WAL ledger (`receipt_events`) + local spill directory
- Protocol upstream routing: `/v1/messages` defaults to `https://api.anthropic.com` (allowlisted), `/v1/responses` defaults to `https://api.openai.com/v1`, and `revlim init --tools codex` places `openai_base_url` at the TOML root before `[section]` headers

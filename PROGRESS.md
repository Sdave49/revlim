# RevLim - Shared Progress & Agent Handoff Log

> Handoff Rule: Run tests, update this file, and commit before switching between Antigravity and DeepAI Code.

## Current Phase
- Active Phase: Phase 3 - Live Control Room & Vercel Zero-Install Demo (Phase 2 completed & verified)
- Last Verified Commit: 43dc955 (Phase 2 proxy, adapters, telemetry, security & tests uncommitted in working tree)
- Last Test Status: PASS — `revlim doctor --json` status `ok` (exit 0); `ruff check backend` 0 errors (exit 0); `pytest backend/tests -v` 52 passed (27 detector + 19 proxy integration + 6 smoke, exit 0); `vitest --run` 2 passed (1 file, exit 0); `vite build` & `vite build --mode demo` built cleanly (exit 0)

## Phase Checklist
- [x] Phase 0: Fortress Setup
  - [x] pyproject.toml, .gitignore, LICENSE (MIT), README.md
  - [x] backend/revlim/config.py and backend/revlim/cli.py (revlim doctor)
  - [x] backend/tests/test_smoke.py (GIL, schema validation, no secret leak)
  - [x] frontend/ Vite + React + TypeScript + Vitest + Ajv2020 schema test
  - [x] .github/workflows/ci.yml (ubuntu-latest + windows-latest)
  - [x] /audit-slice passed with zero blockers
- [x] Phase 1: RevLim-GSR Detector Brain
  - [x] backend/revlim/detector/__init__.py, segmenter.py, lexical.py, embedder.py, geometry.py, engine.py
  - [x] docs/TELEMETRY_SCHEMA.json (`$defs.step_metrics` `additionalProperties: false`)
  - [x] backend/tests/test_detector.py (27 offline deterministic tests incl. adversarial chunk-invariance, soft/hard budgets, non-linear Tier-0 hashing, orthogonality guards, paraphrased loops, all 6 enum schema validation, P99 < 1.0 ms Tier-0 CPU latency)
- [x] Phase 2: Dual-Mode FastAPI Proxy, Adapters & Security
  - [x] backend/revlim/proxy/ (`__init__.py`, `capabilities.py`, `security.py`, `sse.py`, `adapters.py`, `telemetry.py`, `orchestrator.py`, `app.py`)
  - [x] backend/revlim/config.py & backend/revlim/cli.py (`revlim serve`, `access_log=False`, `SecretRedactingFilter` + `dictConfig` query-token scrubbing, proxy defaults)
  - [x] backend/tests/test_proxy_integration.py (19 unmocked offline integration/security tests using `httpx.MockTransport` and real `RevLimDetector`, full `Draft202012Validator` envelope checks, shielded cancellation/ASGI 2.4 cleanup, per-request secret scrubbing, `/api/traces` Origin check, and URL traversal hardening)
  - [x] /audit-slice (Phase 2 adversarial audit & hardening) passed with zero blockers
- [ ] Phase 3: Live Control Room & Vercel Zero-Install Demo
- [ ] Phase 4: Adversarial Audit, Fuzzing & THREAT_MODEL.md
- [ ] Phase 5: Reproducible Benchmark (revlim-bench)
- [ ] Phase 6: Packaging, Demo Video & GitHub Launch

## Verification Commands (Windows 11 PowerShell)
- Set env: $env:PYTHONUTF8="1"; $env:REVLIM_OFFLINE_TIER0="1"
- Doctor: .\.venv\Scripts\revlim.exe doctor
- Lint: .\.venv\Scripts\ruff.exe check backend
- Pytest: .\.venv\Scripts\python.exe -m pytest backend/tests -v
- Vitest: npm --prefix frontend test -- --run
- Builds: npm --prefix frontend run build ; npm --prefix frontend run build:demo

## Notes for Next Agent Session
- Use py -3.13 -m venv .venv and .venv\Scripts\python.exe (never bare python, which is 3.11.9).
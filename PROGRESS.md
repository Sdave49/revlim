# RevLim - Shared Progress & Agent Handoff Log

> Handoff Rule: Run tests, update this file, and commit before switching between Antigravity and DeepAI Code.

## Current Phase
- Active Phase: Phase 5 - Live Upstream Model Validation, Threshold Calibration & Launch Polish (Phase 4 Control Room & Vercel Zero-Install Demo completed & verified)
- Last Verified Commit: ba24683 (Phase 4 Live Control Room, pure-Python wsproto WS runtime, verified offline demo bundle, Vercel config & tests in working tree)
- Last Test Status: PASS — `revlim doctor --json` status `ok` (exit 0); `ruff check backend` 0 errors (exit 0); `pytest backend/tests -v` 67 passed (13 benchmark + 27 detector + 19 proxy integration + 6 smoke + 2 ws_runtime, exit 0); `vitest --run` 18 passed (5 files, exit 0); `vite build` & `vite build --mode demo` built cleanly (exit 0)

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
- [x] Phase 3: Reproducible Benchmark Suite (`revlim bench`)
  - [x] `backend/revlim/bench/` (`__init__.py`, `schema.py`, `checkpoint.py`, `grader.py`, `mock_upstream.py`, `stats.py`, `runner.py`, `__main__.py`)
  - [x] `backend/revlim/cli.py` (`revlim bench` offline/live runner, `--resume` SQLite checkpointing, `--verify-recorded` schema/grading/Pareto/secret verifier)
  - [x] `benchmark/fixtures/offline_suite.jsonl` (15-item suite across `oscillation_loop`, `pivot_self_correction`, `clean_reasoning`, and `watchdog_or_tool` incl. `CONVERGED_EXIT`, `LOOP_BREAKER_EXIT`, `PIVOT_PROTECTED`, `WATCHDOG_ONLY`, `tool_calls`, and `stream: false`)
  - [x] `backend/tests/test_benchmark.py` (13 offline tests covering hardened zero-`eval` grader with bool/MC/tuple/`DEVNULL` code isolation, DoS bounds, zero-drop >70-step TraceStore telemetry reconciliation, chronological Call-2 extraction, apples-to-apples token source pairing, checkpoint drift & CLI `--resume` guards, strict `--verify-recorded` tamper detection, error isolation, SSRF/API-key guards, and zero secret leaks)
  - [x] /audit-slice (Phase 3 adversarial audit & hardening) passed with zero blockers
- [x] Phase 4: Live Control Room & Vercel Zero-Install Demo
  - [x] `pyproject.toml` + `backend/revlim/cli.py` (`wsproto>=1.2.0`, `ws="wsproto"` alongside `http="h11"`) + `backend/tests/test_ws_runtime.py` (2 loopback TCP WebSocket handshake & auth tests)
  - [x] `scripts/export_demo_bundle.py` + `frontend/src/demo/verifiedDemoBundle.json` (15 verified offline scenarios × 3 arms, 310 per-request envelopes validated via `verify_recorded_artifacts` + `Draft202012Validator`, zero secrets/host paths)
  - [x] Live Control Room & Demo Replay UI (`frontend/src/types/telemetry.ts`, `lib/{mode,math,security,liveClient}.ts`, `state/{telemetryStore,replayEngine}.ts`, `components/{ControlRoomHeader,DemoReplayBar,LiveConnectionPanel,KpiStrip,RequestSwitcher,TrajectoryCanvas,TelemetryInspector,ParetoComparisonPanel,VisualizationErrorBoundary,DemoWorkspace,LiveWorkspace}.tsx`, `App.tsx`, `index.css`, `index.html`)
  - [x] `vercel.json` (repo-root single canonical Vercel config for `frontend/dist-demo/` with `connect-src 'none'` CSP & SPA rewrites)
  - [x] Frontend Vitest suite expanded to 18 tests across 5 files (`telemetry.test.ts`, `telemetryStore.test.ts`, `security.test.ts`, `demoIsolation.test.tsx`, `App.test.tsx`)
- [ ] Phase 5: Live Upstream Model Validation, Threshold Calibration & Launch Polish
- [x] Phase 6: Adversarial Audit, Fuzzing & THREAT_MODEL.md / Packaging & Launch
  - [x] `backend/tests/test_adversarial_fuzz.py` (73 deterministic seeded fuzz & adversarial security tests; 140/140 pytest passing)
  - [x] `backend/revlim/proxy/security.py` hardening (exempt allowlisted IPv6 loopback `::1` from `is_reserved`; UTF-8 byte `compare_digest` + `UnicodeEncodeError` guard in `verify_token`)
  - [x] `docs/THREAT_MODEL.md` (trust boundaries, SSRF/Host/Origin/secret-scrubbing/DoS/CSP mitigations, Phase 6 findings, residual risks)
  - [x] `v0.1.0` GitHub Release published via `gh` and `docs/demo-control-room.png` embedded in `README.md`

## Verification Commands (Windows 11 PowerShell)
- Set env: $env:PYTHONUTF8="1"; $env:REVLIM_OFFLINE_TIER0="1"
- Doctor: .\.venv\Scripts\revlim.exe doctor --json
- Bench: .\.venv\Scripts\revlim.exe bench --mode offline --output-dir benchmark\results\verify_offline --json
- Verify Recorded: .\.venv\Scripts\revlim.exe bench --verify-recorded benchmark\results\verify_offline
- Lint: .\.venv\Scripts\ruff.exe check backend
- Pytest: .\.venv\Scripts\python.exe -m pytest backend/tests -v
- Vitest: npm --prefix frontend test -- --run
- Builds: npm --prefix frontend run build ; npm --prefix frontend run build:demo

## Notes for Next Agent Session
- Use py -3.13 -m venv .venv and .venv\Scripts\python.exe (never bare python, which is 3.11.9).
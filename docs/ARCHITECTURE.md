# RevLim Architecture

**Version:** `0.1.1`  
**Updated:** 2026-12-21

RevLim is a CPU-only, OpenAI-compatible local streaming proxy that detects reasoning-model repetition and overthinking loops in real time while preserving valid self-correction pivots. It fails open rather than corrupting or blocking client responses.

## 1. End-to-End Request Lifecycle

1. **Client Request Intake (`backend/revlim/proxy/app.py`):** Accepts OpenAI-compatible chat completion requests on `127.0.0.1:18789` (loopback-only unless explicitly overridden with `--allow-non-loopback`).
2. **Security & Upstream Validation (`backend/revlim/proxy/security.py`):** Enforces SSRF protections on upstream URLs, scrubs API keys/secrets from logs and telemetry, and isolates session tokens to memory via `X-RevLim-Token`.
3. **SSE Normalization & State Machine (`backend/revlim/proxy/orchestrator.py`, `adapters.py`):** Streams upstream chunks through `INIT -> THINKING -> ...` states, separates reasoning traces from visible output, handles tool calls cleanly, and flushes any buffered reasoning trace when leaving `THINKING` (fixed in `0.1.1`).
4. **Real-Time CPU Detector (`backend/revlim/detector/`):** Evaluates completed reasoning steps within a sub-15 ms budget (typically ~1?4 ms P99 in observed runs) across:
   - Lexical repetition & reflection surge (`rpdi_lex`, `jaccard_max`, `lexical.py` ? single-pass $O(N)$ brace scanner for `\boxed{...}` fixed in `0.1.1`).
   - Semantic geometry & progress (`phi_max`, `q_ratio`, `k_rev`, `ner_ratio`).
   - Provisional answer detection & pivot protection (`pivot_protected` suppresses premature exits during genuine self-correction).
5. **Fail-Open Safety & Active Intervention:** In `observe_baseline`, decisions are logged without mutating the stream. In `revlim_active` (`GATED_ACTIVE`), repeated stall signals after a provisional cue can trigger `LOOP_BREAKER_EXIT`; errors, timeouts, or unsupported trace modes (`WATCHDOG_ONLY`) fall back safely to passthrough.
6. **Telemetry Broadcast (`docs/TELEMETRY_SCHEMA.json`):** Emits structured JSON events (`session_status`, `request_started`, `step_evaluated`, `pivot_protected`, `exit_triggered`, `stream_complete`) over WebSocket to the Control Room UI and writes artifacts (`items.jsonl`, `telemetry.jsonl`, `pareto_report.md`) in benchmark runs.
7. **Deterministic Benchmark & Grader (`backend/revlim/bench/`):** Replays offline traces via `MockTransport` or calls live OpenRouter models across `observe_baseline`, `revlim_active`, and `fixed_token_cap`, persists progress in `checkpoint.sqlite3` for `--resume`, grades outputs deterministically (`grader.py`), and validates artifact integrity/secret scrubbing with `--verify-recorded`.

## 2. Frontend Build Targets

- **Local Live Control Room (`npm --prefix frontend run build` -> `dist/`):** Connects to local `revlim serve` WebSocket telemetry for live PCA trajectory, reasoning dynamics timeline, and Pareto comparisons.
- **Static Showcase (`npm --prefix frontend run build:demo` -> `dist-demo/`):** Bundles verified offline replay artifacts with `connect-src 'none'` CSP for zero-install hosting (`https://revlim.vercel.app`).

## 3. Repository Module Map

### Backend (`backend/revlim/`)

- `backend/revlim/__init__.py`
- `backend/revlim/bench/__init__.py`
- `backend/revlim/bench/__main__.py`
- `backend/revlim/bench/checkpoint.py`
- `backend/revlim/bench/grader.py`
- `backend/revlim/bench/mock_upstream.py`
- `backend/revlim/bench/runner.py`
- `backend/revlim/bench/schema.py`
- `backend/revlim/bench/stats.py`
- `backend/revlim/cli.py`
- `backend/revlim/config.py`
- `backend/revlim/detector/__init__.py`
- `backend/revlim/detector/embedder.py`
- `backend/revlim/detector/engine.py`
- `backend/revlim/detector/geometry.py`
- `backend/revlim/detector/lexical.py`
- `backend/revlim/detector/segmenter.py`
- `backend/revlim/proxy/__init__.py`
- `backend/revlim/proxy/adapters.py`
- `backend/revlim/proxy/app.py`
- `backend/revlim/proxy/capabilities.py`
- `backend/revlim/proxy/orchestrator.py`
- `backend/revlim/proxy/security.py`
- `backend/revlim/proxy/sse.py`
- `backend/revlim/proxy/telemetry.py`

### Frontend (`frontend/src/`)

- `frontend/src/App.test.tsx`
- `frontend/src/App.tsx`
- `frontend/src/components/ControlRoomHeader.tsx`
- `frontend/src/components/DemoReplayBar.tsx`
- `frontend/src/components/DemoWorkspace.tsx`
- `frontend/src/components/KpiStrip.tsx`
- `frontend/src/components/LiveConnectionPanel.tsx`
- `frontend/src/components/LiveWorkspace.tsx`
- `frontend/src/components/ParetoComparisonPanel.tsx`
- `frontend/src/components/RequestSwitcher.tsx`
- `frontend/src/components/TelemetryInspector.tsx`
- `frontend/src/components/TrajectoryCanvas.tsx`
- `frontend/src/components/VisualizationErrorBoundary.tsx`
- `frontend/src/demo/demoIsolation.test.tsx`
- `frontend/src/demo/verifiedDemoBundle.json`
- `frontend/src/index.css`
- `frontend/src/lib/liveClient.ts`
- `frontend/src/lib/math.ts`
- `frontend/src/lib/mode.ts`
- `frontend/src/lib/security.test.ts`
- `frontend/src/lib/security.ts`
- `frontend/src/main.tsx`
- `frontend/src/state/replayEngine.ts`
- `frontend/src/state/telemetryStore.test.ts`
- `frontend/src/state/telemetryStore.ts`
- `frontend/src/types/telemetry.test.ts`
- `frontend/src/types/telemetry.ts`
- `frontend/src/vite-env.d.ts`

### 0.1.1 Hardening & Determinism Notes

- **Hardened pre-provisional `LOOP_BREAKER_EXIT` (`detector/engine.py`):** Before a provisional answer cue is observed, loop-breaker exits past `loop_breaker_tokens` require `2` consecutive strong reflective steps with high overlap (`phi_max >= 0.72` or `jaccard_max >= 0.30`); any non-reflective or pivot-protected step resets the streak. Once a provisional answer cue has been seen, standard single-hit loop-breaker semantics apply.
- **Configurable token estimator & pivot toggle (`DetectorConfig`):** `chars_per_token` (default `4.0`, finite `> 0`) and `enable_pivot_protection` (default `True`) support calibration sensitivity analysis and controlled ablation replays.
- **Deterministic LaTeX matrix & MC grading (`bench/grader.py`):** `_extract_matrix_cells` / `_matrices_equivalent` normalize `\dfrac`/`\tfrac` and row-spacing tokens across `pmatrix`/`bmatrix`/`matrix` environments (column vectors and single-row matrices; multi-row+multi-column expected strings combining `&` and `\\` remain a post-Stage-3B follow-up because `_clean_extracted_candidate` collapses `\\` before comparison). Inline multiple-choice extraction uses ASCII-escaped Unicode en/em-dashes (`\u2013`/`\u2014`).
- **4-step startup warmup (`proxy/app.py`):** Lifespan initialization evaluates 4 synthetic steps through `RevLimDetector` so lexical, hash-embedding, and sliding-window geometry/PCA paths are warm before the first live request.

## 4. Related Docs

- [Benchmarks & Evaluation](BENCHMARKS.md)
- [Threat Model](THREAT_MODEL.md)
- [Telemetry Schema](TELEMETRY_SCHEMA.json)

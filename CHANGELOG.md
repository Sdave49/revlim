# Changelog

All notable changes to RevLim are documented in this file.

## [0.4.0] - 2026-12-24

### Added
- **Full Per-Call Usage Ledger (`backend/revlim/core/usage.py`):** Tracks Call 1, Call 2, and every retry attempt separately (`usage_ledger` on `stream_complete`), explicitly separating `provider_exact`, `partial_estimated`, `estimated_aborted_stream`, and `missing` provenance. Reports `mean_total_billed_tokens`, `net_billed_tokens_saved_pct`, and `net_economic_verdict` (`net_savings` / `net_loss` / `break_even`) alongside Call-1 reasoning estimates.
- **Format-Aware Streaming Segmenter (`backend/revlim/detector/segmenter.py`):** Protects fenced code blocks (triple-backtick / tilde), LaTeX display math (`$$...$$`, `\[...\]`), and JSON objects/arrays within `max_chars`, adds multilingual sentence boundaries (CJK/Indic/Arabic), and exports `segmenter_delay` metrics (`max_buffered_chars`, `max_buffered_est_tokens`, `max_step_delay_ms`).
- **Calibrated Risk Band, Conservative `ABSTAIN`, & Privacy-Safe Drift Policy (`backend/revlim/detector/policy.py`):** Adds `InterventionPolicyMode` (`observe`, `handoff`, `runtime_native`), prompt-injection screening, non-English uncalibrated-format abstention, silent fallback embedder abstention, opt-in Call-2 break-even gating (`REVLIM_ENFORCE_BREAKEVEN_GATE=1`), frozen `ModelCalibrationProfile` registry, and scalar-only `SignalDriftMonitor`.
- **Call-2 Stage Instrumentation (`orchestrator.py`):** Records `call1_wall_ms`, `cancel_ms`, `call2_ttft_ms`, `call2_wall_ms`, `call2_retries`, `call2_relapse_chars`, `call2_reasoning_relapsed`, and `call2_concise_followed` on `stream_complete`.
- **Contract-Tested Provider Capability Matrix (`backend/revlim/proxy/provider_matrix.py`, `docs/PROVIDERS.md`):** Single source of truth covering `vLLM`, `llama.cpp`, `Ollama`, `OpenRouter` (visible vs. encrypted), `OpenAI`, `Anthropic`, `Google Gemini`, and generic hosted OpenAI-compatible endpoints, verified against live adapter logic.
- **Proxy Reliability Fuzz & Load Suite (`backend/tests/test_v4_phase3_proxy_reliability.py`):** Covers byte-boundary UTF-8/CRLF/malformed SSE fuzzing, observe-mode raw-byte identity, `REVLIM_ALLOW_NON_STREAMING_UPGRADE=0` strict non-streaming parity, multi-tool preservation, pre-first-byte Call-2 retry rules, 16-stream `http.disconnect` orphan-stream cleanup, golden header allow/deny contracts, and 12-stream slow-consumer backpressure + event-loop lag bounds.
- **Three-Layer Evaluation Engine (`backend/revlim/bench/eval_v4.py`, `docs/BENCHMARKS.md`):** Separates `tier0_offline_contract`, `tier1_replay_split` (disjoint calibration vs. held-out split with leakage guard), and `tier2_live_eval`, computing Wilson 95% CIs and paired bootstrap 95% CIs, plus an executed long-prompt/short-tail losing-workload proof and an honest comparison against PUMA, TRACES, LYNX, and native effort controls.
- **Security Policy & Hardened Ops (`SECURITY.md`, updated `docs/THREAT_MODEL.md`, `/health` policy flags, `test_v4_phase5_security.py`):** Documents vulnerability reporting, threat mitigations, and operator hardening checklist; surfaces net-billed deltas in `ParetoComparisonPanel.tsx`.

### Changed
- Standardized telemetry schema `v2.0.0` metric naming to `identifier_novelty_ratio` across backend, JSON schema, and frontend.
- Made embedder backend resolution explicit (`tier0`, `model2vec`, `auto`) with unambiguous `load_status` (`loaded`, `explicit_tier0`, `fallback_tier0`) instead of silent fallback.

## [0.3.0] - 2026-12-23

- Added universal multi-provider routing (`providers.py`), `python -m revlim` entrypoint, `REVLIM_EXTRA_UPSTREAM_HOSTS` CSV/JSON parsing, and multi-provider live benchmark harness (`live_harness.py`).

## [0.2.0] - 2026-12-22

- Added Seatbelt pipeline (noise filter, agent doom-loop circuit breaker, spend guard, savings receipt ledger, and `revlim init` IDE onboarding).

## [0.1.1] - 2026-12-21

- Initial CPU-only streaming overthinking proxy, RevLim-GSR detector, Control Room UI, static Vercel Demo (`dist-demo`), and deterministic 3-arm offline benchmark runner.

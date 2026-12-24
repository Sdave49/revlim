# RevLim Three-Layer Evaluation & Benchmarks (`v0.4`)

**Version:** `0.4.0`  
**Generated:** 2026-12-24 (directly from executed `eval_v4` artifacts; zero hand-edited numbers)

RevLim separates evaluation into **three distinct layers** so synthetic regression checks are never conflated with held-out calibration or live-provider economics.

---

## Tier 0 — Offline Contract & Regression Suite (`tier0_offline_contract`)

> **Scope disclaimer:** Synthetic offline contract suite proving parser/detector/ledger determinism and anti-regression only; NOT an empirical claim of live model accuracy or net ROI.

- **Dataset:** `benchmark/fixtures/offline_suite.jsonl` (15 items x 3 arms, 334 schema-v2 telemetry events, `iso_budget_cap_tokens=385`, `verify-recorded`: `PASS`).
- **Provenance note:** On intervened rows, Call-1 stream abort omits upstream usage so `usage_provenance` is explicitly marked `partial_estimated` (`ceil_chars_div_4`), while Call-2 prompt + completion tokens are summed into `total_billed_tokens`.

| Arm | Accuracy (Wilson 95% CI) | Call-1 Est R-Tok | Call-1 R-Tok Saved (95% CI) | Mean Total Billed | Net Billed Saved (95% CI) | Net Verdict | False Exit | Harmful | Det P99 |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: |
| `observe_baseline` | 100.0% (15/15) [79.6%, 100.0%] | 482.7 | +0.0% [+0.0%, +0.0%] | 502.9 | +0.0% [+0.0%, +0.0%] | `break_even` | 0.0% | 0 | 1.82 ms |
| `revlim_active` | 100.0% (15/15) [79.6%, 100.0%] | 384.6 | +20.3% [+7.0%, +33.6%] | 569.4 | -13.2% [-29.6%, +1.7%] | `net_loss` | 0.0% | 0 | 1.94 ms |
| `fixed_token_cap` | 80.0% (12/15) [54.8%, 93.0%] | 316.0 | +34.5% [+17.2%, +48.4%] | 557.0 | -10.8% [-31.8%, +10.5%] | `net_loss` | 50.0% | 3 | 1.64 ms |

---

## Tier 1 — Disjoint Calibration vs. Held-Out Replay Split (`tier1_replay_split`)

- **Split hygiene:** `disjoint_verified=True` — **Calibration split** (`n=4`) and **Held-out split** (`n=11`) share zero item IDs; detector thresholds stay frozen.

### Tier 1A: Calibration Split

| Arm | Accuracy (Wilson 95% CI) | Call-1 Est R-Tok | Call-1 R-Tok Saved (95% CI) | Mean Total Billed | Net Billed Saved (95% CI) | Net Verdict | False Exit | Harmful | Det P99 |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: |
| `observe_baseline` | 100.0% (4/4) [51.0%, 100.0%] | 395.8 | +0.0% [+0.0%, +0.0%] | 415.8 | +0.0% [+0.0%, +0.0%] | `break_even` | 0.0% | 0 | 1.63 ms |
| `revlim_active` | 100.0% (4/4) [51.0%, 100.0%] | 292.2 | +26.1% [+0.0%, +50.8%] | 399.2 | +4.0% [+0.0%, +7.9%] | `net_savings` | 0.0% | 0 | 1.47 ms |
| `fixed_token_cap` | 75.0% (3/4) [30.1%, 95.4%] | 208.5 | +47.3% [+0.0%, +58.9%] | 373.2 | +10.2% [-1.8%, +21.7%] | `net_savings` | 50.0% | 1 | 1.20 ms |

### Tier 1B: Held-Out Split (Frozen Thresholds)

| Arm | Accuracy (Wilson 95% CI) | Call-1 Est R-Tok | Call-1 R-Tok Saved (95% CI) | Mean Total Billed | Net Billed Saved (95% CI) | Net Verdict | False Exit | Harmful | Det P99 |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: |
| `observe_baseline` | 100.0% (11/11) [74.1%, 100.0%] | 514.3 | +0.0% [+0.0%, +0.0%] | 534.5 | +0.0% [+0.0%, +0.0%] | `break_even` | 0.0% | 0 | 1.32 ms |
| `revlim_active` | 100.0% (11/11) [74.1%, 100.0%] | 418.2 | +18.7% [+4.8%, +33.4%] | 631.3 | -18.1% [-36.3%, -0.2%] | `net_loss` | 0.0% | 0 | 1.23 ms |
| `fixed_token_cap` | 100.0% (11/11) [74.1%, 100.0%] | 360.0 | +30.0% [+8.2%, +47.1%] | 633.8 | -18.6% [-47.5%, +7.4%] | `net_loss` | 50.0% | 0 | 4.07 ms |

---

## Losing-Workload Disclosure: Long-Prompt / Short-Tail Call-2 Economics

When a request has a large prompt (~1,600 tokens) and only a short remaining reasoning loop tail, **ungated Call-2 handoff loses total billed tokens** because Call 2 must re-prefill the full conversation prompt plus forwarded reasoning prefix. Enabling `REVLIM_ENFORCE_BREAKEVEN_GATE=1` detects negative ROI and **abstains** before aborting Call 1:

| Arm | Intervened | Abstained | Mean Call-1 Est R-Tok | Call-1 Saved % | Mean Total Billed | Net Billed Saved % (95% CI) | Net Verdict |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `observe_baseline` | 0/3 | 0/3 | 447.0 | +0.0% | 2077.0 | +0.0% [+0.0%, +0.0%] | `break_even` |
| `active_ungated` | 3/3 | 0/3 | 377.0 | +15.7% | 2415.0 | -16.3% [-16.3%, -16.3%] | `net_loss` |
| `active_breakeven_gated` | 0/3 | 3/3 | 447.0 | +0.0% | 2077.0 | +0.0% [+0.0%, +0.0%] | `break_even` |

---

## Tier 2 — Live Multi-Model Evaluation Protocol (`tier2_live_eval`)

Live runs require external API credentials (`OPENROUTER_API_KEY`, `GEMINI_API_KEY`, or a local vLLM/llama.cpp/Ollama server) and are never fabricated offline. Use `revlim bench --mode live ...` or `run_v3_live_benchmark()` + `summarize_tier2_live_runs()` to generate live reports with Wilson/bootstrap 95% CIs and full Call-1 + Call-2 + retry `usage_ledger` billing.

Historical `v0.1.1` / `v0.3.0` live OpenRouter observations (prior to v0.4 full Call-2 re-prefill ledger accounting) remain subject to two explicit caveats: (1) local `char/4` estimates deviated from provider `reasoning_tokens` by -33.6% mean across 28 traces, and (2) independent live samples mix intervention effects with decoding variance.

---

## Related Work & Trade-Off Comparison (Honest Scope)

| Approach | Deployment Layer | Model Weights / Logits Needed? | Extra Call-2 Prefill Overhead? | Works on Hosted APIs? | Primary Failure Mode |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **RevLim (`v0.4`)** | Local black-box HTTP streaming proxy | No (text-only heuristics + optional local embeddings) | Yes in `handoff` mode (mitigated by break-even gate; zero in `observe`) | Visible-CoT APIs & local servers (`WATCHDOG_ONLY` on hidden/signed CoT) | Call-2 re-prefill loses money on long-prompt/short-tail loops unless gated; English-calibrated lexical cues |
| **PUMA / White-Box Early-Exit Probes** | Inference engine / hidden-state probe | Yes (hidden states / KV cache / calibrated probe weights) | No (stops decoding in-place inside the same KV cache) | No (self-hosted weights only) | Requires model-specific probe training and custom serving runtime integration |
| **TRACES / Trajectory-Aware Decoding** | Runtime decoding controller | Yes (token-level entropy / logit margin / runtime hooks) | No (in-place `</think>` injection) | No (self-hosted serving stack only) | Tightly coupled to inference engine internals; unavailable behind opaque APIs |
| **LYNX / Learned Early-Stop Classifiers** | Serving-layer verifier / classifier | Yes (trained per-family verifier or fine-tuned head) | No when integrated in-engine; yes if used out-of-band | Limited (needs visible CoT + calibration data) | Domain/version drift across new model checkpoints without recalibration |
| **Native Reasoning Effort / Token Budgets** | Provider API parameter | No (built into provider) | No | Yes (OpenAI `reasoning_effort`, Anthropic `budget_tokens`, Gemini `thinking_budget`) | Static pre-request cap cannot adapt mid-stream to runaway loops or genuine pivots |

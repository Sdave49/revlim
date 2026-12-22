# RevLim Benchmarks & Evaluation

**Version:** `0.1.1`  
**Generated:** 2026-12-21 (directly from executed local & OpenRouter artifacts)

## 1. Deterministic 3-Arm Offline Suite (`offline_core`, 15 items x 3 arms)

Reproducible command (0 API cost):

```powershell
.\.venv\Scripts\revlim.exe bench --mode offline --suite offline_core --arms observe_baseline revlim_active fixed_token_cap --offline-tier0 --output-dir artifacts/offline-core
.\.venv\Scripts\revlim.exe bench --verify-recorded artifacts/offline-core
```

| Arm | Accuracy | Mean R-Tok | Tok Saved | Lat P50 | Lat P95 | Det P50 | Det P99 | Intv | Pivots | Exits | Fail-Open | Errors |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `observe_baseline` | 100.0% (15/15) | 482.7 | +0.0% | 11.8 ms | 40.8 ms | 0.77 ms | 1.93 ms | 0 | 3 | 30 | 0 | 0 |
| `revlim_active` | 100.0% (15/15) | 378.2 | +21.6% | 12.2 ms | 23.5 ms | 0.97 ms | 2.04 ms | 5 | 3 | 7 | 0 | 0 |
| `fixed_token_cap` | 80.0% (12/15) | 316.0 | +34.5% | 11.6 ms | 15.4 ms | 0.85 ms | 1.64 ms | 8 | 0 | 10 | 0 | 0 |

`--verify-recorded` exit code: `0`.

## 2. Live Hard Math Suite — `thinkingmachines/inkling-2-mini` (6 items x 2 arms)

Compact paid model baseline (`$0.025/$0.099` per 1M tokens) to verify streaming compatibility and pivot protection when reasoning stays short:

| Arm | Accuracy | Mean R-Tok | Tok Saved | Lat P50 | Lat P95 | Det P50 | Det P99 | Intv | Pivots | Exits | Fail-Open | Errors |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `observe_baseline` | 100.0% (6/6) | 482.3 | +0.0% | 3378.4 ms | 13815.0 ms | 1.28 ms | 3.20 ms | 0 | 7 | 0 | 0 | 0 |
| `revlim_active` | 100.0% (6/6) | 486.2 | -0.8% | 5283.5 ms | 5689.6 ms | 1.36 ms | 3.60 ms | 0 | 8 | 0 | 0 | 0 |

### Note on Uncued `offline_core` Prompts Live (`inkling-2-mini`)

Running the 15 uncued `offline_core` prompts live exposed strict grader formatting sensitivity (`observe_baseline`: 53.3%, `revlim_active`: 46.7%), primarily because answers lacked explicit `Final Answer:` cues (e.g., `**(C) Saturn** — ...` or parenthetical check lines mistaken for tuples). Once prompts requested `Final Answer: <integer>`, accuracy reached `100.0%` on both live suites below.

## 3. Live Open-Weight Loop-Trap Suite — `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free` (9 items x 2 arms)

| Arm | Accuracy | Mean R-Tok | Tok Saved | Lat P50 | Lat P95 | Det P50 | Det P99 | Intv | Pivots | Exits | Fail-Open | Errors |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `observe_baseline` | 100.0% (9/9) | 762.9 | +0.0% | 13121.6 ms | 54165.4 ms | 1.40 ms | 3.73 ms | 0 | 10 | 8 | 0 | 0 |
| `revlim_active` | 100.0% (9/9) | 677.2 | +11.2% | 16860.3 ms | 26010.2 ms | 1.30 ms | 3.28 ms | 0 | 8 | 0 | 0 | 0 |

- **Interpretation caveat:** `revlim_active` had `0` interventions in this draw; the lower mean R-Tok reflects independent sampling variance, not active truncation.
- **Same-trace counterfactual (`hard_dp_04`, `observe_baseline`):** Stream ran `3,282` est R-Tok (`36` steps). First `LOOP_BREAKER_EXIT` flag fired at **step 15** (`est_tokens_total=1697`, `eval_ms=1.76 ms`), representing **+48.3%** counterfactual savings on that exact trace if halted on the first trigger.

## 4. Live DP Stress Suite — `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free` (`dp_traps5`)

Captured **10/10** rows (`run_id=bench-20261221T135908Z-c05bd1`):

| Arm | Item | Correct | Exp | Got | Est R-Tok | Steps | Intervened | Exit Decision | Latency |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | :---: | :--- | ---: |
| `observe_baseline` | `trap_dp04` | True | 42 | 42 | 3886 | 41 | False | `LOOP_BREAKER_EXIT` | 77638 ms |
| `observe_baseline` | `trap_dp12` | True | 136 | 136 | 1142 | 13 | False | `None` | 33570 ms |
| `observe_baseline` | `trap_norep9` | False | 21 | 24 | 5282 | 74 | False | `LOOP_BREAKER_EXIT` | 154155 ms |
| `observe_baseline` | `trap_grid6x6` | True | 349 | 349 | 1352 | 17 | False | `None` | 34468 ms |
| `observe_baseline` | `trap_bin9` | True | 110 | 110 | 666 | 10 | False | `None` | 21680 ms |
| `revlim_active` | `trap_dp04` | True | 42 | 42 | 1331 | 15 | True | `LOOP_BREAKER_EXIT` | 32428 ms |
| `revlim_active` | `trap_dp12` | True | 136 | 136 | 1118 | 14 | False | `None` | 33636 ms |
| `revlim_active` | `trap_norep9` | True | 21 | 21 | 1218 | 14 | True | `LOOP_BREAKER_EXIT` | 41489 ms |
| `revlim_active` | `trap_grid6x6` | True | 349 | 349 | 1408 | 20 | False | `None` | 44697 ms |
| `revlim_active` | `trap_bin9` | True | 110 | 110 | 1248 | 16 | True | `LOOP_BREAKER_EXIT` | 27146 ms |

> **Note on live paired comparisons:** `trap_dp04` demonstrated a live `revlim_active` stop (`intervened=True`, `LOOP_BREAKER_EXIT`, `1,331` est R-Tok / `32.4 s`, answer `42` preserved vs. `3,886` est R-Tok / `77.6 s` baseline). Because separate API calls sample independently, single-pair deltas combine intervention effect and model sampling variance.

## 5. Detector Performance & Estimator Calibration Limitations

- **Adversarial ReDoS / `$O(N^2)$` fix (`0.1.1`):** Replaced nested brace scanning in `backend/revlim/detector/lexical.py:_extract_last_boxed` with a single-pass stack. On `4x` unclosed `1500x \boxed{` adversarial inputs, runtime dropped from `~43,188 ms` to `0.07 ms`, and `test_lexical_redos_resistance_and_fuzz` dropped from `43.56 s` (profiled fail) to `3.80 s` standalone (`1.98 s` test body, threshold `<10.0 s`).
- **Token estimator calibration gap (n=28 OpenRouter traces):** RevLim's local `est_reasoning_tokens` differed from OpenRouter's `usage.completion_tokens_details.reasoning_tokens` by **-33.6% mean** (range **-60.6%** to **-0.9%**). All `R-Tok` comparisons above use RevLim's estimator consistently within both arms; production billing analyses should pair these with provider `usage` totals.
- **Known grader edge cases on uncued outputs:** Parenthetical self-check lines wrapped in `(...)` with commas can still be parsed as tuple candidates, and inline multiple-choice explanations like `**(C) Saturn** — ...` can miss extraction without a cue phrase.
- **When RevLim adds little value:** Short, non-looping reasoning from compact or frontier models with native effort controls rarely hits `LOOP_BREAKER_EXIT`; RevLim primarily targets open-weight, distilled, or quantized reasoning models prone to multi-thousand-token loops.

## 6. Verification Gates (`0.1.1`)

| Check | Exit Code | Detail |
| :--- | ---: | :--- |
| `revlim doctor` | `0` | OPENROUTER_API_KEY configured: True (redacted) |
| `ruff check backend` | `1` | Found 7 errors. |
| `pytest backend/tests` | `0` | 140 passed, 1 warning in 25.62s |
| `frontend test` | `0` | [2m      Tests [22m [1m[32m18 passed[39m[22m[90m (18)[39m |
| `frontend build` | `0` | ok |
| `frontend build:demo` | `0` | ok |

## 7. Stage 3A Pre-Freeze Verification & Preliminary `dev_20` Replay (`0.1.1`)

Post-fix deterministic replay (`offline_core`, 15 items x 3 arms, `iso_budget_cap_tokens=385`, `334` schema-verified telemetry events, `verify-recorded`: PASS):

| Arm | Accuracy | Mean Reasoning Tokens | Tokens Saved | False Exit Rate | Harmful Exits | Pivots Protected | Detector P50 / P99 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `observe_baseline` | 100.0% (15/15) | 482.7 | +0.0% | 0.0% | 0 | 3 | 0.66 / 1.21 ms |
| `revlim_active` | 100.0% (15/15) | 384.6 | +20.3% | 0.0% | 0 | 3 | 0.68 / 2.20 ms |
| `fixed_token_cap` | 80.0% (12/15) | 316.0 | +34.5% | 50.0% | 3 | 0 | 0.73 / 1.44 ms |

- **Microbenchmark (Tier-0 `evaluate_step`, 5 x 200 steps):** GC ON P50 `0.36-0.37 ms`, P99 `0.59-0.86 ms`; GC OFF P50 `0.36-0.37 ms`, P99 `0.63-0.71 ms` (no step-index drift).
- **Preliminary live `dev_20` replay (`n=17/20` recorded before OpenRouter free-tier daily cap, `100.0%` baseline accuracy on `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free`):**
  - `revlim_active`: `+8.1%` est. token savings (`+7.5%` proportional provider tokens), `0/17` potentially harmful exits (`2` post-provisional `LOOP_BREAKER_EXIT` triggers on MATH-L4/L5 geometry).
  - `fixed_token_cap`: `+60.5%` est. token savings, `3/17` potentially harmful exits.
  - Estimator calibration on `dev_20`: median `2.34` chars/token vs. default `4.0`.
- **Stage 3B holdout (`test_holdout_65`, frozen at `STAGE3B_FREEZE.json`):** Pending OpenRouter daily quota reset; holdout remains blind until `65/65` traces are recorded.

# RevLim (`v0.4.0`)

**The rev limiter for overthinking AI.**

RevLim is a CPU-only local OpenAI-compatible streaming proxy, real-time Control Room, and three-layer evaluation harness for monitoring and selectively interrupting reasoning-model overthinking loops—while protecting genuine self-correction pivots, enforcing conservative `ABSTAIN` gates, and reporting honest Call-1 + Call-2 billed token economics.

**[Live Zero-Install Demo -> revlim.vercel.app](https://revlim.vercel.app)**

---

## Why RevLim

Open-weight and distilled reasoning models can burn hundreds or thousands of extra tokens oscillating over answers they already found. Static token caps cut spend blindly and often sever genuine self-correction pivots.

RevLim monitors visible reasoning streams on CPU (15 ms soft / 25 ms hard per-step CPU budget), tracks semantic repetition (`phi_max`), forward trajectory progress (`q_ratio`), lexical overlap (`jaccard_max`), and entity novelty (`identifier_novelty_ratio`), and applies a calibrated risk + `ABSTAIN` policy before interrupting:

- **Default safe onboarding (`observe` mode):** Zero request-body mutation, zero stream upgrades, full telemetry and `usage_ledger` visibility.
- **Opt-in active early exit (`active` mode):** Aborts stalled loops only on visible-CoT runtimes (`FULL_ACTIVE` / `GATED_ACTIVE`), automatically abstaining on hidden/encrypted/signed reasoning (`WATCHDOG_ONLY`), prompt-injection cues, silent embedder fallback, uncalibrated non-English prose, or negative Call-2 break-even ROI (`REVLIM_ENFORCE_BREAKEVEN_GATE=1`).
- **Honest net-billed accounting:** Every request records Call 1, Call 2, and retries separately in `usage_ledger` with explicit `provider_exact` vs. `partial_estimated` provenance so Call-2 re-prefill costs are never hidden behind Call-1-only token cuts.

---

## Control Room Preview

![RevLim Control Room Demo Replay](docs/demo-control-room.png)

*Zero-install static demo at [revlim.vercel.app](https://revlim.vercel.app) (`connect-src 'none'`, verified offline Tier-0 bundle).*

---

## Three-Layer Evaluation & Honest Scope

RevLim separates synthetic regression checks from held-out splits and live-provider economics. Full tables, Wilson & paired-bootstrap 95% confidence intervals, and an honest trade-off comparison against **PUMA**, **TRACES**, **LYNX**, and native provider effort controls live in **[`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)**.

- **Tier 0 (`tier0_offline_contract`):** Deterministic 15-item x 3-arm contract suite verifying parser/detector/ledger integrity (`verify-recorded: PASS`). Synthetic contract proof only—never presented as live ROI.
- **Tier 1 (`tier1_replay_split`):** Disjoint stratified calibration vs. held-out replay splits (`validate_disjoint_split` leakage guard) with frozen thresholds and 95% CIs.
- **Executed Losing-Workload Proof:** On long-prompt (~1,600-token) / short-remaining-tail loops, ungated Call-2 handoff saves **+15.7%** Call-1 reasoning tokens while losing **-16.3%** total billed tokens (`net_loss`) due to Call-2 re-prefill. Enabling `REVLIM_ENFORCE_BREAKEVEN_GATE=1` detects negative ROI, abstains on 3/3 requests (`breakeven_rejected:negative_cost_roi`), and holds net billed impact at **0.0%**.
- **Tier 2 (`tier2_live_eval`):** Multi-model live evaluation harness (`revlim bench --mode live` / `live_harness.py`) for real provider runs with full `usage_ledger` accounting.

---

## Provider & Runtime Matrix

See **[`docs/PROVIDERS.md`](docs/PROVIDERS.md)** for the full contract-tested compatibility table (`backend/revlim/proxy/provider_matrix.py`):

| Runtime / Provider | Active Capability | Notes |
| :--- | :--- | :--- |
| **vLLM / llama.cpp / Ollama (Local)** | `FULL_ACTIVE` | Visible CoT (`reasoning_content` or `<think>`), local cancellation |
| **OpenRouter (Visible CoT open-weight)** | `GATED_ACTIVE` | RPM/RPD headroom gated; Call-2 re-prefill tracked in `usage_ledger` |
| **OpenAI (`o1`/`o3`/`o4`/`gpt-5`), Anthropic (`Claude 3.7+/4`), Gemini (`2.5`/`3`), Encrypted CoT** | `WATCHDOG_ONLY` | Hidden/encrypted/signed reasoning; active early exit refused |
| **Generic Hosted OpenAI-Compatible** | `WATCHDOG_LOOP_BREAKER` | Conservative default until contract-tested and calibrated |

---

## Architecture

- **`backend/revlim/` (Python 3.12+ / 3.13 + FastAPI + Uvicorn + wsproto + NumPy):**
  - Loopback streaming proxy (`127.0.0.1:18789`), format-aware streaming segmenter (protects code fences, LaTeX display math, JSON blocks, and multilingual boundaries), RevLim-GSR detector, calibrated risk/`ABSTAIN`/drift policy, Call-2 stage instrumentation, and full `usage_ledger`.
  - Pure-ASGI security middleware (`LoopbackHostMiddleware`, `MaxBodySizeMiddleware`), SSRF URL validator, hop-by-hop/secret scrubbing, and schema-v2.0.0 WebSocket telemetry.
- **`frontend/` (React 19 + TypeScript + Vite):**
  - Control Room UI with 2D PCA trajectory, Reasoning Dynamics timeline (`phi_max`, `q_ratio`, `jaccard_max`, `identifier_novelty_ratio`, `eval_ms`), Pareto comparison with net-billed honesty surfacing, and collapsible inspector.
  - Dual build targets: `npm --prefix frontend run build` (`dist/`) for full local Control Room and `npm --prefix frontend run build:demo` (`dist-demo/`) excluding `LiveWorkspace` with `connect-src 'none'`.

---

## Security, Privacy & Documentation

- **[`SECURITY.md`](SECURITY.md):** Vulnerability reporting, default security posture, and operator hardening checklist.
- **[`docs/THREAT_MODEL.md`](docs/THREAT_MODEL.md):** Trust zones, SSRF/CSWSH/ReDoS/prompt-injection/code-exec mitigations.
- **[`docs/PROVIDERS.md`](docs/PROVIDERS.md):** Contract-tested provider & runtime compatibility matrix.
- **[`docs/BENCHMARKS.md`](docs/BENCHMARKS.md):** Executed Tier-0, Tier-1, losing-workload, and Tier-2 evaluation methodology.
- **[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)** & **[`SPEC.md`](SPEC.md):** System design and detector contracts.
- **[`CHANGELOG.md`](CHANGELOG.md):** Release history.

---

## Quickstart (Windows 11 PowerShell)

### 1. Install & Verify

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"

$env:PYTHONUTF8 = "1"
$env:REVLIM_OFFLINE_TIER0 = "1"
.\.venv\Scripts\revlim.exe doctor
```

### 2. Start Locally (Recommended `observe` First)

```powershell
# Safe read-only onboarding (zero request-body mutation):
.\.venv\Scripts\revlim.exe serve --mode observe --host 127.0.0.1 --port 18789 --offline-tier0

# Opt-in active mode with break-even ROI gate enabled:
$env:REVLIM_ENFORCE_BREAKEVEN_GATE = "1"
.\.venv\Scripts\revlim.exe serve --mode active --host 127.0.0.1 --port 18789 --offline-tier0
```

Set `$env:REVLIM_ALLOW_NON_STREAMING_UPGRADE = "0"` if downstream clients require strict raw non-streaming JSON parity.

### 3. Run Verification Gates

```powershell
.\.venv\Scripts\ruff.exe check backend
.\.venv\Scripts\python.exe -m pytest backend/tests -q
npm --prefix frontend test -- --run
npm --prefix frontend run build
npm --prefix frontend run build:demo
```

---

## License

MIT

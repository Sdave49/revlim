# RevLim

**The rev limiter for overthinking AI.**

RevLim is a CPU-only local streaming proxy, real-time Control Room, and reproducible 3-arm benchmark that detects and safely interrupts reasoning LLM overthinking loops while protecting genuine self-correction pivots.

**[Live Zero-Install Demo -> revlim.vercel.app](https://revlim.vercel.app)**

---

## Why RevLim

Reasoning models often spend hundreds of extra tokens re-verifying answers they have already found or oscillating between repeated intermediate steps. Fixed token caps cut spend, but they can also sever valid self-correction chains and hurt accuracy.

RevLim monitors the live stream on CPU (15 ms soft / 25 ms hard single-step CPU budget), tracks semantic repetition (`phi_max`), forward progress (`q_ratio`), lexical overlap (`jaccard_max`), and entity novelty (`identifier_novelty_ratio`), and triggers an early exit when repetition stalls after a provisional answer rather than during a genuine self-correction pivot.

---

## Control Room Preview

![RevLim Control Room Demo Replay](docs/demo-control-room.png)

*Zero-install static demo at [revlim.vercel.app](https://revlim.vercel.app) (`connect-src 'none'`, verified offline Tier-0 bundle).*

---

## Verified Benchmark Results (Offline Tier-0 Suite)

Evaluated across **15 items x 3 arms (45 checked, 313 telemetry events)** spanning four behavioral categories: *Oscillation Loop*, *Self-Correction Pivot*, *Clean Reasoning*, and *Dual-Mode Watchdog & Tools*.

| Arm | Accuracy | Mean Reasoning Tokens | Tokens Saved | Detector P99 | False Exit Rate | Harmful Exits |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Observe Baseline** | 100.0% (15/15) | 462.4 | +0.0% | 1.75 ms | 0.0% | 0 |
| **RevLim Active** | **100.0% (15/15)** | **347.5** | **+24.8%** | **11.17 ms** | **0.0%** | **0** |
| **Fixed Token Cap (B=348)** | 80.0% (12/15) | 301.9 | +34.7% | 2.29 ms | 50.0% | 3 |

> **Takeaway:** `RevLim Active` preserves **100.0% accuracy** with **0.0% false exits** while cutting reasoning tokens by **24.8%**, whereas an iso-budget fixed cap drops to 80.0% accuracy with 3 harmful exits.

---

## Architecture

- **`backend/revlim/` (Python 3.13 + FastAPI + Uvicorn + wsproto + NumPy):** Local OpenAI-compatible streaming proxy (`127.0.0.1:18789`), CPU-only semantic geometry and lexical detector, pivot protection, fail-open latency guards, WebSocket telemetry broadcast, and deterministic 3-arm benchmark runner with `--verify-recorded` integrity checks.
- **`frontend/` (React + TypeScript + Vite):** Control Room UI with custom SVG visualizations:
  - **2D PCA Trajectory** - maps reasoning steps in 2D semantic space so loops and pivots are easy to inspect.
  - **Reasoning Dynamics Timeline** - overlays `phi_max`, `q_ratio`, `jaccard_max`, `identifier_novelty_ratio`, the `0.35` NER pivot threshold, and per-step CPU `eval_ms`.
  - **Pareto Frontier & Collapsible Engineer Inspector** - compares 3-arm accuracy vs. token savings with expandable raw telemetry and event logs.
- **Dual Build Targets:**
  - `npm --prefix frontend run build` (`dist/`) - full Control Room with `LiveWorkspace` for local `revlim serve` streams.
  - `npm --prefix frontend run build:demo` (`dist-demo/`) - static Vercel showcase that excludes `LiveWorkspace` and enforces `connect-src 'none'`.

---

## Security & Privacy Model

- **Loopback-only proxy default:** `revlim serve` binds to `127.0.0.1:18789` unless overridden with `--allow-non-loopback`.
- **RAM-only session tokens:** Live Mode isolates session tokens from persistent storage and passes them via `X-RevLim-Token`, dropping active sockets on proxy URL changes.
- **Strict Demo CSP:** `vercel.json` serves Demo Mode with `connect-src 'none'`, `frame-ancestors 'none'`, `object-src 'none'`, and `Referrer-Policy: no-referrer`.
- **Secret scrubbing:** API keys and authorization headers are redacted across CLI output, logs, and recorded benchmark artifacts.

---

## Requirements

- **Python:** Standard GIL Python 3.13 (`>=3.13,<3.14`)
- **Node.js:** Node.js 24 LTS + npm
- **OS:** Windows 11 primary target (CI verified on `windows-latest` and `ubuntu-latest`)

---

## Quickstart (Windows 11 PowerShell)

### 1. Install & Verify Environment

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"

$env:PYTHONUTF8 = "1"
$env:REVLIM_OFFLINE_TIER0 = "1"
.\.venv\Scripts\revlim.exe doctor
```

### 2. Run the Local Proxy + Live Control Room

Terminal 1 - start the local proxy:

```powershell
.\.venv\Scripts\revlim.exe serve --mode active --host 127.0.0.1 --port 18789 --offline-tier0
```

Terminal 2 - start the frontend:

```powershell
npm --prefix frontend ci
npm --prefix frontend run dev
```

Copy the session token printed by `revlim serve` into the Live Control Room connection panel to inspect live reasoning streams.

### 3. Run & Verify the Reproducible Benchmark

Offline deterministic 3-arm suite (no API key required):

```powershell
.\.venv\Scripts\revlim.exe bench `
  --mode offline `
  --suite offline_core `
  --arms observe_baseline revlim_active fixed_token_cap `
  --offline-tier0 `
  --output-dir artifacts/offline-core

.\.venv\Scripts\revlim.exe bench --verify-recorded artifacts/offline-core
```

Live upstream suite (requires `OPENROUTER_API_KEY`):

```powershell
$env:OPENROUTER_API_KEY = "sk-or-v1-..."
.\.venv\Scripts\revlim.exe bench `
  --mode live `
  --suite live `
  --arms observe_baseline revlim_active fixed_token_cap `
  --output-dir artifacts/live-run

.\.venv\Scripts\revlim.exe bench --verify-recorded artifacts/live-run
```

---

## Verification Commands

```powershell
.\.venv\Scripts\ruff.exe check backend
.\.venv\Scripts\python.exe -m pytest backend/tests -v
npm --prefix frontend test -- --run
npm --prefix frontend run build
npm --prefix frontend run build:demo
```

---

## Documentation & License

- Technical specification: [`SPEC.md`](SPEC.md)
- Implementation log: [`PROGRESS.md`](PROGRESS.md)
- License: MIT - see [`LICENSE`](LICENSE)
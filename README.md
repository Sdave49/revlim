<<<<<<< HEAD
# revlim
=======
# RevLim

**The rev limiter for overthinking AI.**

RevLim is a CPU-only local streaming proxy, live visual Control Room, and reproducible benchmark for detecting and safely interrupting reasoning LLM overthinking loops.

See [`SPEC.md`](SPEC.md) for the technical specification and [`PROGRESS.md`](PROGRESS.md) for current implementation status.

## Requirements

- **OS:** Windows 11 primary target (CI verified on `windows-latest` and `ubuntu-latest`)
- **Python:** Standard GIL Python 3.13 (`>=3.13,<3.14`)
- **Frontend:** Node.js 24 LTS + npm

## Quickstart (Windows 11 PowerShell)

```powershell
# 1. Create and populate Python 3.13 virtual environment
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"

# 2. Verify runtime invariants and secret hygiene
$env:PYTHONUTF8 = "1"
$env:REVLIM_OFFLINE_TIER0 = "1"
.\.venv\Scripts\revlim.exe doctor
.\.venv\Scripts\revlim.exe doctor --json

# 3. Install frontend dependencies and verify
npm --prefix frontend install
npm --prefix frontend test -- --run
npm --prefix frontend run build
npm --prefix frontend run build:demo
```

## Verification Commands

```powershell
.\.venv\Scripts\ruff.exe check backend
.\.venv\Scripts\python.exe -m pytest backend/tests -v
npm --prefix frontend test -- --run
```

## License

MIT — see [`LICENSE`](LICENSE).
>>>>>>> 9f5fe3d (chore: phase 0 fortress setup, revlim doctor, schema contract, and dual-OS CI)

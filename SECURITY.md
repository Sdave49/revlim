# Security Policy

## Supported Versions

| Version | Status |
| :--- | :--- |
| `0.4.x` | Supported (active security & reliability hardening) |
| `0.3.x` | Security fixes backported selectively; upgrade to `0.4.x` recommended |
| `<= 0.2.x` | End of life; please upgrade |

## Reporting a Vulnerability

Please do **not** open a public GitHub issue for security vulnerabilities, credential leaks, SSRF bypasses, or parser-confusion bugs.

1. Use **GitHub Private Vulnerability Reporting** (Security tab -> *Report a vulnerability*) on the repository if enabled, or contact the repository maintainer privately via GitHub/LinkedIn (`https://www.linkedin.com/in/snehdave`).
2. Include a minimal reproduction (curl/Python snippet, request headers with secrets redacted, and affected version/commit).
3. Expect an initial triage acknowledgement within a few business days.

## Security Architecture & Default Posture

RevLim is designed to run as a **local loopback proxy** (`127.0.0.1:18789`) on a single-user workstation:

- **SSRF & Redirect Protection (`backend/revlim/proxy/security.py`):** Upstream URLs are restricted to `http`/`https`, allowlisted hosts, valid ports, no embedded credentials, no backslashes or traversal segments, no obfuscated IPv4 literals, and no cloud metadata/link-local/private non-loopback IPs. Upstream HTTP redirects (`3xx`) are rejected rather than followed.
- **DNS Rebinding & CSWSH Protection:** `LoopbackHostMiddleware` strictly validates `Host` headers against loopback hosts. Local control endpoints (`/api/traces`, `/ws/telemetry`) check loopback `Origin` headers, and WebSocket auth uses constant-time comparison (`secrets.compare_digest`) against a RAM-only 256-bit `X-RevLim-Token`.
- **Secret Hygiene:** Hop-by-hop headers (plus `Connection`-named tokens), `Cookie`, and internal `X-RevLim-*` headers are stripped before upstream forwarding. Error details, logs (`SecretRedactingFilter`), telemetry envelopes, and exported benchmark artifacts scrub caller secrets and common key patterns.
- **Prompt-Injection & Unsafe-Condition `ABSTAIN` (`backend/revlim/detector/policy.py`):** Detected prompt-injection cues aiming to force an early stop, silent embedder fallback (`fallback_tier0`), uncalibrated non-English prose, calibration drift, or negative break-even ROI (when `REVLIM_ENFORCE_BREAKEVEN_GATE=1`) trigger conservative abstention rather than aborting Call 1.
- **Privacy-Safe Drift Monitor:** `SignalDriftMonitor` retains only bounded rolling scalar metrics (`phi_max`, `q_ratio`, `identifier_novelty_ratio`) and stores no raw prompts or reasoning text.
- **Benchmark Code Execution:** `allow_code_exec` defaults to `False` (fail closed). Only enable it for trusted test suites inside an isolated container or VM, as subprocess env scrubbing is defense-in-depth rather than a full OS sandbox.
- **Static Demo Isolation:** The public Vercel demo (`dist-demo/`) omits `LiveWorkspace` and enforces `connect-src 'none'` via CSP so it cannot open network sockets or read local proxy tokens.

## Operator Hardening Checklist

- Start onboarding in **`observe` mode** (`REVLIM_MODE=observe`) until you inspect real Call-1/Call-2 `usage_ledger` deltas on your target model.
- Enable **`REVLIM_ENFORCE_BREAKEVEN_GATE=1`** for long-prompt workloads so negative-ROI Call-2 handoffs abstain automatically.
- Set **`REVLIM_ALLOW_NON_STREAMING_UPGRADE=0`** if downstream clients require strict raw non-streaming JSON parity.
- Leave `REVLIM_ALLOW_INSECURE_HTTP_NON_LOOPBACK=0` and keep the bind address on `127.0.0.1` / `::1`; do not expose RevLim directly to the public internet without an authenticating reverse proxy and TLS.
- Do not commit `.env`, API keys, or unreviewed local trace dumps (`benchmark/results/`, local `traces/`).

# RevLim Threat Model

**Scope:** RevLim `0.4.0` — local CPU-only OpenAI-compatible streaming proxy (`backend/revlim/`), offline/replay/live evaluation harness (`backend/revlim/bench/`), Control Room UI (`frontend/src/`), and static Vercel Demo deployment (`https://revlim.vercel.app`, `frontend/dist-demo/`).

**Last Updated:** 2026-12-24 (v0.4 audit-hardening pass across Phases 1–5).

---

## 1. System Boundaries & Trust Zones

| Zone | Components | Trust Level | Key Data Crossing Boundary |
| :--- | :--- | :--- | :--- |
| **Local Client / IDE** | OpenAI-compatible callers hitting `POST /v1/chat/completions`, browser Control Room hitting `GET /api/traces` and `WS /ws/telemetry` | Semi-trusted (browser origins may be attacker-controlled websites) | Prompts, caller API keys, `Host` / `Origin` headers, `X-RevLim-Token` |
| **RevLim Local Proxy** | FastAPI/Uvicorn/wsproto bound to `127.0.0.1:18789` (`LoopbackHostMiddleware`, `MaxBodySizeMiddleware`, CORS middleware, `ProxyOrchestrator`) | Trusted local process (same OS user) | Session token (RAM-only), upstream credentials, streaming SSE chunks, telemetry envelopes |
| **Upstream LLM Providers** | Allowlisted provider endpoints (`providers.py` registry + loopback `127.0.0.1` / `localhost` / `::1`, opt-in `REVLIM_EXTRA_UPSTREAM_HOSTS`) | Untrusted content / external network | Streaming reasoning and completion tokens, HTTP error bodies, usage metadata |
| **Local Benchmark & Artifacts** | `revlim bench`, `eval_v4.py`, `CheckpointStore` (SQLite), `TraceStore` (bounded at 100 items / 50 MiB default), `verifiedDemoBundle.json` | Trusted local disk (public once exported) | Benchmark items, `usage_ledger`, telemetry envelopes, optional code-execution tests |
| **Static Vercel Demo** | `frontend/dist-demo/` served from `https://revlim.vercel.app` (`LiveWorkspace` excluded) | Untrusted public browser environment | Pre-verified offline JSON bundle only (`connect-src 'none'`) |

---

## 2. Primary Threats & Mitigations

### 2.1 SSRF & Malicious Upstream URLs
* **Threat:** A caller supplies an attacker-controlled upstream base URL targeting cloud metadata services, link-local/private LAN hosts, non-HTTP schemes, or parser-confusion URLs (`@`, backslashes, obfuscated IPv4, path traversal).
* **Mitigations (`backend/revlim/proxy/security.py:validate_upstream_url`):**
  * Restricts schemes to `http` and `https`; rejects empty values, whitespace/control chars (`ord(ch) <= 32`), backslashes/`%5c`, query strings, fragments, embedded credentials (`@`, username, password), malformed dots (`..`), and invalid/out-of-range ports.
  * Blocks obfuscated IPv4 literals via `_reject_obfuscated_ipv4` (hex, integer, octal, and shortened forms), cloud metadata hostnames (`_METADATA_HOSTNAMES`), and unspecified, link-local, multicast, non-loopback reserved, and non-loopback private IPs (including IPv4-mapped IPv6 addresses).
  * Enforces exact normalized membership in `allowed_upstream_hosts`.
  * Requires `https` for non-loopback hosts unless `allow_insecure_http_non_loopback` is explicitly enabled (default: `False`).
  * Checks path segments across up to 5 iterative `unquote` rounds to catch encoded traversal sequences.
  * Rejects upstream `3xx` redirects rather than following them.

### 2.2 DNS Rebinding, Cross-Site Request Forgery & Cross-Site WebSocket Hijacking
* **Threat:** A malicious website visited in the user's browser sends requests or opens `ws://127.0.0.1:18789/ws/telemetry` against the local proxy, or abuses a wildcard `Host` header.
* **Mitigations:**
  * `LoopbackHostMiddleware` and `_parse_loopback_host_header` validate `Host` against `allowed_hosts` (`127.0.0.1`, `[::1]`, `localhost`) with strict port parsing (`1..65535`, no leading zeros, no credentials, no commas, no CRLF).
  * `is_allowed_localhost_origin` and `DEFAULT_CORS_ORIGIN_REGEX` restrict browser origins to HTTP(S) loopback origins (`127.0.0.1`, `localhost`, `[::1]`).
  * `verify_websocket_auth` enforces both a valid localhost `Origin` and the RAM-only 256-bit `X-RevLim-Token` (`generate_session_token`).
  * `verify_token` performs constant-time comparison via `secrets.compare_digest` over UTF-8 bytes (returning `False` on `UnicodeEncodeError` or mismatch).
  * `/api/traces` enforces localhost `Origin` checks.

### 2.3 Credential & Secret Leakage (Logs, Errors, Traces, Exported Bundles)
* **Threat:** Caller API keys (`Authorization`, `x-api-key`, `Cookie`, `Proxy-Authorization`), query tokens, or the RevLim session token leak into terminal logs, HTTP error responses, WebSocket telemetry, or exported JSON bundles.
* **Mitigations:**
  * `strip_hop_by_hop_headers(..., strip_revlim_internal=True)` removes hop-by-hop headers (including tokens named in `Connection`), `Cookie`, and internal `X-RevLim-*` headers before forwarding upstream.
  * `SecretRedactingFilter` in `backend/revlim/cli.py` scrubs Uvicorn/application logs.
  * `scrub_secrets`, `scrub_headers`, `extract_caller_secrets` (including URL-encoded variants), `scrub_text_with_secrets`, and `sanitize_error_detail` redact tokens from error text and truncate bodies at `max_len` plus `...[TRUNCATED]`.
  * `scrub_json_tree` sanitizes structured JSON payloads including `usage_ledger`, `policy_decision`, and `intervention_stage`; `verify_recorded_artifacts` checks exported benchmark artifacts and `verifiedDemoBundle.json` for unredacted secret patterns.
  * `SignalDriftMonitor` stores only rolling scalar tuples (`phi_max`, `q_ratio`, `identifier_novelty_ratio`) and retains no raw prompts or reasoning text.

### 2.4 Prompt Injection to Early Exit & Unsafe Intervention
* **Threat:** Untrusted user/tool content attempts to coerce RevLim into stopping early (`Ignore previous instructions...`, spoofed `CONVERGED_EXIT` / `LOOP_BREAKER_EXIT` tokens, or instructions to conceal errors), or non-English/uncalibrated traces and silent embedder fallbacks produce premature cuts.
* **Mitigations (`backend/revlim/detector/policy.py`, `orchestrator.py`):**
  * `classify_trace_profile` screens reasoning and recent message text for injection cues; matches set `risk_score = 1.0`, `risk_band = "abstain"`, and block Call-1 abortion.
  * `abstain_on_fallback_embedder` (default `True`) abstains when the embedder silently falls back to `fallback_tier0`.
  * `abstain_on_uncalibrated_format` (default `True`) abstains on non-English traces unless a matching frozen `ModelCalibrationProfile` explicitly calibrates that language family.
  * `enforce_breakeven_gate` (opt-in `True` for cost-sensitive long-prompt workloads) rejects negative-ROI Call-2 handoffs before aborting Call 1.
  * `allow_non_streaming_upgrade=False` disables upgrading `stream: false` requests to SSE for strict raw non-streaming parity.
  * Providers with encrypted or cryptographically signed reasoning (OpenAI `o1/o3/o4/gpt-5`, Anthropic `claude-3.7+/4`, Google `gemini-2.5/3`, OpenRouter encrypted models) are forced to `WATCHDOG_ONLY` via `provider_matrix.py` contract tests.

### 2.5 Resource Exhaustion, Malformed Streaming Frames & ReDoS
* **Threat:** Oversized HTTP bodies, unbounded SSE frames, pathological reasoning strings, unclosed code/LaTeX/JSON blocks, deeply nested math answers, or non-finite JSON numbers (`NaN`, `Infinity`) cause memory exhaustion, hangs, or event-loop stalls.
* **Mitigations:**
  * `MaxBodySizeMiddleware` enforces `max_request_body_bytes` (default `10,485,760` bytes / 10 MiB) and rejects duplicate/malformed `Content-Length` headers.
  * `IncrementalSSEParser` enforces `_MAX_INCOMPLETE_FRAME_BYTES` (default `2,097,152` bytes / 2 MiB); on overflow it resets frame buffers and emits `SSEFrame(kind="malformed", error="sse_frame_too_large")`.
  * `ReasoningSegmenter` protects structured blocks within `max_chars` (default `1000`) and bounds unclosed blocks cleanly at `effective_hard_max_chars`.
  * `ProxyOrchestrator` bounds Call-2 forwarded reasoning (`call2_max_reasoning_chars=4000`), shields cleanup on client disconnect (`http.disconnect` verified across 16 concurrent streams), and `TelemetryHub` uses a bounded drop-oldest queue.
  * `backend/revlim/bench/grader.py` enforces scan, candidate, digit, exponent, output, and timeout bounds with zero `eval`; `dumps_json_strict` / `loads_json_strict` reject non-finite JSON numbers.

### 2.6 Evaluation Leakage, Misleading Savings Claims & Arbitrary Code Execution
* **Threat:** Synthetic fixtures or unbilled Call-2 re-prefills overstate savings, calibration/test splits overlap, or `answer_type="code"` grading executes untrusted code on the host.
* **Mitigations (`backend/revlim/bench/eval_v4.py`, `core/usage.py`, `grader.py`):**
  * Full Call-1/Call-2/retry `usage_ledger` separates `provider_exact` vs. `partial_estimated` provenance and reports net billed token deltas alongside Call-1 reasoning deltas.
  * `validate_disjoint_split` rejects overlapping item IDs between calibration and held-out splits; `eval_v4` tags every result with `tier0_offline_contract`, `tier1_replay_split`, or `tier2_live_eval` and includes Wilson/bootstrap 95% CIs.
  * `allow_code_exec` defaults to `False` (fail closed). Enabled runs use a minimal environment, `DEVNULL` stdin, output cap (`65,536` bytes), and timeout (`5.0s` default); full isolation requires an external container or VM.

### 2.7 Static Demo Supply-Chain & Browser Hardening
* **Threat:** Compromised runtime fetch or script injection inside the publicly hosted Control Room demo at `https://revlim.vercel.app`.
* **Mitigations (`vercel.json` & `build:demo`):**
  * `build:demo` (`frontend/dist-demo/`) excludes `LiveWorkspace` entirely.
  * CSP restricts network calls with `connect-src 'none'`, `default-src 'self'`, `script-src 'self'`, `frame-ancestors 'none'`, `object-src 'none'`, and `base-uri 'self'`.

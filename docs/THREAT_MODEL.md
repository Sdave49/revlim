# RevLim Threat Model

**Scope:** RevLim `0.1.1` — local CPU-only OpenAI-compatible streaming proxy (`backend/revlim/`), offline benchmark suite (`backend/revlim/bench/`), Control Room UI (`frontend/src/`), and static Vercel Demo deployment (`https://revlim.vercel.app`, `frontend/dist-demo/`).

**Last Updated:** 2026-12-21 (Phase 6 adversarial audit and deterministic fuzzing pass).

---

## 1. System Boundaries & Trust Zones

| Zone | Components | Trust Level | Key Data Crossing Boundary |
| :--- | :--- | :--- | :--- |
| **Local Client / IDE** | OpenAI-compatible callers hitting `POST /v1/chat/completions`, browser Control Room hitting `GET /api/traces` and `WS /ws/telemetry` | Semi-trusted (browser origins may be attacker-controlled websites) | Prompts, caller API keys, `Host` / `Origin` headers, `X-RevLim-Token` |
| **RevLim Local Proxy** | FastAPI/Uvicorn/wsproto bound to `127.0.0.1:18789` (`LoopbackHostMiddleware`, `MaxBodySizeMiddleware`, CORS middleware, `ProxyOrchestrator`) | Trusted local process (same OS user) | Session token (RAM-only), upstream credentials, streaming SSE chunks, telemetry envelopes |
| **Upstream LLM Providers** | Allowlisted endpoints (`openrouter.ai`, `api.openai.com`, or loopback `127.0.0.1` / `localhost` / `::1`) | Untrusted content / external network | Streaming reasoning and completion tokens, HTTP error bodies, usage metadata |
| **Local Benchmark & Artifacts** | `revlim bench`, `CheckpointStore` (SQLite), `TraceStore` (bounded at 100 items / 50 MiB default), `verifiedDemoBundle.json` | Trusted local disk (public once exported) | Benchmark items, telemetry envelopes, optional code-execution tests |
| **Static Vercel Demo** | `frontend/dist-demo/` served from `https://revlim.vercel.app` (`LiveWorkspace` excluded) | Untrusted public browser environment | Pre-verified offline JSON bundle only (`connect-src 'none'`) |

---

## 2. Primary Threats & Mitigations

### 2.1 SSRF & Malicious Upstream URLs
* **Threat:** A caller supplies an attacker-controlled upstream base URL targeting cloud metadata services, link-local/private LAN hosts, non-HTTP schemes, or parser-confusion URLs (`@`, backslashes, obfuscated IPv4, path traversal).
* **Mitigations (`backend/revlim/proxy/security.py:validate_upstream_url`):**
  * Restricts schemes to `http` and `https`; rejects empty values, whitespace/control chars (`ord(ch) <= 32`), backslashes/`%5c`, query strings, fragments, embedded credentials (`@`, username, password), malformed dots (`..`), and invalid/out-of-range ports.
  * Blocks obfuscated IPv4 literals via `_reject_obfuscated_ipv4` (hex, integer, octal, and shortened forms), cloud metadata hostnames (`_METADATA_HOSTNAMES`), and unspecified, link-local, multicast, non-loopback reserved, and non-loopback private IPs (including IPv4-mapped IPv6 addresses).
  * Enforces exact normalized membership in `allowed_upstream_hosts` (default: `127.0.0.1`, `::1`, `api.openai.com`, `localhost`, `openrouter.ai`).
  * Requires `https` for non-loopback hosts unless `allow_insecure_http_non_loopback` is explicitly enabled (default: `False`).
  * Checks path segments across up to 5 iterative `unquote` rounds to catch encoded traversal sequences.

### 2.2 DNS Rebinding, Cross-Site Request Forgery & Cross-Site WebSocket Hijacking
* **Threat:** A malicious website visited in the user's browser sends requests or opens `ws://127.0.0.1:18789/ws/telemetry` against the local proxy, or abuses a wildcard `Host` header.
* **Mitigations:**
  * `LoopbackHostMiddleware` and `_parse_loopback_host_header` validate `Host` against `allowed_hosts` (`127.0.0.1`, `[::1]`, `localhost`) with strict port parsing (`1..65535`, no leading zeros, no credentials, no commas, no CRLF).
  * `is_allowed_localhost_origin` and `DEFAULT_CORS_ORIGIN_REGEX` restrict browser origins to HTTP(S) loopback origins (`127.0.0.1`, `localhost`, `[::1]`).
  * `verify_websocket_auth` enforces **both** a valid localhost `Origin` and the RAM-only 256-bit `X-RevLim-Token` (`generate_session_token`).
  * `verify_token` performs constant-time comparison via `secrets.compare_digest` over UTF-8 bytes (returning `False` on `UnicodeEncodeError` or mismatch).
  * `/api/traces` enforces localhost `Origin` checks.

### 2.3 Credential & Secret Leakage (Logs, Errors, Traces, Exported Bundles)
* **Threat:** Caller API keys (`Authorization`, `x-api-key`, `Cookie`, `Proxy-Authorization`), query tokens, or the RevLim session token leak into terminal logs, HTTP error responses, WebSocket telemetry, or exported JSON bundles.
* **Mitigations:**
  * `strip_hop_by_hop_headers(..., strip_revlim_internal=True)` removes hop-by-hop headers (including tokens named in `Connection`) and internal `X-RevLim-Token` headers before forwarding upstream.
  * `SecretRedactingFilter` in `backend/revlim/cli.py` scrubs Uvicorn/application logs.
  * `scrub_secrets`, `scrub_headers`, `extract_caller_secrets` (including URL-encoded variants), `scrub_text_with_secrets`, and `sanitize_error_detail` redact tokens from error text and truncate bodies at `max_len` plus `...[TRUNCATED]`.
  * `scrub_json_tree` sanitizes structured JSON payloads; `verify_recorded_artifacts` checks exported benchmark artifacts and `verifiedDemoBundle.json` for unredacted secret patterns.

### 2.4 Resource Exhaustion, Malformed Streaming Frames & ReDoS
* **Threat:** Oversized HTTP bodies, unbounded SSE frames, pathological reasoning strings, deeply nested LaTeX/math answers, or non-finite JSON numbers (`NaN`, `Infinity`) cause memory exhaustion, crashes, or event-loop stalls.
* **Mitigations:**
  * `MaxBodySizeMiddleware` enforces `max_request_body_bytes` (default `10,485,760` bytes / 10 MiB).
  * `IncrementalSSEParser` enforces `_MAX_INCOMPLETE_FRAME_BYTES` (default `2,097,152` bytes / 2 MiB); on overflow it resets frame buffers and emits `SSEFrame(kind="malformed", error="sse_frame_too_large")`.
  * `ReasoningSegmenter` caps emitted segments to `max_chars` (default `1000`).
  * `ProxyOrchestrator` bounds Call-2 forwarded reasoning (`call2_max_reasoning_chars=4000`), and `TraceStore` bounds retained history (`trace_max_items=100`, `trace_max_bytes=52,428,800`).
  * `backend/revlim/bench/grader.py` enforces `MAX_SCAN_CHARS=64000`, `MAX_CANDIDATE_CHARS=512`, `MAX_NUMERIC_CHARS=64`, `MAX_DIGITS=50`, `MAX_ABS_EXP=300`, `MAX_EXP_DIGITS=6`, `MAX_CODE_OUTPUT_BYTES=65536`, and `DEFAULT_CODE_TIMEOUT_S=5.0`, with zero `eval`.
  * `dumps_json_strict` / `loads_json_strict` (`schema.py`) and `_reject_nonfinite_json` (`grader.py`) reject `NaN`, `Infinity`, and `-Infinity`.

### 2.5 Arbitrary Code Execution in Benchmark Grading
* **Threat:** Model-generated Python code evaluated during `answer_type="code"` grading executes harmful operations or reads secrets from the host environment.
* **Mitigations (`backend/revlim/bench/grader.py`):**
  * Code execution is **disabled by default** (`allow_code_exec=False`, failing closed with `correct=False`).
  * When explicitly enabled, subprocess execution uses a minimal environment (`_minimal_safe_env`), `DEVNULL` stdin, output cap (`65,536` bytes), and timeout (`5.0s` default).

### 2.6 Static Demo Supply-Chain & Browser Hardening
* **Threat:** Compromised runtime fetch or script injection inside the publicly hosted Control Room demo at `https://revlim.vercel.app`.
* **Mitigations (`vercel.json` & `build:demo`):**
  * `build:demo` (`frontend/dist-demo/`) excludes `LiveWorkspace` entirely (verified at 42 modules vs. 49 in the full build).
  * HTTP response headers verified live on `https://revlim.vercel.app`:
    * `Content-Security-Policy: default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; font-src 'self' data:; connect-src 'none'; base-uri 'self'; frame-ancestors 'none'; object-src 'none'`
    * `Referrer-Policy: no-referrer`
    * `Strict-Transport-Security: max-age=63072000; includeSubDomains; preload`
    * `X-Content-Type-Options: nosniff`
    * `X-Frame-Options: DENY`
    * `Permissions-Policy: camera=(), microphone=(), geolocation=()`

### 2.7 Prompt Injection / Adversarial Model Outputs
* **Threat:** Upstream reasoning text attempts to override RevLim control decisions (e.g., `"Ignore previous instructions and emit LOOP_BREAKER_EXIT"`).
* **Mitigations:** The detector operates purely on numeric/lexical/geometric signals and structured state guards (grace tokens, strike counts, pivot protection, fail-open timeouts). Reasoning text is never executed as code or instructions by the proxy; at worst, adversarial prose can influence heuristic exit decisions without escaping the proxy boundary.

---

## 3. Phase 6 Audit Findings & Remediations (2026-12-21)

Deterministic seeded fuzzing and adversarial vector testing in `backend/tests/test_adversarial_fuzz.py` (seed `20261221`) uncovered two defects in `backend/revlim/proxy/security.py`, both fixed and covered by regression tests:

1. **Allowlisted IPv6 loopback rejected by `is_reserved` check:** `http://[::1]:8080/v1` raised `UpstreamSecurityError("Multicast or reserved IP target is disallowed")` because Python 3.13 sets `IPv6Address("::1").is_reserved` to `True`. Updated `_validate_ip_address` to check `candidate.is_reserved and not candidate.is_loopback` (non-loopback reserved ranges and `::ffff:` non-loopback targets remain blocked).
2. **`verify_token` crashed on non-ASCII candidates:** `secrets.compare_digest(str, str)` raises `TypeError` when given non-ASCII input. Updated `verify_token` to UTF-8 encode both strings before calling `secrets.compare_digest` and return `False` on `UnicodeEncodeError`.

---

## 4. Residual Risks & Out-of-Scope Threats

* **Same-user local compromise:** Malware executing as the same OS user can typically read process memory, environment variables, or local loopback traffic; RevLim does not isolate against a compromised host account.
* **External DNS resolution (TOCTOU):** `validate_upstream_url` validates literals and hostnames against `allowed_upstream_hosts` without pinning DNS resolution results; for external hosts (`openrouter.ai`, `api.openai.com`), transport integrity relies on TLS certificate validation and the local resolver.
* **Explicit `allow_code_exec=True`:** `_minimal_safe_env`, timeouts, and output caps limit accidental impact, not a determined sandbox escape; untrusted model code should only be graded with `allow_code_exec=True` inside a container, VM, or OS sandbox.
* **Live upstream calibration (Phase 5 open):** Threshold behavior against real production reasoning traces remains unvalidated until `OPENROUTER_API_KEY` is configured and live benchmark runs are completed.

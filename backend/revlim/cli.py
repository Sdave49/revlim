"""Command-line entrypoint for RevLim diagnostics (`revlim doctor`)."""

from __future__ import annotations

import argparse
import asyncio
import copy
import json
import logging
import os
import platform
import secrets
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import starlette
import uvicorn
import uvicorn.config
from pydantic import ValidationError

from revlim.config import (
    DEFAULT_HOST,
    DEFAULT_PORT,
    RevLimSettings,
    is_loopback_host,
    scrub_secrets,
)

MIN_STARLETTE_VERSION = (0, 50, 0)


def _parse_version_tuple(version_str: str) -> tuple[int, ...]:
    parts: list[int] = []
    for segment in version_str.split("."):
        digits = "".join(ch for ch in segment if ch.isdigit())
        if not digits:
            break
        parts.append(int(digits))
    return tuple(parts)


def find_telemetry_schema(start: Path | None = None) -> Path | None:
    """Locate docs/TELEMETRY_SCHEMA.json relative to CWD or package parents."""
    candidates: list[Path] = []
    base = Path.cwd() if start is None else start
    candidates.append(base / "docs" / "TELEMETRY_SCHEMA.json")
    for parent in Path(__file__).resolve().parents:
        candidates.append(parent / "docs" / "TELEMETRY_SCHEMA.json")

    for path in candidates:
        if path.is_file():
            return path
    return None


def _session_token_bits(token: str) -> int:
    try:
        return len(bytes.fromhex(token)) * 8
    except ValueError:
        return len(token.encode("utf-8")) * 8


class SecretRedactingFilter(logging.Filter):
    """Scrub auth tokens, query secrets, and session tokens from logging records."""

    def __init__(self, extra_secrets: Sequence[str] = ()) -> None:
        super().__init__()
        self._extra_secrets: tuple[str, ...] = tuple(s for s in extra_secrets if s)

    def add_secrets(self, extra_secrets: Sequence[str]) -> None:
        merged = dict.fromkeys((*self._extra_secrets, *(s for s in extra_secrets if s)))
        self._extra_secrets = tuple(merged.keys())

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            message = record.getMessage()
        except Exception:
            message = str(record.msg)
        scrubbed = scrub_secrets(message, extra_secrets=self._extra_secrets)
        record.msg = scrubbed
        record.args = None
        if isinstance(record.__dict__.get("color_message"), str):
            record.__dict__["color_message"] = scrubbed
        if isinstance(record.exc_text, str):
            record.exc_text = scrub_secrets(record.exc_text, extra_secrets=self._extra_secrets)
        return True


def _attach_secret_filter(
    target: logging.Logger | logging.Handler,
    extra_secrets: Sequence[str] = (),
) -> SecretRedactingFilter:
    """Attach SecretRedactingFilter idempotently without duplicating existing filters."""
    for existing in target.filters:
        if isinstance(existing, SecretRedactingFilter):
            existing.add_secrets(extra_secrets)
            return existing
    log_filter = SecretRedactingFilter(extra_secrets=extra_secrets)
    target.addFilter(log_filter)
    return log_filter


def _build_uvicorn_log_config(session_token: str) -> dict[str, Any]:
    """Copy Uvicorn LOGGING_CONFIG and attach SecretRedactingFilter to loggers & handlers."""
    log_config = copy.deepcopy(uvicorn.config.LOGGING_CONFIG)
    filters = log_config.setdefault("filters", {})
    filters["revlim_secret_redact"] = {
        "()": "revlim.cli.SecretRedactingFilter",
        "extra_secrets": (session_token,),
    }
    for handler_cfg in log_config.get("handlers", {}).values():
        if isinstance(handler_cfg, dict):
            handler_filters = list(handler_cfg.get("filters") or [])
            if "revlim_secret_redact" not in handler_filters:
                handler_filters.append("revlim_secret_redact")
            handler_cfg["filters"] = handler_filters
            if handler_cfg.get("formatter") == "access":
                handler_cfg["formatter"] = "default"
    for logger_name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        logger_cfg = log_config.get("loggers", {}).get(logger_name)
        if isinstance(logger_cfg, dict):
            logger_filters = list(logger_cfg.get("filters") or [])
            if "revlim_secret_redact" not in logger_filters:
                logger_filters.append("revlim_secret_redact")
            logger_cfg["filters"] = logger_filters
    return log_config


def collect_doctor_report() -> dict[str, Any]:
    """Collect runtime, security, and schema health invariants without exposing secrets."""
    python_313 = sys.version_info[:2] == (3, 13)
    python_supported = sys.version_info >= (3, 12)
    gil_checker = getattr(sys, "_is_gil_enabled", None)
    gil_enabled = bool(gil_checker()) if callable(gil_checker) else True

    starlette_ver = getattr(starlette, "__version__", "0.0.0")
    starlette_ipv6_ready = _parse_version_tuple(starlette_ver) >= MIN_STARLETTE_VERSION

    schema_path = find_telemetry_schema()
    schema_valid = False
    schema_id: str | None = None
    if schema_path is not None:
        try:
            schema_doc = json.loads(schema_path.read_text(encoding="utf-8"))
            schema_id = schema_doc.get("$id")
            schema_valid = isinstance(schema_doc, dict) and "$schema" in schema_doc
        except (OSError, json.JSONDecodeError):
            schema_valid = False

    config_error: str | None = None
    host = ""
    port = 0
    allow_non_loopback = False
    loopback_only = False
    session_token_bits = 0
    offline_tier0 = False
    uvicorn_http = "h11"
    embedder_status: dict[str, Any] = {}
    embedder_ok = True
    embedder_error: str | None = None

    try:
        settings = RevLimSettings()
        host = settings.host
        port = settings.port
        allow_non_loopback = settings.allow_non_loopback
        loopback_only = is_loopback_host(settings.host)
        session_token_bits = _session_token_bits(settings.session_token)
        offline_tier0 = settings.offline_tier0
        uvicorn_http = settings.uvicorn_http
    except ValidationError as exc:
        config_error = scrub_secrets(str(exc))

    from revlim.detector.embedder import (
        Embedder,
        EmbedderLoadError,
        get_embedder_backend_preference,
    )

    try:
        emb_pref = get_embedder_backend_preference()
        emb = Embedder(
            offline_tier0=offline_tier0,
            backend_preference=emb_pref,
        )
        try:
            emb.preload(allow_network=False)
            embedder_status = emb.status()
        except EmbedderLoadError as exc:
            embedder_ok = False
            embedder_error = scrub_secrets(str(exc))
            embedder_status = {**emb.status(), "active_backend": "none"}
    except ValueError as exc:
        embedder_ok = False
        embedder_error = scrub_secrets(str(exc))
        embedder_status = {
            "requested_backend": "invalid",
            "active_backend": "none",
            "model_name": None,
            "configured_model_name": None,
            "model_version": None,
            "active_dim": 0,
            "load_status": "invalid_config",
            "fallback_reason": embedder_error,
            "offline_tier0": offline_tier0,
            "is_preloaded": False,
        }

    from revlim.cli_init import detect_shell_env_conflicts
    from revlim.proxy.app import resolve_ui_dist_dir

    env_warnings = list(detect_shell_env_conflicts())
    ui_dist_dir = resolve_ui_dist_dir()
    configured_providers = [
        name
        for name, env_var in (
            ("openrouter", "OPENROUTER_API_KEY"),
            ("openai", "OPENAI_API_KEY"),
            ("anthropic", "ANTHROPIC_API_KEY"),
            ("gemini", "GEMINI_API_KEY"),
            ("google", "GOOGLE_API_KEY"),
            ("groq", "GROQ_API_KEY"),
            ("deepseek", "DEEPSEEK_API_KEY"),
            ("mistral", "MISTRAL_API_KEY"),
            ("xai", "XAI_API_KEY"),
        )
        if os.environ.get(env_var)
    ]

    all_ok = (
        python_supported
        and gil_enabled
        and starlette_ipv6_ready
        and config_error is None
        and embedder_ok
        and loopback_only
        and session_token_bits >= 256
        and schema_valid
    )

    return {
        "status": "ok" if all_ok else "error",
        "os": platform.system(),
        "python_version": platform.python_version(),
        "python_313": python_313,
        "python_supported": python_supported,
        "gil_enabled": gil_enabled,
        "utf8_mode": bool(sys.flags.utf8_mode),
        "pythonutf8_env": os.environ.get("PYTHONUTF8", "") == "1",
        "starlette_version": starlette_ver,
        "starlette_ipv6_ready": starlette_ipv6_ready,
        "uvicorn_http": uvicorn_http,
        "host": host,
        "port": port,
        "allow_non_loopback": allow_non_loopback,
        "loopback_only": loopback_only,
        "session_token_bits": session_token_bits,
        "offline_tier0": offline_tier0,
        "embedder_backend": embedder_status.get("active_backend", "unknown"),
        "embedder_ok": embedder_ok,
        "embedder_status": embedder_status,
        "embedder_error": embedder_error,
        "telemetry_schema_valid": schema_valid,
        "telemetry_schema_id": schema_id,
        "openrouter_api_key_present": bool(os.environ.get("OPENROUTER_API_KEY")),
        "configured_providers": configured_providers,
        "ui_dist_available": ui_dist_dir is not None,
        "env_warnings": env_warnings,
        "config_error": config_error,
    }


def format_doctor_text(report: dict[str, Any]) -> str:
    """Format doctor report as human-readable ASCII output."""
    lines = [
        f"RevLim Doctor: {report['status'].upper()}",
        f"  OS: {report['os']}",
        (
            f"  Python: {report['python_version']} "
            f"(3.13={report['python_313']}, GIL={report['gil_enabled']})"
        ),
        f"  UTF-8 mode: {report['utf8_mode']} (PYTHONUTF8={report['pythonutf8_env']})",
        (
            f"  Starlette: {report['starlette_version']} "
            f"(IPv6 bracket fix={report['starlette_ipv6_ready']})"
        ),
        f"  Uvicorn HTTP parser: {report['uvicorn_http']}",
        (
            f"  Bind target: {report['host']}:{report['port']} "
            f"(loopback_only={report['loopback_only']})"
        ),
        f"  Session token bits: {report['session_token_bits']}",
        f"  Offline Tier-0: {report['offline_tier0']}",
        f"  Telemetry schema valid: {report['telemetry_schema_valid']}",
        f"  OPENROUTER_API_KEY configured: {report['openrouter_api_key_present']} (redacted)",
        (
            "  Providers detected (env): "
            + (", ".join(report.get("configured_providers") or []) or "none")
        ),
        f"  Built-in UI dist available: {report.get('ui_dist_available', False)}",
    ]
    emb_st = report.get("embedder_status") or {}
    if emb_st:
        lines.append(
            f"  Embedder backend: {emb_st.get('active_backend', 'unknown')} "
            f"(requested={emb_st.get('requested_backend', 'auto')}, "
            f"dim={emb_st.get('active_dim', 0)}, "
            f"status={emb_st.get('load_status', 'unknown')})"
        )
        if emb_st.get("model_name"):
            lines.append(
                f"  Embedder model: {emb_st['model_name']} "
                f"(version={emb_st.get('model_version') or 'unknown'})"
            )
        if emb_st.get("fallback_reason"):
            lines.append(
                f"  [WARN] Embedder fallback/reason: {emb_st['fallback_reason']}"
            )
    for warn in report.get("env_warnings") or []:
        lines.append(f"  [WARN] {warn}")
    if report.get("config_error"):
        lines.append(f"  Config error: {report['config_error']}")
    if report.get("embedder_error"):
        lines.append(f"  Embedder error: {report['embedder_error']}")
    return "\n".join(lines)


def run_doctor(as_json: bool = False) -> int:
    """Execute runtime diagnostic checks and write scrubbed output to stdout."""
    report = collect_doctor_report()
    rendered = json.dumps(report, indent=2) if as_json else format_doctor_text(report)
    safe_output = scrub_secrets(rendered)
    sys.stdout.write(safe_output + "\n")
    sys.stdout.flush()
    return 0 if report["status"] == "ok" else 1


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="revlim", description="RevLim CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    doctor_parser = subparsers.add_parser("doctor", help="Check runtime and security invariants")
    doctor_parser.add_argument("--json", action="store_true", help="Output diagnostics as JSON")

    serve_parser = subparsers.add_parser("serve", help="Run the RevLim local streaming proxy")
    serve_parser.add_argument("--host", default=None, help=f"Bind host (default {DEFAULT_HOST})")
    serve_parser.add_argument(
        "--port", type=int, default=None, help=f"Bind port (default {DEFAULT_PORT})"
    )
    serve_parser.add_argument(
        "--mode",
        choices=("observe", "active"),
        default=None,
        help="Operating mode: observe (shadow) or active (early-exit)",
    )
    serve_parser.add_argument("--upstream", default=None, help="Default upstream base URL")
    serve_parser.add_argument(
        "--record-traces",
        action="store_true",
        help="Persist scrubbed traces as UTF-8 JSONL on disk",
    )
    serve_parser.add_argument(
        "--offline-tier0",
        action="store_true",
        help="Force deterministic offline Tier-0 embedder",
    )
    serve_parser.add_argument(
        "--allow-non-loopback",
        action="store_true",
        help="Allow binding non-loopback interfaces (unsafe)",
    )

    bench_parser = subparsers.add_parser(
        "bench", help="Run or verify the reproducible RevLim benchmark suite"
    )
    bench_parser.add_argument(
        "--mode",
        choices=("offline", "live"),
        default="offline",
        help="Execution mode: offline replay via MockTransport or live upstream",
    )
    bench_parser.add_argument(
        "--suite",
        choices=("offline_core", "calibration", "tier1", "core", "live", "v3_live"),
        default="offline_core",
        help="Built-in benchmark suite name",
    )
    bench_parser.add_argument("--dataset", default=None, help="Path to benchmark JSONL dataset")
    bench_parser.add_argument(
        "--arms",
        nargs="+",
        choices=("observe_baseline", "revlim_active", "fixed_token_cap"),
        default=None,
        help="Comparison arms to execute",
    )
    bench_parser.add_argument(
        "--fixed-cap-tokens",
        type=int,
        default=None,
        help="Optional explicit token cap B for fixed_token_cap (defaults to iso-budget)",
    )
    bench_parser.add_argument("--upstream", default=None, help="Live upstream base URL")
    bench_parser.add_argument("--model", default=None, help="Optional live-mode model override")
    bench_parser.add_argument(
        "--api-key-env",
        default=None,
        help=(
            "Environment variable holding upstream API key for live mode "
            "(default OPENROUTER_API_KEY)"
        ),
    )
    bench_parser.add_argument(
        "--output-dir",
        default=None,
        help="Directory for summary.json, items.jsonl, telemetry.jsonl, and pareto_report.md",
    )
    bench_parser.add_argument("--run-id", default=None, help="Explicit benchmark run identifier")
    bench_parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from checkpoint.sqlite3 in --output-dir",
    )
    bench_parser.add_argument(
        "--concurrency", type=int, default=1, help="Bounded concurrency (default 1)"
    )
    bench_parser.add_argument(
        "--max-items", type=int, default=None, help="Optional cap on dataset items"
    )
    bench_parser.add_argument(
        "--offline-tier0",
        action="store_true",
        help="Force deterministic offline Tier-0 embedder",
    )
    bench_parser.add_argument(
        "--allow-code-exec",
        action="store_true",
        help="Allow subprocess code grading (timeout=5s, disabled by default)",
    )
    bench_parser.add_argument(
        "--verify-recorded",
        default=None,
        help="Verify recorded benchmark artifact directory or items.jsonl offline",
    )
    bench_parser.add_argument(
        "--delay-s",
        type=float,
        default=1.0,
        help="Inter-request pacing delay in seconds for live free-tier runs (default 1.0)",
    )
    bench_parser.add_argument(
        "--max-retries",
        type=int,
        default=3,
        help="Max retries on 429/502/503/504 with Retry-After backoff (default 3)",
    )
    bench_parser.add_argument(
        "--provider-label",
        default="custom",
        help="Human-readable provider label for v3_live benchmark reports",
    )
    bench_parser.add_argument(
        "--allow-custom-host",
        action="store_true",
        help="Temporarily allow custom --upstream host during v3_live benchmark",
    )
    bench_parser.add_argument(
        "--json", action="store_true", help="Output summary or verification report as JSON"
    )
    init_parser = subparsers.add_parser(
        "init", help="Safely wire local coding agents to RevLim with backups"
    )
    init_parser.add_argument(
        "--proxy-url",
        default=f"http://{DEFAULT_HOST}:{DEFAULT_PORT}",
        help=f"Local proxy URL (default http://{DEFAULT_HOST}:{DEFAULT_PORT})",
    )
    init_parser.add_argument(
        "--tools",
        nargs="+",
        choices=("claude_code", "opencode", "aider", "codex"),
        default=None,
        help="Subset of tools to configure (default: all supported)",
    )
    init_parser.add_argument(
        "--home-dir",
        default=None,
        help="Override home directory (useful for staging/testing)",
    )
    init_mode = init_parser.add_mutually_exclusive_group()
    init_mode.add_argument(
        "--apply",
        action="store_true",
        help="Write updates atomically after creating .revlim.bak backups",
    )
    init_mode.add_argument(
        "--rollback",
        action="store_true",
        help="Restore original config files from .revlim.bak backups",
    )
    init_parser.add_argument(
        "--json", action="store_true", help="Output init result as JSON"
    )

    receipt_parser = subparsers.add_parser(
        "receipt", help="Print the local RevLim v2.0 Savings Receipt"
    )
    receipt_parser.add_argument(
        "--window",
        choices=("1h", "today", "24h", "7d", "30d", "all_time"),
        default="today",
        help="Receipt aggregation window (default: today)",
    )
    receipt_parser.add_argument(
        "--db-path",
        default=None,
        help="Path to SQLite receipt ledger (default: ~/.revlim/receipts.sqlite3)",
    )
    receipt_parser.add_argument(
        "--session-id",
        default=None,
        help="Optional session filter",
    )
    receipt_parser.add_argument(
        "--json", action="store_true", help="Output receipt summary as JSON"
    )

    up_parser = subparsers.add_parser(
        "up", help="Start proxy + built-in Control Room UI in one command"
    )
    up_parser.add_argument(
        "--host", default=DEFAULT_HOST, help=f"Bind host (default {DEFAULT_HOST})"
    )
    up_parser.add_argument(
        "--port", type=int, default=DEFAULT_PORT, help=f"Preferred port (default {DEFAULT_PORT})"
    )
    up_parser.add_argument(
        "--mode",
        choices=("observe", "active"),
        default="observe",
        help="Operating mode: observe (shadow) or active (early-exit)",
    )
    up_parser.add_argument("--upstream", default=None, help="Default upstream base URL")
    up_parser.add_argument(
        "--no-browser", action="store_true", help="Do not auto-open the Control Room browser tab"
    )
    up_parser.add_argument(
        "--print-token", action="store_true", help="Print the local session token to stdout"
    )
    up_parser.add_argument(
        "--record-traces", action="store_true", help="Persist scrubbed traces as JSONL"
    )
    up_parser.add_argument(
        "--allow-online-embedder",
        action="store_true",
        help="Allow non-Tier-0 embedder downloads (default uses fast offline Tier-0)",
    )

    run_parser = subparsers.add_parser(
        "run", help="Wrap any command with an ephemeral RevLim proxy (zero global edits)"
    )
    run_parser.add_argument(
        "--mode",
        choices=("observe", "active"),
        default="observe",
        help="Operating mode: observe (shadow) or active (early-exit)",
    )
    run_parser.add_argument("--upstream", default=None, help="Default upstream base URL")
    run_parser.add_argument(
        "--db-path", default=None, help="Optional SQLite receipt ledger path"
    )
    run_parser.add_argument(
        "--no-receipt", action="store_true", help="Suppress exit Savings Receipt on stderr"
    )
    run_parser.add_argument(
        "cmd",
        nargs=argparse.REMAINDER,
        help="Command to execute after `--`, e.g. `revlim run -- python app.py`",
    )

    return parser


def run_serve(args: argparse.Namespace) -> int:
    """Validate runtime settings and launch Uvicorn with pure-Python h11 HTTP and wsproto WS."""
    from revlim.proxy import create_app
    from revlim.proxy.security import UpstreamSecurityError, validate_upstream_url

    overrides: dict[str, Any] = {}
    if args.host is not None:
        overrides["host"] = args.host
    if args.port is not None:
        overrides["port"] = args.port
    if args.mode is not None:
        overrides["mode"] = args.mode
    if args.upstream is not None:
        overrides["upstream_base_url"] = args.upstream
    if args.record_traces:
        overrides["record_traces"] = True
    if args.offline_tier0:
        overrides["offline_tier0"] = True
    if args.allow_non_loopback:
        overrides["allow_non_loopback"] = True

    try:
        settings = RevLimSettings(**overrides)
        validate_upstream_url(settings.upstream_base_url, settings)
    except (ValidationError, UpstreamSecurityError) as exc:
        sys.stderr.write(scrub_secrets(str(exc)) + "\n")
        return 1

    app = create_app(settings)
    extra_secrets = (settings.session_token,)
    for logger_name in ("revlim", "revlim.proxy", "uvicorn", "uvicorn.error", "uvicorn.access"):
        target_logger = logging.getLogger(logger_name)
        _attach_secret_filter(target_logger, extra_secrets=extra_secrets)
        for handler in target_logger.handlers:
            _attach_secret_filter(handler, extra_secrets=extra_secrets)

    uvicorn.run(
        app,
        host=settings.host,
        port=settings.port,
        http="h11",
        ws="wsproto",
        log_level="warning",
        access_log=False,
        log_config=_build_uvicorn_log_config(settings.session_token),
    )
    return 0


def run_bench(args: argparse.Namespace) -> int:
    """Execute offline/live benchmark suite or verify recorded benchmark artifacts."""
    from revlim.bench import (
        ARM_ORDER,
        BenchmarkRunConfig,
        CheckpointStore,
        dumps_json_strict,
        run_benchmark,
        verify_recorded_artifacts,
    )
    from revlim.proxy.security import (
        UpstreamSecurityError,
        scrub_text_with_secrets,
        validate_upstream_url,
    )

    explicit_api_key_env = args.api_key_env
    api_key_env_name = (
        str(explicit_api_key_env).strip()
        if explicit_api_key_env is not None
        else "OPENROUTER_API_KEY"
    )
    api_key_val = os.environ.get(api_key_env_name, "").strip() if api_key_env_name else ""
    try:
        settings = RevLimSettings(
            offline_tier0=True if args.mode == "offline" else bool(args.offline_tier0)
        )
    except ValidationError as exc:
        sys.stderr.write(scrub_secrets(str(exc), extra_secrets=(api_key_val,)) + "\n")
        return 1

    extra_secrets = tuple(s for s in (settings.session_token, api_key_val) if s)
    for logger_name in ("revlim", "revlim.proxy", "revlim.bench"):
        target_logger = logging.getLogger(logger_name)
        _attach_secret_filter(target_logger, extra_secrets=extra_secrets)
        for handler in target_logger.handlers:
            _attach_secret_filter(handler, extra_secrets=extra_secrets)

    if args.verify_recorded:
        report = verify_recorded_artifacts(
            Path(args.verify_recorded),
            allow_code_exec=bool(args.allow_code_exec),
        )
        payload = {
            "valid": report.valid,
            "artifact_dir": report.artifact_dir,
            "items_checked": report.items_checked,
            "telemetry_events_checked": report.telemetry_events_checked,
            "errors": list(report.errors),
        }
        if args.json:
            rendered = dumps_json_strict(payload, indent=2)
        else:
            status_label = "PASS" if report.valid else "FAIL"
            lines = [
                f"RevLim Benchmark Verification: {status_label}",
                f"  Artifact dir: {report.artifact_dir}",
                f"  Items checked: {report.items_checked}",
                f"  Telemetry events checked: {report.telemetry_events_checked}",
            ]
            for err in report.errors:
                lines.append(f"  Error: {err}")
            rendered = "\n".join(lines)
        safe_out = scrub_text_with_secrets(rendered, settings, extra_secrets=extra_secrets)
        sys.stdout.write(safe_out + "\n")
        sys.stdout.flush()
        return 0 if report.valid else 1

    if args.mode == "live":
        if explicit_api_key_env is not None and not api_key_env_name:
            sys.stderr.write("--api-key-env must not be empty.\n")
            return 1
        if not args.upstream:
            sys.stderr.write("Live mode requires --upstream URL.\n")
            return 1
        try:
            validated_upstream = validate_upstream_url(args.upstream, settings)
        except UpstreamSecurityError as exc:
            sys.stderr.write(
                scrub_text_with_secrets(str(exc), settings, extra_secrets=extra_secrets) + "\n"
            )
            return 1
        upstream_host = (urlsplit(validated_upstream).hostname or "").strip()
        if not api_key_val and (
            not is_loopback_host(upstream_host) or explicit_api_key_env is not None
        ):
            sys.stderr.write(
                f"Live mode requires non-empty {api_key_env_name} environment variable "
                f"for upstream {upstream_host!r}.\n"
            )
            return 1

    arms = list(args.arms) if args.arms else list(ARM_ORDER)
    placeholder_output = Path(args.output_dir) if args.output_dir else Path("benchmark") / "results"
    explicit_run_id = str(args.run_id).strip() if args.run_id is not None else None
    probe_run_id = explicit_run_id if explicit_run_id is not None else "validation-probe"

    # Validate flags & config BEFORE creating --output-dir or reading checkpoint.sqlite3.
    try:
        BenchmarkRunConfig(
            run_id=probe_run_id,
            mode=args.mode,
            suite=args.suite,
            dataset_path=Path(args.dataset) if args.dataset else None,
            output_dir=placeholder_output,
            arms=arms,
            fixed_cap_tokens=args.fixed_cap_tokens,
            upstream_url=args.upstream,
            model_override=args.model,
            api_key_env=api_key_env_name,
            concurrency=args.concurrency,
            max_items=args.max_items,
            resume=bool(args.resume),
            offline_tier0=True if args.mode == "offline" else bool(args.offline_tier0),
            allow_code_exec=bool(args.allow_code_exec),
        )
    except ValidationError as exc:
        sys.stderr.write(
            scrub_text_with_secrets(str(exc), settings, extra_secrets=extra_secrets) + "\n"
        )
        return 1

    if explicit_run_id:
        run_id = explicit_run_id
    elif args.resume and args.output_dir:
        checkpoint_db = Path(args.output_dir) / "checkpoint.sqlite3"
        if checkpoint_db.is_file():
            existing_run_ids = CheckpointStore(checkpoint_db).list_run_ids()
            if len(existing_run_ids) == 1:
                run_id = existing_run_ids[0]
            elif len(existing_run_ids) > 1:
                sys.stderr.write(
                    f"Multiple run_ids found in {checkpoint_db}: {', '.join(existing_run_ids)}. "
                    "Pass --run-id to select one.\n"
                )
                return 1
            else:
                run_id = (
                    f"bench-{datetime.now(tz=UTC).strftime('%Y%m%dT%H%M%SZ')}-"
                    f"{secrets.token_hex(3)}"
                )
        else:
            run_id = (
                f"bench-{datetime.now(tz=UTC).strftime('%Y%m%dT%H%M%SZ')}-{secrets.token_hex(3)}"
            )
    else:
        run_id = (
            f"bench-{datetime.now(tz=UTC).strftime('%Y%m%dT%H%M%SZ')}-{secrets.token_hex(3)}"
        )

    output_dir = (
        Path(args.output_dir) if args.output_dir else Path("benchmark") / "results" / run_id
    )

    try:
        cfg = BenchmarkRunConfig(
            run_id=run_id,
            mode=args.mode,
            suite=args.suite,
            dataset_path=Path(args.dataset) if args.dataset else None,
            output_dir=output_dir,
            arms=arms,
            fixed_cap_tokens=args.fixed_cap_tokens,
            upstream_url=args.upstream,
            model_override=args.model,
            api_key_env=api_key_env_name,
            concurrency=args.concurrency,
            max_items=args.max_items,
            resume=bool(args.resume),
            offline_tier0=True if args.mode == "offline" else bool(args.offline_tier0),
            allow_code_exec=bool(args.allow_code_exec),
        )
        summary = asyncio.run(run_benchmark(cfg))
    except (ValidationError, ValueError, FileNotFoundError, OSError) as exc:
        sys.stderr.write(
            scrub_text_with_secrets(str(exc), settings, extra_secrets=extra_secrets) + "\n"
        )
        return 1

    if args.json:
        rendered = dumps_json_strict(summary.model_dump(mode="json"), indent=2)
    else:
        rendered = (
            f"{summary.pareto_table_markdown}\n"
            f"Artifacts written to: {output_dir.resolve()}\n"
        )
    safe_out = scrub_text_with_secrets(rendered, settings, extra_secrets=extra_secrets)
    sys.stdout.write(safe_out + "\n")
    sys.stdout.flush()
    return 0


def run_init(args: argparse.Namespace) -> int:
    """Execute `revlim init` (dry-run by default, --apply, or --rollback)."""
    from revlim.cli_init import apply_init, format_init_preview, rollback_init

    home_dir = Path(args.home_dir) if args.home_dir else None
    try:
        if args.rollback:
            rb = rollback_init(tools=args.tools, home_dir=home_dir)
            if args.json:
                out = json.dumps(
                    {
                        "action": "rollback",
                        "restored_files": list(rb.restored_files),
                        "removed_files": list(rb.removed_files),
                        "skipped_files": list(rb.skipped_files),
                        "manifest_path": rb.manifest_path,
                    },
                    indent=2,
                )
            else:
                out = (
                    f"Rollback complete: restored={len(rb.restored_files)} "
                    f"removed={len(rb.removed_files)} "
                    f"skipped={len(rb.skipped_files)}"
                )
            sys.stdout.write(out + "\n")
            return 0

        res = apply_init(
            proxy_url=args.proxy_url,
            tools=args.tools,
            home_dir=home_dir,
            dry_run=not bool(args.apply),
        )
    except (ValueError, OSError, json.JSONDecodeError) as exc:
        sys.stderr.write(scrub_secrets(str(exc)) + "\n")
        return 1

    if args.json:
        out = json.dumps(
            {
                "dry_run": res.dry_run,
                "proxy_url": res.proxy_url,
                "applied_tools": list(res.applied_tools),
                "backup_paths": list(res.backup_paths),
                "manifest_path": res.manifest_path,
                "items": [
                    {
                        "tool": i.tool,
                        "config_path": i.config_path,
                        "existed": i.existed,
                        "already_configured": i.already_configured,
                        "changed": i.changed,
                        "error": i.error,
                        "warnings": list(i.warnings),
                    }
                    for i in res.items
                ],
            },
            indent=2,
        )
    else:
        out = format_init_preview(res)
    sys.stdout.write(out + "\n")
    return 0


def run_receipt(args: argparse.Namespace) -> int:
    """Execute `revlim receipt` against the local SQLite WAL ledger."""
    from dataclasses import asdict

    from revlim.core.receipts import ReceiptLedger, format_cli_receipt
    from revlim.proxy.seatbelt import _WINDOW_MS

    env_db = os.environ.get("REVLIM_SEATBELT_DB_PATH", "").strip()
    if args.db_path:
        db_path = Path(args.db_path)
    elif env_db:
        db_path = Path(env_db)
    else:
        db_path = Path.home() / ".revlim" / "receipts.sqlite3"
    if not db_path.exists():
        msg = (
            f"No receipt ledger found at {db_path}. "
            "Start with REVLIM_SEATBELT_DB_PATH set to persist receipts."
        )
        if args.json:
            sys.stdout.write(
                json.dumps({"window_label": args.window, "requests_total": 0})
                + "\n"
            )
        else:
            sys.stdout.write(msg + "\n")
        return 0

    span_ms = _WINDOW_MS.get(args.window)
    since_ms = (
        int(datetime.now(UTC).timestamp() * 1000) - span_ms
        if span_ms is not None
        else None
    )
    with ReceiptLedger(db_path) as ledger:
        summary = ledger.summarize(
            since_ms=since_ms,
            session_id=args.session_id,
            window_label=args.window,
        )
    if args.json:
        sys.stdout.write(json.dumps(asdict(summary), indent=2) + "\n")
    else:
        sys.stdout.write(format_cli_receipt(summary) + "\n")
    return 0


def run_up(args: argparse.Namespace) -> int:
    """Launch RevLim proxy + built-in Control Room UI with seamless #token= browser auth."""
    import threading
    import webbrowser

    from revlim.proxy import create_app
    from revlim.proxy.app import resolve_ui_dist_dir
    from revlim.proxy.security import UpstreamSecurityError, validate_upstream_url
    from revlim.runtime import is_revlim_healthy, pick_bind_port

    host = str(args.host or DEFAULT_HOST)
    preferred_port = int(args.port or DEFAULT_PORT)
    if is_revlim_healthy(host, preferred_port):
        url_host = f"[{host}]" if ":" in host and not host.startswith("[") else host
        existing_url = f"http://{url_host}:{preferred_port}"
        sys.stdout.write(
            f"RevLim is already running at {existing_url}\n"
            f"Pass `--port {preferred_port + 1}` to start a separate instance.\n"
        )
        return 0

    port = pick_bind_port(host, preferred_port)
    if port != preferred_port:
        sys.stdout.write(
            f"Port {preferred_port} is busy; using free port {port} instead.\n"
        )

    overrides: dict[str, Any] = {
        "host": host,
        "port": port,
        "mode": args.mode,
        "offline_tier0": not bool(args.allow_online_embedder),
    }
    if args.upstream is not None:
        overrides["upstream_base_url"] = args.upstream
    if args.record_traces:
        overrides["record_traces"] = True

    try:
        settings = RevLimSettings(**overrides)
        validate_upstream_url(settings.upstream_base_url, settings)
    except (ValidationError, UpstreamSecurityError) as exc:
        sys.stderr.write(scrub_secrets(str(exc)) + "\n")
        return 1

    app = create_app(settings)
    extra_secrets = (settings.session_token,)
    for logger_name in ("revlim", "revlim.proxy", "uvicorn", "uvicorn.error", "uvicorn.access"):
        target_logger = logging.getLogger(logger_name)
        _attach_secret_filter(target_logger, extra_secrets=extra_secrets)
        for handler in target_logger.handlers:
            _attach_secret_filter(handler, extra_secrets=extra_secrets)

    raw_h = settings.host
    url_host = f"[{raw_h}]" if ":" in raw_h and not raw_h.startswith("[") else raw_h
    base_url = f"http://{url_host}:{settings.port}"
    ui_ready = resolve_ui_dist_dir() is not None
    ui_state = "ready" if ui_ready else "missing (run npm run build)"
    lines = [
        f"RevLim Control Room -> {base_url} (mode={settings.mode})",
        f"  OpenAI / OpenRouter base_url : {base_url}/v1",
        f"  Anthropic base_url           : {base_url}",
        f"  Built-in UI                  : {ui_state}",
        "  Press Ctrl+C to stop cleanly.",
    ]
    if args.print_token:
        lines.append(f"  Session token                : {settings.session_token}")
    sys.stdout.write("\n".join(lines) + "\n")
    sys.stdout.flush()

    if ui_ready and not args.no_browser:
        open_url = f"{base_url}/#token={settings.session_token}"

        def _open_when_ready() -> None:
            for _ in range(40):
                if is_revlim_healthy(settings.host, settings.port, timeout_s=0.3):
                    webbrowser.open(open_url)
                    return
                threading.Event().wait(0.15)

        threading.Thread(target=_open_when_ready, daemon=True).start()

    try:
        uvicorn.run(
            app,
            host=settings.host,
            port=settings.port,
            http="h11",
            ws="wsproto",
            log_level="warning",
            access_log=False,
            log_config=_build_uvicorn_log_config(settings.session_token),
        )
    except KeyboardInterrupt:
        sys.stdout.write("\nRevLim stopped.\n")
    return 0


def run_wrap(args: argparse.Namespace) -> int:
    """Execute `revlim run -- <command>`."""
    from revlim.runtime import run_wrapped_command

    return run_wrapped_command(
        args.cmd,
        mode=args.mode,
        upstream=args.upstream,
        db_path=args.db_path,
        print_receipt=not bool(args.no_receipt),
    )


def run_v3_live_bench(args: argparse.Namespace) -> int:
    """Execute the Phase 4 multi-provider v3_live benchmark suite (Baseline/Shadow/Active)."""
    from revlim.bench.live_harness import run_v3_live_benchmark
    from revlim.bench.schema import dumps_json_strict

    upstream = (args.upstream or "").strip()
    model = (args.model or "").strip()
    if not upstream or not model:
        sys.stderr.write(
            "v3_live suite requires --upstream <base_url> and --model <model_id>.\n"
        )
        return 2

    api_key_env = (args.api_key_env or "OPENROUTER_API_KEY").strip()
    api_key = os.environ.get(api_key_env, "").strip()
    run_id = (
        str(args.run_id).strip()
        if args.run_id
        else f"v3live-{datetime.now(tz=UTC).strftime('%Y%m%dT%H%M%SZ')}"
    )
    out_dir = (
        Path(args.output_dir)
        if args.output_dir
        else Path("benchmark") / "results" / run_id
    )

    summary = asyncio.run(
        run_v3_live_benchmark(
            upstream_url=upstream,
            model=model,
            api_key=api_key,
            provider_label=str(args.provider_label or "custom"),
            output_dir=out_dir,
            delay_s=max(0.0, float(args.delay_s)),
            max_retries=max(0, int(args.max_retries)),
            allow_custom_host=bool(args.allow_custom_host),
        )
    )
    if args.json:
        out = dumps_json_strict(
            {k: v for k, v in summary.items() if k != "report_markdown"}, indent=2
        )
    else:
        out = (
            f"{summary['report_markdown']}\n"
            f"Artifacts written to: {out_dir.resolve()}\n"
        )
    sys.stdout.write(scrub_secrets(out) + "\n")
    sys.stdout.flush()
    return 0


def _configure_stdio_utf8() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(encoding="utf-8", errors="replace")


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for revlim."""
    _configure_stdio_utf8()
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "doctor":
        return run_doctor(as_json=bool(args.json))
    if args.command == "serve":
        return run_serve(args)
    if args.command == "bench":
        if getattr(args, "suite", None) == "v3_live":
            return run_v3_live_bench(args)
        return run_bench(args)
    if args.command == "init":
        return run_init(args)
    if args.command == "receipt":
        return run_receipt(args)
    if args.command == "up":
        return run_up(args)
    if args.command == "run":
        return run_wrap(args)
    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

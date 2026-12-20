"""Command-line entrypoint for RevLim diagnostics (`revlim doctor`)."""

from __future__ import annotations

import argparse
import copy
import json
import logging
import os
import platform
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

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

    all_ok = (
        python_313
        and gil_enabled
        and starlette_ipv6_ready
        and config_error is None
        and loopback_only
        and session_token_bits >= 256
        and schema_valid
    )

    return {
        "status": "ok" if all_ok else "error",
        "os": platform.system(),
        "python_version": platform.python_version(),
        "python_313": python_313,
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
        "telemetry_schema_valid": schema_valid,
        "telemetry_schema_id": schema_id,
        "openrouter_api_key_present": bool(os.environ.get("OPENROUTER_API_KEY")),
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
    ]
    if report.get("config_error"):
        lines.append(f"  Config error: {report['config_error']}")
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
    return parser


def run_serve(args: argparse.Namespace) -> int:
    """Validate runtime settings and launch Uvicorn with pure-Python h11 HTTP."""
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
        log_level="warning",
        access_log=False,
        log_config=_build_uvicorn_log_config(settings.session_token),
    )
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
    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

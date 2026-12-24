"""Zero-setup embedded proxy lifecycle, `revlim run` wrapper, and `revlim.attach()`."""

from __future__ import annotations

import asyncio
import atexit
import contextlib
import dataclasses
import logging
import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import uvicorn

from revlim.config import (
    DEFAULT_HOST,
    DEFAULT_PORT,
    RevLimSettings,
    generate_session_token,
    scrub_secrets,
)
from revlim.core.receipts import ReceiptLedger, ReceiptSummary, format_cli_receipt
from revlim.proxy import create_app
from revlim.proxy.seatbelt import seatbelt_config_from_env

_LOOPBACK_NO_PROXY: tuple[str, ...] = ("127.0.0.1", "localhost", "::1")
_ATTACH_LOCK = threading.Lock()
_ACTIVE_ATTACHMENT: EmbeddedProxy | None = None
_LOG = logging.getLogger(__name__)


def _format_url_host(host: str) -> str:
    return f"[{host}]" if ":" in host and not host.startswith("[") else host


def default_receipt_db_path() -> Path:
    """Return the default SQLite WAL receipt ledger path."""
    env_db = os.environ.get("REVLIM_SEATBELT_DB_PATH", "").strip()
    if env_db:
        return Path(env_db)
    return Path.home() / ".revlim" / "receipts.sqlite3"


def is_revlim_healthy(host: str, port: int, *, timeout_s: float = 0.6) -> bool:
    """Return True if a RevLim proxy is already responding cleanly on host:port."""
    url = f"http://{_format_url_host(host)}:{port}/health"
    try:
        with httpx.Client(timeout=timeout_s, trust_env=False) as client:
            resp = client.get(url)
            if resp.status_code != 200:
                return False
            data = resp.json()
            return (
                isinstance(data, dict)
                and data.get("status") == "ok"
                and ("schema_version" in data or "offline_tier0" in data or "mode" in data)
            )
    except Exception:
        return False


def is_port_free(host: str, port: int) -> bool:
    """Return True if TCP host:port can currently be bound."""
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    bind_host = host.strip("[]")
    with socket.socket(family, socket.SOCK_STREAM) as sock:
        try:
            sock.bind((bind_host, port))
            return True
        except OSError:
            return False


def pick_bind_port(host: str, preferred: int = DEFAULT_PORT, *, max_steps: int = 10) -> int:
    """Return preferred port if free, otherwise the next free port within max_steps."""
    for offset in range(max_steps + 1):
        candidate = preferred + offset
        if is_port_free(host, candidate):
            return candidate
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def _merge_no_proxy(existing: str) -> str:
    parts = [item.strip() for item in existing.split(",") if item.strip()]
    seen = {item.lower() for item in parts}
    for entry in _LOOPBACK_NO_PROXY:
        if entry not in seen:
            parts.append(entry)
            seen.add(entry)
    return ",".join(parts)


def build_child_env(
    proxy_url: str,
    base_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Return environment dict wired to the local RevLim proxy with loopback proxy bypass."""
    clean = proxy_url.rstrip("/")
    env = dict(os.environ if base_env is None else base_env)
    env["OPENAI_BASE_URL"] = f"{clean}/v1"
    env["OPENAI_API_BASE"] = f"{clean}/v1"
    env["ANTHROPIC_BASE_URL"] = clean
    env["OPENROUTER_BASE_URL"] = f"{clean}/openrouter/v1"
    env["REVLIM_PROXY_URL"] = clean
    existing_no_proxy = env.get("NO_PROXY") or env.get("no_proxy") or ""
    merged_no_proxy = _merge_no_proxy(existing_no_proxy)
    env["NO_PROXY"] = merged_no_proxy
    env["no_proxy"] = merged_no_proxy
    return env


def _override_seatbelt_db_path(db_path: Path) -> Any:
    base = seatbelt_config_from_env()
    if dataclasses.is_dataclass(base):
        return dataclasses.replace(base, db_path=db_path)
    model_copy = getattr(base, "model_copy", None)
    if callable(model_copy):
        return model_copy(update={"db_path": db_path})
    return base


class EmbeddedProxy:
    """Thread-safe loopback RevLim proxy safe to run inside sync or async applications."""

    def __init__(
        self,
        *,
        host: str = DEFAULT_HOST,
        port: int = 0,
        mode: str = "observe",
        upstream: str | None = None,
        offline_tier0: bool = True,
        db_path: str | Path | None = None,
        session_token: str | None = None,
        print_receipt: bool = False,
        env_restore: dict[str, str | None] | None = None,
    ) -> None:
        self.host = host
        self._requested_port = int(port)
        self.port = int(port)
        self.mode = mode if mode in ("observe", "active") else "observe"
        self.upstream = upstream
        self.offline_tier0 = offline_tier0
        self.db_path = Path(db_path) if db_path is not None else default_receipt_db_path()
        self.session_token = session_token or generate_session_token()
        self.print_receipt = print_receipt
        self._env_restore = env_restore
        self._started_ms = int(datetime.now(tz=UTC).timestamp() * 1000)

        self._sock: socket.socket | None = None
        self._server: uvicorn.Server | None = None
        self._thread: threading.Thread | None = None
        self._error: BaseException | None = None
        self._ready = threading.Event()
        self._stopped = False
        self._lock = threading.Lock()

    @property
    def url(self) -> str:
        return f"http://{_format_url_host(self.host)}:{self.port}"

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive() and not self._stopped

    def start(self, *, timeout_s: float = 15.0) -> EmbeddedProxy:
        """Bind a free loopback socket and start the ASGI server on a background daemon thread."""
        with self._lock:
            if self._thread is not None:
                return self

            family = socket.AF_INET6 if ":" in self.host else socket.AF_INET
            sock = socket.socket(family, socket.SOCK_STREAM)
            sock.set_inheritable(False)
            sock.bind((self.host.strip("[]"), self._requested_port))
            sock.listen(128)
            self.port = int(sock.getsockname()[1])
            self._sock = sock

            overrides: dict[str, Any] = {
                "host": self.host,
                "port": self.port,
                "mode": self.mode,
                "offline_tier0": self.offline_tier0,
                "session_token": self.session_token,
            }
            if self.upstream:
                overrides["upstream_base_url"] = self.upstream
            settings = RevLimSettings(**overrides)
            sb_cfg = _override_seatbelt_db_path(self.db_path)
            app = create_app(settings, seatbelt_config=sb_cfg)

            config = uvicorn.Config(
                app,
                host=self.host,
                port=self.port,
                http="h11",
                ws="wsproto",
                log_level="warning",
                access_log=False,
                log_config=None,
            )
            server = uvicorn.Server(config)
            self._server = server

            def _serve() -> None:
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)

                async def _run_srv() -> None:
                    task = asyncio.create_task(server.serve(sockets=[sock]))
                    while not server.started and not task.done():
                        await asyncio.sleep(0.02)
                    self._ready.set()
                    await task

                try:
                    loop.run_until_complete(_run_srv())
                except BaseException as exc:
                    self._error = exc
                    self._ready.set()
                finally:
                    with contextlib.suppress(Exception):
                        loop.close()

            thread = threading.Thread(
                target=_serve,
                name="revlim-embedded-proxy",
                daemon=True,
            )
            self._thread = thread
            thread.start()

        if not self._ready.wait(timeout=timeout_s):
            self.stop(emit_receipt=False)
            raise RuntimeError(f"Embedded RevLim proxy timed out starting on {self.url}")
        if self._error is not None:
            err = scrub_secrets(str(self._error))
            self.stop(emit_receipt=False)
            raise RuntimeError(f"Embedded RevLim proxy failed to start: {err}") from self._error
        return self

    def receipt_summary(self) -> ReceiptSummary | None:
        """Read aggregated savings receipt recorded since this proxy instance started."""
        if not self.db_path.is_file():
            return None
        try:
            with ReceiptLedger(self.db_path) as ledger:
                return ledger.summarize(
                    since_ms=self._started_ms,
                    window_label="session",
                )
        except Exception as exc:
            _LOG.warning("Unable to read session receipt: %s", scrub_secrets(str(exc)))
            return None

    def format_receipt(self) -> str:
        """Return compact ASCII-safe receipt text if any calls were recorded."""
        summary = self.receipt_summary()
        if summary is None or summary.requests_total == 0:
            return ""
        return format_cli_receipt(summary)

    def _restore_env(self) -> None:
        if self._env_restore is None:
            return
        for key, prev in self._env_restore.items():
            if prev is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = prev
        self._env_restore = None

    def stop(self, *, emit_receipt: bool | None = None) -> None:
        """Stop background proxy cleanly, restore env vars if attached, and close socket."""
        with self._lock:
            if self._stopped:
                return
            self._stopped = True
            server = self._server
            thread = self._thread
            sock = self._sock
            self._sock = None

        if server is not None:
            server.should_exit = True
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=5.0)
        if sock is not None:
            with contextlib.suppress(OSError):
                sock.close()

        self._restore_env()

        should_print = self.print_receipt if emit_receipt is None else emit_receipt
        if should_print:
            rendered = self.format_receipt()
            if rendered:
                sys.stderr.write("\n" + rendered + "\n")
                sys.stderr.flush()

        global _ACTIVE_ATTACHMENT
        with _ATTACH_LOCK:
            if _ACTIVE_ATTACHMENT is self:
                _ACTIVE_ATTACHMENT = None

    def close(self) -> None:
        """Alias for stop()."""
        self.stop()

    def detach(self) -> None:
        """Alias for stop(), restoring os.environ to pre-attach values."""
        self.stop()

    def __enter__(self) -> EmbeddedProxy:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.stop()


def attach(
    *,
    mode: str = "observe",
    upstream: str | None = None,
    print_receipt: bool = True,
    db_path: str | Path | None = None,
    offline_tier0: bool = True,
    port: int = 0,
) -> EmbeddedProxy:
    """Attach RevLim to the current Python process in one line (idempotent)."""
    global _ACTIVE_ATTACHMENT
    with _ATTACH_LOCK:
        if _ACTIVE_ATTACHMENT is not None and _ACTIVE_ATTACHMENT.running:
            return _ACTIVE_ATTACHMENT

        proxy = EmbeddedProxy(
            host=DEFAULT_HOST,
            port=port,
            mode=mode,
            upstream=upstream,
            offline_tier0=offline_tier0,
            db_path=db_path,
            print_receipt=print_receipt,
        )
        proxy.start()

        wired = build_child_env(proxy.url, {})
        prev: dict[str, str | None] = {}
        for key, value in wired.items():
            prev[key] = os.environ.get(key)
            os.environ[key] = value
        proxy._env_restore = prev
        _ACTIVE_ATTACHMENT = proxy
        atexit.register(proxy.stop)
        return proxy


def run_wrapped_command(
    command: Sequence[str],
    *,
    mode: str = "observe",
    upstream: str | None = None,
    offline_tier0: bool = True,
    db_path: str | Path | None = None,
    print_receipt: bool = True,
    port: int = 0,
) -> int:
    """Wrap any CLI command with an ephemeral RevLim proxy and print the exit receipt."""
    cmd = list(command)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        sys.stderr.write("Usage: revlim run [options] -- <command> [args...]\n")
        return 2

    resolved_exe = shutil.which(cmd[0])
    if resolved_exe is not None:
        cmd[0] = resolved_exe

    proxy = EmbeddedProxy(
        host=DEFAULT_HOST,
        port=port,
        mode=mode,
        upstream=upstream,
        offline_tier0=offline_tier0,
        db_path=db_path,
        print_receipt=print_receipt,
    )
    proxy.start()
    child_env = build_child_env(proxy.url)
    proc: subprocess.Popen[bytes] | None = None
    exit_code = 1

    prev_sigint = signal.getsignal(signal.SIGINT)

    def _forward_sigint(signum: int, frame: Any) -> None:
        if proc is not None and proc.poll() is None:
            with contextlib.suppress(OSError, ValueError):
                proc.send_signal(signum)

    try:
        if threading.current_thread() is threading.main_thread():
            signal.signal(signal.SIGINT, _forward_sigint)
        sys.stderr.write(f"[revlim] proxy={proxy.url} mode={proxy.mode} (zero global edits)\n")
        sys.stderr.flush()
        proc = subprocess.Popen(cmd, env=child_env)
        exit_code = int(proc.wait())
    except FileNotFoundError:
        sys.stderr.write(f"[revlim] command not found: {cmd[0]}\n")
        exit_code = 127
    except KeyboardInterrupt:
        if proc is not None and proc.poll() is None:
            with contextlib.suppress(OSError):
                proc.terminate()
            with contextlib.suppress(subprocess.TimeoutExpired):
                proc.wait(timeout=3.0)
        exit_code = 130
    finally:
        if threading.current_thread() is threading.main_thread():
            with contextlib.suppress(ValueError, OSError):
                signal.signal(signal.SIGINT, prev_sigint)
        proxy.stop(emit_receipt=print_receipt)
    return exit_code

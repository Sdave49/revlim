"""SQLite WAL savings ledger and Shadow Mode Receipt aggregator."""

from __future__ import annotations

import math
import sqlite3
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS receipt_events (
    event_id TEXT PRIMARY KEY,
    ts_ms INTEGER NOT NULL,
    session_id TEXT NOT NULL,
    protocol TEXT NOT NULL,
    model TEXT NOT NULL,
    mode TEXT NOT NULL,
    actual_usd REAL NOT NULL,
    saved_usd REAL NOT NULL,
    saved_tokens INTEGER NOT NULL,
    saved_ms REAL NOT NULL,
    input_tokens INTEGER NOT NULL,
    output_tokens INTEGER NOT NULL,
    cached_read_tokens INTEGER NOT NULL,
    cache_write_tokens INTEGER NOT NULL,
    cache_busted INTEGER NOT NULL,
    loop_type TEXT NOT NULL,
    intervened INTEGER NOT NULL,
    shadow_would_intervene INTEGER NOT NULL,
    noise_chars_trimmed INTEGER NOT NULL,
    failover_used INTEGER NOT NULL,
    budget_blocked INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_receipt_ts ON receipt_events (ts_ms);
CREATE INDEX IF NOT EXISTS idx_receipt_session ON receipt_events (session_id, ts_ms);
"""


def _finite_nonneg(value: float, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
    ):
        raise ValueError(f"{name} must be finite and >= 0, got {value!r}")
    return float(value)


@dataclass(frozen=True, slots=True)
class ReceiptEvent:
    """Single request telemetry row stored in the local savings ledger."""

    session_id: str
    protocol: str
    model: str
    mode: str
    actual_usd: float = 0.0
    saved_usd: float = 0.0
    saved_tokens: int = 0
    saved_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    cached_read_tokens: int = 0
    cache_write_tokens: int = 0
    cache_busted: bool = False
    loop_type: str = "none"
    intervened: bool = False
    shadow_would_intervene: bool = False
    noise_chars_trimmed: int = 0
    failover_used: bool = False
    budget_blocked: bool = False
    ts_ms: int = 0
    event_id: str = ""

    def normalized(self) -> ReceiptEvent:
        eid = self.event_id or uuid.uuid4().hex
        ts = self.ts_ms or int(time.time() * 1000)
        return ReceiptEvent(
            session_id=self.session_id[:128],
            protocol=self.protocol[:32],
            model=self.model[:128],
            mode=self.mode[:16],
            actual_usd=_finite_nonneg(self.actual_usd, "actual_usd"),
            saved_usd=_finite_nonneg(self.saved_usd, "saved_usd"),
            saved_tokens=max(0, int(self.saved_tokens)),
            saved_ms=_finite_nonneg(self.saved_ms, "saved_ms"),
            input_tokens=max(0, int(self.input_tokens)),
            output_tokens=max(0, int(self.output_tokens)),
            cached_read_tokens=max(0, int(self.cached_read_tokens)),
            cache_write_tokens=max(0, int(self.cache_write_tokens)),
            cache_busted=bool(self.cache_busted),
            loop_type=self.loop_type[:32],
            intervened=bool(self.intervened),
            shadow_would_intervene=bool(self.shadow_would_intervene),
            noise_chars_trimmed=max(0, int(self.noise_chars_trimmed)),
            failover_used=bool(self.failover_used),
            budget_blocked=bool(self.budget_blocked),
            ts_ms=ts,
            event_id=eid,
        )


@dataclass(frozen=True, slots=True)
class ReceiptSummary:
    """Aggregated Savings Receipt across a time window or session."""

    window_label: str
    requests_total: int
    shadow_requests: int
    active_requests: int
    actual_spend_usd: float
    saved_usd: float
    shadow_would_save_usd: float
    saved_tokens: int
    shadow_would_save_tokens: int
    saved_ms: float
    shadow_would_save_ms: float
    reasoning_loops_caught: int
    output_loops_caught: int
    agent_doom_loops_caught: int
    noise_chars_trimmed: int
    cache_hits: int
    cache_busts: int
    failovers: int
    budget_blocks: int


class ReceiptLedger:
    """Thread-safe SQLite WAL ledger powering Shadow Receipts and HUD KPIs."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._db_path = str(db_path)
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            self._db_path,
            check_same_thread=False,
            timeout=5.0,
        )
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute("PRAGMA busy_timeout=5000;")
            self._conn.executescript(_SCHEMA_SQL)
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> ReceiptLedger:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def record(self, event: ReceiptEvent) -> ReceiptEvent:
        ev = event.normalized()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO receipt_events (
                    event_id, ts_ms, session_id, protocol, model, mode,
                    actual_usd, saved_usd, saved_tokens, saved_ms,
                    input_tokens, output_tokens, cached_read_tokens,
                    cache_write_tokens, cache_busted, loop_type,
                    intervened, shadow_would_intervene, noise_chars_trimmed,
                    failover_used, budget_blocked
                ) VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                )
                """,
                (
                    ev.event_id,
                    ev.ts_ms,
                    ev.session_id,
                    ev.protocol,
                    ev.model,
                    ev.mode,
                    ev.actual_usd,
                    ev.saved_usd,
                    ev.saved_tokens,
                    ev.saved_ms,
                    ev.input_tokens,
                    ev.output_tokens,
                    ev.cached_read_tokens,
                    ev.cache_write_tokens,
                    int(ev.cache_busted),
                    ev.loop_type,
                    int(ev.intervened),
                    int(ev.shadow_would_intervene),
                    ev.noise_chars_trimmed,
                    int(ev.failover_used),
                    int(ev.budget_blocked),
                ),
            )
            self._conn.commit()
        return ev

    def summarize(
        self,
        *,
        since_ms: int | None = None,
        session_id: str | None = None,
        window_label: str = "all_time",
    ) -> ReceiptSummary:
        clauses: list[str] = []
        params: list[object] = []
        if since_ms is not None:
            clauses.append("ts_ms >= ?")
            params.append(int(since_ms))
        if session_id is not None:
            clauses.append("session_id = ?")
            params.append(session_id)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"""
            SELECT
                COUNT(*) AS requests_total,
                SUM(CASE WHEN mode = 'shadow' THEN 1 ELSE 0 END) AS shadow_reqs,
                SUM(CASE WHEN mode = 'active' THEN 1 ELSE 0 END) AS active_reqs,
                COALESCE(SUM(actual_usd), 0.0) AS actual_spend_usd,
                COALESCE(
                    SUM(CASE WHEN intervened = 1 THEN saved_usd ELSE 0.0 END),
                    0.0
                ) AS saved_usd,
                COALESCE(
                    SUM(
                        CASE WHEN shadow_would_intervene = 1
                        THEN saved_usd ELSE 0.0 END
                    ),
                    0.0
                ) AS shadow_saved_usd,
                COALESCE(
                    SUM(CASE WHEN intervened = 1 THEN saved_tokens ELSE 0 END),
                    0
                ) AS saved_tokens,
                COALESCE(
                    SUM(
                        CASE WHEN shadow_would_intervene = 1
                        THEN saved_tokens ELSE 0 END
                    ),
                    0
                ) AS shadow_saved_tokens,
                COALESCE(
                    SUM(CASE WHEN intervened = 1 THEN saved_ms ELSE 0.0 END),
                    0.0
                ) AS saved_ms,
                COALESCE(
                    SUM(
                        CASE WHEN shadow_would_intervene = 1
                        THEN saved_ms ELSE 0.0 END
                    ),
                    0.0
                ) AS shadow_saved_ms,
                SUM(
                    CASE WHEN loop_type = 'reasoning'
                        AND (intervened = 1 OR shadow_would_intervene = 1)
                    THEN 1 ELSE 0 END
                ) AS reasoning_loops,
                SUM(
                    CASE WHEN loop_type = 'output'
                        AND (intervened = 1 OR shadow_would_intervene = 1)
                    THEN 1 ELSE 0 END
                ) AS output_loops,
                SUM(
                    CASE WHEN loop_type = 'agent_doom'
                        AND (intervened = 1 OR shadow_would_intervene = 1)
                    THEN 1 ELSE 0 END
                ) AS agent_doom_loops,
                COALESCE(SUM(noise_chars_trimmed), 0) AS noise_chars,
                SUM(CASE WHEN cached_read_tokens > 0 THEN 1 ELSE 0 END)
                    AS cache_hits,
                SUM(CASE WHEN cache_busted = 1 THEN 1 ELSE 0 END)
                    AS cache_busts,
                SUM(CASE WHEN failover_used = 1 THEN 1 ELSE 0 END)
                    AS failovers,
                SUM(CASE WHEN budget_blocked = 1 THEN 1 ELSE 0 END)
                    AS budget_blocks
            FROM receipt_events
            {where}
        """
        with self._lock:
            row = self._conn.execute(sql, params).fetchone()
        return ReceiptSummary(
            window_label=window_label,
            requests_total=int(row["requests_total"] or 0),
            shadow_requests=int(row["shadow_reqs"] or 0),
            active_requests=int(row["active_reqs"] or 0),
            actual_spend_usd=float(row["actual_spend_usd"] or 0.0),
            saved_usd=float(row["saved_usd"] or 0.0),
            shadow_would_save_usd=float(row["shadow_saved_usd"] or 0.0),
            saved_tokens=int(row["saved_tokens"] or 0),
            shadow_would_save_tokens=int(row["shadow_saved_tokens"] or 0),
            saved_ms=float(row["saved_ms"] or 0.0),
            shadow_would_save_ms=float(row["shadow_saved_ms"] or 0.0),
            reasoning_loops_caught=int(row["reasoning_loops"] or 0),
            output_loops_caught=int(row["output_loops"] or 0),
            agent_doom_loops_caught=int(row["agent_doom_loops"] or 0),
            noise_chars_trimmed=int(row["noise_chars"] or 0),
            cache_hits=int(row["cache_hits"] or 0),
            cache_busts=int(row["cache_busts"] or 0),
            failovers=int(row["failovers"] or 0),
            budget_blocks=int(row["budget_blocks"] or 0),
        )

    def recent(
        self,
        *,
        limit: int = 50,
        session_id: str | None = None,
    ) -> list[dict[str, object]]:
        lim = max(1, min(500, int(limit)))
        with self._lock:
            if session_id is not None:
                cur = self._conn.execute(
                    "SELECT * FROM receipt_events WHERE session_id = ? "
                    "ORDER BY ts_ms DESC LIMIT ?",
                    (session_id, lim),
                )
            else:
                cur = self._conn.execute(
                    "SELECT * FROM receipt_events ORDER BY ts_ms DESC LIMIT ?",
                    (lim,),
                )
            return [dict(r) for r in cur.fetchall()]

    def prune_older_than(self, cutoff_ms: int) -> int:
        with self._lock:
            cur = self._conn.execute(
                "DELETE FROM receipt_events WHERE ts_ms < ?",
                (int(cutoff_ms),),
            )
            self._conn.commit()
            return int(cur.rowcount or 0)


def format_cli_receipt(summary: ReceiptSummary) -> str:
    """Format a compact terminal Savings Receipt card with free-tier value metrics."""
    total_saved_usd = summary.saved_usd + summary.shadow_would_save_usd
    total_saved_tokens = summary.saved_tokens + summary.shadow_would_save_tokens
    total_loops = (
        summary.reasoning_loops_caught
        + summary.output_loops_caught
        + summary.agent_doom_loops_caught
    )
    total_saved_ms = summary.saved_ms + summary.shadow_would_save_ms
    mins, secs = divmod(int(total_saved_ms // 1000), 60)
    time_str = f"{mins}m {secs:02d}s" if mins else f"{secs}s"
    lines = [
        f"RevLim Receipt ({summary.window_label})",
        f"  Calls watched : {summary.requests_total} "
        f"(active={summary.active_requests}, shadow={summary.shadow_requests})",
        f"  Loops caught  : reasoning={summary.reasoning_loops_caught}, "
        f"agent_doom={summary.agent_doom_loops_caught}, "
        f"output={summary.output_loops_caught}",
        f"  Context trim  : {summary.noise_chars_trimmed:,} junk chars | "
        f"cache_hits={summary.cache_hits} | cache_busts={summary.cache_busts}",
        f"  Tokens / Time : active_saved={summary.saved_tokens:,} tok | "
        f"shadow_est={summary.shadow_would_save_tokens:,} tok | time_saved=~{time_str}",
        f"  Spend / Saved : actual=${summary.actual_spend_usd:.2f} | "
        f"active_saved=${summary.saved_usd:.2f} | "
        f"shadow_est=${summary.shadow_would_save_usd:.2f} (~{time_str})",
    ]
    if (
        summary.actual_spend_usd == 0.0
        and total_saved_usd == 0.0
        and (total_saved_tokens > 0 or total_loops > 0)
    ):
        lines.append(
            f"  Quota value   : {total_saved_tokens:,} tok & "
            f"{total_loops} loop(s) protected (free/local run)"
        )
    if (
        summary.shadow_requests > 0
        and summary.active_requests == 0
        and (total_saved_usd > 0 or total_saved_tokens > 0 or total_loops > 0)
    ):
        lines.append(
            "  Tip: run `revlim up --mode active` or "
            "`revlim run --mode active -- <cmd>` to enforce savings."
        )
    return "\n".join(lines)

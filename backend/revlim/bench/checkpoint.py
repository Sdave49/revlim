"""Windows-safe SQLite checkpoint-resume store for RevLim benchmarks."""

from __future__ import annotations

import contextlib
import sqlite3
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from revlim.bench.schema import (
    ItemExecutionResult,
    dumps_json_strict,
    loads_json_strict,
    scrub_json_tree,
)
from revlim.config import RevLimSettings


class CheckpointStore:
    """SQLite checkpoint store keyed by (run_id, arm, item_id) with DELETE journal mode."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        # DELETE journal mode avoids lingering -wal/-shm handles on Windows 11 cleanup.
        conn.execute("PRAGMA journal_mode=DELETE;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def _init_schema(self) -> None:
        with contextlib.closing(self._connect()) as conn, conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY,
                    metadata_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS item_results (
                    run_id TEXT NOT NULL,
                    arm TEXT NOT NULL,
                    item_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    result_json TEXT NOT NULL,
                    telemetry_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (run_id, arm, item_id)
                )
                """
            )

    def upsert_run(
        self,
        *,
        run_id: str,
        metadata: dict[str, Any],
        settings: RevLimSettings,
        extra_secrets: Iterable[str] = (),
    ) -> None:
        """Persist scrubbed run metadata row."""
        clean_meta = scrub_json_tree(metadata, settings, extra_secrets=extra_secrets)
        clean_json = dumps_json_strict(clean_meta)
        now_iso = datetime.now(tz=UTC).isoformat()
        with contextlib.closing(self._connect()) as conn, conn:
            conn.execute(
                """
                INSERT INTO runs (run_id, metadata_json, created_at)
                VALUES (?, ?, ?)
                ON CONFLICT(run_id) DO UPDATE SET metadata_json = excluded.metadata_json
                """,
                (run_id, clean_json, now_iso),
            )

    def save_item(
        self,
        *,
        result: ItemExecutionResult,
        telemetry_envelopes: list[dict[str, Any]],
        settings: RevLimSettings,
        extra_secrets: Iterable[str] = (),
    ) -> None:
        """Persist scrubbed ItemExecutionResult and correlated telemetry envelopes."""
        clean_result_obj = scrub_json_tree(
            result.model_dump(mode="json"), settings, extra_secrets=extra_secrets
        )
        clean_result = dumps_json_strict(clean_result_obj)

        clean_telemetry_obj = scrub_json_tree(
            telemetry_envelopes, settings, extra_secrets=extra_secrets
        )
        clean_telemetry = dumps_json_strict(clean_telemetry_obj)

        now_iso = datetime.now(tz=UTC).isoformat()
        with contextlib.closing(self._connect()) as conn, conn:
            conn.execute(
                """
                INSERT INTO item_results (
                    run_id, arm, item_id, status, result_json, telemetry_json, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id, arm, item_id) DO UPDATE SET
                    status = excluded.status,
                    result_json = excluded.result_json,
                    telemetry_json = excluded.telemetry_json,
                    updated_at = excluded.updated_at
                """,
                (
                    result.run_id,
                    result.arm,
                    result.item_id,
                    result.status,
                    clean_result,
                    clean_telemetry,
                    now_iso,
                ),
            )

    def load_completed_items(
        self,
        *,
        run_id: str,
        arm: str,
    ) -> dict[str, tuple[ItemExecutionResult, list[dict[str, Any]]]]:
        """Load completed (status == 'ok') items for resume; prior errors are re-executed."""
        loaded: dict[str, tuple[ItemExecutionResult, list[dict[str, Any]]]] = {}
        with contextlib.closing(self._connect()) as conn:
            rows = conn.execute(
                """
                SELECT item_id, result_json, telemetry_json
                FROM item_results
                WHERE run_id = ? AND arm = ? AND status = 'ok'
                """,
                (run_id, arm),
            ).fetchall()

        for item_id, result_json, telemetry_json in rows:
            res_obj = ItemExecutionResult.model_validate(loads_json_strict(result_json))
            tel_obj = loads_json_strict(telemetry_json)
            if not isinstance(tel_obj, list):
                tel_obj = []
            loaded[str(item_id)] = (res_obj, tel_obj)
        return loaded

    def get_run_metadata(self, run_id: str) -> dict[str, Any] | None:
        """Load stored metadata JSON for `run_id`, or return None if absent."""
        with contextlib.closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT metadata_json FROM runs WHERE run_id = ?",
                (run_id,),
            ).fetchone()
        if row is None:
            return None
        parsed = loads_json_strict(str(row[0]))
        return dict(parsed) if isinstance(parsed, dict) else None

    def list_run_ids(self) -> list[str]:
        """Return distinct run_ids recorded in the checkpoint store in deterministic order."""
        with contextlib.closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT run_id FROM runs ORDER BY created_at ASC, run_id ASC"
            ).fetchall()
        return [str(row[0]) for row in rows]

    def read_all_payload_texts(self) -> list[str]:
        """Return all stored JSON payload strings for secret-hygiene scanning."""
        texts: list[str] = []
        with contextlib.closing(self._connect()) as conn:
            for (meta_text,) in conn.execute("SELECT metadata_json FROM runs").fetchall():
                texts.append(str(meta_text))
            for res_text, tel_text in conn.execute(
                "SELECT result_json, telemetry_json FROM item_results"
            ).fetchall():
                texts.append(str(res_text))
                texts.append(str(tel_text))
        return texts

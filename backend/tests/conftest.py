from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def _isolate_seatbelt_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Prevent tests from writing into the user's real ~/.revlim directory."""
    monkeypatch.setenv("REVLIM_SEATBELT_DB_PATH", str(tmp_path / "receipts.sqlite3"))
    monkeypatch.setenv("REVLIM_SEATBELT_SPILL_DIR", str(tmp_path / "spills"))
    monkeypatch.delenv("REVLIM_SEATBELT_MODE", raising=False)
    monkeypatch.delenv("REVLIM_SEATBELT_DAILY_CAP_USD", raising=False)

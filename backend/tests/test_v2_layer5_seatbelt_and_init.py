"""Milestone 6A tests for SeatbeltPipeline and safe `revlim init`."""

from __future__ import annotations

import json
import statistics
import time
from pathlib import Path

import pytest

from revlim.cli_init import (
    apply_init,
    format_init_preview,
    rollback_init,
)
from revlim.proxy.seatbelt import SeatbeltConfig, SeatbeltPipeline
from revlim.routing import SpendConfig


def _big_log() -> str:
    lines = ["=== pytest starts ==="]
    for i in range(160):
        lines.append(f"tests/test_{i:03d}.py::test_ok PASSED")
    lines.append("AssertionError: token expired")
    for i in range(160, 260):
        lines.append(f"tests/test_{i:03d}.py::test_ok PASSED")
    lines.append("1 failed, 259 passed")
    return "\n".join(lines)


def test_seatbelt_shadow_and_active_full_lifecycle(tmp_path: Path) -> None:
    cfg = SeatbeltConfig(
        default_mode="shadow",
        db_path=tmp_path / "receipts.sqlite3",
        spill_dir=tmp_path / "spills",
        spend=SpendConfig(session_cap_usd=0.05),
    )
    with SeatbeltPipeline(cfg) as sb:
        # 1. Shadow mode watches a doom loop + bloated tool output without blocking
        doom_payload = {
            "model": "claude-sonnet-4-6",
            "max_tokens": 512,
            "system": "Coding agent",
            "messages": [
                {"role": "user", "content": "Fix auth"},
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "t1",
                            "name": "bash",
                            "input": {"command": "pytest"},
                        }
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "t1",
                            "content": _big_log(),
                            "is_error": True,
                        }
                    ],
                },
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "t2",
                            "name": "bash",
                            "input": {"command": "pytest"},
                        }
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "t2",
                            "content": "AssertionError: token expired\n1 failed",
                            "is_error": True,
                        }
                    ],
                },
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "t3",
                            "name": "bash",
                            "input": {"command": "pytest"},
                        }
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "t3",
                            "content": "AssertionError: token expired\n1 failed",
                            "is_error": True,
                        }
                    ],
                },
            ],
        }
        pre_sh = sb.preflight(
            doom_payload,
            path="/v1/messages",
            headers={"x-revlim-session": "s_shadow"},
            mode="shadow",
        )
        assert pre_sh.short_circuit is False
        assert pre_sh.action == "shadow_observed"
        assert pre_sh.agent_loop_decision is not None
        assert pre_sh.agent_loop_decision.should_break is True
        assert pre_sh.noise_result is not None
        assert pre_sh.noise_result.blocks_would_trim == 1

        post_sh = sb.postflight(
            pre_sh,
            raw_usage={
                "input_tokens": 500,
                "output_tokens": 300,
                "cache_read_input_tokens": 4000,
            },
            content_chars=1200,
            ttft_ms=420.0,
            generation_ms=2000.0,
        )
        assert post_sh.cost.total_usd > 0.0
        assert post_sh.receipt_event is not None
        assert post_sh.receipt_event.shadow_would_intervene is True

        # 2. Active mode immediately breaks the doom loop with Anthropic message
        pre_act = sb.preflight(
            doom_payload,
            path="/v1/messages",
            headers={"x-revlim-session": "s_active_loop"},
            mode="active",
        )
        assert pre_act.short_circuit is True
        assert pre_act.short_circuit_status == 200
        assert pre_act.short_circuit_body is not None
        assert pre_act.short_circuit_body["type"] == "message"
        assert "Circuit Breaker" in pre_act.short_circuit_body["content"][0]["text"]

        # 3. Active mode spend kill-switch returns HTTP 429 once cap is hit
        chat_p = {
            "model": "claude-sonnet-4-6",
            "messages": [{"role": "user", "content": "Write tests."}],
        }
        s_cap = sb.sessions.get_or_create("sid:s_capped")
        sb.spend_guard.record_spend("sid:s_capped", 0.06, session=s_cap)
        pre_cap = sb.preflight(
            chat_p,
            path="/v1/chat/completions",
            headers={"x-revlim-session": "s_capped"},
            mode="active",
        )
        assert pre_cap.short_circuit is True
        assert pre_cap.short_circuit_status == 429
        assert pre_cap.action == "budget_blocked"

        snap = sb.status_snapshot()
        assert snap["receipt_today"]["agent_doom_loops_caught"] == 2
        assert snap["receipt_today"]["budget_blocks"] == 1
        assert "RevLim Receipt (today)" in sb.format_receipt(window="today")


def test_seatbelt_fail_open_resilience_when_layer_crashes() -> None:
    with SeatbeltPipeline(SeatbeltConfig(default_mode="active")) as sb:
        def _boom(*_a, **_kw):
            raise RuntimeError("injected detector crash")

        sb._agent_loop.evaluate = _boom  # type: ignore[method-assign]
        sb._noise_filter.apply = _boom  # type: ignore[method-assign]

        payload = {
            "model": "gpt-5",
            "messages": [{"role": "user", "content": "Hello"}],
        }
        res = sb.preflight(payload, path="/v1/chat/completions", mode="active")
        assert res.short_circuit is False
        assert res.forward_payload is payload
        stats = sb.supervisor.snapshot()
        assert stats["agent_loop"].errors == 1
        assert stats["noise_filter"].errors == 1


def test_cli_init_dry_run_apply_idempotent_rollback_and_guards(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    claude_cfg = home / ".claude" / "settings.json"
    claude_cfg.parent.mkdir(parents=True)
    orig_claude = json.dumps({"theme": "dark", "env": {"FOO": "bar"}}, indent=2)
    claude_cfg.write_text(orig_claude, encoding="utf-8")

    aider_cfg = home / ".aider.conf.yml"
    orig_aider = "# existing comment\nmodel: gpt-5\n"
    aider_cfg.write_text(orig_aider, encoding="utf-8")

    # Reject non-loopback proxy URLs
    with pytest.raises(ValueError, match="non-loopback"):
        apply_init("https://evil.example.com", home_dir=home, dry_run=True)

    # 1. Dry-run MUST NOT mutate or create any files
    dry = apply_init(
        "http://127.0.0.1:8000",
        tools=("claude_code", "aider", "codex"),
        home_dir=home,
        dry_run=True,
    )
    assert dry.dry_run is True
    assert claude_cfg.read_text(encoding="utf-8") == orig_claude
    assert not (home / ".codex" / "config.toml").exists()
    preview = format_init_preview(dry)
    assert "DRY RUN" in preview and "WOULD UPDATE" in preview

    # 2. Apply updates existing files with .revlim.bak backups & creates codex file
    applied = apply_init(
        "http://127.0.0.1:8000",
        tools=("claude_code", "aider", "codex"),
        home_dir=home,
        dry_run=False,
    )
    assert set(applied.applied_tools) == {"claude_code", "aider", "codex"}
    assert len(applied.backup_paths) == 2

    new_claude = json.loads(claude_cfg.read_text(encoding="utf-8"))
    assert new_claude["theme"] == "dark"
    assert new_claude["env"]["FOO"] == "bar"
    assert new_claude["env"]["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:8000"
    assert "# existing comment" in aider_cfg.read_text(encoding="utf-8")
    assert "openai-api-base: http://127.0.0.1:8000/v1" in aider_cfg.read_text(
        encoding="utf-8"
    )
    assert (home / ".codex" / "config.toml").exists()

    # 3. Re-running apply_init is strictly idempotent (zero duplicate writes)
    again = apply_init(
        "http://127.0.0.1:8000",
        tools=("claude_code", "aider", "codex"),
        home_dir=home,
        dry_run=False,
    )
    assert again.applied_tools == ()
    assert all(i.already_configured for i in again.items)

    # 4. Rollback restores exact pre-init bytes and removes newly created file
    rb = rollback_init(home_dir=home)
    assert len(rb.restored_files) == 2
    assert len(rb.removed_files) == 1
    assert claude_cfg.read_text(encoding="utf-8") == orig_claude
    assert aider_cfg.read_text(encoding="utf-8") == orig_aider
    assert not (home / ".codex" / "config.toml").exists()

    # 5. Malformed JSON is safely skipped without overwriting
    broken = home / ".config" / "opencode" / "opencode.json"
    broken.parent.mkdir(parents=True)
    broken.write_text("{broken json", encoding="utf-8")
    res_bad = apply_init(
        "http://127.0.0.1:8000",
        tools=("opencode",),
        home_dir=home,
        dry_run=False,
    )
    assert res_bad.applied_tools == ()
    assert res_bad.items[0].error is not None
    assert broken.read_text(encoding="utf-8") == "{broken json"


def test_seatbelt_preflight_sub_millisecond_latency_budget() -> None:
    payload = {
        "model": "claude-sonnet-4-6",
        "messages": [{"role": "user", "content": "Refactor module cleanly."}],
    }
    headers = {"x-revlim-session": "perf_run"}
    timings: list[float] = []
    with SeatbeltPipeline(SeatbeltConfig(default_mode="active")) as sb:
        for _ in range(500):
            t0 = time.perf_counter()
            sb.preflight(payload, path="/v1/chat/completions", headers=headers)
            timings.append((time.perf_counter() - t0) * 1000.0)
    med_ms = statistics.median(timings)
    assert med_ms < 1.0, f"Seatbelt preflight median too high: {med_ms:.3f} ms"

"""Milestone 1 adversarial tests for RevLim v2.0 Core Spine."""

from __future__ import annotations

import asyncio
import json
import math
import statistics
import threading
import time
from pathlib import Path

import pytest

from revlim.core.envelope import (
    NormalizedUsage,
    ProtocolKind,
    detect_protocol,
    normalize_request,
    parse_usage,
)
from revlim.core.pricing import ModelPrice, PricingCatalog
from revlim.core.receipts import ReceiptEvent, ReceiptLedger, format_cli_receipt
from revlim.core.sessions import SessionStore, derive_session_key
from revlim.core.supervisor import FailOpenSupervisor


def test_envelope_openai_chat_tools_and_cache_breakpoints() -> None:
    payload = {
        "model": "deepseek/deepseek-r1",
        "stream": True,
        "tools": [{"type": "function", "function": {"name": "edit_file"}}],
        "messages": [
            {"role": "system", "content": "You are a coding agent."},
            {"role": "user", "content": "Fix auth.py"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "edit_file",
                            "arguments": json.dumps({"file_path": "src/auth.py"}),
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_1",
                "content": (
                    "Traceback (most recent call last):\n"
                    "ValueError: bad token"
                ),
            },
        ],
    }
    env = normalize_request(payload, path="/v1/chat/completions")
    assert env.protocol == ProtocolKind.OPENAI_CHAT
    assert env.model == "deepseek/deepseek-r1"
    assert env.stream is True
    assert env.has_tools is True
    assert env.has_hosted_tools is False
    assert env.failover_eligible is True
    assert len(env.tool_calls) == 1
    assert env.tool_calls[0].target == "src/auth.py"
    assert len(env.tool_results) == 1
    assert env.tool_results[0].tool_name == "edit_file"
    assert env.tool_results[0].is_error is True
    assert env.tool_results[0].before_cache_breakpoint is False


def test_envelope_anthropic_cache_breakpoints_and_usage() -> None:
    payload = {
        "model": "claude-sonnet-4-6",
        "max_tokens": 1024,
        "system": [
            {
                "type": "text",
                "text": "Repo instructions",
                "cache_control": {"type": "ephemeral"},
            }
        ],
        "messages": [
            {"role": "user", "content": "Run pytest"},
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "tu_1",
                        "name": "bash",
                        "input": {"command": "pytest -q"},
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "tu_1",
                        "content": "3 failed",
                        "is_error": True,
                        "cache_control": {"type": "ephemeral"},
                    },
                    {
                        "type": "tool_result",
                        "tool_use_id": "tu_1",
                        "content": "new trailing output",
                    },
                ],
            },
        ],
    }
    env = normalize_request(payload, path="/v1/messages")
    assert env.protocol == ProtocolKind.ANTHROPIC_MESSAGES
    assert env.has_explicit_cache_control is True
    assert len(env.tool_results) == 2
    assert env.tool_results[0].before_cache_breakpoint is True
    assert env.tool_results[1].before_cache_breakpoint is False
    assert env.tool_results[0].is_error is True
    assert env.tool_results[1].is_error is False

    usage = parse_usage(
        {
            "input_tokens": 120,
            "output_tokens": 80,
            "cache_creation_input_tokens": 500,
            "cache_read_input_tokens": 4000,
        },
        ProtocolKind.ANTHROPIC_MESSAGES,
    )
    assert usage.input_tokens == 120
    assert usage.cached_read_tokens == 4000
    assert usage.cache_write_tokens == 500
    assert usage.total_tokens == 4700


def test_envelope_openai_responses_stateful_and_hosted_blocks_failover() -> None:
    stateful = {
        "model": "gpt-5",
        "previous_response_id": "resp_123",
        "input": "Continue",
    }
    env_s = normalize_request(stateful, path="/v1/responses")
    assert env_s.protocol == ProtocolKind.OPENAI_RESPONSES
    assert env_s.is_stateful_upstream is True
    assert env_s.failover_eligible is False

    hosted = {
        "model": "gpt-5",
        "store": False,
        "tools": [{"type": "web_search_preview"}],
        "input": [
            {
                "type": "function_call",
                "call_id": "fc_1",
                "name": "read_file",
                "arguments": json.dumps({"path": "README.md"}),
            },
            {
                "type": "function_call_output",
                "call_id": "fc_1",
                "output": "ok",
                "prompt_cache_breakpoint": {"type": "ephemeral"},
            },
        ],
    }
    env_h = normalize_request(hosted, path="/v1/responses")
    assert env_h.has_hosted_tools is True
    assert env_h.failover_eligible is False
    assert env_h.tool_results[0].before_cache_breakpoint is True
    detected = detect_protocol("/unknown", {"input": "hi"})
    assert detected == ProtocolKind.OPENAI_RESPONSES


def test_session_isolation_secret_safety_and_lru_ttl() -> None:
    env_a = normalize_request(
        {"model": "gpt-5", "messages": [{"role": "system", "content": "Agent A"}]}
    )
    env_b = normalize_request(
        {"model": "gpt-5", "messages": [{"role": "system", "content": "Agent B"}]}
    )
    secret_tok = "sk-or-v1-supersecret999999999999"
    sid_a = derive_session_key({"Authorization": f"Bearer {secret_tok}"}, env_a)
    sid_b = derive_session_key({"Authorization": f"Bearer {secret_tok}"}, env_b)
    assert sid_a != sid_b
    assert secret_tok not in sid_a
    assert "supersecret" not in sid_a

    explicit = derive_session_key({"X-RevLim-Session": "cursor tab #1!"}, env_a)
    assert explicit.startswith("sid:")
    assert "!" not in explicit

    store = SessionStore(max_sessions=2, ttl_ms=1000)
    s1 = store.get_or_create("s1", now_ms=100)
    s1.mark_tool_hash_immutable("abc123")
    store.get_or_create("s2", now_ms=200)
    store.get_or_create("s1", now_ms=300)  # touch s1 so s2 is LRU
    store.get_or_create("s3", now_ms=400)  # evicts s2
    assert store.get("s2", now_ms=450) is None
    s1_now = store.get("s1", now_ms=450)
    assert s1_now is not None
    assert "abc123" in s1_now.immutable_tool_result_hashes
    assert store.active_count(now_ms=2000) == 0


def test_pricing_protocol_cache_math_and_overrides(tmp_path: Path) -> None:
    cat = PricingCatalog()
    free_model = "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free"
    free_p, free_known = cat.resolve(free_model)
    assert free_known is True
    assert free_p.input_per_1m == 0.0 and free_p.output_per_1m == 0.0

    # OpenAI: input_tokens INCLUDES cached_read_tokens
    oa_usage = NormalizedUsage(
        input_tokens=10_000,
        output_tokens=1_000,
        cached_read_tokens=8_000,
    )
    oa_cost = cat.estimate_cost(
        "gpt-4o", oa_usage, protocol=ProtocolKind.OPENAI_CHAT
    )
    # 2k uncached @ $2.50 + 8k cached @ $1.25 + 1k out @ $10 = $0.025
    assert math.isclose(oa_cost.total_usd, 0.025, rel_tol=1e-6)

    # Anthropic: input_tokens EXCLUDES cache_read & cache_write
    an_usage = NormalizedUsage(
        input_tokens=1_000,
        output_tokens=1_000,
        cached_read_tokens=10_000,
        cache_write_tokens=2_000,
    )
    an_cost = cat.estimate_cost(
        "claude-sonnet-4-6",
        an_usage,
        protocol=ProtocolKind.ANTHROPIC_MESSAGES,
    )
    # (1k*3 + 10k*0.3 + 2k*3.75 + 1k*15) / 1e6 = 0.0285
    assert math.isclose(an_cost.total_usd, 0.0285, rel_tol=1e-6)

    ov_file = tmp_path / "prices.json"
    ov_file.write_text(
        json.dumps({"my-custom": {"input_per_1m": 5.0, "output_per_1m": 20.0}}),
        encoding="utf-8",
    )
    cat2 = PricingCatalog.from_json_file(ov_file)
    cp, cknown = cat2.resolve("org/my-custom-v2")
    assert cknown is True and cp.input_per_1m == 5.0

    with pytest.raises(ValueError, match="finite"):
        ModelPrice(math.nan, 1.0, 0.1, 1.0)


def test_receipt_ledger_wal_concurrency_and_cli_format(tmp_path: Path) -> None:
    db_file = tmp_path / "receipts.sqlite3"
    with ReceiptLedger(db_file) as ledger:
        errors: list[Exception] = []

        def worker(tid: int) -> None:
            try:
                for i in range(10):
                    ledger.record(
                        ReceiptEvent(
                            session_id=f"sess_{tid % 2}",
                            protocol="openai_chat",
                            model="claude-sonnet-4-6",
                            mode="shadow" if i % 2 == 0 else "active",
                            actual_usd=0.10,
                            saved_usd=0.05,
                            saved_tokens=500,
                            saved_ms=1200.0,
                            cached_read_tokens=1000 if i == 0 else 0,
                            loop_type="agent_doom" if i == 0 else "reasoning",
                            intervened=(i % 2 == 1),
                            shadow_would_intervene=(i % 2 == 0),
                            noise_chars_trimmed=2000,
                            ts_ms=1_000_000 + tid * 100 + i,
                        )
                    )
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(t,)) for t in range(4)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        assert not errors

        summary = ledger.summarize(window_label="today")
        assert summary.requests_total == 40
        assert summary.shadow_requests == 20
        assert summary.active_requests == 20
        assert math.isclose(summary.saved_usd, 1.0, rel_tol=1e-6)
        assert math.isclose(summary.shadow_would_save_usd, 1.0, rel_tol=1e-6)
        assert summary.agent_doom_loops_caught == 4
        assert summary.reasoning_loops_caught == 36
        assert summary.noise_chars_trimmed == 80_000

        txt = format_cli_receipt(summary)
        assert "RevLim Receipt (today)" in txt
        assert "agent_doom=4" in txt

        pruned = ledger.prune_older_than(1_000_200)
        assert pruned == 20

        with pytest.raises(ValueError, match="actual_usd"):
            ledger.record(
                ReceiptEvent(
                    session_id="s",
                    protocol="openai_chat",
                    model="m",
                    mode="shadow",
                    actual_usd=math.inf,
                )
            )


def test_fail_open_supervisor_circuit_breaker_and_scrubbing() -> None:
    sup = FailOpenSupervisor(max_consecutive_errors=2, cooldown_ms=50)

    def boom() -> str:
        raise RuntimeError(
            "failed with sk-or-v1-abc123456789012345678901234567890"
        )

    r1 = sup.run_sync("noise_filter", boom, default="passthrough")
    assert r1.ok is False and r1.value == "passthrough" and r1.circuit_open is False
    assert "abc1234567890" not in (r1.error_message or "")

    r2 = sup.run_sync("noise_filter", boom, default="passthrough")
    assert r2.ok is False and r2.circuit_open is False

    called = False

    def should_not_run() -> str:
        nonlocal called
        called = True
        return "ran"

    r3 = sup.run_sync("noise_filter", should_not_run, default="passthrough")
    assert r3.ok is False and r3.circuit_open is True and called is False

    time.sleep(0.06)
    r4 = sup.run_sync("noise_filter", lambda: "recovered", default="passthrough")
    assert r4.ok is True and r4.value == "recovered"

    async def async_boom() -> int:
        raise ValueError("bad")

    r_async = asyncio.run(sup.run_async("async_mod", async_boom, default=7))
    assert r_async.ok is False and r_async.value == 7
    assert sup.snapshot()["noise_filter"].circuit_opens == 1


def test_core_spine_sub_millisecond_latency_budget() -> None:
    payload = {
        "model": "claude-sonnet-4-6",
        "stream": True,
        "messages": [
            {"role": "system", "content": "You are a helpful coding assistant."},
            {"role": "user", "content": "Refactor module X cleanly."},
        ],
    }
    headers = {"x-api-key": "sk-ant-test-key", "user-agent": "claude-code/2.0"}
    store = SessionStore()
    timings_ms: list[float] = []
    for _ in range(500):
        t0 = time.perf_counter()
        env = normalize_request(payload, path="/v1/messages")
        sid = derive_session_key(headers, env)
        store.get_or_create(sid)
        timings_ms.append((time.perf_counter() - t0) * 1000.0)
    med_ms = statistics.median(timings_ms)
    assert med_ms < 1.0, f"Core spine median latency too high: {med_ms:.3f} ms"

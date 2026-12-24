"""Milestone 4 adversarial & prefix-immutability tests for Layer 3 context."""

from __future__ import annotations

import hashlib
import json
import statistics
import time
from pathlib import Path
from typing import Any

import pytest

from revlim.context import (
    CacheBustReason,
    CacheHealthMonitor,
    NoiseFilter,
    NoiseFilterConfig,
    SpillStore,
)
from revlim.core.envelope import (
    NormalizedUsage,
    ProtocolKind,
    normalize_request,
)
from revlim.core.sessions import SessionStore


def _make_big_pytest_log() -> str:
    lines = ["=== pytest session starts ===", "platform win32 -- Python 3.13"]
    for i in range(180):
        lines.append(f"tests/test_mod_{i:03d}.py::test_ok_{i:03d} PASSED [ 50%]")
    lines.append("Traceback (most recent call last):")
    lines.append('  File "src/auth.py", line 88, in verify_token')
    lines.append("AssertionError: expired jwt signature")
    for i in range(180, 340):
        lines.append(f"tests/test_mod_{i:03d}.py::test_ok_{i:03d} PASSED [ 99%]")
    lines.append("=== 1 failed, 339 passed in 4.12s ===")
    return "\n".join(lines)


def _anthropic_payload(
    *,
    tool_outputs: list[tuple[str, str, str, bool]],
    system_text: str = "You are a coding assistant.",
) -> dict[str, Any]:
    msgs: list[dict[str, Any]] = [{"role": "user", "content": "Run tests."}]
    for cid, name, text, has_cc in tool_outputs:
        tool_target = "package-lock.json" if name == "read" else "cmd"
        msgs.append(
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": cid,
                        "name": name,
                        "input": {"path": tool_target},
                    }
                ],
            }
        )
        blk: dict[str, Any] = {
            "type": "tool_result",
            "tool_use_id": cid,
            "content": text,
        }
        if has_cc:
            blk["cache_control"] = {"type": "ephemeral"}
        msgs.append({"role": "user", "content": [blk]})
    return {
        "model": "claude-sonnet-4-6",
        "max_tokens": 1024,
        "system": system_text,
        "messages": msgs,
    }


def test_cryptographic_prefix_immutability_across_replays_and_cache_bp(
    tmp_path: Path,
) -> None:
    spill = SpillStore(tmp_path / "spills", max_files=5)
    nf = NoiseFilter(NoiseFilterConfig(), spill_store=spill)
    store = SessionStore()
    sess = store.get_or_create("claude_code_1")

    big_log = _make_big_pytest_log()
    assert len(big_log) > 15_000

    # Turn 1: big_log arrives fresh (no cache breakpoint on it yet) -> trimmed
    p1 = _anthropic_payload(tool_outputs=[("t1", "bash", big_log, False)])
    env1 = normalize_request(p1, path="/v1/messages")
    r1 = nf.apply(p1, env1, session=sess, shadow_mode=False)
    assert r1.modified is True
    assert r1.blocks_trimmed == 1
    assert r1.chars_saved > 10_000
    # Caller's original dict must NEVER be mutated in place
    assert p1["messages"][2]["content"][0]["content"] == big_log

    trimmed_t1_text = r1.payload["messages"][2]["content"][0]["content"]
    assert "AssertionError: expired jwt signature" in trimmed_t1_text
    assert "=== 1 failed, 339 passed in 4.12s ===" in trimmed_t1_text
    sha16 = r1.summaries[0].content_sha16
    assert spill.read(sha16) == big_log

    # Turn 2: stateless client replays raw big_log AND moves cache_control ONTO t1!
    # Prefix bytes for t1 MUST remain cryptographically identical to Turn 1.
    p2 = _anthropic_payload(
        tool_outputs=[
            ("t1", "bash", big_log, True),
            ("t2", "read", "x" * 12_000, False),
        ]
    )
    env2 = normalize_request(p2, path="/v1/messages")
    r2 = nf.apply(p2, env2, session=sess, shadow_mode=False)
    assert r2.modified is True
    assert r2.blocks_trimmed == 2

    replayed_t1_text = r2.payload["messages"][2]["content"][0]["content"]
    h1 = hashlib.sha256(trimmed_t1_text.encode("utf-8")).hexdigest()
    h2 = hashlib.sha256(replayed_t1_text.encode("utf-8")).hexdigest()
    assert h1 == h2, "Prefix hash drifted across replay when cache_control moved!"


def test_shadow_to_active_flip_and_existing_breakpoint_never_bust_cache() -> None:
    nf = NoiseFilter()
    store = SessionStore()
    sess = store.get_or_create("shadow_flip_sess")

    big_a = _make_big_pytest_log()
    big_b = json.dumps({"items": [{"id": i, "val": "v" * 80} for i in range(120)]})

    # Turn 1 runs in SHADOW mode -> big_a sent raw upstream, marked immutable
    p1 = _anthropic_payload(tool_outputs=[("s1", "bash", big_a, False)])
    r1 = nf.apply(
        p1,
        normalize_request(p1, path="/v1/messages"),
        session=sess,
        shadow_mode=True,
    )
    assert r1.modified is False
    assert r1.blocks_would_trim == 1
    assert r1.shadow_chars_would_save > 10_000

    # Turn 2 flips to ACTIVE mode -> big_a MUST stay untouched, big_b gets trimmed
    p2 = _anthropic_payload(
        tool_outputs=[
            ("s1", "bash", big_a, False),
            ("s2", "bash", big_b, False),
        ]
    )
    r2 = nf.apply(
        p2,
        normalize_request(p2, path="/v1/messages"),
        session=sess,
        shadow_mode=False,
    )
    assert r2.modified is True
    assert r2.blocks_skipped_cache_guard == 1
    assert r2.blocks_trimmed == 1
    assert r2.payload["messages"][2]["content"][0]["content"] == big_a
    trimmed_b = r2.payload["messages"][4]["content"][0]["content"]
    assert "JSON object" in trimmed_b
    assert len(trimmed_b) < len(big_b)

    # First-seen block behind cache_control is NEVER trimmed
    sess_bp = store.get_or_create("bp_first_seen")
    p_bp = _anthropic_payload(tool_outputs=[("bp1", "bash", big_a, True)])
    r_bp = nf.apply(
        p_bp,
        normalize_request(p_bp, path="/v1/messages"),
        session=sess_bp,
        shadow_mode=False,
    )
    assert r_bp.modified is False
    assert r_bp.blocks_skipped_cache_guard == 1


def test_openai_chat_responses_and_spill_path_traversal_guard(
    tmp_path: Path,
) -> None:
    spill = SpillStore(tmp_path / "spills", max_files=2)
    assert spill.read("../../etc/passwd") is None
    with pytest.raises(ValueError, match="Invalid spill id"):
        spill.write("../escape", "bad")

    nf = NoiseFilter(spill_store=spill)
    big_log = _make_big_pytest_log()

    # OpenAI Chat Completions
    chat_p = {
        "model": "gpt-5",
        "messages": [
            {"role": "user", "content": "run"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "oc1",
                        "type": "function",
                        "function": {"name": "bash", "arguments": '{"cmd":"pytest"}'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "oc1", "content": big_log},
        ],
    }
    r_chat = nf.apply(
        chat_p, normalize_request(chat_p, path="/v1/chat/completions")
    )
    assert r_chat.modified is True
    assert len(r_chat.payload["messages"][2]["content"]) < 3400

    # OpenAI Responses
    resp_p = {
        "model": "gpt-5",
        "store": False,
        "input": [
            {
                "type": "function_call",
                "call_id": "rc1",
                "name": "read_file",
                "arguments": '{"path":"package-lock.json"}',
            },
            {
                "type": "function_call_output",
                "call_id": "rc1",
                "output": "a" * 10_000,
            },
        ],
    }
    r_resp = nf.apply(resp_p, normalize_request(resp_p, path="/v1/responses"))
    assert r_resp.modified is True
    assert "lockfile_or_bundle" in r_resp.payload["input"][1]["output"]


def test_cache_health_monitor_detects_system_drift_and_prefix_bust() -> None:
    mon = CacheHealthMonitor()
    store = SessionStore()
    sess = store.get_or_create("cache_sess")

    # Turn 1: Healthy warm cache read on Anthropic (10K cached, 500 fresh)
    p1 = _anthropic_payload(
        tool_outputs=[("c1", "bash", "ok", True)],
        system_text="Static system prompt",
    )
    env1 = normalize_request(p1, path="/v1/messages")
    rep1 = mon.observe(
        env1,
        NormalizedUsage(
            input_tokens=500,
            output_tokens=200,
            cached_read_tokens=10_000,
            cache_write_tokens=0,
        ),
        session=sess,
    )
    assert rep1.cache_busted is False
    assert rep1.hit_ratio > 0.90

    # Turn 2: Dynamic timestamp added to system prompt -> cache collapses!
    p2 = _anthropic_payload(
        tool_outputs=[("c1", "bash", "ok", True), ("c2", "bash", "ok2", False)],
        system_text="Static system prompt | now=2026-12-22T18:18:01Z",
    )
    env2 = normalize_request(p2, path="/v1/messages")
    rep2 = mon.observe(
        env2,
        NormalizedUsage(
            input_tokens=500,
            output_tokens=200,
            cached_read_tokens=0,
            cache_write_tokens=11_000,
        ),
        session=sess,
    )
    assert rep2.cache_busted is True
    assert rep2.bust_reason == CacheBustReason.SYSTEM_PROMPT_DRIFT
    assert rep2.lost_cached_tokens == 10_000
    assert rep2.estimated_bust_cost_usd > 0.0
    assert "system prompt changed" in rep2.warning_message

    # OpenAI prefix bust (same system prompt, cached tokens drop sharply)
    sess_oa = store.get_or_create("oa_cache")
    oa_p1 = {
        "model": "gpt-4o",
        "messages": [
            {"role": "system", "content": "Stable sys"},
            {"role": "user", "content": "A" * 2000},
        ],
    }
    oa_env1 = normalize_request(oa_p1, path="/v1/chat/completions")
    assert oa_env1.protocol == ProtocolKind.OPENAI_CHAT
    mon.observe(
        oa_env1,
        NormalizedUsage(
            input_tokens=8000, output_tokens=100, cached_read_tokens=6000
        ),
        session=sess_oa,
    )
    oa_p2 = {
        "model": "gpt-4o",
        "messages": [
            {"role": "system", "content": "Stable sys"},
            {"role": "user", "content": "A" * 2000},
            {"role": "user", "content": "B" * 500},
        ],
    }
    rep_oa2 = mon.observe(
        normalize_request(oa_p2, path="/v1/chat/completions"),
        NormalizedUsage(
            input_tokens=8500, output_tokens=100, cached_read_tokens=500
        ),
        session=sess_oa,
    )
    assert rep_oa2.cache_busted is True
    assert rep_oa2.bust_reason == CacheBustReason.PREFIX_MUTATION_OR_TTL


def test_layer3_sub_millisecond_latency_budget() -> None:
    nf = NoiseFilter()
    mon = CacheHealthMonitor()
    store = SessionStore()
    sess = store.get_or_create("perf_sess")
    big_log = _make_big_pytest_log()
    payload = _anthropic_payload(tool_outputs=[("p1", "bash", big_log, False)])
    env = normalize_request(payload, path="/v1/messages")
    usage = NormalizedUsage(
        input_tokens=400, output_tokens=80, cached_read_tokens=4000
    )

    timings: list[float] = []
    for _ in range(500):
        t0 = time.perf_counter()
        nf.apply(payload, env, session=sess, shadow_mode=False)
        mon.observe(env, usage, session=sess)
        timings.append((time.perf_counter() - t0) * 1000.0)
    med_ms = statistics.median(timings)
    assert med_ms < 1.0, f"Layer 3 median latency too high: {med_ms:.3f} ms"

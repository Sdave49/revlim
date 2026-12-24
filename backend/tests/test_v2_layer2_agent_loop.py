"""Milestone 3 adversarial & chaos tests for Layer 2 Agent Doom-Loop Breaker."""

from __future__ import annotations

import json
import random
import statistics
import time
from typing import Any

from revlim.core.envelope import ProtocolKind, normalize_request
from revlim.core.sessions import SessionStore
from revlim.detector import (
    AgentLoopConfig,
    AgentLoopDetector,
    AgentLoopKind,
    build_circuit_breaker_response,
    extract_failure_count,
    fingerprint_error,
)


def _openai_chat_from_pairs(
    pairs: list[tuple[str, str, dict[str, Any], str]],
    *,
    model: str = "gpt-5",
) -> dict[str, Any]:
    msgs: list[dict[str, Any]] = [
        {"role": "system", "content": "You are a coding agent."},
        {"role": "user", "content": "Fix failing unit tests."},
    ]
    for cid, name, args, result in pairs:
        msgs.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": cid,
                        "type": "function",
                        "function": {
                            "name": name,
                            "arguments": json.dumps(args, sort_keys=True),
                        },
                    }
                ],
            }
        )
        msgs.append(
            {
                "role": "tool",
                "tool_call_id": cid,
                "content": result,
            }
        )
    return {"model": model, "messages": msgs}


def _anthropic_from_pairs(
    pairs: list[tuple[str, str, dict[str, Any], str]],
    *,
    model: str = "claude-sonnet-4-6",
) -> dict[str, Any]:
    msgs: list[dict[str, Any]] = [{"role": "user", "content": "Fix tests."}]
    for cid, name, args, result in pairs:
        msgs.append(
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": cid,
                        "name": name,
                        "input": args,
                    }
                ],
            }
        )
        msgs.append(
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": cid,
                        "content": result,
                        "is_error": "failed" in result.lower()
                        or "error" in result.lower(),
                    }
                ],
            }
        )
    return {
        "model": model,
        "max_tokens": 1024,
        "system": "Coding agent.",
        "messages": msgs,
    }


def _responses_from_pairs(
    pairs: list[tuple[str, str, dict[str, Any], str]],
    *,
    model: str = "gpt-5",
) -> dict[str, Any]:
    items: list[dict[str, Any]] = [{"role": "user", "content": "Fix tests."}]
    for cid, name, args, result in pairs:
        items.append(
            {
                "type": "function_call",
                "call_id": cid,
                "name": name,
                "arguments": json.dumps(args, sort_keys=True),
            }
        )
        items.append(
            {
                "type": "function_call_output",
                "call_id": cid,
                "output": result,
            }
        )
    return {"model": model, "store": False, "input": items}


def test_error_fingerprint_noise_immunity_and_failure_counts() -> None:
    err1 = (
        "\x1b[31m2026-12-22 18:01:12 FAILED tests/test_auth.py:42\x1b[0m\n"
        "AssertionError: token mismatch at 0x7f9a00112233 pid=1001 in 0.42s\n"
        "3 failed, 12 passed"
    )
    err2 = (
        "2026-12-22 18:02:55 FAILED tests/test_auth.py:47\n"
        "AssertionError: token mismatch at 0x7f9a99887766 pid=9982 in 1.19s\n"
        "3 failed, 12 passed"
    )
    assert fingerprint_error(err1) == fingerprint_error(err2)
    assert extract_failure_count(err1) == 3
    assert extract_failure_count("Found 7 errors in src/app.ts") == 7
    assert extract_failure_count("All checks passed!") is None

    # Envelope error classifier: 0 failed is clean; 3 failed is an error
    ok_env = normalize_request(
        _openai_chat_from_pairs(
            [("z1", "bash", {"command": "pytest"}, "0 failed, 15 passed")]
        )
    )
    bad_env = normalize_request(
        _openai_chat_from_pairs(
            [("z2", "bash", {"command": "pytest"}, "3 failed, 12 passed")]
        )
    )
    assert ok_env.tool_results[0].is_error is False
    assert bad_env.tool_results[0].is_error is True


def test_identical_error_repeat_across_all_three_protocols() -> None:
    pairs = [
        (
            "c1",
            "bash",
            {"command": "pytest tests/test_auth.py"},
            "2026-12-22 18:01:01 AssertionError: invalid sig 0x1111\n2 failed",
        ),
        (
            "c2",
            "edit_file",
            {"file_path": "src/auth.py", "patch": "try 1"},
            "ok",
        ),
        (
            "c3",
            "bash",
            {"command": "pytest tests/test_auth.py"},
            "2026-12-22 18:01:15 AssertionError: invalid sig 0x2222\n2 failed",
        ),
        (
            "c4",
            "edit_file",
            {"file_path": "src/auth.py", "patch": "try 2"},
            "ok",
        ),
        (
            "c5",
            "bash",
            {"command": "pytest tests/test_auth.py"},
            "2026-12-22 18:01:30 AssertionError: invalid sig 0x3333\n2 failed",
        ),
    ]
    det = AgentLoopDetector()

    for path, builder, expected_proto in (
        ("/v1/chat/completions", _openai_chat_from_pairs, ProtocolKind.OPENAI_CHAT),
        ("/v1/messages", _anthropic_from_pairs, ProtocolKind.ANTHROPIC_MESSAGES),
        ("/v1/responses", _responses_from_pairs, ProtocolKind.OPENAI_RESPONSES),
    ):
        env = normalize_request(builder(pairs), path=path)
        assert env.protocol == expected_proto
        dec = det.evaluate(env)
        assert dec.should_break is True
        assert dec.kind == AgentLoopKind.IDENTICAL_ERROR_REPEAT
        assert dec.strike_count == 3
        resp = build_circuit_breaker_response(dec, env)
        assert resp["revlim_intervention"]["kind"] == "identical_error_repeat"


def test_action_oscillation_flip_flop_caught() -> None:
    pairs = [
        ("c1", "edit_file", {"file_path": "src/api.py", "diff": "A"}, "ok"),
        ("c2", "bash", {"command": "pytest"}, "TypeError: expected str\n1 failed"),
        ("c3", "edit_file", {"file_path": "src/api.py", "diff": "B"}, "ok"),
        ("c4", "bash", {"command": "pytest"}, "ValueError: bad json\n1 failed"),
        ("c5", "edit_file", {"file_path": "src/api.py", "diff": "A"}, "ok"),
        ("c6", "bash", {"command": "pytest"}, "TypeError: expected str\n1 failed"),
        ("c7", "edit_file", {"file_path": "src/api.py", "diff": "B"}, "ok"),
        ("c8", "bash", {"command": "pytest"}, "ValueError: bad json\n1 failed"),
    ]
    env = normalize_request(
        _openai_chat_from_pairs(pairs), path="/v1/chat/completions"
    )
    dec = AgentLoopDetector().evaluate(env)
    assert dec.should_break is True
    assert dec.kind == AgentLoopKind.ACTION_OSCILLATION


def test_exact_read_spin_and_edit_fail_churn() -> None:
    # 1. Read-only exact spin (4 identical reads of same file)
    read_pairs = [
        (f"r{i}", "read_file", {"file_path": "config.toml"}, "port = 8000")
        for i in range(4)
    ]
    env_r = normalize_request(
        _openai_chat_from_pairs(read_pairs), path="/v1/chat/completions"
    )
    dec_r = AgentLoopDetector().evaluate(env_r)
    assert dec_r.should_break is True
    assert dec_r.kind == AgentLoopKind.EXACT_TOOL_REPEAT

    # 2. Edit churn: 4 distinct patches on auth.py, distinct errors, stuck at 3+ failed
    churn_pairs = [
        ("e1", "edit_file", {"file_path": "auth.py", "v": 1}, "ok"),
        ("t1", "bash", {"command": "pytest"}, "Error alpha\n3 failed"),
        ("e2", "edit_file", {"file_path": "auth.py", "v": 2}, "ok"),
        ("t2", "bash", {"command": "pytest"}, "Error beta\n3 failed"),
        ("e3", "edit_file", {"file_path": "auth.py", "v": 3}, "ok"),
        ("t3", "bash", {"command": "pytest"}, "Error gamma\n3 failed"),
        ("e4", "edit_file", {"file_path": "auth.py", "v": 4}, "ok"),
        ("t4", "bash", {"command": "pytest"}, "Error delta\n4 failed"),
    ]
    env_c = normalize_request(
        _openai_chat_from_pairs(churn_pairs), path="/v1/chat/completions"
    )
    dec_c = AgentLoopDetector().evaluate(env_c)
    assert dec_c.should_break is True
    assert dec_c.kind == AgentLoopKind.EDIT_FAIL_CHURN


def test_progress_immunity_stall_recovery_and_replay_dedup() -> None:
    det = AgentLoopDetector()
    store = SessionStore()
    sess = store.get_or_create("dev_session")

    # Strictly shrinking pytest failure counts: 8 -> 5 -> 2 -> 1
    progressive_pairs: list[tuple[str, str, dict[str, Any], str]] = []
    for idx, fail_n in enumerate((8, 5, 2, 1), 1):
        progressive_pairs.append(
            (f"pe{idx}", "edit_file", {"file_path": "core.py", "v": idx}, "ok")
        )
        progressive_pairs.append(
            (
                f"pt{idx}",
                "bash",
                {"command": "pytest"},
                f"AssertionError: mismatch\n{fail_n} failed",
            )
        )
        env = normalize_request(
            _openai_chat_from_pairs(progressive_pairs),
            path="/v1/chat/completions",
        )
        dec = det.evaluate(env, session=sess)
        assert dec.should_break is False, f"False positive at fail_n={fail_n}"

    # Brief early stall followed by clear recovery (5 -> 5 -> 3 -> 2) stays immune
    recovery_pairs: list[tuple[str, str, dict[str, Any], str]] = []
    for idx, fail_n in enumerate((5, 5, 3, 2), 1):
        recovery_pairs.append(
            (f"re{idx}", "edit_file", {"file_path": "core.py", "v": idx}, "ok")
        )
        recovery_pairs.append(
            (
                f"rt{idx}",
                "bash",
                {"command": "pytest"},
                f"Failure case {idx}\n{fail_n} failed",
            )
        )
    env_rec = normalize_request(_openai_chat_from_pairs(recovery_pairs))
    assert det.evaluate(env_rec).should_break is False

    # Verify a single repeated failure replayed across turns is NOT double-counted
    sess2 = store.get_or_create("dedup_session")
    one_fail = [
        ("u1", "bash", {"command": "pytest"}, "ValueError: x\n1 failed"),
    ]
    for _ in range(5):
        env_rep = normalize_request(
            _openai_chat_from_pairs(one_fail), path="/v1/chat/completions"
        )
        assert det.evaluate(env_rep, session=sess2).should_break is False


def test_secret_scrubbing_and_concurrent_session_isolation() -> None:
    store = SessionStore()
    s_loop = store.get_or_create("agent_a")
    s_clean = store.get_or_create("agent_b")
    det = AgentLoopDetector()

    secret = "sk-or-v1-deadbeef1234567890abcdef1234567890"
    loop_pairs = [
        (
            f"x{i}",
            "bash",
            {"command": f"curl -H {secret} http://localhost"},
            f"Error: auth rejected for {secret}\n1 failed",
        )
        for i in range(3)
    ]
    clean_pairs = [
        ("y1", "read_file", {"file_path": "a.py"}, "print(1)"),
        ("y2", "read_file", {"file_path": "b.py"}, "print(2)"),
    ]
    dec_a = det.evaluate(
        normalize_request(_openai_chat_from_pairs(loop_pairs)), session=s_loop
    )
    dec_b = det.evaluate(
        normalize_request(_openai_chat_from_pairs(clean_pairs)), session=s_clean
    )
    assert dec_a.should_break is True
    assert secret not in dec_a.nudge_text
    assert dec_b.should_break is False


def test_chaos_simulation_120_randomized_agent_sessions_and_latency() -> None:
    rng = random.Random(20261222)
    det = AgentLoopDetector(AgentLoopConfig())

    false_positives = 0
    missed_loops = 0

    # 60 randomized healthy sessions (progressing fixes + multi-file refactors)
    for sid in range(60):
        pairs: list[tuple[str, str, dict[str, Any], str]] = []
        if sid % 2 == 0:
            for step in range(rng.randint(4, 10)):
                fname = f"src/mod_{sid}_{step}.py"
                pairs.append((f"r{step}", "read_file", {"file_path": fname}, "code"))
                pairs.append(
                    (f"e{step}", "edit_file", {"file_path": fname, "v": step}, "ok")
                )
            pairs.append(("t_ok", "bash", {"command": "pytest"}, "20 passed"))
        else:
            counts = sorted(rng.sample(range(1, 15), 4), reverse=True)
            for idx, cnt in enumerate(counts):
                pairs.append(
                    (f"e{idx}", "edit_file", {"file_path": "app.py", "v": idx}, "ok")
                )
                pairs.append(
                    (
                        f"t{idx}",
                        "bash",
                        {"command": "pytest"},
                        f"AssertionError: case {idx}\n{cnt} failed",
                    )
                )
        env = normalize_request(_openai_chat_from_pairs(pairs))
        if det.evaluate(env).should_break:
            false_positives += 1

    # 60 randomized doom-loop sessions across all 4 failure modes
    for sid in range(60):
        mode = sid % 4
        pairs = []
        if mode == 0:
            for k in range(3):
                pairs.append(
                    (
                        f"e{k}",
                        "bash",
                        {"command": "pytest -q"},
                        f"2026-12-22 18:0{k}:00 KeyError: 'tok' 0x{1000 + k}\n2 failed",
                    )
                )
        elif mode == 1:
            for k in range(4):
                patch = "A" if k % 2 == 0 else "B"
                err = "TypeError: x" if k % 2 == 0 else "ValueError: y"
                pairs.append(
                    (f"m{k}", "edit_file", {"file_path": "svc.py", "p": patch}, "ok")
                )
                pairs.append(
                    (f"t{k}", "bash", {"command": "pytest"}, f"{err}\n1 failed")
                )
        elif mode == 2:
            for k in range(4):
                pairs.append(
                    (f"q{k}", "read_file", {"file_path": "settings.json"}, "{}")
                )
        else:
            for k in range(4):
                pairs.append(
                    (f"c{k}", "edit_file", {"file_path": "worker.py", "v": k}, "ok")
                )
                pairs.append(
                    (
                        f"f{k}",
                        "bash",
                        {"command": "pytest"},
                        f"Error variant {k}\n5 failed",
                    )
                )
        env = normalize_request(_openai_chat_from_pairs(pairs))
        if not det.evaluate(env).should_break:
            missed_loops += 1

    assert false_positives == 0, f"Chaos sim had {false_positives} false positives"
    assert missed_loops == 0, f"Chaos sim missed {missed_loops} doom loops"

    # Sub-millisecond latency budget on a 24-step agent history (500 runs)
    heavy_pairs = [
        (f"h{i}", "edit_file", {"file_path": f"f{i}.py", "v": i}, "ok")
        for i in range(24)
    ]
    heavy_env = normalize_request(_openai_chat_from_pairs(heavy_pairs))
    timings: list[float] = []
    for _ in range(500):
        t0 = time.perf_counter()
        det.evaluate(heavy_env)
        timings.append((time.perf_counter() - t0) * 1000.0)
    med_ms = statistics.median(timings)
    assert med_ms < 1.0, f"AgentLoopDetector median latency too high: {med_ms:.3f} ms"

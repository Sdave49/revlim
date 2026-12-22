"""Milestone 5 adversarial tests for Layer 4 spend kill-switch & failover."""

from __future__ import annotations

import asyncio
import math
import statistics
import time
from pathlib import Path

import pytest

from revlim.core.envelope import ProtocolKind, normalize_request
from revlim.core.receipts import ReceiptEvent, ReceiptLedger
from revlim.core.sessions import SessionStore
from revlim.routing import (
    AttemptResponse,
    BudgetScope,
    FailoverConfig,
    FailoverRouter,
    FailoverTarget,
    MidStreamError,
    SpendConfig,
    SpendGuard,
    build_budget_exceeded_response,
)


def _chat_env(model: str = "claude-sonnet-4-6", chars: int = 4000):
    return normalize_request(
        {
            "model": model,
            "stream": True,
            "messages": [{"role": "user", "content": "x" * chars}],
        },
        path="/v1/chat/completions",
    )


def test_spend_guard_caps_shadow_mode_free_bypass_and_rolling_windows() -> None:
    guard = SpendGuard(
        SpendConfig(
            session_cap_usd=1.00,
            hourly_cap_usd=2.00,
            daily_cap_usd=5.00,
            warn_ratio=0.80,
        )
    )
    store = SessionStore()
    sess_a = store.get_or_create("sess_a")
    sess_b = store.get_or_create("sess_b")
    t0 = 10_000_000_000

    env_paid = _chat_env("claude-sonnet-4-6", chars=4000)

    # Spend $0.85 on sess_a -> allowed with soft warning (>=80%)
    guard.record_spend("sess_a", 0.85, session=sess_a, now_ms=t0)
    d1 = guard.check_request(
        env_paid, session_id="sess_a", session=sess_a, now_ms=t0 + 100
    )
    assert d1.allowed is True and d1.blocked is False
    assert d1.warning_scope == BudgetScope.SESSION

    # Spend another $0.20 on sess_a ($1.05 > $1.00) -> blocked in active mode
    guard.record_spend("sess_a", 0.20, session=sess_a, now_ms=t0 + 200)
    d_act = guard.check_request(
        env_paid,
        session_id="sess_a",
        session=sess_a,
        shadow_mode=False,
        now_ms=t0 + 300,
    )
    assert d_act.allowed is False and d_act.blocked is True
    assert d_act.exceeded_scope == BudgetScope.SESSION
    code, body = build_budget_exceeded_response(d_act, env_paid)
    assert code == 429 and body["error"]["code"] == "budget_cap_exceeded"

    # Anthropic error shape check
    an_env = normalize_request(
        {
            "model": "claude-sonnet-4-6",
            "max_tokens": 256,
            "messages": [{"role": "user", "content": "hi"}],
        },
        path="/v1/messages",
    )
    code_an, body_an = build_budget_exceeded_response(d_act, an_env)
    assert code_an == 429 and body_an["error"]["type"] == "rate_limit_error"

    # Shadow mode NEVER blocks even when capped, but marks would_block=True
    d_sh = guard.check_request(
        env_paid,
        session_id="sess_a",
        session=sess_a,
        shadow_mode=True,
        now_ms=t0 + 300,
    )
    assert d_sh.allowed is True and d_sh.blocked is False
    assert d_sh.would_block is True

    # Free/local model bypasses paid spend cap so local fallback keeps working
    d_free = guard.check_request(
        _chat_env("ollama/qwen3:14b"),
        session_id="sess_a",
        session=sess_a,
        shadow_mode=False,
        now_ms=t0 + 300,
    )
    assert d_free.allowed is True and d_free.reason == "free_model_bypass"

    # sess_b pushes hourly spend over $2.00 -> blocked on HOURLY scope
    guard.record_spend("sess_b", 0.96, session=sess_b, now_ms=t0 + 400)
    d_hr = guard.check_request(
        env_paid, session_id="sess_b", session=sess_b, now_ms=t0 + 500
    )
    assert d_hr.blocked is True and d_hr.exceeded_scope == BudgetScope.HOURLY

    # 61 minutes later, hourly window clears while daily spend remains ($2.01)
    t_later = t0 + 3_660_000
    d_clear = guard.check_request(
        env_paid, session_id="sess_b", session=sess_b, now_ms=t_later
    )
    assert d_clear.allowed is True and math.isclose(
        d_clear.daily_usd, 2.01, rel_tol=1e-6
    )

    with pytest.raises(ValueError, match="session_cap_usd"):
        SpendConfig(session_cap_usd=-1.0)


def test_spend_guard_seeds_accurately_from_sqlite_receipt_ledger(
    tmp_path: Path,
) -> None:
    now_ms = 20_000_000_000
    db_file = tmp_path / "receipts.sqlite3"
    with ReceiptLedger(db_file) as ledger:
        # 1 event 3 hours ago ($1.50), 1 event 10 minutes ago ($0.75)
        ledger.record(
            ReceiptEvent(
                session_id="old",
                protocol="openai_chat",
                model="gpt-5",
                mode="active",
                actual_usd=1.50,
                ts_ms=now_ms - 3 * 3_600_000,
            )
        )
        ledger.record(
            ReceiptEvent(
                session_id="recent",
                protocol="openai_chat",
                model="gpt-5",
                mode="active",
                actual_usd=0.75,
                ts_ms=now_ms - 600_000,
            )
        )
        guard = SpendGuard(SpendConfig(hourly_cap_usd=1.00, daily_cap_usd=2.00))
        snap = guard.seed_from_ledger(ledger, now_ms=now_ms)
        assert math.isclose(snap.hourly_usd, 0.75, rel_tol=1e-6)
        assert math.isclose(snap.daily_usd, 2.25, rel_tol=1e-6)

        dec = guard.check_request(
            _chat_env("gpt-5"), session_id="fresh", now_ms=now_ms
        )
        assert dec.blocked is True and dec.exceeded_scope == BudgetScope.DAILY


def test_failover_chain_429_503_cooldown_and_model_mapping() -> None:
    targets = [
        FailoverTarget(
            name="openrouter",
            base_url="https://openrouter.ai/api/v1",
            priority=1,
            cooldown_base_ms=10_000,
        ),
        FailoverTarget(
            name="nvidia_nim",
            base_url="https://integrate.api.nvidia.com/v1",
            model_map={"deepseek/deepseek-r1": "deepseek-ai/deepseek-r1"},
            priority=2,
            cooldown_base_ms=10_000,
        ),
        FailoverTarget(
            name="ollama_local",
            base_url="http://127.0.0.1:11434/v1",
            default_model="qwen3:14b",
            priority=3,
            is_local=True,
        ),
    ]
    router = FailoverRouter(targets, config=FailoverConfig(max_attempts=3))
    env = _chat_env("deepseek/deepseek-r1")
    secret = "sk-or-v1-secretkey12345678901234567890"
    seen: list[tuple[str, str]] = []

    async def attempt(
        tgt: FailoverTarget, model: str
    ) -> AttemptResponse[str]:
        seen.append((tgt.name, model))
        if tgt.name == "openrouter":
            return AttemptResponse(
                status_code=429,
                headers={"Retry-After": "45"},
                error=f"rate limited with {secret}",
            )
        if tgt.name == "nvidia_nim":
            return AttemptResponse(status_code=503, error="upstream overloaded")
        return AttemptResponse(status_code=200, value=f"ok:{model}")

    t_now = 500_000
    res = asyncio.run(router.execute(env, attempt, now_ms=t_now))
    assert res.ok is True
    assert res.failover_used is True
    assert res.selected_target == "ollama_local"
    assert res.resolved_model == "qwen3:14b"
    assert seen == [
        ("openrouter", "deepseek/deepseek-r1"),
        ("nvidia_nim", "deepseek-ai/deepseek-r1"),
        ("ollama_local", "qwen3:14b"),
    ]

    # Secrets scrubbed & Retry-After honored (45s cooldown)
    health = router.health_snapshot(now_ms=t_now + 1_000)
    assert health["openrouter"].healthy is False
    assert health["openrouter"].cooldown_until_ms == t_now + 45_000
    assert secret not in (health["openrouter"].last_error or "")
    assert health["ollama_local"].healthy is True

    # Next request immediately routes to healthy ollama_local first
    order, _ = router.plan(env, now_ms=t_now + 1_000)
    assert order[0].name == "ollama_local"


def test_failover_strictly_blocks_stateful_hosted_and_midstream_retries() -> None:
    targets = [
        FailoverTarget(
            name="primary",
            base_url="https://api.openai.com/v1",
            protocols=frozenset(
                {ProtocolKind.OPENAI_CHAT, ProtocolKind.OPENAI_RESPONSES}
            ),
            priority=1,
        ),
        FailoverTarget(
            name="backup",
            base_url="https://openrouter.ai/api/v1",
            protocols=frozenset(
                {ProtocolKind.OPENAI_CHAT, ProtocolKind.OPENAI_RESPONSES}
            ),
            priority=2,
        ),
    ]
    router = FailoverRouter(targets)

    # Invariant 2: Stateful /v1/responses MUST NOT fail over to backup
    env_stateful = normalize_request(
        {
            "model": "gpt-5",
            "previous_response_id": "resp_999",
            "input": "continue",
        },
        path="/v1/responses",
    )
    called_stateful: list[str] = []

    async def fail_503(
        tgt: FailoverTarget, _m: str
    ) -> AttemptResponse[str]:
        called_stateful.append(tgt.name)
        return AttemptResponse(status_code=503, error="busy")

    res_st = asyncio.run(router.execute(env_stateful, fail_503, now_ms=10_000))
    assert res_st.ok is False
    assert called_stateful == ["primary"]
    assert res_st.skipped_failover_reason == "ineligible_stateful_or_hosted_tools"

    # Invariant 3: Mid-stream error MUST NOT retry on backup
    env_chat = _chat_env("gpt-5")
    called_mid: list[str] = []

    async def mid_stream_crash(
        tgt: FailoverTarget, _m: str
    ) -> AttemptResponse[str]:
        called_mid.append(tgt.name)
        raise MidStreamError("socket reset after 12 tokens")

    res_mid = asyncio.run(
        router.execute(env_chat, mid_stream_crash, now_ms=900_000)
    )
    assert res_mid.ok is False
    assert len(called_mid) == 1
    assert res_mid.skipped_failover_reason == "mid_stream_abort_no_retry"

    # Non-retryable 400 Bad Request MUST NOT fail over
    called_400: list[str] = []

    async def bad_req(
        tgt: FailoverTarget, _m: str
    ) -> AttemptResponse[str]:
        called_400.append(tgt.name)
        return AttemptResponse(status_code=400, error="invalid param")

    res_400 = asyncio.run(router.execute(env_chat, bad_req, now_ms=900_000))
    assert res_400.ok is False and res_400.final_status_code == 400
    assert len(called_400) == 1
    assert res_400.skipped_failover_reason == "non_retryable_status"


def test_layer4_sub_millisecond_latency_budget() -> None:
    guard = SpendGuard(SpendConfig(daily_cap_usd=10.0))
    router = FailoverRouter(
        [
            FailoverTarget(name="p1", base_url="https://a.example/v1", priority=1),
            FailoverTarget(name="p2", base_url="https://b.example/v1", priority=2),
        ]
    )
    env = _chat_env("claude-sonnet-4-6")
    timings: list[float] = []
    for _ in range(500):
        t0 = time.perf_counter()
        guard.check_request(env, session_id="perf")
        router.plan(env)
        timings.append((time.perf_counter() - t0) * 1000.0)
    med_ms = statistics.median(timings)
    assert med_ms < 1.0, f"Layer 4 median latency too high: {med_ms:.3f} ms"

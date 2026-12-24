"""Milestone 7 full-stack concurrent stress, latency & release audit."""

from __future__ import annotations

import asyncio
import hashlib
import json
import sqlite3
import statistics
import time
from pathlib import Path
from typing import Any

import httpx
from fastapi.testclient import TestClient

from revlim.config import RevLimSettings
from revlim.core.envelope import ProtocolKind
from revlim.proxy.app import create_app
from revlim.proxy.seatbelt import SeatbeltConfig, SeatbeltPipeline
from revlim.routing import FailoverRouter, FailoverTarget, SpendConfig


def _settings(token: str = "tok-" + "b" * 32) -> RevLimSettings:
    return RevLimSettings(
        host="127.0.0.1",
        port=18789,
        session_token=token,
        offline_tier0=True,
        upstream_base_url="http://127.0.0.1:9991",
    )


def _bloated_pytest_log(agent_id: int) -> str:
    lines = [f"=== pytest agent-{agent_id} starts ==="]
    for i in range(180):
        lines.append(f"tests/test_a{agent_id}_{i:03d}.py::test_ok PASSED [ 50%]")
    lines.append("Traceback (most recent call last):")
    lines.append(f'  File "src/svc_{agent_id}.py", line 42, in run')
    lines.append(f"AssertionError: invariant check failed for agent {agent_id}")
    for i in range(180, 320):
        lines.append(f"tests/test_a{agent_id}_{i:03d}.py::test_ok PASSED [ 99%]")
    lines.append("=== 1 failed, 319 passed in 2.45s ===")
    return "\n".join(lines)


def _anthropic_with_tool_log(
    log_text: str,
    *,
    with_cache_bp: bool,
    extra_user: str | None = None,
) -> dict[str, Any]:
    blk: dict[str, Any] = {
        "type": "tool_result",
        "tool_use_id": "t_big",
        "content": log_text,
    }
    if with_cache_bp:
        blk["cache_control"] = {"type": "ephemeral"}
    msgs: list[dict[str, Any]] = [
        {"role": "user", "content": "Run tests and diagnose."},
        {
            "role": "assistant",
            "content": [
                {
                    "type": "tool_use",
                    "id": "t_big",
                    "name": "bash",
                    "input": {"command": "pytest"},
                }
            ],
        },
        {"role": "user", "content": [blk]},
    ]
    if extra_user:
        msgs.append({"role": "assistant", "content": "Checking details."})
        msgs.append({"role": "user", "content": extra_user})
    return {
        "model": "claude-sonnet-4-6",
        "max_tokens": 256,
        "system": "You are a coding agent.",
        "messages": msgs,
    }


def _anthropic_doom(
    *,
    stream: bool,
    extra_text: str = "AssertionError: loop crash",
) -> dict[str, Any]:
    msgs: list[dict[str, Any]] = [{"role": "user", "content": "Fix bug"}]
    for i in range(3):
        msgs.append(
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": f"d{i}",
                        "name": "bash",
                        "input": {"command": "pytest"},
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
                        "tool_use_id": f"d{i}",
                        "content": f"{extra_text}\n1 failed",
                        "is_error": True,
                    }
                ],
            }
        )
    return {
        "model": "claude-sonnet-4-6",
        "max_tokens": 128,
        "stream": stream,
        "messages": msgs,
    }


def test_concurrent_multi_agent_stress_and_wal_integrity(
    tmp_path: Path,
) -> None:
    cfg = _settings()
    seen_an_hashes: dict[str, list[str]] = {}
    responses_backup_hits: list[str] = []

    def mock_upstream(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/v1/messages":
            body = json.loads(req.content.decode("utf-8"))
            msgs = body.get("messages", [])
            if len(msgs) >= 3:
                txt = str(msgs[2]["content"][0]["content"])
                tag = txt.splitlines()[1] if len(txt.splitlines()) > 1 else txt[:30]
                digest = hashlib.sha256(txt.encode()).hexdigest()
                seen_an_hashes.setdefault(tag, []).append(digest)
            return httpx.Response(
                200,
                json={
                    "id": "msg_ok",
                    "type": "message",
                    "role": "assistant",
                    "model": body.get("model", "claude-sonnet-4-6"),
                    "content": [{"type": "text", "text": "Diagnosed."}],
                    "usage": {
                        "input_tokens": 300,
                        "output_tokens": 60,
                        "cache_read_input_tokens": 2000,
                    },
                },
            )

        if req.url.path == "/v1/responses":
            body = json.loads(req.content.decode("utf-8"))
            if req.url.port == 9991:
                return httpx.Response(503, text="primary overloaded")
            responses_backup_hits.append(str(body.get("previous_response_id") or ""))
            return httpx.Response(
                200,
                json={
                    "id": "resp_backup",
                    "object": "response",
                    "output": [],
                    "usage": {
                        "input_tokens": 150,
                        "output_tokens": 40,
                        "total_tokens": 190,
                    },
                },
            )

        sse = (
            'data: {"id":"c1","object":"chat.completion.chunk","created":1,'
            '"model":"gpt-4o-mini","choices":[{"index":0,'
            '"delta":{"content":"Ready."},"finish_reason":"stop"}],'
            '"usage":{"prompt_tokens":80,"completion_tokens":12,'
            '"total_tokens":92}}\n\n'
            "data: [DONE]\n\n"
        )
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=sse.encode(),
        )

    router = FailoverRouter(
        [
            FailoverTarget(
                name="primary",
                base_url="http://127.0.0.1:9991",
                protocols=frozenset(
                    {ProtocolKind.ANTHROPIC_MESSAGES, ProtocolKind.OPENAI_RESPONSES}
                ),
                priority=1,
            ),
            FailoverTarget(
                name="backup",
                base_url="http://127.0.0.1:9992",
                protocols=frozenset(
                    {ProtocolKind.ANTHROPIC_MESSAGES, ProtocolKind.OPENAI_RESPONSES}
                ),
                priority=2,
            ),
        ]
    )
    db_file = tmp_path / "stress.sqlite3"
    spill_dir = tmp_path / "spills"
    sb_cfg = SeatbeltConfig(
        default_mode="active",
        db_path=db_file,
        spill_dir=spill_dir,
        spend=SpendConfig(session_cap_usd=0.05),
    )
    app = create_app(
        cfg,
        upstream_transport=httpx.MockTransport(mock_upstream),
        seatbelt_config=sb_cfg,
        failover_router=router,
    )

    async def _run_all() -> dict[str, Any]:
        async with app.router.lifespan_context(app):
            cap_sess = app.state.seatbelt.sessions.get_or_create("sid:capped_one")
            app.state.seatbelt.spend_guard.record_spend(
                "sid:capped_one", 0.06, session=cap_sess
            )

            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(
                transport=transport, base_url="http://127.0.0.1:18789"
            ) as client:

                async def healthy_anthropic(idx: int) -> None:
                    log = _bloated_pytest_log(idx)
                    hdrs = {"X-RevLim-Session": f"an_ok_{idx}"}
                    r1 = await client.post(
                        "/v1/messages",
                        headers=hdrs,
                        json=_anthropic_with_tool_log(log, with_cache_bp=False),
                    )
                    assert r1.status_code == 200
                    assert r1.headers["x-revlim-action"] == "noise_trimmed"
                    r2 = await client.post(
                        "/v1/messages",
                        headers=hdrs,
                        json=_anthropic_with_tool_log(
                            log, with_cache_bp=True, extra_user="Now patch it."
                        ),
                    )
                    assert r2.status_code == 200
                    assert r2.headers["x-revlim-action"] == "noise_trimmed"

                async def doom_anthropic(idx: int) -> None:
                    r = await client.post(
                        "/v1/messages",
                        headers={"X-RevLim-Session": f"an_doom_{idx}"},
                        json=_anthropic_doom(stream=(idx % 2 == 0)),
                    )
                    assert r.status_code == 200
                    assert "Circuit Breaker" in r.text

                async def stateless_resp(idx: int) -> bool:
                    r = await client.post(
                        "/v1/responses",
                        headers={"X-RevLim-Session": f"resp_ok_{idx}"},
                        json={"model": "gpt-5", "store": False, "input": "hi"},
                    )
                    assert r.status_code == 200
                    assert r.json()["id"] == "resp_backup"
                    return r.headers.get("x-revlim-failover") == "true"

                async def stateful_resp(idx: int) -> None:
                    r = await client.post(
                        "/v1/responses",
                        headers={"X-RevLim-Session": f"resp_st_{idx}"},
                        json={
                            "model": "gpt-5",
                            "previous_response_id": f"prev_{idx}",
                            "input": "continue",
                        },
                    )
                    assert r.status_code == 503

                async def chat_stream(idx: int) -> None:
                    r = await client.post(
                        "/v1/chat/completions",
                        headers={"X-RevLim-Session": f"chat_{idx}"},
                        json={
                            "model": "gpt-4o-mini",
                            "stream": True,
                            "messages": [{"role": "user", "content": "ping"}],
                        },
                    )
                    assert r.status_code == 200
                    assert "Ready." in r.text

                async def budget_checks() -> None:
                    r_paid = await client.post(
                        "/v1/messages",
                        headers={"X-RevLim-Session": "capped_one"},
                        json={
                            "model": "claude-sonnet-4-6",
                            "max_tokens": 64,
                            "messages": [{"role": "user", "content": "blocked"}],
                        },
                    )
                    assert r_paid.status_code == 429
                    r_free = await client.post(
                        "/v1/messages",
                        headers={"X-RevLim-Session": "capped_one"},
                        json={
                            "model": "ollama/qwen3:14b",
                            "max_tokens": 64,
                            "messages": [{"role": "user", "content": "free ok"}],
                        },
                    )
                    assert r_free.status_code == 200

                tasks = [
                    *(healthy_anthropic(i) for i in range(8)),
                    *(doom_anthropic(i) for i in range(6)),
                    *(stateless_resp(i) for i in range(4)),
                    *(stateful_resp(i) for i in range(2)),
                    *(chat_stream(i) for i in range(4)),
                    budget_checks(),
                ]
                results = await asyncio.gather(*tasks)
                assert any(val is True for val in results)

                status = await client.get(
                    "/api/v2/seatbelt/status",
                    headers={"X-RevLim-Token": cfg.session_token},
                )
                assert status.status_code == 200
                return status.json()

    snap = asyncio.run(_run_all())

    # 1. Zero supervisor errors across every layer under concurrent load
    for layer_name, layer_stats in snap["supervisor"].items():
        assert layer_stats["errors"] == 0, f"Layer {layer_name} errored"

    # 2. Cryptographic prefix immutability across every healthy agent's Turn 1 & 2
    assert len(seen_an_hashes) == 8
    for tag, hashes in seen_an_hashes.items():
        assert len(hashes) == 2 and hashes[0] == hashes[1], f"Drift on {tag}"

    # 3. Stateful /v1/responses NEVER reached backup
    assert all(prev == "" for prev in responses_backup_hits)

    # 4. Exact WAL receipt totals + local SpillStore archives created
    rec = snap["receipt_today"]
    assert rec["requests_total"] == 32
    assert rec["agent_doom_loops_caught"] == 6
    assert rec["budget_blocks"] == 1
    assert rec["failovers"] >= 1
    assert rec["noise_chars_trimmed"] > 80_000
    assert len(list(spill_dir.glob("*.txt"))) == 8


def test_full_pipeline_p50_p99_latency_budget() -> None:
    big_log = _bloated_pytest_log(99)
    payload = _anthropic_with_tool_log(big_log, with_cache_bp=False)
    headers = {"x-revlim-session": "latency_bench"}
    usage = {
        "input_tokens": 400,
        "output_tokens": 120,
        "cache_read_input_tokens": 4000,
    }

    pre_ms: list[float] = []
    post_ms: list[float] = []
    with SeatbeltPipeline(SeatbeltConfig(default_mode="active")) as sb:
        # Warmup 20 cycles
        for _ in range(20):
            pr = sb.preflight(payload, path="/v1/messages", headers=headers)
            sb.postflight(pr, raw_usage=usage, content_chars=480, ttft_ms=300.0)

        for _ in range(400):
            t0 = time.perf_counter()
            pr = sb.preflight(payload, path="/v1/messages", headers=headers)
            pre_ms.append((time.perf_counter() - t0) * 1000.0)

            t1 = time.perf_counter()
            sb.postflight(
                pr,
                raw_usage=usage,
                content_chars=480,
                ttft_ms=300.0,
                generation_ms=1200.0,
            )
            post_ms.append((time.perf_counter() - t1) * 1000.0)

    pre_sorted = sorted(pre_ms)
    post_sorted = sorted(post_ms)
    pre_p50 = statistics.median(pre_sorted)
    pre_p99 = pre_sorted[int(len(pre_sorted) * 0.99)]
    post_p50 = statistics.median(post_sorted)
    post_p99 = post_sorted[int(len(post_sorted) * 0.99)]

    assert pre_p50 < 1.0, f"Preflight P50 too high: {pre_p50:.3f} ms"
    assert pre_p99 < 10.0, f"Preflight P99 too high: {pre_p99:.3f} ms"
    assert post_p50 < 1.5, f"Postflight P50 too high: {post_p50:.3f} ms"
    assert post_p99 < 10.0, f"Postflight P99 too high: {post_p99:.3f} ms"


def test_zero_secret_leak_and_wal_restart_durability(tmp_path: Path) -> None:
    secret_or = "sk-or-v1-feedface1234567890abcdef1234567890"
    secret_gen = "sk-proj-secretvalue9876543210abcdef"
    cfg = _settings()
    db_file = tmp_path / "persist.sqlite3"

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/v1/responses":
            return httpx.Response(
                503, text=f"Upstream rejected {secret_or} and {secret_gen}"
            )
        # Expensive single call: 40K uncached input tokens on Sonnet (~$0.12)
        return httpx.Response(
            200,
            json={
                "id": "msg_cost",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-4-6",
                "content": [{"type": "text", "text": "ok"}],
                "usage": {"input_tokens": 40_000, "output_tokens": 100},
            },
        )

    router = FailoverRouter(
        [
            FailoverTarget(
                name="p1",
                base_url="http://127.0.0.1:9991",
                protocols=frozenset(
                    {ProtocolKind.ANTHROPIC_MESSAGES, ProtocolKind.OPENAI_RESPONSES}
                ),
                priority=1,
            )
        ]
    )
    app1 = create_app(
        cfg,
        upstream_transport=httpx.MockTransport(handler),
        seatbelt_config=SeatbeltConfig(
            default_mode="active",
            db_path=db_file,
            spend=SpendConfig(daily_cap_usd=0.50),
        ),
        failover_router=router,
    )
    with TestClient(app1, base_url="http://127.0.0.1:18789") as c1:
        # 1. Doom loop containing secrets MUST scrub secrets from nudge & SQLite
        r_cb = c1.post(
            "/v1/messages",
            headers={"X-RevLim-Session": "sec_loop"},
            json=_anthropic_doom(
                stream=False, extra_text=f"Auth fail {secret_or} {secret_gen}"
            ),
        )
        assert r_cb.status_code == 200
        assert secret_or not in r_cb.text and secret_gen not in r_cb.text

        # 2. Upstream 503 error containing secrets MUST scrub failover health
        r_err = c1.post(
            "/v1/responses",
            json={"model": "gpt-5", "store": False, "input": "ping"},
        )
        assert r_err.status_code == 503
        assert secret_or not in r_err.text and secret_gen not in r_err.text

        # 3. Record ~$0.12 spend into WAL ledger
        r_cost = c1.post(
            "/v1/messages",
            headers={"X-RevLim-Session": "cost_sess"},
            json={
                "model": "claude-sonnet-4-6",
                "max_tokens": 64,
                "messages": [{"role": "user", "content": "big prompt"}],
            },
        )
        assert r_cost.status_code == 200

        # Audit all control JSON endpoints + failover health for zero leaks
        auth = {"X-RevLim-Token": cfg.session_token}
        blobs = [
            c1.get("/api/v2/seatbelt/status", headers=auth).text,
            c1.get("/api/v2/receipt?window=today", headers=auth).text,
            c1.get("/api/v2/receipt/recent", headers=auth).text,
            str(router.health_snapshot()),
        ]
        for blob in blobs:
            assert secret_or not in blob
            assert secret_gen not in blob

    # Inspect every table & raw database bytes in SQLite for zero secret leaks
    with sqlite3.connect(str(db_file)) as conn:
        tables = [
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        ]
        assert tables, "Expected at least one table in receipt database"
        for tbl in tables:
            safe_tbl = tbl.replace('"', '""')
            dump = str(conn.execute(f'SELECT * FROM "{safe_tbl}"').fetchall())
            assert secret_or not in dump
            assert secret_gen not in dump
    raw_db = db_file.read_bytes().decode("latin-1", errors="ignore")
    assert secret_or not in raw_db
    assert secret_gen not in raw_db

    # 4. Restart a fresh proxy instance with $0.10 daily cap -> MUST block immediately
    app2 = create_app(
        cfg,
        upstream_transport=httpx.MockTransport(handler),
        seatbelt_config=SeatbeltConfig(
            default_mode="active",
            db_path=db_file,
            spend=SpendConfig(daily_cap_usd=0.10),
        ),
    )
    with TestClient(app2, base_url="http://127.0.0.1:18789") as c2:
        r_blocked = c2.post(
            "/v1/messages",
            headers={"X-RevLim-Session": "fresh_after_restart"},
            json={
                "model": "claude-sonnet-4-6",
                "max_tokens": 64,
                "messages": [{"role": "user", "content": "should be blocked"}],
            },
        )
        assert r_blocked.status_code == 429
        assert r_blocked.json()["revlim_intervention"]["scope"] == "daily"


def test_demo_bundle_tree_shakes_live_seatbelt_code() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    demo_assets = repo_root / "frontend" / "dist-demo" / "assets"
    if not demo_assets.exists():
        return
    js_files = list(demo_assets.glob("*.js"))
    assert js_files, "Expected built JS assets in frontend/dist-demo/assets"
    for js_file in js_files:
        text = js_file.read_text(encoding="utf-8", errors="replace")
        assert "/api/v2/seatbelt/status" not in text
        assert "Seatbelt Savings Receipt" not in text

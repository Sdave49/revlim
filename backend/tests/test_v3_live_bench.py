from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from pathlib import Path

import httpx

from revlim.bench.live_harness import (
    parse_retry_after_seconds,
    run_v3_live_benchmark,
)


def test_parse_retry_after_seconds_handles_int_date_and_fallback() -> None:
    assert parse_retry_after_seconds({"Retry-After": "4"}) == 4.0
    assert parse_retry_after_seconds({"retry-after": "120"}, max_s=30.0) == 30.0
    assert parse_retry_after_seconds({}, default_s=2.5) == 2.5

    future_dt = datetime.now(tz=UTC) + timedelta(seconds=8)
    hdr = {"Retry-After": format_datetime(future_dt, usegmt=True)}
    parsed = parse_retry_after_seconds(hdr, max_s=60.0)
    assert 4.0 <= parsed <= 12.0


def test_v3_live_harness_handles_429_retry_and_all_four_buckets(tmp_path: Path) -> None:
    call_counter = {"n": 0, "injected_429": False}

    def _mock_handler(request: httpx.Request) -> httpx.Response:
        call_counter["n"] += 1
        if not call_counter["injected_429"]:
            call_counter["injected_429"] = True
            return httpx.Response(
                429,
                headers={"Retry-After": "0"},
                json={"error": {"message": "Rate limit exceeded"}},
            )

        body = json.loads(request.content.decode("utf-8"))
        messages = body.get("messages") or []
        prompt_blob = json.dumps(messages).lower()
        is_stream = bool(body.get("stream", False))

        if "train leaves at 08:15" in prompt_blob:
            text = "216 / 72 = 3 hours. FINAL: 11:15"
        elif "valid json array of 4 objects" in prompt_blob:
            text = json.dumps(
                [{"id": i, "service": f"svc-{i}", "status": "ok"} for i in range(1, 5)]
            )
        elif "bat and a ball" in prompt_blob:
            text = "Ball = 5 cents, bat = 105 cents. FINAL: 5 cents."
        elif "migration" in prompt_blob:
            text = "Migration 0042_add_sessions failed due to a lock timeout."
        else:
            text = "Attempting to diagnose test_auth.py failure."

        if is_stream:
            sse = (
                f'data: {{"id":"cmpl-1","object":"chat.completion.chunk","model":"test-m",'
                f'"choices":[{{"index":0,"delta":{{"role":"assistant","content":{json.dumps(text)}}},'
                f'"finish_reason":null}}]}}\n\n'
                f'data: {{"id":"cmpl-1","object":"chat.completion.chunk","model":"test-m",'
                f'"choices":[{{"index":0,"delta":{{}},"finish_reason":"stop"}}],'
                f'"usage":{{"prompt_tokens":40,"completion_tokens":18,"total_tokens":58}}}}\n\n'
                "data: [DONE]\n\n"
            ).encode()
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse)

        return httpx.Response(
            200,
            json={
                "id": "cmpl-2",
                "object": "chat.completion",
                "model": "test-m",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": text},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 50, "completion_tokens": 16, "total_tokens": 66},
            },
        )

    out_dir = tmp_path / "live_out"
    summary = asyncio.run(
        run_v3_live_benchmark(
            upstream_url="http://127.0.0.1:19999/v1",
            model="test-reasoning-model",
            api_key="sk-secret-unit-test-token-9999",
            provider_label="mock-provider",
            output_dir=out_dir,
            delay_s=0.0,
            max_retries=2,
            upstream_transport=httpx.MockTransport(_mock_handler),
        )
    )

    assert summary["total_retries"] >= 1
    assert summary["arms"]["baseline"]["passed"] == 5
    assert summary["arms"]["shadow"]["passed"] == 5
    assert summary["arms"]["active"]["passed"] == 5
    assert summary["arms"]["active"]["false_positives"] == 0
    assert summary["arms"]["active"]["short_circuits"] == 1
    assert summary["arms"]["active"]["noise_chars_trimmed"] > 0

    summary_json_text = (out_dir / "summary.json").read_text(encoding="utf-8")
    report_md_text = (out_dir / "report.md").read_text(encoding="utf-8")
    assert "sk-secret-unit-test-token-9999" not in summary_json_text
    assert "sk-secret-unit-test-token-9999" not in report_md_text
    assert "| `active` |" in report_md_text


def test_extra_upstream_hosts_accepts_csv_and_json_env(monkeypatch) -> None:
    from revlim.config import RevLimSettings

    monkeypatch.setenv("REVLIM_EXTRA_UPSTREAM_HOSTS", "coarena.ai, openrouter.ai")
    s_csv = RevLimSettings(offline_tier0=True)
    assert tuple(s_csv.extra_upstream_hosts) == ("coarena.ai", "openrouter.ai")

    monkeypatch.setenv("REVLIM_EXTRA_UPSTREAM_HOSTS", '["nexrouter.io", "api.custom.dev"]')
    s_json = RevLimSettings(offline_tier0=True)
    assert tuple(s_json.extra_upstream_hosts) == ("nexrouter.io", "api.custom.dev")

    monkeypatch.setenv("REVLIM_EXTRA_UPSTREAM_HOSTS", "")
    s_empty = RevLimSettings(offline_tier0=True)
    assert tuple(s_empty.extra_upstream_hosts) == ()

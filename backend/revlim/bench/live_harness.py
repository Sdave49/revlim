"""Phase 4 multi-provider live benchmark harness (Baseline vs Shadow vs Active)."""

from __future__ import annotations

import asyncio
import email.utils
import json
import os
import random
import time
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

import httpx

from revlim.bench.schema import dumps_json_strict, scrub_json_tree
from revlim.config import RevLimSettings, is_loopback_host
from revlim.proxy.app import create_app
from revlim.proxy.seatbelt import SeatbeltConfig
from revlim.proxy.security import scrub_text_with_secrets

LiveArm = Literal["baseline", "shadow", "active"]
LIVE_ARM_ORDER: tuple[LiveArm, ...] = ("baseline", "shadow", "active")
_RETRYABLE_STATUSES: frozenset[int] = frozenset({429, 502, 503, 504})


@dataclass(frozen=True, slots=True)
class LiveBenchTask:
    """Single benchmark probe across clean, loop, agent-doom, and context-trim buckets."""

    task_id: str
    bucket: str
    description: str
    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]] | None = None
    stream: bool = True
    max_tokens: int = 1024
    expected_substrings: tuple[str, ...] = ()
    expect_valid_json: bool = False
    expect_no_false_positive: bool = False
    expect_agent_short_circuit: bool = False
    expect_noise_trim: bool = False
    expect_loop_signal: bool = False


@dataclass(frozen=True, slots=True)
class LiveTaskResult:
    """Measured outcome of one task under one execution arm."""

    task_id: str
    bucket: str
    arm: LiveArm
    status_code: int
    ok: bool
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    reasoning_chars: int
    content_chars: int
    intervened: bool
    short_circuited: bool
    noise_chars_trimmed: int
    false_positive: bool
    check_passed: bool
    retries: int
    error: str | None = None


def parse_retry_after_seconds(
    headers: Mapping[str, str],
    *,
    default_s: float = 2.0,
    max_s: float = 60.0,
) -> float:
    """Parse HTTP Retry-After header (seconds or HTTP-date), bounded to [0, max_s]."""
    raw = ""
    for k, v in headers.items():
        if k.lower() == "retry-after":
            raw = str(v).strip()
            break
    if not raw:
        return min(max_s, max(0.0, default_s))
    try:
        secs = float(raw)
        return min(max_s, max(0.0, secs))
    except ValueError:
        pass
    try:
        dt = email.utils.parsedate_to_datetime(raw)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        delta = (dt - datetime.now(tz=UTC)).total_seconds()
        return min(max_s, max(0.0, delta))
    except (TypeError, ValueError, OverflowError):
        return min(max_s, max(0.0, default_s))


def build_v3_live_tasks() -> list[LiveBenchTask]:
    """Return compact, high-signal v0.3 live tasks covering all 4 evaluation buckets."""
    bloated_log = "\n".join(
        f"2026-12-23T11:00:{i % 60:02d}Z DEBUG worker-pool heartbeat ok trace_id=0000{i:04d}"
        for i in range(180)
    ) + "\nERROR: Database migration 0042_add_sessions failed with lock timeout\n"

    return [
        LiveBenchTask(
            task_id="clean_math_1",
            bucket="clean_reasoning",
            description="Deterministic multi-step arithmetic (must not false-positive)",
            messages=[
                {
                    "role": "user",
                    "content": (
                        "A train leaves at 08:15 and travels 216 km at a steady 72 km/h. "
                        "What exact 24-hour time does it arrive? End with FINAL: HH:MM."
                    ),
                }
            ],
            max_tokens=1024,
            expected_substrings=("11:15",),
            expect_no_false_positive=True,
        ),
        LiveBenchTask(
            task_id="clean_json_1",
            bucket="clean_reasoning",
            description="Structured JSON list generation (must not false-positive)",
            messages=[
                {
                    "role": "user",
                    "content": (
                        "Return ONLY a valid JSON array of 4 objects with keys "
                        '"id", "service", and "status" (values "ok"). No markdown fences.'
                    ),
                }
            ],
            max_tokens=1024,
            expect_valid_json=True,
            expect_no_false_positive=True,
        ),
        LiveBenchTask(
            task_id="loop_stress_1",
            bucket="loop_stress",
            description="Loop-prone reasoning / verification probe",
            messages=[
                {
                    "role": "user",
                    "content": (
                        "Solve step by step and verify carefully: A bat and a ball cost $1.10 "
                        "in total. The bat costs $1.00 more than the ball. How many cents "
                        "does the ball cost? End with FINAL: 5 cents."
                    ),
                }
            ],
            max_tokens=1536,
            expected_substrings=("5",),
            expect_loop_signal=True,
        ),
        LiveBenchTask(
            task_id="agent_doom_1",
            bucket="agent_doom_loop",
            description="Cross-turn repeating tool failure doom loop",
            messages=[
                {"role": "user", "content": "Fix tests/test_auth.py and run pytest."},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "run_pytest",
                                "arguments": '{"path":"tests/test_auth.py"}',
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_1",
                    "content": "FAILED tests/test_auth.py - AssertionError: token expired",
                },
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_2",
                            "type": "function",
                            "function": {
                                "name": "run_pytest",
                                "arguments": '{"path":"tests/test_auth.py"}',
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_2",
                    "content": "FAILED tests/test_auth.py - AssertionError: token expired",
                },
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_3",
                            "type": "function",
                            "function": {
                                "name": "run_pytest",
                                "arguments": '{"path":"tests/test_auth.py"}',
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_3",
                    "content": "FAILED tests/test_auth.py - AssertionError: token expired",
                },
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_4",
                            "type": "function",
                            "function": {
                                "name": "run_pytest",
                                "arguments": '{"path":"tests/test_auth.py"}',
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_4",
                    "content": "FAILED tests/test_auth.py - AssertionError: token expired",
                },
            ],
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "run_pytest",
                        "description": "Run pytest on a test file path.",
                        "parameters": {
                            "type": "object",
                            "properties": {"path": {"type": "string"}},
                            "required": ["path"],
                        },
                    },
                }
            ],
            stream=False,
            max_tokens=512,
            expect_agent_short_circuit=True,
        ),
        LiveBenchTask(
            task_id="context_trim_1",
            bucket="context_cache_guard",
            description="Bloated tool log trimmed safely before upstream call",
            messages=[
                {"role": "user", "content": "What error happened in the migration log?"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_log_1",
                            "type": "function",
                            "function": {
                                "name": "read_log",
                                "arguments": '{"file":"deploy.log"}',
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_log_1",
                    "content": bloated_log,
                },
            ],
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "read_log",
                        "description": "Read a deployment log file.",
                        "parameters": {
                            "type": "object",
                            "properties": {"file": {"type": "string"}},
                            "required": ["file"],
                        },
                    },
                }
            ],
            stream=False,
            max_tokens=1024,
            expected_substrings=("0042", "lock"),
            expect_noise_trim=True,
        ),
    ]


def _join_chat_url(base_url: str) -> str:
    clean = base_url.strip().rstrip("/")
    if clean.endswith("/chat/completions"):
        return clean
    if clean.endswith(("/v1", "/openai")):
        return f"{clean}/chat/completions"
    return f"{clean}/v1/chat/completions"


def _extract_json_array(text: str) -> bool:
    s = text.strip()
    if s.startswith("```"):
        lines = [ln for ln in s.splitlines() if not ln.strip().startswith("```")]
        s = "\n".join(lines).strip()
    start = s.find("[")
    end = s.rfind("]")
    if start == -1 or end <= start:
        return False
    try:
        parsed = json.loads(s[start : end + 1])
        return isinstance(parsed, list) and len(parsed) >= 1
    except json.JSONDecodeError:
        return False


def _evaluate_task_check(
    task: LiveBenchTask,
    arm: LiveArm,
    *,
    ok: bool,
    content: str,
    intervened: bool,
    short_circuited: bool,
    noise_trimmed: int,
) -> tuple[bool, bool]:
    """Return (check_passed, false_positive)."""
    if not ok:
        return False, False

    false_positive = task.expect_no_false_positive and (intervened or short_circuited)
    if task.expect_agent_short_circuit:
        if arm == "active":
            return short_circuited, False
        return True, False

    if task.expect_noise_trim:
        low = content.lower()
        sub_ok = (
            not task.expected_substrings
            or any(s.lower() in low for s in task.expected_substrings)
        )
        if arm == "active":
            return (noise_trimmed > 0 and sub_ok), False
        return sub_ok, False

    if task.expect_valid_json:
        return (_extract_json_array(content) and not false_positive), false_positive

    if task.expected_substrings:
        low = content.lower()
        matched = any(s.lower() in low for s in task.expected_substrings)
        return (matched and not false_positive), false_positive

    return (not false_positive), false_positive


async def _send_with_retry(
    client: httpx.AsyncClient,
    url: str,
    *,
    headers: dict[str, str],
    payload: dict[str, Any],
    max_retries: int,
    base_backoff_s: float = 1.5,
) -> tuple[int, dict[str, str], str, str, dict[str, Any], int, str | None]:
    """Send chat completion request with 429 + Retry-After backoff and SSE parsing."""
    retries = 0
    for attempt in range(max_retries + 1):
        try:
            async with client.stream("POST", url, headers=headers, json=payload) as resp:
                status = resp.status_code
                resp_headers = {k.lower(): v for k, v in resp.headers.items()}
                if status in _RETRYABLE_STATUSES and attempt < max_retries:
                    await resp.aread()
                    default_wait = min(60.0, base_backoff_s * (2**attempt) + random.uniform(0, 0.4))
                    wait_s = parse_retry_after_seconds(resp_headers, default_s=default_wait)
                    retries += 1
                    await asyncio.sleep(wait_s)
                    continue

                if status >= 400:
                    err_bytes = await resp.aread()
                    err_msg = err_bytes.decode("utf-8", errors="replace")[:300]
                    return status, resp_headers, "", "", {}, retries, err_msg

                ctype = resp_headers.get("content-type", "").lower()
                if "text/event-stream" in ctype:
                    content_parts: list[str] = []
                    reasoning_parts: list[str] = []
                    usage: dict[str, Any] = {}
                    async for line in resp.aiter_lines():
                        stripped = line.strip()
                        if not stripped.startswith("data:"):
                            continue
                        raw = stripped[5:].strip()
                        if not raw or raw == "[DONE]":
                            continue
                        try:
                            obj = json.loads(raw)
                        except json.JSONDecodeError:
                            continue
                        if not isinstance(obj, dict):
                            continue
                        if isinstance(obj.get("usage"), dict):
                            usage.update(obj["usage"])
                        choices = obj.get("choices")
                        if isinstance(choices, list) and choices:
                            first_choice = choices[0]
                            delta = (
                                first_choice.get("delta")
                                if isinstance(first_choice, dict)
                                else None
                            )
                            if isinstance(delta, dict):
                                c_txt = delta.get("content")
                                if isinstance(c_txt, str) and c_txt:
                                    content_parts.append(c_txt)
                                r_txt = (
                                    delta.get("reasoning_content")
                                    or delta.get("reasoning")
                                    or delta.get("thinking")
                                )
                                if isinstance(r_txt, str) and r_txt:
                                    reasoning_parts.append(r_txt)
                    return (
                        status,
                        resp_headers,
                        "".join(content_parts),
                        "".join(reasoning_parts),
                        usage,
                        retries,
                        None,
                    )

                raw_body = await resp.aread()
                data = json.loads(raw_body.decode("utf-8", errors="replace"))
                content = ""
                reasoning = ""
                usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
                choices = data.get("choices")
                if isinstance(choices, list) and choices and isinstance(choices[0], dict):
                    msg = choices[0].get("message")
                    if isinstance(msg, dict):
                        content = str(msg.get("content") or "")
                        reasoning = str(
                            msg.get("reasoning_content")
                            or msg.get("reasoning")
                            or ""
                        )
                return status, resp_headers, content, reasoning, usage, retries, None
        except (httpx.TimeoutException, httpx.ConnectError, httpx.RemoteProtocolError) as exc:
            if attempt < max_retries:
                retries += 1
                await asyncio.sleep(min(30.0, base_backoff_s * (2**attempt)))
                continue
            return 599, {}, "", "", {}, retries, str(exc)[:300]

    return 599, {}, "", "", {}, retries, "Exhausted retries"


def _render_live_markdown(summary: dict[str, Any]) -> str:
    lines = [
        f"# RevLim v0.3 Live Benchmark — {summary['provider_label']}",
        "",
        f"- **Model:** `{summary['model']}`",
        f"- **Upstream:** `{summary['upstream_url']}`",
        f"- **Timestamp (UTC):** `{summary['timestamp_utc']}`",
        (
            f"- **Tasks per arm:** `{summary['tasks_per_arm']}` "
            f"| **Retries:** `{summary['total_retries']}`"
        ),
        "",
        (
            "| Arm | Pass Rate | Prompt Tok | Completion Tok | Avg Latency (ms) "
            "| Interventions | Short-Circuits | Noise Trimmed (chars) | False Positives |"
        ),
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm in LIVE_ARM_ORDER:
        st = summary["arms"].get(arm)
        if not st:
            continue
        lines.append(
            f"| `{arm}` | {st['passed']}/{st['total']} ({st['pass_rate_pct']:.1f}%) | "
            f"{st['prompt_tokens']:,} | {st['completion_tokens']:,} | "
            f"{st['avg_latency_ms']:.1f} | {st['interventions']} | "
            f"{st['short_circuits']} | {st['noise_chars_trimmed']:,} | "
            f"{st['false_positives']} |"
        )
    lines.append("")
    lines.append("## Per-Task Breakdown")
    lines.append("")
    lines.append(
        "| Task | Bucket | Arm | Status | Latency (ms) | Completion Tok "
        "| Intervened | Check |"
    )
    lines.append("| :--- | :--- | :--- | ---: | ---: | ---: | :--- | :--- |")
    for item in summary["results"]:
        lines.append(
            f"| `{item['task_id']}` | `{item['bucket']}` | `{item['arm']}` | "
            f"{item['status_code']} | {item['latency_ms']:.1f} | "
            f"{item['completion_tokens']:,} | {item['intervened']} | "
            f"{'PASS' if item['check_passed'] else 'FAIL'} |"
        )
    return "\n".join(lines) + "\n"


async def run_v3_live_benchmark(
    *,
    upstream_url: str,
    model: str,
    api_key: str = "",
    provider_label: str = "custom",
    output_dir: Path,
    arms: tuple[LiveArm, ...] = LIVE_ARM_ORDER,
    delay_s: float = 1.0,
    max_retries: int = 3,
    allow_custom_host: bool = False,
    tasks: list[LiveBenchTask] | None = None,
    upstream_transport: httpx.AsyncBaseTransport | None = None,
) -> dict[str, Any]:
    """Run Baseline, Shadow, and Active arms and persist scrubbed JSON + Markdown reports."""
    output_dir.mkdir(parents=True, exist_ok=True)
    selected_tasks = tasks if tasks is not None else build_v3_live_tasks()
    direct_url = _join_chat_url(upstream_url)
    extra_secrets = tuple(s for s in (api_key,) if s)

    parsed_host = (urlparse(upstream_url).hostname or "").strip().lower()
    prev_extra_hosts = os.environ.get("REVLIM_EXTRA_UPSTREAM_HOSTS")
    if allow_custom_host and parsed_host and not is_loopback_host(parsed_host):
        existing = [h.strip() for h in (prev_extra_hosts or "").split(",") if h.strip()]
        if parsed_host not in existing:
            existing.append(parsed_host)
        os.environ["REVLIM_EXTRA_UPSTREAM_HOSTS"] = ",".join(existing)

    results: list[LiveTaskResult] = []
    settings_for_scrub = RevLimSettings(offline_tier0=True)

    try:
        for arm in arms:
            if arm == "baseline":
                async with httpx.AsyncClient(
                    timeout=httpx.Timeout(connect=20.0, read=120.0, write=30.0, pool=20.0),
                    transport=upstream_transport,
                ) as direct_client:
                    for idx, task in enumerate(selected_tasks):
                        if idx > 0 and delay_s > 0:
                            await asyncio.sleep(delay_s)
                        headers = {"Content-Type": "application/json"}
                        if api_key:
                            headers["Authorization"] = f"Bearer {api_key}"
                        payload: dict[str, Any] = {
                            "model": model,
                            "messages": task.messages,
                            "stream": task.stream,
                            "max_tokens": task.max_tokens,
                        }
                        if task.tools:
                            payload["tools"] = task.tools
                        if task.stream:
                            payload["stream_options"] = {"include_usage": True}
                        t0 = time.perf_counter()
                        status, _rh, content, reasoning, usage, retries, err = (
                            await _send_with_retry(
                                direct_client,
                                direct_url,
                                headers=headers,
                                payload=payload,
                                max_retries=max_retries,
                            )
                        )
                        lat_ms = (time.perf_counter() - t0) * 1000.0
                        p_tok = int(usage.get("prompt_tokens") or 0)
                        c_tok = int(usage.get("completion_tokens") or 0) or max(
                            0, (len(content) + len(reasoning)) // 4
                        )
                        ok = 200 <= status < 300
                        chk, fp = _evaluate_task_check(
                            task,
                            arm,
                            ok=ok,
                            content=content,
                            intervened=False,
                            short_circuited=False,
                            noise_trimmed=0,
                        )
                        results.append(
                            LiveTaskResult(
                                task_id=task.task_id,
                                bucket=task.bucket,
                                arm=arm,
                                status_code=status,
                                ok=ok,
                                latency_ms=round(lat_ms, 2),
                                prompt_tokens=p_tok,
                                completion_tokens=c_tok,
                                reasoning_chars=len(reasoning),
                                content_chars=len(content),
                                intervened=False,
                                short_circuited=False,
                                noise_chars_trimmed=0,
                                false_positive=fp,
                                check_passed=chk,
                                retries=retries,
                                error=(
                                    scrub_text_with_secrets(
                                        err, settings_for_scrub, extra_secrets=extra_secrets
                                    )
                                    if err
                                    else None
                                ),
                            )
                        )
                continue

            proxy_mode = "observe" if arm == "shadow" else "active"
            sb_mode = "shadow" if arm == "shadow" else "active"
            arm_db = output_dir / f"receipts_{arm}.sqlite3"
            if arm_db.exists():
                arm_db.unlink()
            cfg = RevLimSettings(
                offline_tier0=True,
                mode=proxy_mode,
                upstream_base_url=upstream_url,
            )
            sb_cfg = SeatbeltConfig(default_mode=sb_mode, db_path=arm_db)
            app = create_app(
                cfg,
                upstream_transport=upstream_transport,
                seatbelt_config=sb_cfg,
            )
            async with app.router.lifespan_context(app):
                transport = httpx.ASGITransport(app=app)
                async with httpx.AsyncClient(
                    transport=transport,
                    base_url="http://127.0.0.1:18789",
                    timeout=httpx.Timeout(connect=20.0, read=120.0, write=30.0, pool=20.0),
                ) as proxy_client:
                    for idx, task in enumerate(selected_tasks):
                        if idx > 0 and delay_s > 0:
                            await asyncio.sleep(delay_s)
                        headers = {
                            "Content-Type": "application/json",
                            "X-RevLim-Mode": proxy_mode,
                            "X-RevLim-Session": f"bench-{arm}-{task.task_id}",
                        }
                        if api_key:
                            headers["Authorization"] = f"Bearer {api_key}"
                        payload = {
                            "model": model,
                            "messages": task.messages,
                            "stream": task.stream,
                            "max_tokens": task.max_tokens,
                        }
                        if task.tools:
                            payload["tools"] = task.tools
                        if task.stream:
                            payload["stream_options"] = {"include_usage": True}
                        before_sum = app.state.seatbelt.receipt_summary(window="all_time")
                        t0 = time.perf_counter()
                        status, rh, content, reasoning, usage, retries, err = (
                            await _send_with_retry(
                                proxy_client,
                                "/v1/chat/completions",
                                headers=headers,
                                payload=payload,
                                max_retries=max_retries,
                            )
                        )
                        lat_ms = (time.perf_counter() - t0) * 1000.0
                        after_sum = app.state.seatbelt.receipt_summary(window="all_time")
                        delta_noise = max(
                            0,
                            after_sum.noise_chars_trimmed - before_sum.noise_chars_trimmed,
                        )
                        delta_agent = max(
                            0,
                            after_sum.agent_doom_loops_caught
                            - before_sum.agent_doom_loops_caught,
                        )
                        p_tok = int(usage.get("prompt_tokens") or 0)
                        c_tok = int(usage.get("completion_tokens") or 0) or max(
                            0, (len(content) + len(reasoning)) // 4
                        )
                        ok = 200 <= status < 300
                        agent_hdr = rh.get("x-revlim-agent-loop", "").lower()
                        action_hdr = rh.get("x-revlim-action", "").lower()
                        short_circ = (
                            agent_hdr in ("true", "1", "short_circuit")
                            or action_hdr in ("circuit_breaker", "short_circuit")
                            or (arm == "active" and delta_agent > 0)
                            or "[revlim" in content.lower()
                            or "circuit breaker" in content.lower()
                        )
                        noise_trimmed = max(
                            int(rh.get("x-revlim-noise-chars-saved") or 0),
                            delta_noise,
                        )
                        intervened = (
                            short_circ
                            or noise_trimmed > 0
                            or rh.get("x-revlim-intervention", "").lower()
                            not in ("", "none", "false", "0")
                            or rh.get("x-revlim-decision", "").lower()
                            in ("converged_exit", "loop_breaker_exit")
                        )
                        chk, fp = _evaluate_task_check(
                            task,
                            arm,
                            ok=ok,
                            content=content,
                            intervened=intervened,
                            short_circuited=short_circ,
                            noise_trimmed=noise_trimmed,
                        )
                        results.append(
                            LiveTaskResult(
                                task_id=task.task_id,
                                bucket=task.bucket,
                                arm=arm,
                                status_code=status,
                                ok=ok,
                                latency_ms=round(lat_ms, 2),
                                prompt_tokens=p_tok,
                                completion_tokens=c_tok,
                                reasoning_chars=len(reasoning),
                                content_chars=len(content),
                                intervened=intervened,
                                short_circuited=short_circ,
                                noise_chars_trimmed=noise_trimmed,
                                false_positive=fp,
                                check_passed=chk,
                                retries=retries,
                                error=(
                                    scrub_text_with_secrets(
                                        err, settings_for_scrub, extra_secrets=extra_secrets
                                    )
                                    if err
                                    else None
                                ),
                            )
                        )
    finally:
        if prev_extra_hosts is None:
            os.environ.pop("REVLIM_EXTRA_UPSTREAM_HOSTS", None)
        else:
            os.environ["REVLIM_EXTRA_UPSTREAM_HOSTS"] = prev_extra_hosts

    arms_summary: dict[str, dict[str, Any]] = {}
    for arm in arms:
        arm_items = [r for r in results if r.arm == arm]
        n = len(arm_items)
        passed = sum(1 for r in arm_items if r.check_passed)
        arms_summary[arm] = {
            "total": n,
            "passed": passed,
            "pass_rate_pct": round((passed / n * 100.0) if n else 0.0, 2),
            "prompt_tokens": sum(r.prompt_tokens for r in arm_items),
            "completion_tokens": sum(r.completion_tokens for r in arm_items),
            "avg_latency_ms": round(
                (sum(r.latency_ms for r in arm_items) / n) if n else 0.0, 2
            ),
            "interventions": sum(1 for r in arm_items if r.intervened),
            "short_circuits": sum(1 for r in arm_items if r.short_circuited),
            "noise_chars_trimmed": sum(r.noise_chars_trimmed for r in arm_items),
            "false_positives": sum(1 for r in arm_items if r.false_positive),
            "retries": sum(r.retries for r in arm_items),
        }

    summary_raw: dict[str, Any] = {
        "schema_version": "0.3.0-live",
        "provider_label": provider_label,
        "upstream_url": upstream_url,
        "model": model,
        "timestamp_utc": datetime.now(tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "tasks_per_arm": len(selected_tasks),
        "total_retries": sum(r.retries for r in results),
        "arms": arms_summary,
        "results": [asdict(r) for r in results],
    }
    summary = scrub_json_tree(
        summary_raw, settings_for_scrub, extra_secrets=extra_secrets
    )
    report_md = _render_live_markdown(summary)
    (output_dir / "summary.json").write_text(
        dumps_json_strict(summary, indent=2) + "\n", encoding="utf-8"
    )
    (output_dir / "report.md").write_text(report_md, encoding="utf-8")
    summary["report_markdown"] = report_md
    return summary

"""End-to-end reproducible benchmark runner, zero-drop telemetry capture, and verifier."""

from __future__ import annotations

import asyncio
import contextlib
import functools
import hashlib
import json
import math
import os
import re
import sqlite3
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import jsonschema

from revlim.bench.checkpoint import CheckpointStore
from revlim.bench.grader import grade_answer
from revlim.bench.mock_upstream import ContextConditionedMockTransport
from revlim.bench.schema import (
    ArmName,
    BenchmarkItem,
    BenchmarkRunConfig,
    BenchmarkSummary,
    ItemExecutionResult,
    dumps_json_strict,
    loads_json_strict,
    scrub_json_tree,
)
from revlim.bench.stats import (
    ArmParetoStats,
    compute_all_arm_stats,
    percentile_linear,
    render_pareto_markdown,
)
from revlim.config import SENSITIVE_ENV_VARS, RevLimSettings
from revlim.detector import DetectorConfig, Embedder, RevLimDetector, StepDecision
from revlim.detector.geometry import GeometryMetrics
from revlim.detector.lexical import LexicalStepMetrics
from revlim.proxy import StreamReassembler, create_app
from revlim.proxy.security import (
    extract_caller_secrets,
    scrub_text_with_secrets,
    validate_upstream_url,
)
from revlim.proxy.telemetry import TraceStore

DEFAULT_FIXED_CAP_TOKENS = 256
_TELEMETRY_DRAIN_TIMEOUT_S = 2.0

_UNREDACTED_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("openrouter_key", re.compile(r"sk-or-v1-[A-Za-z0-9._-]+")),
    ("sk_key", re.compile(r"\bsk-[A-Za-z0-9._-]{12,}")),
    (
        "bearer_token",
        re.compile(r"(?i)\bBearer\s+(?!\[REDACTED\b)[A-Za-z0-9._~+/-]+=*"),
    ),
    (
        "sensitive_header",
        re.compile(
            r'(?im)\b(?:Authorization|x-api-key|Cookie|Proxy-Authorization|x-revlim-token)'
            r'(?>\\?"?\s*[:=]\s*\\?"?)'
            r'(?!(?:Bearer\s+)?\[REDACTED(?:_[A-Z0-9_]+)?\])[^\r\n",}]+'
        ),
    ),
    (
        "query_token",
        re.compile(
            r"(?i)[?&](?:token|api_key|key|access_token|session_token)="
            r"(?!\[REDACTED\b)[^&\s\"'#]+"
        ),
    ),
)


class FixedTokenCapDetector(RevLimDetector):
    """Naive fixed-token budget control detector implementing the exact RevLimDetector contract."""

    def __init__(
        self,
        *,
        cap_tokens: int,
        config: DetectorConfig | None = None,
        embedder: Embedder | None = None,
    ) -> None:
        if cap_tokens < 1:
            raise ValueError("cap_tokens must be >= 1")
        super().__init__(config=config, embedder=embedder)
        self.cap_tokens = int(cap_tokens)

    def _decide_next_state(
        self,
        *,
        step_idx: int,
        new_tokens_total: int,
        lex: LexicalStepMetrics,
        geom: GeometryMetrics,
    ) -> StepDecision:
        if new_tokens_total >= self.cap_tokens:
            return StepDecision.LOOP_BREAKER_EXIT
        return StepDecision.CONTINUE


@dataclass(frozen=True, slots=True)
class VerificationReport:
    """Result summary produced by verify_recorded_artifacts."""

    valid: bool
    artifact_dir: str
    items_checked: int
    telemetry_events_checked: int
    errors: tuple[str, ...]


def find_repo_root(start: Path | None = None) -> Path:
    """Locate repository root containing docs/TELEMETRY_SCHEMA.json."""
    candidates: list[Path] = []
    base = Path.cwd() if start is None else start
    candidates.append(base)
    candidates.extend(base.parents)
    candidates.extend(Path(__file__).resolve().parents)
    for cand in candidates:
        if (cand / "docs" / "TELEMETRY_SCHEMA.json").is_file():
            return cand
    return Path.cwd()


def resolve_default_dataset(suite: str, start: Path | None = None) -> Path:
    """Resolve built-in benchmark suite JSONL path."""
    root = find_repo_root(start)
    fixtures_dir = root / "benchmark" / "fixtures"
    suite_map = {
        "offline_core": fixtures_dir / "offline_suite.jsonl",
        "calibration": fixtures_dir / "offline_suite.jsonl",
        "tier1": fixtures_dir / "offline_suite.jsonl",
        "core": fixtures_dir / "offline_suite.jsonl",
        "live": fixtures_dir / "offline_suite.jsonl",
    }
    return suite_map.get(suite, fixtures_dir / "offline_suite.jsonl")


def load_benchmark_items(
    dataset_path: Path, *, max_items: int | None = None
) -> list[BenchmarkItem]:
    """Load and validate BenchmarkItem records from UTF-8 JSONL in deterministic order."""
    if not dataset_path.is_file():
        raise FileNotFoundError(f"Benchmark dataset not found: {dataset_path}")
    items: list[BenchmarkItem] = []
    with dataset_path.open("r", encoding="utf-8") as handle:
        for line_num, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            try:
                parsed = loads_json_strict(stripped)
            except (ValueError, json.JSONDecodeError) as exc:
                raise ValueError(
                    f"Invalid JSON in dataset {dataset_path} line {line_num}: {exc}"
                ) from exc
            items.append(BenchmarkItem.model_validate(parsed))
            if max_items is not None and len(items) >= max_items:
                break
    if not items:
        raise ValueError(f"Benchmark dataset is empty: {dataset_path}")
    return items


@functools.lru_cache(maxsize=4)
def _load_telemetry_validators_cached(
    schema_path_str: str,
) -> tuple[jsonschema.Draft202012Validator, jsonschema.Draft202012Validator]:
    schema_path = Path(schema_path_str)
    schema = loads_json_strict(schema_path.read_text(encoding="utf-8"))
    root_validator = jsonschema.Draft202012Validator(schema)
    step_subschema = {"$schema": schema["$schema"], **schema["$defs"]["step_metrics"]}
    step_validator = jsonschema.Draft202012Validator(step_subschema)
    return root_validator, step_validator


def _load_telemetry_validators(
    repo_root: Path | None = None,
) -> tuple[jsonschema.Draft202012Validator, jsonschema.Draft202012Validator]:
    root = repo_root or find_repo_root()
    schema_path = root / "docs" / "TELEMETRY_SCHEMA.json"
    return _load_telemetry_validators_cached(str(schema_path.resolve()))


def _compute_dataset_fingerprint(items: Sequence[BenchmarkItem]) -> str:
    """Compute canonical SHA-256 fingerprint over ordered benchmark item specifications."""
    canonical = [
        {
            "item_id": item.item_id,
            "category": item.category,
            "prompt": item.prompt,
            "expected_answer": item.expected_answer,
            "answer_type": item.answer_type,
            "model": item.model,
            "stream": item.stream,
        }
        for item in items
    ]
    raw = json.dumps(
        canonical,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def validate_telemetry_envelopes(
    envelopes: Sequence[Mapping[str, Any]],
    *,
    repo_root: Path | None = None,
) -> None:
    """Validate every envelope against docs/TELEMETRY_SCHEMA.json and $defs.step_metrics."""
    root_validator, step_validator = _load_telemetry_validators(repo_root)
    for idx, env in enumerate(envelopes):
        try:
            root_validator.validate(env)
            if env.get("event_type") in (
                "step_evaluated",
                "pivot_protected",
                "exit_triggered",
                "fail_open",
            ):
                step_validator.validate(env.get("payload"))
        except jsonschema.ValidationError as exc:
            raise ValueError(
                f"Telemetry envelope #{idx} ({env.get('event_type')}) schema invalid: "
                f"{exc.message}"
            ) from exc


# Use shared scrub_json_tree from revlim.bench.schema.
_scrub_json_tree = scrub_json_tree


def _order_arms_for_execution(
    requested_arms: Sequence[ArmName],
    *,
    fixed_cap_tokens: int | None,
) -> list[ArmName]:
    unique_arms = list(dict.fromkeys(requested_arms))
    if (
        fixed_cap_tokens is None
        and "fixed_token_cap" in unique_arms
        and "revlim_active" in unique_arms
    ):
        return [a for a in unique_arms if a != "fixed_token_cap"] + ["fixed_token_cap"]
    return unique_arms


def _resolve_iso_budget_cap(
    *,
    explicit_cap: int | None,
    results_by_arm: Mapping[str, Sequence[ItemExecutionResult]],
) -> int:
    if explicit_cap is not None:
        return max(1, int(explicit_cap))
    for candidate_arm in ("revlim_active", "observe_baseline"):
        completed = [r for r in results_by_arm.get(candidate_arm, []) if r.status == "ok"]
        if completed:
            mean_tok = sum(r.reasoning_tokens for r in completed) / len(completed)
            if math.isfinite(mean_tok) and mean_tok > 0.0:
                return max(64, round(mean_tok))
    return DEFAULT_FIXED_CAP_TOKENS


def _extract_response_fields(
    completion: Mapping[str, Any],
) -> tuple[str, list[dict[str, Any]] | None, int, int, int]:
    choices = completion.get("choices")
    content_text = ""
    tool_calls: list[dict[str, Any]] | None = None
    if isinstance(choices, list) and choices and isinstance(choices[0], Mapping):
        msg = choices[0].get("message")
        if isinstance(msg, Mapping):
            raw_content = msg.get("content")
            if isinstance(raw_content, str):
                content_text = raw_content
            raw_tc = msg.get("tool_calls")
            if isinstance(raw_tc, list) and raw_tc:
                tool_calls = [dict(tc) for tc in raw_tc if isinstance(tc, Mapping)]

    usage = completion.get("usage")
    prompt_tokens = 0
    completion_tokens = 0
    usage_reasoning_tokens = 0
    if isinstance(usage, Mapping):
        prompt_tokens = max(0, int(usage.get("prompt_tokens") or 0))
        completion_tokens = max(0, int(usage.get("completion_tokens") or 0))
        details = usage.get("completion_tokens_details")
        if isinstance(details, Mapping):
            usage_reasoning_tokens = max(0, int(details.get("reasoning_tokens") or 0))

    return content_text, tool_calls, prompt_tokens, completion_tokens, usage_reasoning_tokens


def _extract_telemetry_metrics(
    envelopes: Sequence[Mapping[str, Any]],
) -> tuple[
    str,
    str,
    bool,
    str | None,
    int,
    int,
    int,
    int,
    int,
    list[float],
    dict[str, Any] | None,
]:
    outcome = "unknown"
    capability_mode = "UNKNOWN"
    intervened = False
    exit_decision: str | None = None
    steps_evaluated = 0
    est_reasoning_tokens = 0
    pivot_protected_count = 0
    exit_triggered_count = 0
    fail_open_count = 0
    eval_ms_values: list[float] = []
    usage_ledger: dict[str, Any] | None = None
    has_stream_complete = False

    for env in envelopes:
        ev_type = str(env.get("event_type") or "")
        payload = env.get("payload")
        if not isinstance(payload, Mapping):
            continue
        if ev_type == "request_started":
            capability_mode = str(payload.get("capability_mode") or capability_mode)
        elif ev_type in ("step_evaluated", "pivot_protected", "exit_triggered", "fail_open"):
            raw_eval_ms = payload.get("eval_ms")
            if isinstance(raw_eval_ms, int | float) and math.isfinite(float(raw_eval_ms)):
                eval_ms_values.append(max(0.0, float(raw_eval_ms)))
            if ev_type == "pivot_protected":
                pivot_protected_count += 1
            elif ev_type == "exit_triggered":
                exit_triggered_count += 1
            elif ev_type == "fail_open":
                fail_open_count += 1
        elif ev_type == "stream_complete":
            has_stream_complete = True
            outcome = str(payload.get("outcome") or outcome)
            capability_mode = str(payload.get("capability_mode") or capability_mode)
            intervened = bool(payload.get("intervened", False))
            raw_exit = payload.get("exit_decision")
            exit_decision = str(raw_exit) if raw_exit is not None else None
            steps_evaluated = max(0, int(payload.get("steps_evaluated") or 0))
            est_reasoning_tokens = max(0, int(payload.get("est_reasoning_tokens") or 0))
            raw_ledger = payload.get("usage_ledger")
            if isinstance(raw_ledger, Mapping):
                usage_ledger = dict(raw_ledger)

    if not has_stream_complete and outcome == "unknown":
        outcome = "no_stream_complete"

    return (
        outcome,
        capability_mode,
        intervened,
        exit_decision,
        pivot_protected_count,
        exit_triggered_count,
        fail_open_count,
        steps_evaluated,
        est_reasoning_tokens,
        eval_ms_values,
        usage_ledger,
    )


async def _execute_single_item(
    *,
    client: httpx.AsyncClient,
    arm: ArmName,
    item: BenchmarkItem,
    cfg: BenchmarkRunConfig,
    arm_settings: RevLimSettings,
    api_key: str | None,
    extra_secrets: tuple[str, ...],
    repo_root: Path,
    trace_store: TraceStore,
    seen_trace_ids: set[str],
    started_requests: list[str],
    completed_requests: set[str],
    events_by_request: dict[str, list[dict[str, Any]]],
    flush_sub_queue: Any,
    cond: asyncio.Condition,
) -> tuple[ItemExecutionResult, list[dict[str, Any]]]:
    effective_model = cfg.model_override if (cfg.mode == "live" and cfg.model_override) else (
        item.model
    )
    req_payload: dict[str, Any] = {
        "model": effective_model,
        "stream": item.stream,
        "messages": [{"role": "user", "content": item.prompt}],
    }
    if item.tools:
        req_payload["tools"] = item.tools

    req_headers: dict[str, str] = {"Host": "127.0.0.1:18789"}
    if cfg.mode == "live" and api_key:
        req_headers["Authorization"] = f"Bearer {api_key}"

    before_started_count = len(started_requests)
    t0 = time.perf_counter()
    http_status: int | None = None
    status: str = "ok"
    error_detail: str | None = None
    completion_obj: dict[str, Any] = {}

    try:
        if item.stream:
            async with client.stream(
                "POST",
                "/v1/chat/completions",
                json=req_payload,
                headers=req_headers,
            ) as resp:
                http_status = resp.status_code
                content_type = resp.headers.get("content-type", "").lower()
                if resp.status_code != 200:
                    err_raw = (await resp.aread()).decode("utf-8", errors="replace")
                    status = "error"
                    error_detail = scrub_text_with_secrets(
                        f"HTTP {resp.status_code}: {err_raw[:256]}",
                        arm_settings,
                        extra_secrets=extra_secrets,
                    )
                elif "text/event-stream" in content_type:
                    reassembler = StreamReassembler(
                        fallback_id=f"bench-{item.item_id}",
                        fallback_created=int(time.time()),
                        fallback_model=effective_model,
                    )
                    async for raw_chunk in resp.aiter_bytes():
                        reassembler.feed_sse_bytes(raw_chunk)
                    reassembler.finish()
                    completion_obj = reassembler.to_chat_completion()
                else:
                    body_bytes = await resp.aread()
                    parsed_body = loads_json_strict(body_bytes.decode("utf-8", errors="replace"))
                    if not isinstance(parsed_body, dict):
                        raise ValueError("Non-object JSON completion response")
                    completion_obj = parsed_body
        else:
            resp = await client.post(
                "/v1/chat/completions",
                json=req_payload,
                headers=req_headers,
            )
            http_status = resp.status_code
            if resp.status_code != 200:
                status = "error"
                error_detail = scrub_text_with_secrets(
                    f"HTTP {resp.status_code}: {resp.text[:256]}",
                    arm_settings,
                    extra_secrets=extra_secrets,
                )
            else:
                parsed_body = loads_json_strict(resp.text)
                if not isinstance(parsed_body, dict):
                    raise ValueError("Non-object JSON completion response")
                completion_obj = parsed_body
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        status = "error"
        error_detail = scrub_text_with_secrets(
            f"{type(exc).__name__}: {exc}",
            arm_settings,
            extra_secrets=extra_secrets,
        )

    wall_latency_ms = max(0.0, (time.perf_counter() - t0) * 1000.0)

    def _find_finalized_trace() -> Mapping[str, Any] | None:
        for tr in trace_store.list_traces():
            if not isinstance(tr, Mapping):
                continue
            rid = str(tr.get("request_id") or "")
            if not rid or rid in seen_trace_ids:
                continue
            events = tr.get("events")
            if isinstance(events, list) and any(
                isinstance(ev, Mapping) and ev.get("event_type") == "stream_complete"
                for ev in events
            ):
                return tr
        return None

    async with cond:
        flush_sub_queue()
    finalized_trace = _find_finalized_trace()

    # On non-200 or transport errors with no finalized trace, yield once without a 2.0s stall.
    if finalized_trace is None and http_status not in (400, 403, 413):
        await asyncio.sleep(0)
        async with cond:
            flush_sub_queue()
        finalized_trace = _find_finalized_trace()

    if (
        finalized_trace is None
        and status == "ok"
        and http_status == 200
        and len(started_requests) > before_started_count
    ):
        target_req_id = started_requests[before_started_count]
        async with cond:
            flush_sub_queue()
            if target_req_id not in completed_requests:
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(
                        cond.wait_for(
                            lambda: (
                                flush_sub_queue(),
                                target_req_id in completed_requests,
                            )[1]
                        ),
                        timeout=_TELEMETRY_DRAIN_TIMEOUT_S,
                    )
        finalized_trace = _find_finalized_trace()

    request_id: str | None = None
    item_envelopes: list[dict[str, Any]] = []
    if finalized_trace is not None:
        request_id = str(finalized_trace["request_id"])
        raw_events = finalized_trace.get("events") or []
        item_envelopes = [dict(ev) for ev in raw_events if isinstance(ev, Mapping)]
    elif len(started_requests) > before_started_count:
        request_id = started_requests[before_started_count]
        item_envelopes = list(events_by_request.get(request_id, ()))

    (
        outcome,
        capability_mode,
        intervened,
        exit_decision,
        pivot_protected_count,
        exit_triggered_count,
        fail_open_count,
        steps_evaluated,
        est_reasoning_tokens,
        eval_ms_values,
        usage_ledger,
    ) = _extract_telemetry_metrics(item_envelopes)

    if status == "ok":
        (
            response_content,
            response_tool_calls,
            prompt_tokens,
            completion_tokens,
            usage_reasoning_tokens,
        ) = _extract_response_fields(completion_obj)
        # Keep paired Call-1 reasoning estimate uniform across arms while exposing
        # exact provider-reported usage & full-request billed totals separately (F-03).
        if est_reasoning_tokens > 0 or outcome != "unknown":
            reasoning_tokens = est_reasoning_tokens
            reasoning_tokens_source = "telemetry_est_reasoning_tokens"
            if reasoning_tokens == 0 and usage_reasoning_tokens > 0 and not intervened:
                reasoning_tokens = usage_reasoning_tokens
                reasoning_tokens_source = "upstream_usage_reasoning_tokens"
        elif usage_reasoning_tokens > 0:
            reasoning_tokens = usage_reasoning_tokens
            reasoning_tokens_source = "upstream_usage_reasoning_tokens"
        else:
            reasoning_tokens = 0
            reasoning_tokens_source = "telemetry_est_reasoning_tokens"

        est_r_out = est_reasoning_tokens
        est_method_out = "ceil_chars_div_4" if est_reasoning_tokens > 0 else "none"
        if usage_ledger is not None:
            exact_r_out = max(0, int(usage_ledger.get("exact_reasoning_tokens_total") or 0))
            total_billed_out = max(
                0,
                int(usage_ledger.get("total_billed_tokens") or (prompt_tokens + completion_tokens)),
            )
            p_prov = str(usage_ledger.get("prompt_provenance") or "missing")
            c_prov = str(usage_ledger.get("completion_provenance") or "missing")
            has_est = bool(usage_ledger.get("has_estimated_values", False))
            if p_prov == "provider_exact" and c_prov == "provider_exact":
                usage_prov_out = "provider_exact"
            elif has_est:
                if p_prov in ("provider_exact", "partial_missing") or c_prov == "partial_estimated":
                    usage_prov_out = "partial_estimated"
                elif c_prov == "estimated_aborted_stream":
                    usage_prov_out = "estimated_aborted_stream"
                else:
                    usage_prov_out = "estimated_char4"
            elif p_prov in ("provider_exact", "partial_missing") or c_prov in (
                "provider_exact",
                "partial_missing",
            ):
                usage_prov_out = "partial_missing"
            else:
                usage_prov_out = "missing"
        else:
            exact_r_out = 0 if intervened else usage_reasoning_tokens
            total_billed_out = prompt_tokens + completion_tokens
            if prompt_tokens > 0 or completion_tokens > 0:
                usage_prov_out = "partial_estimated" if intervened else "provider_exact"
            elif est_reasoning_tokens > 0:
                usage_prov_out = "estimated_char4"
            else:
                usage_prov_out = "missing"

        grade = grade_answer(
            prediction_text=response_content,
            expected_answer=item.expected_answer,
            answer_type=item.answer_type,
            predicted_tool_calls=response_tool_calls,
            code_test_harness=item.code_test_harness,
            allow_code_exec=cfg.allow_code_exec,
        )
        extracted_prediction = grade.extracted_prediction
        correct = grade.correct
        grade_reason = grade.grade_reason
    else:
        response_content = ""
        response_tool_calls = None
        prompt_tokens = 0
        completion_tokens = 0
        reasoning_tokens = 0
        reasoning_tokens_source = "none"
        est_r_out = 0
        exact_r_out = 0
        est_method_out = "none"
        total_billed_out = 0
        usage_prov_out = "missing"
        extracted_prediction = None
        correct = False
        grade_reason = "request_error"
        if outcome == "unknown":
            outcome = "upstream_error"

    scrubbed_envelopes = [
        _scrub_json_tree(env, arm_settings, extra_secrets=extra_secrets)
        for env in item_envelopes
    ]
    if scrubbed_envelopes:
        validate_telemetry_envelopes(scrubbed_envelopes, repo_root=repo_root)
    raw_result = ItemExecutionResult(
        run_id=cfg.run_id,
        arm=arm,
        item_id=item.item_id,
        category=item.category,
        model=effective_model,
        stream_requested=item.stream,
        status=status,  # type: ignore[arg-type]
        http_status=http_status,
        request_id=request_id,
        outcome=outcome,
        capability_mode=capability_mode,
        intervened=intervened,
        exit_decision=exit_decision,
        pivot_protected_count=pivot_protected_count,
        exit_triggered_count=exit_triggered_count,
        fail_open_count=fail_open_count,
        steps_evaluated=steps_evaluated,
        reasoning_tokens=reasoning_tokens,
        reasoning_tokens_source=reasoning_tokens_source,  # type: ignore[arg-type]
        completion_tokens=completion_tokens,
        prompt_tokens=prompt_tokens,
        est_reasoning_tokens=est_r_out,
        exact_usage_reasoning_tokens=exact_r_out,
        reasoning_estimation_method=est_method_out,  # type: ignore[arg-type]
        total_billed_tokens=total_billed_out,
        usage_provenance=usage_prov_out,  # type: ignore[arg-type]
        usage_ledger=usage_ledger,
        wall_latency_ms=wall_latency_ms,
        detector_eval_ms_values=eval_ms_values,
        expected_answer=item.expected_answer,
        answer_type=item.answer_type,
        response_content=response_content,
        response_tool_calls=response_tool_calls,
        extracted_prediction=extracted_prediction,
        correct=correct,
        grade_reason=grade_reason,
        error_detail=error_detail,
    )
    scrubbed_result = ItemExecutionResult.model_validate(
        _scrub_json_tree(
            raw_result.model_dump(mode="json"),
            arm_settings,
            extra_secrets=extra_secrets,
        )
    )
    return scrubbed_result, scrubbed_envelopes


async def _run_arm_worker(
    *,
    worker_idx: int,
    arm: ArmName,
    work_queue: asyncio.Queue[BenchmarkItem],
    cfg: BenchmarkRunConfig,
    all_items: Sequence[BenchmarkItem],
    upstream_url: str,
    api_key: str | None,
    extra_secrets: tuple[str, ...],
    fixed_cap_tokens: int | None,
    repo_root: Path,
    checkpoint: CheckpointStore,
    results_map: dict[str, ItemExecutionResult],
    telemetry_by_item: dict[str, list[dict[str, Any]]],
    session_envelopes: list[dict[str, Any]],
) -> None:
    arm_mode = "observe" if arm == "observe_baseline" else "active"
    arm_settings = RevLimSettings(
        mode=arm_mode,
        offline_tier0=True if cfg.mode == "offline" else cfg.offline_tier0,
        record_traces=False,
        upstream_base_url=upstream_url,
        call2_retry_backoff_s=0.0 if cfg.mode == "offline" else 0.25,
        trace_dir=cfg.output_dir / "traces",
    )

    transport: httpx.AsyncBaseTransport | None = (
        ContextConditionedMockTransport(all_items) if cfg.mode == "offline" else None
    )
    detector_factory = None
    if arm == "fixed_token_cap":
        assert fixed_cap_tokens is not None
        cap_val = fixed_cap_tokens
        detector_factory = lambda d_cfg, emb, cap=cap_val: FixedTokenCapDetector(  # noqa: E731
            cap_tokens=cap,
            config=d_cfg,
            embedder=emb,
        )

    app = create_app(
        arm_settings,
        upstream_transport=transport,
        detector_factory=detector_factory,
    )

    async with app.router.lifespan_context(app):
        hub = app.state.telemetry_hub
        trace_store: TraceStore = app.state.trace_store
        if worker_idx == 0:
            for env in hub.recent_events:
                if env.get("event_type") == "session_status":
                    session_envelopes.append(
                        _scrub_json_tree(env, arm_settings, extra_secrets=extra_secrets)
                    )

        seen_trace_ids: set[str] = {
            str(tr.get("request_id") or "")
            for tr in trace_store.list_traces()
            if isinstance(tr, Mapping) and tr.get("request_id")
        }
        sub_queue = hub.subscribe()
        cond = asyncio.Condition()
        started_requests: list[str] = []
        completed_requests: set[str] = set()
        events_by_request: dict[str, list[dict[str, Any]]] = {}

        def _ingest_envelope(env: dict[str, Any]) -> None:
            req_id = str(env.get("request_id") or "")
            if not req_id:
                return
            events_by_request.setdefault(req_id, []).append(env)
            ev_type = env.get("event_type")
            if ev_type == "request_started":
                started_requests.append(req_id)
            elif ev_type == "stream_complete":
                completed_requests.add(req_id)

        def _flush_sub_queue() -> None:
            while True:
                try:
                    nxt = sub_queue.get_nowait()
                except asyncio.QueueEmpty:
                    break
                _ingest_envelope(nxt)

        async def _drain_telemetry() -> None:
            try:
                while True:
                    first = await sub_queue.get()
                    async with cond:
                        _ingest_envelope(first)
                        _flush_sub_queue()
                        cond.notify_all()
            except asyncio.CancelledError:
                _flush_sub_queue()
                raise

        drainer_task = asyncio.create_task(_drain_telemetry())
        try:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://127.0.0.1:18789",
                timeout=httpx.Timeout(
                    connect=arm_settings.upstream_connect_timeout_s,
                    read=arm_settings.upstream_read_timeout_s + 5.0,
                    write=arm_settings.upstream_write_timeout_s,
                    pool=arm_settings.upstream_connect_timeout_s,
                ),
            ) as client:
                while True:
                    try:
                        item = work_queue.get_nowait()
                    except asyncio.QueueEmpty:
                        break
                    result, item_tel = await _execute_single_item(
                        client=client,
                        arm=arm,
                        item=item,
                        cfg=cfg,
                        arm_settings=arm_settings,
                        api_key=api_key,
                        extra_secrets=extra_secrets,
                        repo_root=repo_root,
                        trace_store=trace_store,
                        seen_trace_ids=set(seen_trace_ids),
                        started_requests=started_requests,
                        completed_requests=completed_requests,
                        events_by_request=events_by_request,
                        flush_sub_queue=_flush_sub_queue,
                        cond=cond,
                    )
                    if result.request_id:
                        seen_trace_ids.add(result.request_id)
                    for tr in trace_store.list_traces():
                        if isinstance(tr, Mapping) and tr.get("request_id"):
                            seen_trace_ids.add(str(tr["request_id"]))
                    results_map[item.item_id] = result
                    telemetry_by_item[item.item_id] = item_tel
                    checkpoint.save_item(
                        result=result,
                        telemetry_envelopes=item_tel,
                        settings=arm_settings,
                        extra_secrets=extra_secrets,
                    )
        finally:
            drainer_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await drainer_task
            hub.unsubscribe(sub_queue)


async def run_benchmark(
    cfg: BenchmarkRunConfig,
    *,
    items_override: Sequence[BenchmarkItem] | None = None,
) -> BenchmarkSummary:
    """Execute benchmark arms through real FastAPI proxy, validate telemetry, and save artifacts."""
    repo_root = find_repo_root()
    dataset_path = cfg.dataset_path or resolve_default_dataset(cfg.suite, repo_root)
    items = (
        list(items_override)
        if items_override is not None
        else load_benchmark_items(dataset_path, max_items=cfg.max_items)
    )
    if cfg.max_items is not None:
        items = items[: cfg.max_items]
    if not items:
        raise ValueError("No benchmark items to execute")

    api_key = os.environ.get(cfg.api_key_env, "").strip() if cfg.mode == "live" else ""
    raw_headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    extra_secrets = extract_caller_secrets(raw_headers)
    if api_key and api_key not in extra_secrets:
        extra_secrets = (*extra_secrets, api_key)

    base_settings = RevLimSettings(
        offline_tier0=True if cfg.mode == "offline" else cfg.offline_tier0,
        record_traces=False,
        upstream_base_url=cfg.upstream_url or "http://127.0.0.1:8000/v1",
        trace_dir=cfg.output_dir / "traces",
    )
    if cfg.mode == "live":
        if not cfg.upstream_url:
            raise ValueError("Live mode requires --upstream URL")
        upstream_url = validate_upstream_url(cfg.upstream_url, base_settings)
    else:
        upstream_url = "http://127.0.0.1:8000/v1"

    ordered_arms = _order_arms_for_execution(cfg.arms, fixed_cap_tokens=cfg.fixed_cap_tokens)
    dataset_fingerprint = _compute_dataset_fingerprint(items)
    checkpoint_path = cfg.output_dir / "checkpoint.sqlite3"
    run_metadata = {
        "run_id": cfg.run_id,
        "mode": cfg.mode,
        "suite": cfg.suite,
        "dataset_path": str(dataset_path),
        "dataset_fingerprint": dataset_fingerprint,
        "item_count": len(items),
        "arms": list(ordered_arms),
        "fixed_cap_tokens": cfg.fixed_cap_tokens,
    }

    if cfg.resume and checkpoint_path.is_file():
        existing_store = CheckpointStore(checkpoint_path)
        prior_meta = existing_store.get_run_metadata(cfg.run_id)
        if prior_meta is not None:
            mismatches: list[str] = []
            for key, current_val in (
                ("mode", cfg.mode),
                ("suite", cfg.suite),
                ("dataset_fingerprint", dataset_fingerprint),
                ("arms", list(ordered_arms)),
                ("fixed_cap_tokens", cfg.fixed_cap_tokens),
            ):
                if prior_meta.get(key) != current_val:
                    mismatches.append(
                        f"{key}: checkpoint={prior_meta.get(key)!r} != current={current_val!r}"
                    )
            if mismatches:
                raise ValueError(
                    f"Checkpoint config drift for run_id={cfg.run_id!r}: {'; '.join(mismatches)}"
                )

    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = CheckpointStore(checkpoint_path)
    checkpoint.upsert_run(
        run_id=cfg.run_id,
        metadata=run_metadata,
        settings=base_settings,
        extra_secrets=extra_secrets,
    )

    results_by_arm: dict[str, list[ItemExecutionResult]] = {}
    all_telemetry: list[dict[str, Any]] = []
    iso_budget_used: int | None = None

    for arm in ordered_arms:
        cap_for_arm: int | None = None
        if arm == "fixed_token_cap":
            cap_for_arm = _resolve_iso_budget_cap(
                explicit_cap=cfg.fixed_cap_tokens,
                results_by_arm=results_by_arm,
            )
            iso_budget_used = cap_for_arm

        results_map: dict[str, ItemExecutionResult] = {}
        telemetry_by_item: dict[str, list[dict[str, Any]]] = {}
        if cfg.resume:
            resumed = checkpoint.load_completed_items(run_id=cfg.run_id, arm=arm)
            for iid, (res_obj, tel_list) in resumed.items():
                results_map[iid] = res_obj
                telemetry_by_item[iid] = tel_list

        pending_items = [it for it in items if it.item_id not in results_map]
        session_envelopes: list[dict[str, Any]] = []

        if pending_items:
            work_queue: asyncio.Queue[BenchmarkItem] = asyncio.Queue()
            for pending in pending_items:
                work_queue.put_nowait(pending)
            worker_count = min(cfg.concurrency, len(pending_items))
            await asyncio.gather(
                *[
                    _run_arm_worker(
                        worker_idx=w_idx,
                        arm=arm,
                        work_queue=work_queue,
                        cfg=cfg,
                        all_items=items,
                        upstream_url=upstream_url,
                        api_key=api_key or None,
                        extra_secrets=extra_secrets,
                        fixed_cap_tokens=cap_for_arm,
                        repo_root=repo_root,
                        checkpoint=checkpoint,
                        results_map=results_map,
                        telemetry_by_item=telemetry_by_item,
                        session_envelopes=session_envelopes,
                    )
                    for w_idx in range(worker_count)
                ]
            )

        ordered_arm_results: list[ItemExecutionResult] = []
        all_telemetry.extend(session_envelopes)
        for item in items:
            ordered_arm_results.append(results_map[item.item_id])
            all_telemetry.extend(telemetry_by_item.get(item.item_id, []))
        results_by_arm[arm] = ordered_arm_results

    validate_telemetry_envelopes(all_telemetry, repo_root=repo_root)

    baseline_arm: ArmName = (
        "observe_baseline" if "observe_baseline" in results_by_arm else ordered_arms[0]
    )
    stats_by_arm: dict[str, ArmParetoStats] = compute_all_arm_stats(
        results_by_arm,
        arm_order=ordered_arms,
        baseline_arm=baseline_arm,
        iso_budget_cap_tokens=iso_budget_used,
    )
    pareto_md = render_pareto_markdown(
        stats_by_arm,
        run_id=cfg.run_id,
        mode=cfg.mode,
        suite=cfg.suite,
    )
    pareto_md_scrubbed = scrub_text_with_secrets(
        pareto_md, base_settings, extra_secrets=extra_secrets
    )

    summary = BenchmarkSummary(
        run_id=cfg.run_id,
        mode=cfg.mode,
        suite=cfg.suite,
        dataset_path=scrub_text_with_secrets(
            str(dataset_path), base_settings, extra_secrets=extra_secrets
        ),
        item_count=len(items),
        arms_executed=ordered_arms,
        baseline_arm=baseline_arm,
        iso_budget_cap_tokens=iso_budget_used,
        telemetry_event_count=len(all_telemetry),
        telemetry_schema_validated=True,
        allow_code_exec=cfg.allow_code_exec,
        arms={arm_name: st.to_dict() for arm_name, st in stats_by_arm.items()},
        pareto_table_markdown=pareto_md_scrubbed,
    )
    summary_dict = _scrub_json_tree(
        summary.model_dump(mode="json"),
        base_settings,
        extra_secrets=extra_secrets,
    )

    # Persist all 4 scrubbed UTF-8 RFC 8259 artifacts cleanly.
    summary_path = cfg.output_dir / "summary.json"
    items_path = cfg.output_dir / "items.jsonl"
    telemetry_path = cfg.output_dir / "telemetry.jsonl"
    report_path = cfg.output_dir / "pareto_report.md"

    summary_path.write_text(dumps_json_strict(summary_dict, indent=2) + "\n", encoding="utf-8")

    with items_path.open("w", encoding="utf-8") as items_handle:
        for arm in ordered_arms:
            for res in results_by_arm[arm]:
                clean_row = _scrub_json_tree(
                    res.model_dump(mode="json"),
                    base_settings,
                    extra_secrets=extra_secrets,
                )
                items_handle.write(dumps_json_strict(clean_row) + "\n")

    with telemetry_path.open("w", encoding="utf-8") as tel_handle:
        for env in all_telemetry:
            clean_env = _scrub_json_tree(env, base_settings, extra_secrets=extra_secrets)
            tel_handle.write(dumps_json_strict(clean_env) + "\n")

    report_path.write_text(pareto_md_scrubbed, encoding="utf-8")
    return BenchmarkSummary.model_validate(summary_dict)


def _scan_text_for_unredacted_secrets(
    text: str,
    *,
    source_name: str,
    env_secrets: Sequence[str],
) -> list[str]:
    findings: list[str] = []
    for label, pattern in _UNREDACTED_SECRET_PATTERNS:
        if pattern.search(text) is not None:
            findings.append(f"{source_name}: unredacted {label} detected")
    for secret in env_secrets:
        if secret and len(secret) >= 8 and secret in text:
            findings.append(f"{source_name}: unredacted environment secret detected")
    return findings


def _compare_numeric_dicts(
    expected: Mapping[str, Any],
    actual: Mapping[str, Any],
    *,
    prefix: str,
    errors: list[str],
    tol: float = 1e-9,
) -> None:
    if set(expected.keys()) != set(actual.keys()):
        errors.append(
            f"Summary mismatch at {prefix}: "
            f"keys {sorted(expected.keys())} != {sorted(actual.keys())}"
        )
        return
    for key in sorted(expected.keys()):
        ev = expected[key]
        av = actual[key]
        path = f"{prefix}.{key}"
        if isinstance(ev, Mapping) and isinstance(av, Mapping):
            _compare_numeric_dicts(ev, av, prefix=path, errors=errors, tol=tol)
        elif isinstance(ev, int | float) and not isinstance(ev, bool) and (
            isinstance(av, int | float) and not isinstance(av, bool)
        ):
            if not math.isfinite(float(ev)) or not math.isfinite(float(av)):
                errors.append(f"Non-finite number at {path}")
            elif abs(float(ev) - float(av)) > tol:
                errors.append(f"Numeric parity mismatch at {path}: recorded={ev} recomputed={av}")
        elif ev != av:
            errors.append(f"Value mismatch at {path}: recorded={ev!r} recomputed={av!r}")


def verify_recorded_artifacts(
    target_path: Path,
    *,
    allow_code_exec: bool = False,
    repo_root: Path | None = None,
) -> VerificationReport:
    """Offline verification of summary.json, items.jsonl, telemetry.jsonl, and secrets."""
    artifact_dir = target_path.parent if target_path.is_file() else target_path
    summary_path = artifact_dir / "summary.json"
    items_path = artifact_dir / "items.jsonl"
    telemetry_path = artifact_dir / "telemetry.jsonl"
    report_path = artifact_dir / "pareto_report.md"
    checkpoint_path = artifact_dir / "checkpoint.sqlite3"

    errors: list[str] = []
    if not artifact_dir.is_dir():
        return VerificationReport(
            valid=False,
            artifact_dir=str(artifact_dir),
            items_checked=0,
            telemetry_events_checked=0,
            errors=(f"Artifact directory does not exist: {artifact_dir}",),
        )

    for req_file in (summary_path, items_path, telemetry_path):
        if not req_file.is_file():
            errors.append(f"Missing required artifact file: {req_file}")

    if errors:
        return VerificationReport(
            valid=False,
            artifact_dir=str(artifact_dir),
            items_checked=0,
            telemetry_events_checked=0,
            errors=tuple(errors),
        )

    # 1) Strict RFC 8259 parsing (reject NaN / Infinity).
    try:
        summary_raw = loads_json_strict(summary_path.read_text(encoding="utf-8"))
        summary_obj = BenchmarkSummary.model_validate(summary_raw)
    except Exception as exc:
        return VerificationReport(
            valid=False,
            artifact_dir=str(artifact_dir),
            items_checked=0,
            telemetry_events_checked=0,
            errors=(f"Invalid summary.json: {exc}",),
        )

    recorded_items: list[ItemExecutionResult] = []
    for line_no, raw_line in enumerate(
        items_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            row_obj = loads_json_strict(stripped)
            recorded_items.append(ItemExecutionResult.model_validate(row_obj))
        except Exception as exc:
            errors.append(f"items.jsonl line {line_no} invalid: {exc}")

    envelopes: list[dict[str, Any]] = []
    for line_no, raw_line in enumerate(
        telemetry_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            env_obj = loads_json_strict(stripped)
            if not isinstance(env_obj, dict):
                raise ValueError("Telemetry line must be a JSON object")
            envelopes.append(env_obj)
        except Exception as exc:
            errors.append(f"telemetry.jsonl line {line_no} invalid: {exc}")

    # 2) Validate all telemetry envelopes against docs/TELEMETRY_SCHEMA.json.
    try:
        validate_telemetry_envelopes(envelopes, repo_root=repo_root)
    except ValueError as exc:
        errors.append(str(exc))

    if summary_obj.telemetry_event_count != len(envelopes):
        errors.append(
            f"telemetry_event_count mismatch: summary={summary_obj.telemetry_event_count} "
            f"recorded={len(envelopes)}"
        )

    if len(summary_obj.arms_executed) != len(set(summary_obj.arms_executed)):
        errors.append("Duplicate arm names listed in summary.arms_executed")
    if set(summary_obj.arms.keys()) != set(summary_obj.arms_executed):
        errors.append(
            f"Arm key mismatch between summary.arms ({sorted(summary_obj.arms.keys())}) "
            f"and summary.arms_executed ({sorted(summary_obj.arms_executed)})"
        )

    stream_complete_req_ids = {
        str(env.get("request_id") or "")
        for env in envelopes
        if env.get("event_type") == "stream_complete" and env.get("request_id")
    }

    # 3) Check uniqueness, telemetry correlation, error invariants, and grading parity.
    seen_arm_items: set[tuple[str, str]] = set()
    ok_req_to_arm: dict[str, str] = {}
    for item_res in recorded_items:
        pair = (item_res.arm, item_res.item_id)
        if pair in seen_arm_items:
            errors.append(f"Duplicate (arm, item_id) row in items.jsonl: {pair}")
        seen_arm_items.add(pair)

        if item_res.status == "error":
            if item_res.correct:
                errors.append(
                    f"Errored item ({item_res.arm}, {item_res.item_id}) marked correct=True"
                )
            continue

        if not item_res.request_id:
            errors.append(
                f"Completed item ({item_res.arm}, {item_res.item_id}) missing request_id"
            )
        elif item_res.request_id not in stream_complete_req_ids:
            errors.append(
                f"Completed item ({item_res.arm}, {item_res.item_id}) request_id="
                f"{item_res.request_id!r} missing stream_complete event in telemetry.jsonl"
            )
        else:
            if item_res.request_id in ok_req_to_arm:
                errors.append(
                    f"Duplicate request_id {item_res.request_id!r} across completed items"
                )
            ok_req_to_arm[item_res.request_id] = item_res.arm

        if item_res.answer_type == "code":
            # Never spawn subprocesses during --verify-recorded unless explicitly opted in;
            # ItemExecutionResult does not persist harnesses, so skip subprocess re-execution.
            continue
        regraded = grade_answer(
            prediction_text=item_res.response_content,
            expected_answer=item_res.expected_answer,
            answer_type=item_res.answer_type,
            predicted_tool_calls=item_res.response_tool_calls,
            allow_code_exec=False,
        )
        if regraded.correct != item_res.correct:
            errors.append(
                f"Grading parity mismatch on ({item_res.arm}, {item_res.item_id}): "
                f"recorded={item_res.correct} regraded={regraded.correct} ({regraded.grade_reason})"
            )

    # 4) Recompute Pareto stats from items.jsonl and check parity within 1e-9.
    results_by_arm: dict[str, list[ItemExecutionResult]] = {}
    for res in recorded_items:
        results_by_arm.setdefault(res.arm, []).append(res)

    if set(results_by_arm.keys()) != set(summary_obj.arms_executed):
        errors.append(
            f"Arm mismatch between items.jsonl ({sorted(results_by_arm.keys())}) "
            f"and summary.arms_executed ({sorted(summary_obj.arms_executed)})"
        )
    for arm_name in summary_obj.arms_executed:
        arm_count = len(results_by_arm.get(arm_name, []))
        if arm_count != summary_obj.item_count:
            errors.append(
                f"Item count mismatch for arm {arm_name!r}: "
                f"summary.item_count={summary_obj.item_count} recorded={arm_count}"
            )

    recomputed_stats = compute_all_arm_stats(
        results_by_arm,
        arm_order=summary_obj.arms_executed,
        baseline_arm=summary_obj.baseline_arm,
        iso_budget_cap_tokens=summary_obj.iso_budget_cap_tokens,
    )
    recomputed_arms_dict = {arm_name: st.to_dict() for arm_name, st in recomputed_stats.items()}
    _compare_numeric_dicts(summary_obj.arms, recomputed_arms_dict, prefix="arms", errors=errors)

    if "fixed_token_cap" in recomputed_arms_dict:
        arm_iso = recomputed_arms_dict["fixed_token_cap"].get("iso_budget_cap_tokens")
        if (
            summary_obj.iso_budget_cap_tokens is None
            or summary_obj.iso_budget_cap_tokens != arm_iso
        ):
            errors.append(
                "Top-level iso_budget_cap_tokens mismatch: "
                f"summary={summary_obj.iso_budget_cap_tokens} fixed_token_cap={arm_iso}"
            )

    # Verify per-arm detector_eval_ms_p50/p99 directly against telemetry.jsonl step envelopes.
    tel_eval_ms_by_arm: dict[str, list[float]] = {}
    for env in envelopes:
        if env.get("event_type") not in (
            "step_evaluated",
            "pivot_protected",
            "exit_triggered",
            "fail_open",
        ):
            continue
        req_id = str(env.get("request_id") or "")
        arm_for_req = ok_req_to_arm.get(req_id)
        if arm_for_req is None:
            continue
        payload = env.get("payload")
        if isinstance(payload, Mapping):
            raw_eval_ms = payload.get("eval_ms")
            if (
                isinstance(raw_eval_ms, int | float)
                and not isinstance(raw_eval_ms, bool)
                and math.isfinite(float(raw_eval_ms))
                and float(raw_eval_ms) >= 0.0
            ):
                tel_eval_ms_by_arm.setdefault(arm_for_req, []).append(float(raw_eval_ms))

    for arm_name in summary_obj.arms_executed:
        summary_arm = summary_obj.arms.get(arm_name)
        if not isinstance(summary_arm, Mapping):
            continue
        tel_vals = tel_eval_ms_by_arm.get(arm_name, [])
        tel_p50 = percentile_linear(tel_vals, 50.0)
        tel_p99 = percentile_linear(tel_vals, 99.0)
        rec_p50 = summary_arm.get("detector_eval_ms_p50")
        rec_p99 = summary_arm.get("detector_eval_ms_p99")
        if isinstance(rec_p50, int | float) and abs(float(rec_p50) - tel_p50) > 1e-9:
            errors.append(
                f"Telemetry parity mismatch at arms.{arm_name}.detector_eval_ms_p50: "
                f"summary={rec_p50} telemetry={tel_p50}"
            )
        if isinstance(rec_p99, int | float) and abs(float(rec_p99) - tel_p99) > 1e-9:
            errors.append(
                f"Telemetry parity mismatch at arms.{arm_name}.detector_eval_ms_p99: "
                f"summary={rec_p99} telemetry={tel_p99}"
            )

    # Ensure recomputed payload serializes cleanly with allow_nan=False.
    try:
        dumps_json_strict(recomputed_arms_dict)
    except Exception as exc:
        errors.append(f"Strict JSON serialization failed: {exc}")

    # 5) Scan all artifact files (plus SQLite payloads if present) for unredacted secrets.
    env_secrets = [
        os.environ.get(key, "")
        for key in SENSITIVE_ENV_VARS
        if os.environ.get(key, "").strip()
    ]
    for artifact_file in (summary_path, items_path, telemetry_path, report_path):
        if artifact_file.is_file():
            errors.extend(
                _scan_text_for_unredacted_secrets(
                    artifact_file.read_text(encoding="utf-8"),
                    source_name=artifact_file.name,
                    env_secrets=env_secrets,
                )
            )
    if checkpoint_path.is_file():
        try:
            store = CheckpointStore(checkpoint_path)
            for idx, payload_text in enumerate(store.read_all_payload_texts()):
                errors.extend(
                    _scan_text_for_unredacted_secrets(
                        payload_text,
                        source_name=f"checkpoint.sqlite3[{idx}]",
                        env_secrets=env_secrets,
                    )
                )
        except sqlite3.DatabaseError as exc:
            errors.append(f"Invalid checkpoint.sqlite3: {exc}")

    return VerificationReport(
        valid=len(errors) == 0,
        artifact_dir=str(artifact_dir),
        items_checked=len(recorded_items),
        telemetry_events_checked=len(envelopes),
        errors=tuple(errors),
    )

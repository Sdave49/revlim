"""Data models and RFC 8259 strict JSON helpers for RevLim Phase 3 benchmarks."""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from revlim.config import SENSITIVE_HEADERS, RevLimSettings
from revlim.proxy.security import scrub_text_with_secrets

BENCHMARK_SUMMARY_SCHEMA_VERSION = "1.0.0"

ArmName = Literal["observe_baseline", "revlim_active", "fixed_token_cap"]
BenchmarkCategory = Literal[
    "oscillation_loop",
    "pivot_self_correction",
    "clean_reasoning",
    "watchdog_or_tool",
]
AnswerType = Literal["auto", "numeric", "multiple_choice", "tuple", "tool_call", "code"]
ExecutionMode = Literal["offline", "live"]
SuiteName = Literal["offline_core", "calibration", "tier1", "core", "live"]
ReasoningFieldName = Literal["reasoning_content", "reasoning", "reasoning_details"]

ARM_ORDER: tuple[ArmName, ...] = ("observe_baseline", "revlim_active", "fixed_token_cap")
CATEGORY_ORDER: tuple[BenchmarkCategory, ...] = (
    "oscillation_loop",
    "pivot_self_correction",
    "clean_reasoning",
    "watchdog_or_tool",
)


def _reject_nonfinite_constant(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant disallowed per RFC 8259: {token!r}")


def _assert_finite_tree(value: Any, *, path: str = "$") -> None:
    if isinstance(value, bool) or value is None:
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"Non-finite float at {path}: {value!r}")
        return
    if isinstance(value, int | str):
        return
    if isinstance(value, Mapping):
        for k, v in value.items():
            _assert_finite_tree(v, path=f"{path}.{k}")
        return
    if isinstance(value, list | tuple):
        for idx, item in enumerate(value):
            _assert_finite_tree(item, path=f"{path}[{idx}]")
        return


def dumps_json_strict(payload: Any, *, indent: int | None = None) -> str:
    """Serialize JSON strictly per RFC 8259 (rejecting NaN/Inf)."""
    _assert_finite_tree(payload)
    return json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=indent)


def dump_json_strict(path: Path, payload: Any, *, indent: int | None = 2) -> None:
    """Write strictly finite UTF-8 JSON file with parent directory creation."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = dumps_json_strict(payload, indent=indent) + "\n"
    path.write_text(text, encoding="utf-8")


def loads_json_strict(text: str) -> Any:
    """Parse JSON while strictly rejecting NaN, Infinity, and -Infinity constants."""
    return json.loads(text, parse_constant=_reject_nonfinite_constant)


def scrub_json_tree(
    value: Any,
    settings: RevLimSettings,
    *,
    extra_secrets: Iterable[str] = (),
) -> Any:
    """Recursively scrub secrets in string leaves BEFORE JSON serialization."""
    if isinstance(value, str):
        return scrub_text_with_secrets(value, settings, extra_secrets=extra_secrets)
    if isinstance(value, Mapping):
        cleaned: dict[str, Any] = {}
        for k, v in value.items():
            key_str = str(k)
            if key_str.lower() in SENSITIVE_HEADERS:
                cleaned[key_str] = "[REDACTED]"
            else:
                cleaned[key_str] = scrub_json_tree(v, settings, extra_secrets=extra_secrets)
        return cleaned
    if isinstance(value, list):
        return [scrub_json_tree(item, settings, extra_secrets=extra_secrets) for item in value]
    if isinstance(value, tuple):
        return [scrub_json_tree(item, settings, extra_secrets=extra_secrets) for item in value]
    return value


class OfflineTraceSpec(BaseModel):
    """Scripted Call-1 behavior for deterministic offline replay via MockTransport."""

    model_config = ConfigDict(extra="forbid")

    call1_reasoning_steps: list[str] = Field(default_factory=list)
    call1_final_content: str = ""
    call1_tool_calls: list[dict[str, Any]] | None = None
    call1_finish_reason: str = "stop"
    call1_usage: dict[str, Any] | None = None
    inline_think: bool = False
    reasoning_field: ReasoningFieldName = "reasoning_content"
    encrypted_midstream: bool = False
    openrouter_headers: dict[str, str] = Field(default_factory=dict)


class BenchmarkItem(BaseModel):
    """Single reproducible benchmark dataset item."""

    model_config = ConfigDict(extra="forbid")

    item_id: str = Field(min_length=1)
    category: BenchmarkCategory
    prompt: str = Field(min_length=1)
    expected_answer: str
    answer_type: AnswerType = "auto"
    model: str = "deepseek/deepseek-r1"
    stream: bool = True
    tools: list[dict[str, Any]] | None = None
    code_test_harness: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    offline_trace: OfflineTraceSpec | None = None

    @field_validator("item_id")
    @classmethod
    def _validate_item_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("item_id must not be empty")
        return cleaned


class BenchmarkRunConfig(BaseModel):
    """Execution configuration for a benchmark run."""

    model_config = ConfigDict(extra="forbid")

    run_id: str = Field(min_length=1)
    mode: ExecutionMode = "offline"
    suite: SuiteName = "offline_core"
    dataset_path: Path | None = None
    output_dir: Path
    arms: list[ArmName] = Field(default_factory=lambda: list(ARM_ORDER))
    fixed_cap_tokens: int | None = Field(default=None, ge=1)
    upstream_url: str | None = None
    model_override: str | None = None
    api_key_env: str = "OPENROUTER_API_KEY"
    concurrency: int = Field(default=1, ge=1, le=32)
    max_items: int | None = Field(default=None, ge=1)
    resume: bool = False
    offline_tier0: bool = True
    allow_code_exec: bool = False


class ItemExecutionResult(BaseModel):
    """Recorded per-(arm, item_id) execution, response, grading, and telemetry link."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    arm: ArmName
    item_id: str
    category: BenchmarkCategory
    model: str
    stream_requested: bool
    status: Literal["ok", "error"]
    http_status: int | None = None
    request_id: str | None = None
    outcome: str = "unknown"
    capability_mode: str = "UNKNOWN"
    intervened: bool = False
    exit_decision: str | None = None
    pivot_protected_count: int = Field(default=0, ge=0)
    exit_triggered_count: int = Field(default=0, ge=0)
    fail_open_count: int = Field(default=0, ge=0)
    steps_evaluated: int = Field(default=0, ge=0)
    reasoning_tokens: int = Field(default=0, ge=0)
    reasoning_tokens_source: Literal[
        "telemetry_est_reasoning_tokens",
        "upstream_usage_reasoning_tokens",
        "none",
    ] = "none"
    completion_tokens: int = Field(default=0, ge=0)
    prompt_tokens: int = Field(default=0, ge=0)
    est_reasoning_tokens: int = Field(default=0, ge=0)
    exact_usage_reasoning_tokens: int = Field(default=0, ge=0)
    reasoning_estimation_method: Literal["ceil_chars_div_4", "none"] = "none"
    total_billed_tokens: int = Field(default=0, ge=0)
    usage_provenance: Literal[
        "provider_exact",
        "estimated_char4",
        "estimated_aborted_stream",
        "partial_estimated",
        "partial_missing",
        "missing",
    ] = "missing"
    usage_ledger: dict[str, Any] | None = None
    wall_latency_ms: float = Field(default=0.0, ge=0.0)
    detector_eval_ms_values: list[float] = Field(default_factory=list)
    expected_answer: str
    answer_type: AnswerType
    response_content: str = ""
    response_tool_calls: list[dict[str, Any]] | None = None
    extracted_prediction: str | None = None
    correct: bool = False
    grade_reason: str = ""
    error_detail: str | None = None


class BenchmarkSummary(BaseModel):
    """Top-level summary artifact saved to summary.json."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = BENCHMARK_SUMMARY_SCHEMA_VERSION
    run_id: str
    mode: ExecutionMode
    suite: str
    dataset_path: str
    item_count: int = Field(ge=0)
    arms_executed: list[ArmName]
    baseline_arm: ArmName
    iso_budget_cap_tokens: int | None = None
    telemetry_event_count: int = Field(ge=0)
    telemetry_schema_validated: bool = True
    allow_code_exec: bool = False
    arms: dict[str, dict[str, Any]]
    pareto_table_markdown: str

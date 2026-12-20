"""Generate, verify, scrub, and export static Demo Mode artifacts for Vercel (`dist-demo/`)."""

from __future__ import annotations

import asyncio
import gzip
import json
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Any

import jsonschema

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from revlim.bench import (  # noqa: E402
    ARM_ORDER,
    BenchmarkRunConfig,
    loads_json_strict,
    run_benchmark,
    verify_recorded_artifacts,
)
from revlim.bench.runner import load_benchmark_items, resolve_default_dataset  # noqa: E402
from revlim.bench.schema import _assert_finite_tree  # noqa: E402

SCHEMA_PATH = REPO_ROOT / "docs" / "TELEMETRY_SCHEMA.json"
DEFAULT_OUTPUT_PATH = REPO_ROOT / "frontend" / "src" / "demo" / "verifiedDemoBundle.json"
NORMALIZED_DATASET_PATH = "benchmark/fixtures/offline_suite.jsonl"

SHOWCASE_SPEC: tuple[tuple[str, str, str], ...] = (
    (
        "osc_arith_01",
        "Oscillation Loop · Converged Early-Exit",
        "Cuts repetitive arithmetic verification at step 5 via CONVERGED_EXIT (351 vs 765 tokens).",
    ),
    (
        "osc_loopbreaker_05",
        "Oscillation Loop · Loop-Breaker Guard",
        "Triggers LOOP_BREAKER_EXIT past 1,200 reasoning tokens (1,211 vs 1,404 tokens).",
    ),
    (
        "piv_01",
        "Self-Correction Pivot · Protected",
        "PIVOT_PROTECTED clears strikes and preserves exact answer 53 where fixed_token_cap fails.",
    ),
    (
        "clean_geo_01",
        "Clean Multi-Step Reasoning",
        "Completes in 3 concise steps with 0 false exits across every arm.",
    ),
    (
        "watchdog_encrypted_02",
        "Dual-Mode Honesty · Encrypted Midstream",
        "Detects encrypted reasoning trace and holds WATCHDOG_ONLY (intervened: false).",
    ),
    (
        "watchdog_o3_01",
        "Dual-Mode Honesty · Restricted Model",
        "Routes openai/o3-mini strictly to WATCHDOG_ONLY without aborting upstream.",
    ),
    (
        "tool_stream_03",
        "Tool-Calling Stream · Safe Pass-Through",
        "Enforces tool-aware grace/strike thresholds and emits validated compute_orbit tool_calls.",
    ),
)

_FORBIDDEN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("openrouter_key", re.compile(r"sk-or-v1-[A-Za-z0-9._-]+")),
    ("sk_key", re.compile(r"\bsk-[A-Za-z0-9]{16,}")),
    ("bearer_token", re.compile(r"(?i)\bBearer\s+(?!\[REDACTED\b)\S+")),
    (
        "query_token",
        re.compile(
            r"(?i)[?&](?:token|api_key|key|access_token|session_token)=(?!\[REDACTED\b)[^&\s\"']+"
        ),
    ),
    (
        "sensitive_header",
        re.compile(
            r"(?im)\b(?:Authorization|x-api-key|Cookie|Proxy-Authorization|x-revlim-token)"
            r"""["']?\s*[:=]\s*["']?(?!(?:Bearer\s+)?\[REDACTED\b)[^\r\n",}]+"""
        ),
    ),
    ("windows_drive_path", re.compile(r"(?i)\b[A-Z]:(?:\\\\|\\|/)")),
    ("posix_user_path", re.compile(r"/(?:Users|home)/[^\s\"']+")),
)


def _validate_envelopes(envelopes: list[dict[str, Any]]) -> None:
    schema = loads_json_strict(SCHEMA_PATH.read_text(encoding="utf-8"))
    root_validator = jsonschema.Draft202012Validator(schema)
    step_subschema = {"$schema": schema["$schema"], **schema["$defs"]["step_metrics"]}
    step_validator = jsonschema.Draft202012Validator(step_subschema)

    for idx, env in enumerate(envelopes):
        root_validator.validate(env)
        if env.get("event_type") in (
            "step_evaluated",
            "pivot_protected",
            "exit_triggered",
            "fail_open",
        ):
            step_validator.validate(env.get("payload"))
        elif idx < 0:
            raise AssertionError("unreachable")


def _scan_text_clean(text: str) -> list[str]:
    errors: list[str] = []
    for label, pattern in _FORBIDDEN_PATTERNS:
        match = pattern.search(text)
        if match is not None:
            errors.append(f"Forbidden {label} pattern found: {match.group(0)!r}")
    return errors


def export_verified_demo_bundle(output_path: Path = DEFAULT_OUTPUT_PATH) -> dict[str, Any]:
    """Run Phase 3 offline benchmark, verify integrity, scrub paths, and write JSON bundle."""
    os.environ["REVLIM_OFFLINE_TIER0"] = "1"
    os.environ["PYTHONUTF8"] = "1"

    dataset_path = resolve_default_dataset("offline_core", REPO_ROOT)
    dataset_items = load_benchmark_items(dataset_path)
    prompts_by_id = {item.item_id: item.prompt for item in dataset_items}

    with tempfile.TemporaryDirectory(
        prefix="revlim-demo-export-", ignore_cleanup_errors=True
    ) as tmp_dir_raw:
        tmp_dir = Path(tmp_dir_raw)
        cfg = BenchmarkRunConfig(
            run_id="revlim-demo-offline-core",
            mode="offline",
            suite="offline_core",
            dataset_path=dataset_path,
            output_dir=tmp_dir,
            arms=list(ARM_ORDER),
            offline_tier0=True,
            allow_code_exec=False,
        )
        asyncio.run(run_benchmark(cfg))

        report = verify_recorded_artifacts(tmp_dir, allow_code_exec=False, repo_root=REPO_ROOT)
        if not report.valid:
            raise RuntimeError(
                "verify_recorded_artifacts failed: " + "; ".join(report.errors)
            )

        summary_raw = loads_json_strict((tmp_dir / "summary.json").read_text(encoding="utf-8"))
        items_raw = [
            loads_json_strict(line)
            for line in (tmp_dir / "items.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        telemetry_raw = [
            loads_json_strict(line)
            for line in (tmp_dir / "telemetry.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    summary_raw["dataset_path"] = NORMALIZED_DATASET_PATH

    events_by_request: dict[str, list[dict[str, Any]]] = {}
    for env in telemetry_raw:
        req_id = str(env["request_id"])
        events_by_request.setdefault(req_id, []).append(env)

    items_by_id_arm: dict[str, dict[str, dict[str, Any]]] = {}
    for row in items_raw:
        iid = str(row["item_id"])
        arm = str(row["arm"])
        items_by_id_arm.setdefault(iid, {})[arm] = row

    showcase_map = {iid: (title, note) for iid, title, note in SHOWCASE_SPEC}
    for showcase_id, _, _ in SHOWCASE_SPEC:
        arm_rows = items_by_id_arm.get(showcase_id)
        if not arm_rows:
            raise RuntimeError(f"Showcase item {showcase_id!r} missing from recorded benchmark")
        seen_req_ids: set[str] = set()
        for arm_name in ARM_ORDER:
            row = arm_rows.get(arm_name)
            if row is None:
                raise RuntimeError(
                    f"Showcase item {showcase_id!r} missing arm {arm_name!r}"
                )
            req_id = str(row.get("request_id") or "")
            if not req_id:
                raise RuntimeError(
                    f"Showcase item ({showcase_id!r}, {arm_name!r}) missing request_id"
                )
            if req_id in seen_req_ids:
                raise RuntimeError(
                    f"Showcase item {showcase_id!r} reused request_id {req_id!r}"
                )
            seen_req_ids.add(req_id)

    ordered_item_ids = [iid for iid, _, _ in SHOWCASE_SPEC] + [
        it.item_id for it in dataset_items if it.item_id not in showcase_map
    ]

    exported_envelopes: list[dict[str, Any]] = []
    scenarios: list[dict[str, Any]] = []
    for iid in ordered_item_ids:
        arm_rows = items_by_id_arm[iid]
        sample_row = arm_rows["revlim_active"]
        title, note = showcase_map.get(
            iid,
            (
                f"{sample_row['category']} · {iid}",
                f"Verified offline replay for {iid} across all 3 comparison arms.",
            ),
        )
        arms_payload: dict[str, Any] = {}
        for arm_name in ARM_ORDER:
            row = arm_rows[arm_name]
            req_id = str(row["request_id"])
            req_events = events_by_request.get(req_id, [])
            if not req_events:
                raise RuntimeError(f"No telemetry envelopes for ({iid}, {arm_name}, {req_id})")
            exported_envelopes.extend(req_events)
            arms_payload[arm_name] = {
                "request_id": req_id,
                "status": row["status"],
                "outcome": row["outcome"],
                "capability_mode": row["capability_mode"],
                "intervened": bool(row["intervened"]),
                "exit_decision": row["exit_decision"],
                "pivot_protected_count": int(row["pivot_protected_count"]),
                "exit_triggered_count": int(row["exit_triggered_count"]),
                "fail_open_count": int(row["fail_open_count"]),
                "steps_evaluated": int(row["steps_evaluated"]),
                "reasoning_tokens": int(row["reasoning_tokens"]),
                "reasoning_tokens_source": row["reasoning_tokens_source"],
                "completion_tokens": int(row["completion_tokens"]),
                "prompt_tokens": int(row["prompt_tokens"]),
                "wall_latency_ms": float(row["wall_latency_ms"]),
                "extracted_prediction": row["extracted_prediction"],
                "correct": bool(row["correct"]),
                "grade_reason": row["grade_reason"],
                "events": req_events,
            }

        scenarios.append(
            {
                "item_id": iid,
                "title": title,
                "note": note,
                "featured": iid in showcase_map,
                "category": sample_row["category"],
                "model": sample_row["model"],
                "prompt": prompts_by_id[iid],
                "expected_answer": sample_row["expected_answer"],
                "answer_type": sample_row["answer_type"],
                "stream_requested": bool(sample_row["stream_requested"]),
                "arms": arms_payload,
            }
        )

    _validate_envelopes(exported_envelopes)

    bundle: dict[str, Any] = {
        "schema_version": "1.0.0",
        "source_label": "Verified Offline Tier-0 Replay (15-item fixture suite)",
        "verification": {
            "verified": True,
            "items_checked": report.items_checked,
            "telemetry_events_checked": report.telemetry_events_checked,
        },
        "summary": summary_raw,
        "scenarios": scenarios,
    }
    _assert_finite_tree(bundle)

    serialized = json.dumps(bundle, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    scan_errors = _scan_text_clean(serialized)
    if scan_errors:
        raise RuntimeError("Demo bundle safety scan failed: " + "; ".join(scan_errors))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(serialized)

    raw_bytes = len(serialized.encode("utf-8"))
    gz_bytes = len(gzip.compress(serialized.encode("utf-8"), compresslevel=9))
    print(
        f"Exported verified demo bundle to {output_path}: "
        f"{len(scenarios)} scenarios, {len(exported_envelopes)} telemetry envelopes, "
        f"raw={raw_bytes} B, gzip={gz_bytes} B"
    )
    return bundle


if __name__ == "__main__":
    export_verified_demo_bundle()

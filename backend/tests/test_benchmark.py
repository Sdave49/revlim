"""Offline deterministic tests for Phase 3 RevLim benchmark, grader, and Pareto stats."""

from __future__ import annotations

import asyncio
import contextlib
import copy
import io
import json
import logging
import os
import shutil
import sqlite3
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import pytest

from revlim.bench import (
    BenchmarkItem,
    BenchmarkRunConfig,
    CheckpointStore,
    ContextConditionedMockTransport,
    FixedTokenCapDetector,
    ItemExecutionResult,
    OfflineTraceSpec,
    compute_all_arm_stats,
    compute_arm_stats,
    dumps_json_strict,
    extract_final_answer,
    grade_answer,
    loads_json_strict,
    percentile_linear,
    run_benchmark,
    verify_recorded_artifacts,
)
from revlim.bench.mock_upstream import extract_candidate_from_reasoning_prefix
from revlim.bench.runner import _scan_text_for_unredacted_secrets, validate_telemetry_envelopes
from revlim.cli import _attach_secret_filter
from revlim.cli import main as cli_main
from revlim.config import RevLimSettings
from revlim.detector import DetectorConfig, Embedder, RevLimDetector, StepDecision
from revlim.proxy import create_app

REPO_ROOT = Path(__file__).resolve().parents[2]
OFFLINE_SUITE_PATH = REPO_ROOT / "benchmark" / "fixtures" / "offline_suite.jsonl"


def _cli_base_cmd() -> list[str]:
    scripts_dir = Path(sys.executable).parent
    exe_name = "revlim.exe" if sys.platform == "win32" else "revlim"
    revlim_exe = scripts_dir / exe_name
    return [str(revlim_exe)] if revlim_exe.is_file() else [sys.executable, "-m", "revlim.cli"]


def test_grader_nested_latex_fractions_decimals_tuples_and_assignments() -> None:
    """Grader handles nested \\boxed, signed \\dfrac/\\tfrac, fractions, -0.0, and tuples."""
    assert grade_answer(
        prediction_text=r"Therefore, the result is \boxed{\frac{1}{2}}.",
        expected_answer="0.5",
    ).correct is True

    assert grade_answer(
        prediction_text=r"Final answer: \boxed{\dfrac{2}{4}}",
        expected_answer="0.50",
    ).correct is True

    assert grade_answer(
        prediction_text=r"\boxed{\tfrac{-3}{4}}",
        expected_answer=r"-\frac{3}{4}",
    ).correct is True

    assert grade_answer(
        prediction_text=r"\boxed{\frac{1}{-2}}",
        expected_answer="-0.5",
    ).correct is True

    assert grade_answer(
        prediction_text=r"\boxed{x = 42}",
        expected_answer="42",
    ).correct is True

    assert grade_answer(
        prediction_text="Final answer: -0.0",
        expected_answer="0.0",
    ).correct is True

    # Strict integer mismatch and strict zero-tolerance rejection.
    assert grade_answer(prediction_text="10000001", expected_answer="10000000").correct is False
    assert grade_answer(prediction_text="1e-7", expected_answer="0").correct is False
    assert grade_answer(prediction_text="0.5001", expected_answer="0.5").correct is False

    # Coordinate/tuple comma preservation: "(1, 2)" must NEVER collapse into "(12)".
    assert grade_answer(
        prediction_text=r"\boxed{(1, 2)}",
        expected_answer="(12)",
        answer_type="tuple",
    ).correct is False
    assert grade_answer(
        prediction_text=r"\boxed{(12)}",
        expected_answer="(1, 2)",
        answer_type="tuple",
    ).correct is False
    assert grade_answer(
        prediction_text=r"\boxed{(1/2, -0.0)}",
        expected_answer="(0.5, 0)",
        answer_type="tuple",
    ).correct is True
    assert grade_answer(
        prediction_text=r"\boxed{[1,000, 2]}",
        expected_answer="[1000, 2]",
        answer_type="tuple",
    ).correct is True
    assert grade_answer(
        prediction_text=r"Set is \boxed{\{1, 2\}}",
        expected_answer="{1, 2}",
    ).correct is True

    # Closed <think> blocks stripped; unclosed <think> yields no extracted final answer.
    assert grade_answer(
        prediction_text="<think>Draft \\boxed{99}</think>\nFinal answer: \\boxed{42}",
        expected_answer="42",
    ).correct is True
    assert extract_final_answer("<think>Stuck thinking \\boxed{42}") is None


def test_grader_multiple_choice_tool_calls_dos_bounds_and_code_safety(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Grader guards MC prose traps, tool calls, malformed/huge inputs, and code env."""
    # Multiple choice: reject lowercase "a" in ordinary prose.
    assert (
        grade_answer(
            prediction_text="A bird flew away and the answer is a mystery.",
            expected_answer="A",
            answer_type="multiple_choice",
        ).correct
        is False
    )
    assert (
        grade_answer(
            prediction_text="We need a better option, perhaps option a good start.",
            expected_answer="A",
            answer_type="multiple_choice",
        ).correct
        is False
    )
    assert (
        grade_answer(
            prediction_text="After checking all four choices, the answer is (b).",
            expected_answer="B",
            answer_type="multiple_choice",
        ).correct
        is True
    )
    assert (
        grade_answer(
            prediction_text="Therefore:\n\\boxed{\\text{C}}",
            expected_answer="C",
            answer_type="multiple_choice",
        ).correct
        is True
    )
    assert (
        grade_answer(
            prediction_text="Reasoning complete.\nD.",
            expected_answer="D",
            answer_type="multiple_choice",
        ).correct
        is True
    )

    # Structural tool_call grading (key-order insensitive, safe on malformed JSON).
    expected_tc = json.dumps({"name": "lookup_quote", "arguments": {"ticker": "NVDA", "limit": 5}})
    assert (
        grade_answer(
            prediction_text="",
            expected_answer=expected_tc,
            answer_type="tool_call",
            predicted_tool_calls=[
                {
                    "function": {
                        "name": "lookup_quote",
                        "arguments": '{"limit": 5, "ticker": "NVDA"}',
                    }
                }
            ],
        ).correct
        is True
    )
    assert (
        grade_answer(
            prediction_text="",
            expected_answer=expected_tc,
            answer_type="tool_call",
            predicted_tool_calls=[
                {"function": {"name": "lookup_quote", "arguments": "{broken_json"}}
            ],
        ).correct
        is False
    )

    # DoS / malformed / non-finite bounds never raise or hang.
    t0 = time.perf_counter()
    for bad_pred in (
        "",
        "   ",
        r"\boxed{\frac{1}{0}}",
        r"\boxed{\frac{1}{2",
        "Final answer: NaN",
        "Final answer: Infinity",
        "Final answer: -inf",
        "Final answer: 1e10000",
        "Final answer: " + ("9" * 5000),
    ):
        res = grade_answer(prediction_text=bad_pred, expected_answer="1")
        assert res.correct is False
    assert (time.perf_counter() - t0) < 0.5

    # Code grading: disabled by default; scrubbed env + timeout when explicitly enabled.
    disabled_res = grade_answer(
        prediction_text="```python\ndef add(a, b): return a + b\n```",
        expected_answer="code_pass",
        answer_type="code",
        code_test_harness="assert add(2, 3) == 5",
        allow_code_exec=False,
    )
    assert disabled_res.correct is False
    assert disabled_res.grade_reason == "code_exec_disabled"

    secret_val = "sk-or-v1-SUBPROCESSSECRET999"
    monkeypatch.setenv("OPENROUTER_API_KEY", secret_val)
    env_check = grade_answer(
        prediction_text=(
            "```python\n"
            "import os\n"
            "def has_secret():\n"
            "    return 'OPENROUTER_API_KEY' in os.environ\n"
            "```"
        ),
        expected_answer="code_pass",
        answer_type="code",
        code_test_harness="assert has_secret() is False",
        allow_code_exec=True,
        code_timeout_s=5.0,
    )
    assert env_check.correct is True

    # Infinite stdout spam + infinite loop capped cleanly via subprocess timeout.
    timeout_res = grade_answer(
        prediction_text="```python\nwhile True:\n    print('spam' * 100)\n```",
        expected_answer="code_pass",
        answer_type="code",
        code_test_harness="assert True",
        allow_code_exec=True,
        code_timeout_s=0.4,
    )
    assert timeout_res.correct is False
    assert timeout_res.grade_reason == "code_timeout"


def test_pareto_stats_edge_cases_and_strict_json_purity() -> None:
    """Pareto math guards empty/1-item lists, excludes error 0-tokens, and rejects NaN/Inf."""
    assert percentile_linear([], 50.0) == 0.0
    assert percentile_linear([42.0], 99.0) == 42.0
    assert percentile_linear([10.0, 20.0], 50.0) == 15.0

    # Strict RFC 8259 allow_nan=False enforcement.
    with pytest.raises(ValueError):
        dumps_json_strict({"val": float("nan")})
    with pytest.raises(ValueError):
        dumps_json_strict({"val": float("inf")})
    with pytest.raises(ValueError):
        loads_json_strict('{"val": NaN}')

    def _mk_item(
        arm: Any,
        item_id: str,
        cat: Any,
        *,
        status: Any = "ok",
        tokens: int = 100,
        latency: float = 10.0,
        correct: bool = True,
        intervened: bool = False,
        eval_ms: list[float] | None = None,
    ) -> ItemExecutionResult:
        return ItemExecutionResult(
            run_id="r-edge",
            arm=arm,
            item_id=item_id,
            category=cat,
            model="deepseek/deepseek-r1",
            stream_requested=True,
            status=status,
            reasoning_tokens=tokens,
            reasoning_tokens_source="telemetry_est_reasoning_tokens" if status == "ok" else "none",
            wall_latency_ms=latency,
            detector_eval_ms_values=eval_ms or [1.0],
            expected_answer="1",
            answer_type="numeric",
            correct=correct,
            intervened=intervened,
        )

    # Errored item with tokens=0 must NOT inflate savings or lower mean_reasoning_tokens,
    # and paired comparison must exclude items missing in active arm.
    base_items = [
        _mk_item("observe_baseline", "i1", "oscillation_loop", tokens=100, latency=20.0),
        _mk_item("observe_baseline", "i2", "oscillation_loop", tokens=100, latency=20.0),
        _mk_item("observe_baseline", "i3", "oscillation_loop", tokens=1000, latency=100.0),
    ]
    act_items = [
        _mk_item(
            "revlim_active", "i1", "oscillation_loop", tokens=50, latency=10.0, intervened=True
        ),
        _mk_item(
            "revlim_active", "i2", "oscillation_loop", tokens=50, latency=10.0, intervened=True
        ),
        _mk_item(
            "revlim_active",
            "i3",
            "oscillation_loop",
            status="error",
            tokens=0,
            latency=1.0,
            correct=False,
        ),
    ]
    stats = compute_all_arm_stats(
        {"observe_baseline": base_items, "revlim_active": act_items},
        arm_order=["observe_baseline", "revlim_active"],
        baseline_arm="observe_baseline",
    )
    act_st = stats["revlim_active"]
    assert act_st.total_items == 3
    assert act_st.completed_items == 2
    assert act_st.error_count == 1
    assert act_st.accuracy == pytest.approx(2 / 3)
    assert act_st.completed_accuracy == pytest.approx(1.0)
    # Completed items only: mean(50, 50) = 50 (0-token error excluded!); paired base mean = 100.
    assert act_st.mean_reasoning_tokens == pytest.approx(50.0)
    assert act_st.reasoning_tokens_saved_pct == pytest.approx(50.0)
    assert act_st.wall_latency_ms_p95 == pytest.approx(10.0)

    # Zero baseline tokens yields 0.0% savings safely without ZeroDivisionError.
    zero_base = [_mk_item("observe_baseline", "z1", "clean_reasoning", tokens=0)]
    zero_act = [_mk_item("revlim_active", "z1", "clean_reasoning", tokens=0)]
    zero_stats = compute_arm_stats("revlim_active", zero_act, baseline_results=zero_base)
    assert zero_stats.reasoning_tokens_saved_pct == 0.0

    # Empty arm stats produce finite zeroes cleanly.
    empty_stats = compute_arm_stats("revlim_active", [])
    assert empty_stats.accuracy == 0.0
    assert empty_stats.wall_latency_ms_p95 == 0.0
    dumps_json_strict(empty_stats.to_dict())


@pytest.mark.anyio
async def test_full_offline_benchmark_end_to_end_and_context_conditioned_arms(
    tmp_path: Path,
) -> None:
    """Full end-to-end offline benchmark runs through real FastAPI proxy across all 3 arms."""
    out_dir = tmp_path / "bench_full"
    cfg = BenchmarkRunConfig(
        run_id="test-e2e-001",
        mode="offline",
        suite="offline_core",
        dataset_path=OFFLINE_SUITE_PATH,
        output_dir=out_dir,
        # Intentionally pass fixed_token_cap first to verify auto-ordering LAST when cap is None.
        arms=["fixed_token_cap", "observe_baseline", "revlim_active"],
        offline_tier0=True,
    )
    summary = await run_benchmark(cfg)

    assert summary.arms_executed == ["observe_baseline", "revlim_active", "fixed_token_cap"]
    assert summary.item_count == 15
    assert summary.telemetry_schema_validated is True
    assert summary.iso_budget_cap_tokens is not None and summary.iso_budget_cap_tokens > 0

    obs = summary.arms["observe_baseline"]
    act = summary.arms["revlim_active"]
    cap = summary.arms["fixed_token_cap"]

    # Capability & savings assertions across all 4 categories.
    assert obs["accuracy"] == pytest.approx(1.0)
    assert act["accuracy"] == pytest.approx(1.0)
    assert act["error_count"] == 0
    assert act["false_exit_rate"] == 0.0
    assert act["harmful_exit_count"] == 0
    assert act["pivot_protected_count"] >= 3
    assert act["mean_reasoning_tokens"] < obs["mean_reasoning_tokens"]
    assert act["reasoning_tokens_saved_pct"] > 15.0
    assert act["categories"]["oscillation_loop"]["reasoning_tokens_saved_pct"] > 30.0
    assert act["categories"]["oscillation_loop"]["intervened_count"] == 5
    assert act["categories"]["pivot_self_correction"]["accuracy"] == pytest.approx(1.0)
    assert act["categories"]["clean_reasoning"]["false_exit_rate"] == 0.0
    assert act["categories"]["watchdog_or_tool"]["accuracy"] == pytest.approx(1.0)
    assert act["categories"]["watchdog_or_tool"]["intervened_count"] == 0

    # Iso-budget fixed cap loses accuracy on pivots because Call 2 sees pre-pivot wrong reasoning!
    assert cap["categories"]["pivot_self_correction"]["accuracy"] == pytest.approx(0.0)
    assert cap["harmful_exit_count"] == 3
    assert act["accuracy"] > cap["accuracy"]

    # Verify files, strict JSON purity, zero-drop telemetry & Draft202012Validator compliance.
    items_rows = [
        loads_json_strict(line)
        for line in (out_dir / "items.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(items_rows) == 45

    act_by_id = {r["item_id"]: r for r in items_rows if r["arm"] == "revlim_active"}
    assert act_by_id["osc_loopbreaker_05"]["exit_decision"] == "LOOP_BREAKER_EXIT"
    assert act_by_id["osc_mc_04"]["intervened"] is True
    assert act_by_id["osc_mc_04"]["stream_requested"] is False
    assert act_by_id["watchdog_o3_01"]["capability_mode"] == "WATCHDOG_ONLY"
    assert act_by_id["watchdog_o3_01"]["intervened"] is False
    assert act_by_id["watchdog_encrypted_02"]["capability_mode"] == "WATCHDOG_ONLY"
    assert act_by_id["watchdog_encrypted_02"]["intervened"] is False
    assert act_by_id["tool_stream_03"]["response_tool_calls"] is not None
    assert act_by_id["tool_nonstream_04"]["response_tool_calls"] is not None

    telemetry_rows = [
        loads_json_strict(line)
        for line in (out_dir / "telemetry.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(telemetry_rows) == summary.telemetry_event_count
    assert len(telemetry_rows) > 250  # Well beyond maxsize=64; zero-drop drained concurrently.
    validate_telemetry_envelopes(telemetry_rows, repo_root=REPO_ROOT)

    report = verify_recorded_artifacts(out_dir, repo_root=REPO_ROOT)
    assert report.valid is True, report.errors
    assert report.items_checked == 45
    assert report.telemetry_events_checked == len(telemetry_rows)


@pytest.mark.anyio
async def test_checkpoint_resume_and_verify_recorded_tamper_detection(tmp_path: Path) -> None:
    """Checkpoint --resume completes partial runs; --verify-recorded catches tampering."""
    subset_items = [
        BenchmarkItem.model_validate(loads_json_strict(line))
        for line in OFFLINE_SUITE_PATH.read_text(encoding="utf-8").splitlines()[:6]
        if line.strip()
    ]
    full_dir = tmp_path / "full_run"
    full_cfg = BenchmarkRunConfig(
        run_id="resume-parity-run",
        mode="offline",
        suite="offline_core",
        output_dir=full_dir,
        arms=["observe_baseline", "revlim_active"],
        offline_tier0=True,
    )
    full_summary = await run_benchmark(full_cfg, items_override=subset_items)

    # Seed a partial checkpoint containing 3 completed items + 1 error item in observe_baseline.
    resume_dir = tmp_path / "resume_run"
    store = CheckpointStore(resume_dir / "checkpoint.sqlite3")
    seed_settings = RevLimSettings(offline_tier0=True)
    full_item_rows = [
        ItemExecutionResult.model_validate(loads_json_strict(line))
        for line in (full_dir / "items.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    full_tel_rows = [
        loads_json_strict(line)
        for line in (full_dir / "telemetry.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    obs_rows = [r for r in full_item_rows if r.arm == "observe_baseline"]
    for ok_row in obs_rows[:3]:
        rel_tel = [e for e in full_tel_rows if e.get("request_id") == ok_row.request_id]
        store.save_item(result=ok_row, telemetry_envelopes=rel_tel, settings=seed_settings)
    # Item 4 recorded as an error -> resume MUST re-run it.
    err_row = obs_rows[3].model_copy(
        update={
            "status": "error",
            "correct": False,
            "reasoning_tokens": 0,
            "error_detail": "transient",
        }
    )
    store.save_item(result=err_row, telemetry_envelopes=[], settings=seed_settings)

    resume_cfg = BenchmarkRunConfig(
        run_id="resume-parity-run",
        mode="offline",
        suite="offline_core",
        output_dir=resume_dir,
        arms=["observe_baseline", "revlim_active"],
        resume=True,
        offline_tier0=True,
    )
    resumed_summary = await run_benchmark(resume_cfg, items_override=subset_items)

    assert resumed_summary.arms["observe_baseline"]["accuracy"] == pytest.approx(
        full_summary.arms["observe_baseline"]["accuracy"]
    )
    assert resumed_summary.arms["revlim_active"]["accuracy"] == pytest.approx(
        full_summary.arms["revlim_active"]["accuracy"]
    )
    assert resumed_summary.arms["observe_baseline"]["mean_reasoning_tokens"] == pytest.approx(
        full_summary.arms["observe_baseline"]["mean_reasoning_tokens"]
    )
    assert verify_recorded_artifacts(resume_dir, repo_root=REPO_ROOT).valid is True

    # Tamper detection checks in verify_recorded_artifacts:
    # 1) Numeric summary mismatch.
    bad_sum_dir = tmp_path / "bad_summary"
    bad_sum_dir.mkdir()
    for fname in ("summary.json", "items.jsonl", "telemetry.jsonl", "pareto_report.md"):
        (bad_sum_dir / fname).write_text(
            (resume_dir / fname).read_text(encoding="utf-8"), encoding="utf-8"
        )
    tampered_sum = loads_json_strict((bad_sum_dir / "summary.json").read_text(encoding="utf-8"))
    tampered_sum["arms"]["revlim_active"]["accuracy"] = 0.123
    (bad_sum_dir / "summary.json").write_text(dumps_json_strict(tampered_sum), encoding="utf-8")
    rep_sum = verify_recorded_artifacts(bad_sum_dir, repo_root=REPO_ROOT)
    assert rep_sum.valid is False
    assert any("Numeric parity mismatch" in e for e in rep_sum.errors)

    # 2) Invalid telemetry schema in telemetry.jsonl.
    bad_tel_text = (bad_sum_dir / "telemetry.jsonl").read_text(encoding="utf-8")
    (bad_sum_dir / "summary.json").write_text(
        (resume_dir / "summary.json").read_text(encoding="utf-8"), encoding="utf-8"
    )
    (bad_sum_dir / "telemetry.jsonl").write_text(
        bad_tel_text + '{"schema_version":"2.0.0","event_type":"bogus"}\n', encoding="utf-8"
    )
    rep_tel = verify_recorded_artifacts(bad_sum_dir, repo_root=REPO_ROOT)
    assert rep_tel.valid is False

    # 3) Unredacted secret leaked into pareto_report.md.
    (bad_sum_dir / "telemetry.jsonl").write_text(bad_tel_text, encoding="utf-8")
    (bad_sum_dir / "pareto_report.md").write_text(
        "Leaked sk-or-v1-UNREDACTEDSECRET12345\n", encoding="utf-8"
    )
    rep_sec = verify_recorded_artifacts(bad_sum_dir, repo_root=REPO_ROOT)
    assert rep_sec.valid is False
    assert any("unredacted" in e.lower() for e in rep_sec.errors)


@pytest.mark.anyio
async def test_fixed_cap_fallback_and_per_item_error_isolation_no_secret_leak(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """fixed_token_cap works standalone, emits schema-valid steps, and isolates upstream errors."""
    # 1) Standalone fixed_token_cap without revlim_active falls back cleanly to positive default.
    single_item = [
        BenchmarkItem.model_validate(
            loads_json_strict(OFFLINE_SUITE_PATH.read_text(encoding="utf-8").splitlines()[0])
        )
    ]
    solo_dir = tmp_path / "solo_cap"
    solo_summary = await run_benchmark(
        BenchmarkRunConfig(
            run_id="solo-cap-run",
            mode="offline",
            suite="offline_core",
            output_dir=solo_dir,
            arms=["fixed_token_cap"],
            offline_tier0=True,
        ),
        items_override=single_item,
    )
    assert solo_summary.iso_budget_cap_tokens == 256
    assert verify_recorded_artifacts(solo_dir, repo_root=REPO_ROOT).valid is True

    # 2) FixedTokenCapDetector emits valid RevLimDetector StepEvaluation envelopes.
    emb = Embedder(offline_tier0=True)
    emb.preload(allow_network=False)
    cap_det = FixedTokenCapDetector(cap_tokens=10, config=DetectorConfig(), embedder=emb)
    assert isinstance(cap_det, RevLimDetector)
    step_evals = cap_det.process_text(("word " * 60) + "\n\n")
    assert len(step_evals) == 1
    assert step_evals[0].metrics.decision == StepDecision.LOOP_BREAKER_EXIT
    validate_telemetry_envelopes(
        [step_evals[0].to_telemetry_envelope(request_id="req-cap-1", timestamp_ms=100)],
        repo_root=REPO_ROOT,
    )

    # 3) Per-item upstream error isolation & secret scrubbing in live mode (mocked via create_app).
    secret_key = "sk-or-v1-LIVEBENCHSECRET999888"
    monkeypatch.setenv("OPENROUTER_API_KEY", secret_key)

    def faulty_handler(request: httpx.Request) -> httpx.Response:
        body = loads_json_strict(request.content.decode("utf-8"))
        prompt = body["messages"][-1]["content"]
        if "FAIL_ME" in prompt:
            return httpx.Response(
                500,
                text=f"Upstream rejected Authorization: Bearer {secret_key} ?token=rawtok123",
            )
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=(
                b'data: {"id":"ok1","created":1,"model":"m","choices":[{"index":0,'
                b'"delta":{"content":"Final answer: 7"},"finish_reason":"stop"}]}\n\n'
                b"data: [DONE]\n\n"
            ),
        )

    # Verify ContextConditionedMockTransport preserves Call-2 isolation on premature empty prefix.
    transport = ContextConditionedMockTransport(single_item)
    empty_c2_req = httpx.Request(
        "POST",
        "http://127.0.0.1:8000/v1/chat/completions",
        json={
            "model": "deepseek/deepseek-r1",
            "stream": True,
            "messages": [
                {"role": "user", "content": single_item[0].prompt},
                {"role": "assistant", "content": "Checking problem setup without any answer."},
                {
                    "role": "user",
                    "content": (
                        "Your reasoning has converged. "
                        "Provide only the concise, direct final answer."
                    ),
                },
            ],
        },
    )
    resp_empty_c2 = transport.handle_request(empty_c2_req)
    assert resp_empty_c2.status_code == 200

    # Exercise live-mode per-item error isolation inside run_benchmark (via upstream MockTransport)
    from revlim.bench import runner as bench_runner

    def _live_err_app_factory(
        settings: RevLimSettings | None = None,
        *,
        upstream_transport: Any = None,
        detector_factory: Any = None,
    ) -> Any:
        return create_app(
            settings,
            upstream_transport=httpx.MockTransport(faulty_handler),
            detector_factory=detector_factory,
        )

    monkeypatch.setattr(bench_runner, "create_app", _live_err_app_factory)
    err_items = [
        BenchmarkItem(
            item_id="err_item_1",
            category="clean_reasoning",
            prompt="FAIL_ME please",
            expected_answer="7",
            answer_type="numeric",
        ),
        BenchmarkItem(
            item_id="ok_item_2",
            category="clean_reasoning",
            prompt="OK_ITEM please",
            expected_answer="7",
            answer_type="numeric",
        ),
    ]
    live_err_dir = tmp_path / "live_err_isolation"
    live_summary = await run_benchmark(
        BenchmarkRunConfig(
            run_id="live-err-isolation",
            mode="live",
            suite="live",
            output_dir=live_err_dir,
            arms=["observe_baseline", "revlim_active"],
            upstream_url="http://127.0.0.1:8000/v1",
            offline_tier0=True,
        ),
        items_override=err_items,
    )
    assert live_summary.arms["revlim_active"]["error_count"] == 1
    assert live_summary.arms["revlim_active"]["completed_items"] == 1
    assert live_summary.arms["revlim_active"]["accuracy"] == pytest.approx(0.5)
    assert live_summary.arms["revlim_active"]["completed_accuracy"] == pytest.approx(1.0)
    assert verify_recorded_artifacts(live_err_dir, repo_root=REPO_ROOT).valid is True
    for artifact in ("summary.json", "items.jsonl", "telemetry.jsonl", "pareto_report.md"):
        content = (live_err_dir / artifact).read_text(encoding="utf-8")
        assert secret_key not in content
        assert "rawtok123" not in content
    cp_live = CheckpointStore(live_err_dir / "checkpoint.sqlite3")
    for payload_text in cp_live.read_all_payload_texts():
        assert secret_key not in payload_text
        assert "rawtok123" not in payload_text

    # 4) Custom non-sk API key via api_key_env echoed in error + stream is scrubbed across 5 files.
    custom_secret = "my-local-vllm-secret-998877"
    monkeypatch.setenv("CUSTOM_VLLM_KEY", custom_secret)

    def _custom_key_handler(request: httpx.Request) -> httpx.Response:
        body = loads_json_strict(request.content.decode("utf-8"))
        if "ERR_CUSTOM" in body["messages"][-1]["content"]:
            return httpx.Response(401, text=f"Bad key={custom_secret}")
        chunk = (
            'data: {"id":"ck1","created":1,"model":"m","choices":[{"index":0,'
            f'"delta":{{"content":"Echo {custom_secret} Final answer: 7"}},'
            '"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n'
        )
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=chunk.encode("utf-8"),
        )

    monkeypatch.setattr(
        bench_runner,
        "create_app",
        lambda settings=None, *, upstream_transport=None, detector_factory=None: create_app(
            settings,
            upstream_transport=httpx.MockTransport(_custom_key_handler),
            detector_factory=detector_factory,
        ),
    )
    custom_dir = tmp_path / "custom_non_sk_scrub"
    await run_benchmark(
        BenchmarkRunConfig(
            run_id="custom-non-sk",
            mode="live",
            suite="live",
            output_dir=custom_dir,
            arms=["observe_baseline"],
            upstream_url="http://127.0.0.1:8000/v1",
            api_key_env="CUSTOM_VLLM_KEY",
            offline_tier0=True,
        ),
        items_override=[
            BenchmarkItem(
                item_id="err_c",
                category="clean_reasoning",
                prompt="ERR_CUSTOM",
                expected_answer="7",
                answer_type="numeric",
            ),
            BenchmarkItem(
                item_id="ok_c",
                category="clean_reasoning",
                prompt="OK_CUSTOM",
                expected_answer="7",
                answer_type="numeric",
            ),
        ],
    )
    for artifact in ("summary.json", "items.jsonl", "telemetry.jsonl", "pareto_report.md"):
        assert custom_secret not in (custom_dir / artifact).read_text(encoding="utf-8")
    for payload_text in CheckpointStore(custom_dir / "checkpoint.sqlite3").read_all_payload_texts():
        assert custom_secret not in payload_text


def test_cli_bench_offline_verify_recorded_and_live_ssrf_rejection(tmp_path: Path) -> None:
    """CLI `revlim bench` passes offline + verify-recorded, scrubs secrets, and blocks SSRF."""
    secret_key = "sk-or-v1-CLIBENCHSECRET777666"
    sub_env = {
        **os.environ,
        "OPENROUTER_API_KEY": secret_key,
        "PYTHONUTF8": "1",
        "REVLIM_OFFLINE_TIER0": "1",
    }
    cli_out = tmp_path / "cli_out"
    base_cmd = _cli_base_cmd()

    # 1) Live SSRF URL must fail before network/disk write.
    ssrf_proc = subprocess.run(
        [
            *base_cmd,
            "bench",
            "--mode",
            "live",
            "--upstream",
            "http://169.254.169.254/latest/meta-data",
            "--output-dir",
            str(tmp_path / "ssrf_out"),
        ],
        cwd=REPO_ROOT,
        env=sub_env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=20,
    )
    assert ssrf_proc.returncode != 0
    assert secret_key not in ssrf_proc.stdout
    assert secret_key not in ssrf_proc.stderr
    assert not (tmp_path / "ssrf_out").exists()

    # 2) Offline benchmark via CLI --json.
    run_proc = subprocess.run(
        [
            *base_cmd,
            "bench",
            "--mode",
            "offline",
            "--output-dir",
            str(cli_out),
            "--json",
        ],
        cwd=REPO_ROOT,
        env=sub_env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
    )
    assert run_proc.returncode == 0, run_proc.stderr
    assert secret_key not in run_proc.stdout
    assert secret_key not in run_proc.stderr
    summary_payload = loads_json_strict(run_proc.stdout)
    assert summary_payload["item_count"] == 15
    assert summary_payload["arms"]["revlim_active"]["accuracy"] == pytest.approx(1.0)

    # 3) --verify-recorded via CLI.
    ver_proc = subprocess.run(
        [*base_cmd, "bench", "--verify-recorded", str(cli_out), "--json"],
        cwd=REPO_ROOT,
        env=sub_env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=20,
    )
    assert ver_proc.returncode == 0, ver_proc.stderr
    ver_payload = loads_json_strict(ver_proc.stdout)
    assert ver_payload["valid"] is True
    assert ver_payload["items_checked"] == 45


class _TestAsyncChunks(httpx.AsyncByteStream):
    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = chunks

    async def __aiter__(self):  # type: ignore[override]
        for chunk in self._chunks:
            await asyncio.sleep(0)
            yield chunk

    async def aclose(self) -> None:
        return None


@pytest.mark.anyio
async def test_zero_drop_zero_stall_telemetry_over_70_steps_and_concurrency(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Capture 100% of >70 step events on non-stream & single-chunk SSE without 2s stalls."""
    steps_75 = [
        f"Distinct step {i:03d} evaluating orthogonal polynomial {i * 97} and coeff_{i} = {i * 3} "
        f"with independent boundary term delta_{i} = {i * 11 + 5} and unique mathematical phrasing "
        f"so this segment exceeds two hundred twenty characters cleanly.\n\n"
        for i in range(75)
    ]

    # 1) Offline concurrency=3 with 75-step non-stream WATCHDOG_ONLY & 75-step streaming items.
    items = [
        BenchmarkItem(
            item_id="nonstream_75",
            category="clean_reasoning",
            prompt="Compute 1 + 1.",
            expected_answer="2",
            answer_type="numeric",
            model="openai/o3-mini",
            stream=False,
            offline_trace=OfflineTraceSpec(
                call1_reasoning_steps=steps_75,
                call1_final_content="Final answer: 2",
            ),
        ),
        BenchmarkItem(
            item_id="stream_75",
            category="clean_reasoning",
            prompt="Compute 2 + 2.",
            expected_answer="4",
            answer_type="numeric",
            model="openai/o3-mini",
            stream=True,
            offline_trace=OfflineTraceSpec(
                call1_reasoning_steps=steps_75,
                call1_final_content="Final answer: 4",
            ),
        ),
        BenchmarkItem(
            item_id="short_item",
            category="clean_reasoning",
            prompt="Compute 3 + 3.",
            expected_answer="6",
            answer_type="numeric",
            model="openai/o3-mini",
            stream=True,
            offline_trace=OfflineTraceSpec(
                call1_reasoning_steps=steps_75[:4],
                call1_final_content="Final answer: 6",
            ),
        ),
    ]
    out_dir = tmp_path / "burst_conc"
    t0 = time.perf_counter()
    summary = await run_benchmark(
        BenchmarkRunConfig(
            run_id="burst-75",
            mode="offline",
            suite="offline_core",
            output_dir=out_dir,
            arms=["observe_baseline"],
            concurrency=3,
            offline_tier0=True,
        ),
        items_override=items,
    )
    elapsed_s = time.perf_counter() - t0
    assert elapsed_s < 4.0  # Zero 2.0s stalls per item.

    rows = [
        loads_json_strict(line)
        for line in (out_dir / "items.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    tels = [
        loads_json_strict(line)
        for line in (out_dir / "telemetry.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    validate_telemetry_envelopes(tels, repo_root=REPO_ROOT)
    assert len({r["request_id"] for r in rows}) == 3
    for row in rows:
        req_tels = [t for t in tels if t["request_id"] == row["request_id"]]
        step_evs = [
            t
            for t in req_tels
            if t["event_type"]
            in ("step_evaluated", "pivot_protected", "exit_triggered", "fail_open")
        ]
        assert len(step_evs) == row["steps_evaluated"]
        if row["item_id"] in ("nonstream_75", "stream_75"):
            assert row["steps_evaluated"] == 75
            assert len(step_evs) == 75
            assert row["reasoning_tokens_source"] == "telemetry_est_reasoning_tokens"
        assert any(t["event_type"] == "stream_complete" for t in req_tels)
    assert verify_recorded_artifacts(out_dir, repo_root=REPO_ROOT).valid is True
    assert summary.telemetry_event_count == len(tels)

    # 2) Single-chunk SSE payload delivering 75 frames at once + HTTP 500 error (zero 2.0s stall).
    def _sc_line(delta: dict[str, Any], finish: str | None = None) -> str:
        chunk_obj = {
            "id": "sc1",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "openai/o3-mini",
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        }
        return f"data: {json.dumps(chunk_obj)}\n\n"

    sse_parts = [_sc_line({"role": "assistant"})]
    for st in steps_75:
        sse_parts.append(_sc_line({"reasoning_content": st}))
    sse_parts.append(_sc_line({"content": "Final answer: 2"}, finish="stop"))
    sse_parts.append("data: [DONE]\n\n")
    single_chunk_bytes = "".join(sse_parts).encode("utf-8")

    from revlim.bench import runner as bench_runner

    def _single_chunk_or_err_app(
        settings: RevLimSettings | None = None,
        *,
        upstream_transport: Any = None,
        detector_factory: Any = None,
    ) -> Any:
        def _handler(request: httpx.Request) -> httpx.Response:
            body = loads_json_strict(request.content.decode("utf-8"))
            if "FAIL_FAST" in body["messages"][-1]["content"]:
                return httpx.Response(500, text="upstream failed")
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=single_chunk_bytes,
            )

        return create_app(
            settings,
            upstream_transport=httpx.MockTransport(_handler),
            detector_factory=detector_factory,
        )

    monkeypatch.setattr(bench_runner, "create_app", _single_chunk_or_err_app)
    single_dir = tmp_path / "single_chunk"
    t1 = time.perf_counter()
    await run_benchmark(
        BenchmarkRunConfig(
            run_id="single-chunk-75",
            mode="live",
            suite="live",
            output_dir=single_dir,
            arms=["observe_baseline"],
            upstream_url="http://127.0.0.1:8000/v1",
            offline_tier0=True,
        ),
        items_override=[
            BenchmarkItem(
                item_id="sc_75",
                category="clean_reasoning",
                prompt="1 + 1?",
                expected_answer="2",
                answer_type="numeric",
                model="openai/o3-mini",
                stream=True,
            ),
            BenchmarkItem(
                item_id="err_fast",
                category="clean_reasoning",
                prompt="FAIL_FAST",
                expected_answer="2",
                answer_type="numeric",
                model="openai/o3-mini",
                stream=True,
            ),
        ],
    )
    assert (time.perf_counter() - t1) < 2.0  # Neither burst SSE nor HTTP 500 stalls 2.0s.
    sc_rows = [
        loads_json_strict(line)
        for line in (single_dir / "items.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    sc_tels = [
        loads_json_strict(line)
        for line in (single_dir / "telemetry.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    ok_row = next(r for r in sc_rows if r["item_id"] == "sc_75")
    ok_steps = [
        t
        for t in sc_tels
        if t["request_id"] == ok_row["request_id"]
        and t["event_type"]
        in ("step_evaluated", "pivot_protected", "exit_triggered", "fail_open")
    ]
    assert len(ok_steps) == 75
    assert verify_recorded_artifacts(single_dir, repo_root=REPO_ROOT).valid is True


@pytest.mark.anyio
async def test_fixed_cap_watchdog_disarm_flush_and_chronological_call2_extraction() -> None:
    """Verify FixedTokenCapDetector WATCHDOG_ONLY/flush honesty and chronological Call-2."""
    def _sse(delta: dict[str, Any], finish: str | None = None) -> bytes:
        payload = {
            "id": "fc1",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "m",
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        }
        return f"data: {json.dumps(payload)}\n\n".encode()

    # 1) WATCHDOG_ONLY (o3-mini) must never intervene under FixedTokenCapDetector.
    app_wd = create_app(
        RevLimSettings(mode="active", offline_tier0=True),
        upstream_transport=httpx.MockTransport(
            lambda _req: httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=_TestAsyncChunks(
                    [
                        _sse({"reasoning_content": ("step text " * 25) + "\n\n"}),
                        _sse({"reasoning_content": ("more text " * 25) + "\n\n"}),
                        _sse({"content": "Final answer: 1"}, "stop"),
                        b"data: [DONE]\n\n",
                    ]
                ),
            )
        ),
        detector_factory=lambda cfg, emb: FixedTokenCapDetector(
            cap_tokens=20, config=cfg, embedder=emb
        ),
    )
    async with app_wd.router.lifespan_context(app_wd):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app_wd), base_url="http://127.0.0.1:18789"
        ) as client:
            resp = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "openai/o3-mini",
                    "stream": True,
                    "messages": [{"role": "user", "content": "hi"}],
                },
                headers={"Host": "127.0.0.1:18789"},
            )
            assert resp.status_code == 200
        tr = app_wd.state.trace_store.list_traces()[0]
        sc = [e for e in tr["events"] if e["event_type"] == "stream_complete"][0]["payload"]
        assert sc["capability_mode"] == "WATCHDOG_ONLY"
        assert sc["intervened"] is False
        assert app_wd.state.orchestrator.active_requests == 0

    # 2) Disarm on content before cap + buffered text in flush() never triggers active exit.
    app_disarm = create_app(
        RevLimSettings(mode="active", offline_tier0=True),
        upstream_transport=httpx.MockTransport(
            lambda _req: httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=_TestAsyncChunks(
                    [
                        _sse(
                            {
                                "reasoning_content": (
                                    "Buffered 65-char thought before content appears."
                                )
                            }
                        ),
                        _sse({"content": "Final answer: 42"}),
                        _sse({}, "stop"),
                        b"data: [DONE]\n\n",
                    ]
                ),
            )
        ),
        detector_factory=lambda cfg, emb: FixedTokenCapDetector(
            cap_tokens=10, config=cfg, embedder=emb
        ),
    )
    async with app_disarm.router.lifespan_context(app_disarm):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app_disarm), base_url="http://127.0.0.1:18789"
        ) as client:
            resp = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "deepseek/deepseek-r1",
                    "stream": True,
                    "messages": [{"role": "user", "content": "hi"}],
                },
                headers={"Host": "127.0.0.1:18789"},
            )
            assert resp.status_code == 200
        tr_d = app_disarm.state.trace_store.list_traces()[0]
        sc_d = [e for e in tr_d["events"] if e["event_type"] == "stream_complete"][0]["payload"]
        assert sc_d["intervened"] is False
        assert sc_d["outcome"] == "completed"

    # 3) Chronological Call-2 candidate extraction: later explicit cue beats earlier \boxed{...},
    # while trailing verification assignments (e.g. x=2, y=-5) do not override \boxed{(2, -5)}.
    assert (
        extract_candidate_from_reasoning_prefix(
            r"Initial draft \boxed{12}. Actually mistake; the final answer is 53."
        )
        == "53"
    )
    assert (
        extract_candidate_from_reasoning_prefix(
            r"Provisional answer \boxed{(2, -5)}. Let me verify x = 2 gives y = -5 cleanly."
        )
        == "(2, -5)"
    )
    assert (
        extract_candidate_from_reasoning_prefix("First draft x = 12. Recomputing yields x = 53.")
        == "53"
    )
    assert (
        extract_candidate_from_reasoning_prefix(r"Therefore the final answer is \boxed{53}.")
        == "53"
    )

    # Concurrent requests against ContextConditionedMockTransport stay isolated.
    suite_items = [
        BenchmarkItem.model_validate(loads_json_strict(line))
        for line in OFFLINE_SUITE_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    transport = ContextConditionedMockTransport(suite_items)
    stream_items = [it for it in suite_items if it.stream]

    async def _fetch_c1(item: BenchmarkItem) -> str:
        req = httpx.Request(
            "POST",
            "http://127.0.0.1:8000/v1/chat/completions",
            json={
                "model": item.model,
                "stream": True,
                "messages": [{"role": "user", "content": item.prompt}],
            },
        )
        resp = transport.handle_request(req)
        parts: list[str] = []
        async for chunk in resp.stream:  # type: ignore[union-attr]
            parts.append(chunk.decode("utf-8"))
        return "".join(parts)

    bodies = await asyncio.gather(*(_fetch_c1(it) for it in stream_items))
    assert all(f"c1-{it.item_id}" in body for it, body in zip(stream_items, bodies, strict=True))


def test_grader_hardened_bool_coercion_mc_ambiguity_tuples_and_code_fd_cap() -> None:
    """Verify bool/int strictness, MC ambiguity traps, tuple regrouping, and fd-1 isolation."""
    # 1) tool_call rejects Python True == 1 / False == 0 at all nesting levels.
    exp_nested = json.dumps(
        {"name": "fn", "arguments": {"flag": True, "zero": 0, "nested": [{"ok": False, "n": 1}]}}
    )
    assert (
        grade_answer(
            prediction_text="",
            expected_answer=exp_nested,
            answer_type="tool_call",
            predicted_tool_calls=[
                {
                    "function": {
                        "name": "fn",
                        "arguments": json.dumps(
                            {"flag": 1, "zero": False, "nested": [{"ok": 0, "n": True}]}
                        ),
                    }
                }
            ],
        ).correct
        is False
    )
    assert (
        grade_answer(
            prediction_text="",
            expected_answer=json.dumps({"name": "fn", "arguments": {"n": 1}}),
            answer_type="tool_call",
            predicted_tool_calls=[{"function": {"name": "fn", "arguments": '{"n": true}'}}],
        ).correct
        is False
    )
    assert (
        grade_answer(
            prediction_text="",
            expected_answer=json.dumps({"name": "fn", "arguments": {"n": 1}}),
            answer_type="tool_call",
            predicted_tool_calls=[{"function": {"name": "fn", "arguments": '{"n": NaN}'}}],
        ).correct
        is False
    )

    # 2) Multiple-choice rejects ambiguity while accepting valid prose follow-ups.
    for ambig in (
        "The answer is (A) or (B)",
        "Answer: A OR B",
        "Answer: A/B",
        "Answer: A, B",
        "Answer: A and B",
        "Answer: A & B",
        "Answer: A, or B",
    ):
        assert (
            grade_answer(
                prediction_text=ambig, expected_answer="A", answer_type="multiple_choice"
            ).correct
            is False
        ), ambig

    for valid_mc in (
        "Answer: A. Because 2+2=4",
        "Answer: A, because it converges",
        r"\boxed{(A)}",
    ):
        assert (
            grade_answer(
                prediction_text=valid_mc, expected_answer="A", answer_type="multiple_choice"
            ).correct
            is True
        ), valid_mc

    # 3) Tuple thousands regrouping + backslash parity.
    assert grade_answer(
        prediction_text=r"\boxed{(1,000,2)}", expected_answer="(1000, 2)", answer_type="tuple"
    ).correct is True
    assert grade_answer(
        prediction_text=r"\boxed{(1,000,000,2)}",
        expected_answer="(1000000, 2)",
        answer_type="tuple",
    ).correct is True
    assert grade_answer(
        prediction_text=r"\boxed{(1,234)}", expected_answer="(1, 234)", answer_type="tuple"
    ).correct is True
    assert grade_answer(
        prediction_text=r"\boxed{(1, 234)}", expected_answer="(1234)", answer_type="tuple"
    ).correct is False
    assert grade_answer(
        prediction_text=r"\boxed{(1, 2)}", expected_answer="(12)", answer_type="tuple"
    ).correct is False
    assert extract_final_answer(r"\boxed{a\}") is None
    assert extract_final_answer(r"\boxed{a\\}") == r"a\\"

    # 4) code grader: from __future__ import + <think> strip + os.write(1, ...) timeout.
    future_ok = grade_answer(
        prediction_text=(
            "<think>draft</think>\n"
            "```python\n"
            "from __future__ import annotations\n"
            "def add_one(x: int) -> int:\n"
            "    return x + 1\n"
            "```"
        ),
        expected_answer="code_pass",
        answer_type="code",
        code_test_harness="assert add_one(4) == 5",
        allow_code_exec=True,
    )
    assert future_ok.correct is True

    fd_spam = grade_answer(
        prediction_text="```python\nimport os\nwhile True:\n    os.write(1, b'X' * 65536)\n```",
        expected_answer="code_pass",
        answer_type="code",
        code_test_harness="assert True",
        allow_code_exec=True,
        code_timeout_s=0.4,
    )
    assert fd_spam.correct is False
    assert fd_spam.grade_reason == "code_timeout"


@pytest.mark.anyio
async def test_verify_recorded_strictness_secret_patterns_and_stats_source_parity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify --verify-recorded catches structural tampers and stats guards token sources."""
    subset = [
        BenchmarkItem.model_validate(loads_json_strict(line))
        for line in OFFLINE_SUITE_PATH.read_text(encoding="utf-8").splitlines()[:4]
        if line.strip()
    ]
    base_dir = tmp_path / "base_rec"
    summary = await run_benchmark(
        BenchmarkRunConfig(
            run_id="rec-strict",
            mode="offline",
            suite="offline_core",
            output_dir=base_dir,
            offline_tier0=True,
        ),
        items_override=subset,
    )
    assert verify_recorded_artifacts(base_dir, repo_root=REPO_ROOT).valid is True

    # Offline suite items all use identical telemetry_est_reasoning_tokens across all 3 arms.
    base_items_rows = [
        loads_json_strict(line)
        for line in (base_dir / "items.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert all(
        r["reasoning_tokens_source"] == "telemetry_est_reasoning_tokens" for r in base_items_rows
    )

    def _clone(name: str) -> Path:
        dest = tmp_path / name
        shutil.copytree(base_dir, dest)
        return dest

    # 1) Duplicate (arm, item_id) with identical row count & recomputed arm stats.
    d_dup = _clone("dup_swap")
    rows_dup = [
        loads_json_strict(line)
        for line in (d_dup / "items.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    rev_idxs = [i for i, r in enumerate(rows_dup) if r["arm"] == "revlim_active"]
    rows_dup[rev_idxs[1]] = copy.deepcopy(rows_dup[rev_idxs[0]])
    by_arm: dict[str, list[ItemExecutionResult]] = {}
    for row in rows_dup:
        by_arm.setdefault(row["arm"], []).append(ItemExecutionResult.model_validate(row))
    sum_dup = loads_json_strict((d_dup / "summary.json").read_text(encoding="utf-8"))
    st_dup = compute_all_arm_stats(
        by_arm,
        arm_order=sum_dup["arms_executed"],
        baseline_arm=sum_dup["baseline_arm"],
        iso_budget_cap_tokens=sum_dup["iso_budget_cap_tokens"],
    )
    sum_dup["arms"] = {k: v.to_dict() for k, v in st_dup.items()}
    (d_dup / "items.jsonl").write_text(
        "\n".join(dumps_json_strict(r) for r in rows_dup) + "\n", encoding="utf-8"
    )
    (d_dup / "summary.json").write_text(dumps_json_strict(sum_dup, indent=2), encoding="utf-8")
    assert verify_recorded_artifacts(d_dup, repo_root=REPO_ROOT).valid is False

    # 2) Missing item vs summary.item_count.
    d_miss = _clone("miss_item")
    rows_miss = [
        r
        for r in (
            loads_json_strict(line)
            for line in (d_miss / "items.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
        if r["item_id"] != subset[0].item_id
    ]
    by_arm_m: dict[str, list[ItemExecutionResult]] = {}
    for row in rows_miss:
        by_arm_m.setdefault(row["arm"], []).append(ItemExecutionResult.model_validate(row))
    sum_miss = loads_json_strict((d_miss / "summary.json").read_text(encoding="utf-8"))
    st_miss = compute_all_arm_stats(
        by_arm_m,
        arm_order=sum_miss["arms_executed"],
        baseline_arm=sum_miss["baseline_arm"],
        iso_budget_cap_tokens=sum_miss["iso_budget_cap_tokens"],
    )
    sum_miss["arms"] = {k: v.to_dict() for k, v in st_miss.items()}
    (d_miss / "items.jsonl").write_text(
        "\n".join(dumps_json_strict(r) for r in rows_miss) + "\n", encoding="utf-8"
    )
    (d_miss / "summary.json").write_text(dumps_json_strict(sum_miss, indent=2), encoding="utf-8")
    assert verify_recorded_artifacts(d_miss, repo_root=REPO_ROOT).valid is False

    # 3) telemetry_event_count mismatch & missing stream_complete.
    d_tel = _clone("miss_sc")
    tels = [
        loads_json_strict(line)
        for line in (d_tel / "telemetry.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    removed = False
    kept = []
    for ev in tels:
        if not removed and ev["event_type"] == "stream_complete":
            removed = True
            continue
        kept.append(ev)
    (d_tel / "telemetry.jsonl").write_text(
        "\n".join(dumps_json_strict(e) for e in kept) + "\n", encoding="utf-8"
    )
    assert verify_recorded_artifacts(d_tel, repo_root=REPO_ROOT).valid is False

    # 4) Top-level iso_budget_cap_tokens drift.
    d_iso = _clone("iso_drift")
    sum_iso = loads_json_strict((d_iso / "summary.json").read_text(encoding="utf-8"))
    sum_iso["iso_budget_cap_tokens"] = (sum_iso["iso_budget_cap_tokens"] or 100) + 77
    (d_iso / "summary.json").write_text(dumps_json_strict(sum_iso, indent=2), encoding="utf-8")
    assert verify_recorded_artifacts(d_iso, repo_root=REPO_ROOT).valid is False

    # 4b) Tampering eval_ms inside telemetry.jsonl triggers telemetry parity error.
    d_eval = _clone("tel_eval_drift")
    tels_eval = [
        loads_json_strict(line)
        for line in (d_eval / "telemetry.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    for ev in tels_eval:
        if ev["event_type"] == "step_evaluated":
            ev["payload"]["eval_ms"] = 123.456
    (d_eval / "telemetry.jsonl").write_text(
        "\n".join(dumps_json_strict(e) for e in tels_eval) + "\n", encoding="utf-8"
    )
    assert verify_recorded_artifacts(d_eval, repo_root=REPO_ROOT).valid is False

    # 5) Secret injected raw into checkpoint.sqlite3 is caught, while clean [REDACTED] passes.
    d_cp = _clone("cp_secret")
    CheckpointStore(d_cp / "checkpoint.sqlite3")
    with (
        contextlib.closing(sqlite3.connect(str(d_cp / "checkpoint.sqlite3"))) as conn,
        conn,
    ):
        conn.execute(
            "INSERT INTO runs (run_id, metadata_json, created_at) VALUES (?, ?, ?)",
            ("leaked-row", '{"note": "sk-or-v1-LEAKEDSQLITE999"}', "2026-01-01T00:00:00Z"),
        )
    assert verify_recorded_artifacts(d_cp, repo_root=REPO_ROOT).valid is False

    for clean_txt in (
        '{"Authorization": "[REDACTED]", "x-api-key": "[REDACTED]"}',
        r'{"detail": "\"Authorization\": \"[REDACTED]\""}',
        "Authorization: Bearer [REDACTED]",
        "Cookie: [REDACTED]",
        "https://example.com?token=[REDACTED]",
    ):
        assert _scan_text_for_unredacted_secrets(clean_txt, source_name="ok", env_secrets=()) == []
    assert (
        _scan_text_for_unredacted_secrets(
            '{"Authorization": "raw-secret-123"}', source_name="bad", env_secrets=()
        )
        != []
    )

    # 6) Recorded code item verified with allow_code_exec=False never spawns subprocess.
    def _fail_run(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("subprocess.run must not be called when allow_code_exec=False")

    monkeypatch.setattr(subprocess, "run", _fail_run)
    d_code = _clone("code_no_exec")
    code_row = copy.deepcopy(base_items_rows[0])
    code_row["answer_type"] = "code"
    code_row["response_content"] = "```python\nraise SystemExit(1)\n```"
    code_row["expected_answer"] = "code_pass"
    code_row["correct"] = True
    req_id_keep = code_row["request_id"]
    kept_tels = [
        loads_json_strict(line)
        for line in (d_code / "telemetry.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip() and loads_json_strict(line).get("request_id") == req_id_keep
    ]
    (d_code / "items.jsonl").write_text(dumps_json_strict(code_row) + "\n", encoding="utf-8")
    (d_code / "telemetry.jsonl").write_text(
        "\n".join(dumps_json_strict(e) for e in kept_tels) + "\n", encoding="utf-8"
    )
    st_code = compute_all_arm_stats(
        {"observe_baseline": [ItemExecutionResult.model_validate(code_row)]},
        arm_order=["observe_baseline"],
        baseline_arm="observe_baseline",
    )
    sum_code = loads_json_strict((d_code / "summary.json").read_text(encoding="utf-8"))
    sum_code["arms_executed"] = ["observe_baseline"]
    sum_code["arms"] = {"observe_baseline": st_code["observe_baseline"].to_dict()}
    sum_code["item_count"] = 1
    sum_code["telemetry_event_count"] = len(kept_tels)
    sum_code["iso_budget_cap_tokens"] = None
    (d_code / "summary.json").write_text(dumps_json_strict(sum_code, indent=2), encoding="utf-8")
    assert (
        verify_recorded_artifacts(d_code, allow_code_exec=False, repo_root=REPO_ROOT).valid is True
    )

    # 7) stats.py excludes mismatched reasoning_tokens_source pairs and guards absent baseline_arm.
    absent_stats = compute_all_arm_stats({}, arm_order=["observe_baseline"])
    assert absent_stats["observe_baseline"].total_items == 0
    assert absent_stats["observe_baseline"].accuracy == 0.0
    assert compute_all_arm_stats({}, arm_order=[]) == {}
    mk = lambda arm, iid, tok, src: ItemExecutionResult(  # noqa: E731
        run_id="s-par",
        arm=arm,
        item_id=iid,
        category="oscillation_loop",
        model="deepseek/deepseek-r1",
        stream_requested=True,
        status="ok",
        reasoning_tokens=tok,
        reasoning_tokens_source=src,  # type: ignore[arg-type]
        expected_answer="1",
        answer_type="numeric",
        correct=True,
    )
    paired_st = compute_all_arm_stats(
        {
            "observe_baseline": [
                mk("observe_baseline", "i1", 400, "telemetry_est_reasoning_tokens"),
                mk("observe_baseline", "i2", 1000, "telemetry_est_reasoning_tokens"),
            ],
            "revlim_active": [
                mk("revlim_active", "i1", 200, "telemetry_est_reasoning_tokens"),
                mk("revlim_active", "i2", 100, "upstream_usage_reasoning_tokens"),
            ],
        },
        arm_order=["observe_baseline", "revlim_active"],
        baseline_arm="observe_baseline",
    )
    # Only i1 shares identical source -> (400 - 200) / 400 = 50.0% (i2 excluded).
    assert paired_st["revlim_active"].reasoning_tokens_saved_pct == pytest.approx(50.0)
    assert summary.item_count == 4


@pytest.mark.anyio
async def test_checkpoint_drift_guards(tmp_path: Path) -> None:
    """Allow harmless --concurrency change on resume while rejecting config/arms/dataset drift."""
    subset = [
        BenchmarkItem.model_validate(loads_json_strict(line))
        for line in OFFLINE_SUITE_PATH.read_text(encoding="utf-8").splitlines()[:2]
        if line.strip()
    ]
    drift_dir = tmp_path / "drift_run"
    await run_benchmark(
        BenchmarkRunConfig(
            run_id="drift-1",
            mode="offline",
            suite="offline_core",
            output_dir=drift_dir,
            arms=["observe_baseline"],
            concurrency=1,
            offline_tier0=True,
        ),
        items_override=subset,
    )
    # Harmless --concurrency change succeeds on resume.
    await run_benchmark(
        BenchmarkRunConfig(
            run_id="drift-1",
            mode="offline",
            suite="offline_core",
            output_dir=drift_dir,
            arms=["observe_baseline"],
            concurrency=2,
            resume=True,
            offline_tier0=True,
        ),
        items_override=subset,
    )
    # Config/dataset/arms drift raises ValueError before mutating rows.
    with pytest.raises(ValueError, match="Checkpoint config drift"):
        await run_benchmark(
            BenchmarkRunConfig(
                run_id="drift-1",
                mode="offline",
                suite="offline_core",
                output_dir=drift_dir,
                arms=["observe_baseline", "revlim_active"],
                resume=True,
                offline_tier0=True,
            ),
            items_override=subset,
        )


def test_cli_resume_live_key_guard_and_secret_filter(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify CLI --resume auto-resolution, live API-key guard, invalid flags, and filter."""
    monkeypatch.setenv("PYTHONUTF8", "1")
    monkeypatch.setenv("REVLIM_OFFLINE_TIER0", "1")

    ds_file = tmp_path / "two_items.jsonl"
    ds_file.write_text(
        "\n".join(OFFLINE_SUITE_PATH.read_text(encoding="utf-8").splitlines()[:2]) + "\n",
        encoding="utf-8",
    )
    cli_res_dir = tmp_path / "cli_res"

    rc1 = cli_main(
        [
            "bench",
            "--mode",
            "offline",
            "--dataset",
            str(ds_file),
            "--arms",
            "observe_baseline",
            "--output-dir",
            str(cli_res_dir),
            "--json",
        ]
    )
    out1 = capsys.readouterr()
    assert rc1 == 0, out1.err
    r1_id = loads_json_strict(out1.out)["run_id"]

    rc2 = cli_main(
        [
            "bench",
            "--mode",
            "offline",
            "--dataset",
            str(ds_file),
            "--arms",
            "observe_baseline",
            "--resume",
            "--output-dir",
            str(cli_res_dir),
            "--json",
        ]
    )
    out2 = capsys.readouterr()
    assert rc2 == 0, out2.err
    assert loads_json_strict(out2.out)["run_id"] == r1_id

    # Seed a second run_id into checkpoint.sqlite3 -> --resume without --run-id fails non-zero.
    CheckpointStore(cli_res_dir / "checkpoint.sqlite3").upsert_run(
        run_id="second-run-id",
        metadata={"run_id": "second-run-id"},
        settings=RevLimSettings(offline_tier0=True),
    )
    rc3 = cli_main(
        [
            "bench",
            "--mode",
            "offline",
            "--dataset",
            str(ds_file),
            "--resume",
            "--output-dir",
            str(cli_res_dir),
        ]
    )
    out3 = capsys.readouterr()
    assert rc3 != 0
    assert "Multiple run_ids" in out3.err

    # CLI --mode live rejects unset API key on non-loopback BEFORE creating output_dir,
    # while permitting loopback without OPENROUTER_API_KEY (and failing on invalid flags).
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    unset_out = tmp_path / "unset_live"
    rc_unset = cli_main(
        [
            "bench",
            "--mode",
            "live",
            "--upstream",
            "https://openrouter.ai/api/v1",
            "--output-dir",
            str(unset_out),
        ]
    )
    _ = capsys.readouterr()
    assert rc_unset != 0
    assert not unset_out.exists()

    # Loopback without OPENROUTER_API_KEY passes key guard and hits empty dataset cleanly.
    empty_ds = tmp_path / "empty.jsonl"
    empty_ds.write_text("", encoding="utf-8")
    loop_out = tmp_path / "loop_empty"
    rc_loop = cli_main(
        [
            "bench",
            "--mode",
            "live",
            "--upstream",
            "http://127.0.0.1:8000/v1",
            "--dataset",
            str(empty_ds),
            "--output-dir",
            str(loop_out),
        ]
    )
    out_loop = capsys.readouterr()
    assert rc_loop != 0
    assert "Benchmark dataset is empty" in out_loop.err
    assert not loop_out.exists()

    # Invalid numeric flags fail before touching disk.
    for bad_flag in (["--concurrency", "0"], ["--fixed-cap-tokens", "0"], ["--max-items", "0"]):
        bad_dir = tmp_path / f"bad_{bad_flag[0].lstrip('-')}"
        rc_bad = cli_main(["bench", *bad_flag, "--output-dir", str(bad_dir)])
        _ = capsys.readouterr()
        assert rc_bad != 0
        assert not bad_dir.exists()

    # SecretRedactingFilter idempotency & safe handling of ?token= and %20 args.
    probe_logger = logging.getLogger("revlim.bench.test_filter")
    probe_logger.handlers.clear()
    probe_logger.filters.clear()
    buf = io.StringIO()
    probe_logger.addHandler(logging.StreamHandler(buf))
    probe_logger.setLevel(logging.INFO)
    probe_logger.propagate = False
    f1 = _attach_secret_filter(probe_logger, extra_secrets=("custom-non-sk-secret-998877",))
    f2 = _attach_secret_filter(probe_logger, extra_secrets=("other-secret-112233",))
    assert f1 is f2 and len(probe_logger.filters) == 1
    probe_logger.info(
        "ws://127.0.0.1:18789/ws?token=abc123&q=%20 key=custom-non-sk-secret-998877",
        "unused",
    )
    logged = buf.getvalue()
    assert "abc123" not in logged
    assert "custom-non-sk-secret-998877" not in logged
    assert "token=[REDACTED]" in logged

"""Phase 4 tests: Wilson/bootstrap 95% CIs, split hygiene, losing workload, and BENCHMARKS.md."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from revlim.bench.eval_v4 import (
    paired_bootstrap_mean_delta_ci95,
    paired_bootstrap_pct_saved_ci95,
    partition_stratified_calibration_holdout,
    render_related_work_comparison_md,
    run_losing_workload_experiment,
    run_tier0_offline_contract,
    run_tier1_split_evaluation,
    summarize_tier2_live_runs,
    validate_disjoint_split,
    wilson_ci95,
)
from revlim.bench.schema import BenchmarkItem

REPO_ROOT = Path(__file__).resolve().parents[2]
OFFLINE_SUITE = REPO_ROOT / "benchmark" / "fixtures" / "offline_suite.jsonl"


def _load_offline_items() -> list[BenchmarkItem]:
    return [
        BenchmarkItem.model_validate(json.loads(ln))
        for ln in OFFLINE_SUITE.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]


def test_wilson_and_paired_bootstrap_ci_contracts() -> None:
    assert wilson_ci95(0, 0) == (0.0, 0.0)
    lo0, hi0 = wilson_ci95(0, 15)
    assert lo0 == 0.0 and 0.15 < hi0 < 0.25
    lo1, hi1 = wilson_ci95(15, 15)
    assert 0.75 < lo1 < 0.85 and hi1 == 1.0

    # Deterministic paired bootstrap
    b = [100.0, 200.0, 300.0, 400.0]
    t = [80.0, 160.0, 240.0, 320.0]
    m1 = paired_bootstrap_mean_delta_ci95(b, t, seed=42)
    m2 = paired_bootstrap_mean_delta_ci95(b, t, seed=42)
    assert m1 == m2
    assert m1[0] == -50.0
    assert m1[1] <= m1[0] <= m1[2]

    p_saved, p_lo, p_hi = paired_bootstrap_pct_saved_ci95(b, t, seed=42)
    assert p_saved == 20.0
    assert p_lo <= p_saved <= p_hi


def test_split_leakage_guard_rejects_overlap_and_stratified_partition_is_disjoint() -> None:
    items = _load_offline_items()
    cal, hold = partition_stratified_calibration_holdout(items)
    assert len(cal) >= 4
    assert len(hold) >= 8
    assert len(cal) + len(hold) == len(items)
    validate_disjoint_split(cal, hold)

    with pytest.raises(ValueError, match="Data leakage detected"):
        validate_disjoint_split(cal, [cal[0], *hold])


@pytest.mark.anyio
async def test_tier0_and_tier1_end_to_end_evaluation_and_provenance(tmp_path: Path) -> None:
    items = _load_offline_items()
    t0 = await run_tier0_offline_contract(
        repo_root=REPO_ROOT, output_dir=tmp_path / "t0", items=items
    )
    assert t0["tier"] == "tier0_offline_contract"
    assert t0["verified"] is True
    assert "NOT an empirical claim" in t0["disclaimer"]
    act = t0["arms"]["revlim_active"]
    assert act["total_items"] == len(items)
    assert act["accuracy_ci95"][0] > 0.7
    assert "partial_estimated" in act["provenance_counts"]

    cal, hold = partition_stratified_calibration_holdout(items)
    t1 = await run_tier1_split_evaluation(
        repo_root=REPO_ROOT,
        output_dir=tmp_path / "t1",
        calibration_items=cal,
        held_out_items=hold,
    )
    assert t1["tier"] == "tier1_replay_split"
    assert t1["disjoint_verified"] is True
    assert set(t1["splits"]["calibration"]["item_ids"]).isdisjoint(
        set(t1["splits"]["held_out"]["item_ids"])
    )


@pytest.mark.anyio
async def test_losing_workload_exposes_honest_net_loss_and_breakeven_gate_abstains(
    tmp_path: Path,
) -> None:
    res = await run_losing_workload_experiment(tmp_path)
    ungated = res["arms"]["active_ungated"]
    gated = res["arms"]["active_breakeven_gated"]

    # Ungated Call-2 cuts Call-1 reasoning, yet LOSES net billed tokens due to re-prefill.
    assert ungated["intervened_count"] == 3
    assert ungated["call1_est_saved_pct"] > 0.0
    assert ungated["net_billed_saved_pct"] < 0.0
    assert ungated["net_economic_verdict"] == "net_loss"

    # Break-even gate catches negative ROI and abstains, preventing any billed loss.
    assert gated["intervened_count"] == 0
    assert gated["abstained_count"] == 3
    assert gated["net_billed_saved_pct"] == 0.0
    assert gated["net_economic_verdict"] == "break_even"
    assert all(
        str(reason).startswith("breakeven_rejected:") for reason in gated["abstain_reasons"]
    )


def test_tier2_live_aggregator_and_benchmarks_doc_contracts() -> None:
    mock_live = {
        "provider_label": "OpenRouter",
        "model": "deepseek/deepseek-r1",
        "results": [
            {
                "task_id": "t1",
                "arm": "baseline",
                "check_passed": True,
                "false_positive": False,
                "prompt_tokens": 200,
                "completion_tokens": 600,
            },
            {
                "task_id": "t2",
                "arm": "baseline",
                "check_passed": True,
                "false_positive": False,
                "prompt_tokens": 200,
                "completion_tokens": 500,
            },
            {
                "task_id": "t1",
                "arm": "active",
                "check_passed": True,
                "false_positive": False,
                "prompt_tokens": 650,
                "completion_tokens": 250,
            },
            {
                "task_id": "t2",
                "arm": "active",
                "check_passed": True,
                "false_positive": False,
                "prompt_tokens": 600,
                "completion_tokens": 200,
            },
        ],
    }
    agg = summarize_tier2_live_runs([mock_live])
    assert agg["tier"] == "tier2_live_eval"
    assert agg["model_count"] == 1
    active_card = agg["models"][0]["arms"]["active"]
    # Baseline total = 800 + 700 = 1500; Active total = 900 + 800 = 1700 -> honest net_loss
    assert active_card["net_billed_saved_pct"] < 0.0
    assert active_card["net_economic_verdict"] == "net_loss"

    doc = (REPO_ROOT / "docs" / "BENCHMARKS.md").read_text(encoding="utf-8")
    for required in (
        "tier0_offline_contract",
        "tier1_replay_split",
        "tier2_live_eval",
        "Wilson 95% CI",
        "Losing-Workload Disclosure",
        "`net_loss`",
        "PUMA",
        "TRACES",
        "LYNX",
    ):
        assert required in doc, f"Missing required section/term in docs/BENCHMARKS.md: {required}"
    assert "PUMA" in render_related_work_comparison_md()

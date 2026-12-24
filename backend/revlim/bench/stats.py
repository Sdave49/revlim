"""Pareto statistics, paired error-excluding metrics, and Markdown report generation."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

from revlim.bench.schema import CATEGORY_ORDER, ItemExecutionResult


def _ensure_finite(value: float, *, name: str) -> float:
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"Non-finite statistic computed for {name}: {value!r}")
    return val


def percentile_linear(values: Sequence[float | int], q: float) -> float:
    """Compute linear-interpolated percentile q in [0, 100], guarding empty/1-item inputs."""
    finite_sorted = sorted(float(v) for v in values if math.isfinite(float(v)))
    n = len(finite_sorted)
    if n == 0:
        return 0.0
    if n == 1:
        return _ensure_finite(finite_sorted[0], name="percentile_single")
    clamped_q = min(100.0, max(0.0, float(q)))
    pos = (clamped_q / 100.0) * (n - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    frac = pos - lo
    interp = finite_sorted[lo] + frac * (finite_sorted[hi] - finite_sorted[lo])
    return _ensure_finite(interp, name=f"percentile_{q}")


def _mean_finite(values: Sequence[float | int]) -> float:
    finite = [float(v) for v in values if math.isfinite(float(v))]
    if not finite:
        return 0.0
    return _ensure_finite(sum(finite) / len(finite), name="mean")


@dataclass(frozen=True, slots=True)
class CategoryBreakdown:
    """Per-category efficiency, capability, and safety breakdown."""

    category: str
    total_items: int
    completed_items: int
    error_count: int
    correct_count: int
    accuracy: float
    completed_accuracy: float
    mean_reasoning_tokens: float
    median_reasoning_tokens: float
    reasoning_tokens_saved_pct: float
    intervened_count: int
    pivot_protected_count: int
    exit_triggered_count: int
    false_exit_rate: float
    harmful_exit_count: int


@dataclass(frozen=True, slots=True)
class ArmParetoStats:
    """Full Pareto metrics for one benchmark arm."""

    arm: str
    total_items: int
    completed_items: int
    error_count: int
    correct_count: int
    accuracy: float
    completed_accuracy: float
    accuracy_delta: float
    mean_reasoning_tokens: float
    median_reasoning_tokens: float
    reasoning_tokens_saved_pct: float
    wall_latency_ms_p50: float
    wall_latency_ms_p95: float
    detector_eval_ms_p50: float
    detector_eval_ms_p99: float
    false_exit_rate: float
    harmful_exit_count: int
    pivot_protected_count: int
    exit_triggered_count: int
    intervened_count: int
    fail_open_count: int
    iso_budget_cap_tokens: int | None
    categories: dict[str, dict[str, Any]]
    mean_total_billed_tokens: float = 0.0
    net_billed_tokens_saved_pct: float = 0.0
    net_economic_verdict: str = "break_even"

    def to_dict(self) -> dict[str, Any]:
        """Convert to plain finite JSON-ready dictionary."""
        return asdict(self)


def _compute_paired_savings_pct(
    arm_completed: dict[str, ItemExecutionResult],
    baseline_completed: dict[str, ItemExecutionResult] | None,
) -> float:
    if baseline_completed is None:
        return 0.0
    shared_ids = sorted(
        iid
        for iid in (set(arm_completed.keys()) & set(baseline_completed.keys()))
        if arm_completed[iid].reasoning_tokens_source
        == baseline_completed[iid].reasoning_tokens_source
        and arm_completed[iid].reasoning_tokens_source != "none"
    )
    if not shared_ids:
        return 0.0
    base_mean = _mean_finite([baseline_completed[iid].reasoning_tokens for iid in shared_ids])
    if base_mean <= 0.0:
        return 0.0
    arm_mean = _mean_finite([arm_completed[iid].reasoning_tokens for iid in shared_ids])
    return _ensure_finite(((base_mean - arm_mean) / base_mean) * 100.0, name="savings_pct")


def _compute_harmful_exit_count(
    completed_items: Sequence[ItemExecutionResult],
    baseline_by_id: dict[str, ItemExecutionResult] | None,
) -> int:
    if baseline_by_id is None:
        return 0
    harmful = 0
    for item in completed_items:
        if not item.intervened or item.correct:
            continue
        base = baseline_by_id.get(item.item_id)
        if base is not None and base.status == "ok" and base.correct:
            harmful += 1
    return harmful


def compute_arm_stats(
    arm: str,
    results: Sequence[ItemExecutionResult],
    *,
    baseline_results: Sequence[ItemExecutionResult] | None = None,
    baseline_accuracy: float | None = None,
    iso_budget_cap_tokens: int | None = None,
) -> ArmParetoStats:
    """Compute Pareto stats for one arm, excluding status=='error' items from savings/latency."""
    total_items = len(results)
    completed = [r for r in results if r.status == "ok"]
    completed_items = len(completed)
    error_count = total_items - completed_items
    correct_count = sum(1 for r in completed if r.correct)

    accuracy = _ensure_finite(
        correct_count / total_items if total_items > 0 else 0.0, name="accuracy"
    )
    completed_accuracy = _ensure_finite(
        correct_count / completed_items if completed_items > 0 else 0.0,
        name="completed_accuracy",
    )

    if baseline_accuracy is not None:
        accuracy_delta = _ensure_finite(accuracy - baseline_accuracy, name="accuracy_delta")
    elif baseline_results is not None:
        base_total = len(baseline_results)
        base_correct = sum(1 for r in baseline_results if r.status == "ok" and r.correct)
        base_acc = (base_correct / base_total) if base_total > 0 else 0.0
        accuracy_delta = _ensure_finite(accuracy - base_acc, name="accuracy_delta")
    else:
        accuracy_delta = 0.0

    reasoning_vals = [r.reasoning_tokens for r in completed]
    latency_vals = [r.wall_latency_ms for r in completed]
    eval_ms_vals = [
        ms
        for r in completed
        for ms in r.detector_eval_ms_values
        if math.isfinite(ms) and ms >= 0.0
    ]

    mean_reasoning_tokens = _mean_finite(reasoning_vals)
    median_reasoning_tokens = percentile_linear(reasoning_vals, 50.0)

    arm_completed_map = {r.item_id: r for r in completed}
    baseline_by_id = (
        {r.item_id: r for r in baseline_results} if baseline_results is not None else None
    )
    baseline_completed_map = (
        {r.item_id: r for r in baseline_results if r.status == "ok"}
        if baseline_results is not None
        else None
    )
    reasoning_tokens_saved_pct = _compute_paired_savings_pct(
        arm_completed_map, baseline_completed_map
    )

    wall_latency_ms_p50 = percentile_linear(latency_vals, 50.0)
    wall_latency_ms_p95 = percentile_linear(latency_vals, 95.0)
    detector_eval_ms_p50 = percentile_linear(eval_ms_vals, 50.0)
    detector_eval_ms_p99 = percentile_linear(eval_ms_vals, 99.0)

    non_loop_completed = [
        r for r in completed if r.category in ("clean_reasoning", "pivot_self_correction")
    ]
    false_exits = sum(1 for r in non_loop_completed if r.intervened)
    false_exit_rate = _ensure_finite(
        false_exits / len(non_loop_completed) if non_loop_completed else 0.0,
        name="false_exit_rate",
    )

    harmful_exit_count = _compute_harmful_exit_count(completed, baseline_by_id)
    pivot_protected_count = sum(r.pivot_protected_count for r in results)
    exit_triggered_count = sum(r.exit_triggered_count for r in results)
    intervened_count = sum(1 for r in completed if r.intervened)
    fail_open_count = sum(
        max(r.fail_open_count, 1 if r.outcome == "fail_open" else 0) for r in results
    )

    categories_out: dict[str, dict[str, Any]] = {}
    present_categories = [c for c in CATEGORY_ORDER if any(r.category == c for r in results)]
    for extra_cat in sorted({r.category for r in results}):
        if extra_cat not in present_categories:
            present_categories.append(extra_cat)

    for cat in present_categories:
        cat_all = [r for r in results if r.category == cat]
        cat_ok = [r for r in cat_all if r.status == "ok"]
        cat_correct = sum(1 for r in cat_ok if r.correct)
        cat_total = len(cat_all)
        cat_ok_count = len(cat_ok)
        cat_acc = _ensure_finite(
            cat_correct / cat_total if cat_total > 0 else 0.0, name=f"{cat}.accuracy"
        )
        cat_ok_acc = _ensure_finite(
            cat_correct / cat_ok_count if cat_ok_count > 0 else 0.0,
            name=f"{cat}.completed_accuracy",
        )
        cat_tokens = [r.reasoning_tokens for r in cat_ok]
        cat_ok_map = {r.item_id: r for r in cat_ok}
        cat_base_map = (
            {r.item_id: r for r in baseline_results if r.status == "ok" and r.category == cat}
            if baseline_results is not None
            else None
        )
        cat_non_loop = [
            r for r in cat_ok if r.category in ("clean_reasoning", "pivot_self_correction")
        ]
        cat_false_exits = sum(1 for r in cat_non_loop if r.intervened)
        cat_breakdown = CategoryBreakdown(
            category=cat,
            total_items=cat_total,
            completed_items=cat_ok_count,
            error_count=cat_total - cat_ok_count,
            correct_count=cat_correct,
            accuracy=cat_acc,
            completed_accuracy=cat_ok_acc,
            mean_reasoning_tokens=_mean_finite(cat_tokens),
            median_reasoning_tokens=percentile_linear(cat_tokens, 50.0),
            reasoning_tokens_saved_pct=_compute_paired_savings_pct(cat_ok_map, cat_base_map),
            intervened_count=sum(1 for r in cat_ok if r.intervened),
            pivot_protected_count=sum(r.pivot_protected_count for r in cat_all),
            exit_triggered_count=sum(r.exit_triggered_count for r in cat_all),
            false_exit_rate=_ensure_finite(
                cat_false_exits / len(cat_non_loop) if cat_non_loop else 0.0,
                name=f"{cat}.false_exit_rate",
            ),
            harmful_exit_count=_compute_harmful_exit_count(cat_ok, baseline_by_id),
        )
        categories_out[cat] = asdict(cat_breakdown)

    billed_vals = [r.total_billed_tokens for r in completed]
    mean_total_billed_tokens = _mean_finite(billed_vals)
    net_billed_tokens_saved_pct = 0.0
    if baseline_by_id is not None:
        comp_by_id = {r.item_id: r for r in completed}
        shared_billed = [
            iid
            for iid in sorted(comp_by_id.keys())
            if iid in baseline_by_id
            and comp_by_id[iid].total_billed_tokens > 0
            and baseline_by_id[iid].total_billed_tokens > 0
        ]
        if shared_billed:
            base_b_mean = _mean_finite(
                [baseline_by_id[iid].total_billed_tokens for iid in shared_billed]
            )
            arm_b_mean = _mean_finite(
                [comp_by_id[iid].total_billed_tokens for iid in shared_billed]
            )
            if base_b_mean > 0.0:
                net_billed_tokens_saved_pct = _ensure_finite(
                    ((base_b_mean - arm_b_mean) / base_b_mean) * 100.0,
                    name="net_billed_tokens_saved_pct",
                )
    if net_billed_tokens_saved_pct > 0.01:
        net_economic_verdict = "net_savings"
    elif net_billed_tokens_saved_pct < -0.01:
        net_economic_verdict = "net_loss"
    else:
        net_economic_verdict = "break_even"

    return ArmParetoStats(
        arm=arm,
        total_items=total_items,
        completed_items=completed_items,
        error_count=error_count,
        correct_count=correct_count,
        accuracy=accuracy,
        completed_accuracy=completed_accuracy,
        accuracy_delta=accuracy_delta,
        mean_reasoning_tokens=mean_reasoning_tokens,
        median_reasoning_tokens=median_reasoning_tokens,
        reasoning_tokens_saved_pct=reasoning_tokens_saved_pct,
        wall_latency_ms_p50=wall_latency_ms_p50,
        wall_latency_ms_p95=wall_latency_ms_p95,
        detector_eval_ms_p50=detector_eval_ms_p50,
        detector_eval_ms_p99=detector_eval_ms_p99,
        false_exit_rate=false_exit_rate,
        harmful_exit_count=harmful_exit_count,
        pivot_protected_count=pivot_protected_count,
        exit_triggered_count=exit_triggered_count,
        intervened_count=intervened_count,
        fail_open_count=fail_open_count,
        iso_budget_cap_tokens=iso_budget_cap_tokens,
        categories=categories_out,
        mean_total_billed_tokens=mean_total_billed_tokens,
        net_billed_tokens_saved_pct=net_billed_tokens_saved_pct,
        net_economic_verdict=net_economic_verdict,
    )


def compute_all_arm_stats(
    results_by_arm: dict[str, list[ItemExecutionResult]],
    *,
    arm_order: Sequence[str],
    baseline_arm: str = "observe_baseline",
    iso_budget_cap_tokens: int | None = None,
) -> dict[str, ArmParetoStats]:
    """Compute Pareto statistics for every executed arm anchored to baseline_arm."""
    if baseline_arm in results_by_arm:
        base_results = results_by_arm[baseline_arm]
    elif arm_order:
        baseline_arm = arm_order[0]
        base_results = results_by_arm.get(baseline_arm, [])
    else:
        return {}

    base_stats = compute_arm_stats(
        baseline_arm,
        base_results,
        iso_budget_cap_tokens=iso_budget_cap_tokens if baseline_arm == "fixed_token_cap" else None,
    )
    stats_by_arm: dict[str, ArmParetoStats] = {baseline_arm: base_stats}

    for arm in arm_order:
        if arm == baseline_arm:
            continue
        arm_results = results_by_arm.get(arm, [])
        stats_by_arm[arm] = compute_arm_stats(
            arm,
            arm_results,
            baseline_results=base_results,
            baseline_accuracy=base_stats.accuracy,
            iso_budget_cap_tokens=iso_budget_cap_tokens if arm == "fixed_token_cap" else None,
        )
    return {arm: stats_by_arm[arm] for arm in arm_order if arm in stats_by_arm}


def render_pareto_markdown(
    stats_by_arm: dict[str, ArmParetoStats],
    *,
    run_id: str,
    mode: str,
    suite: str,
) -> str:
    """Render side-by-side Pareto efficiency, capability, and safety Markdown tables."""
    lines: list[str] = [
        f"# RevLim Benchmark Pareto Report ({run_id})",
        "",
        f"- **Mode:** `{mode}`",
        f"- **Suite:** `{suite}`",
        "",
        "## Overall Arm Comparison",
        "",
        (
            "| Arm | Accuracy | Acc Delta | Mean R-Tok | Median R-Tok | Tok Saved % | "
            "Lat P50 (ms) | Lat P95 (ms) | Det P50 (ms) | Det P99 (ms) | "
            "False Exit | Harmful Exits | Pivots Prot | Exits Trig | Fail-Open | Errors |"
        ),
        (
            "| --- | ---: | ---: | ---: | ---: | ---: | "
            "---: | ---: | ---: | ---: | "
            "---: | ---: | ---: | ---: | ---: | ---: |"
        ),
    ]

    for arm, st in stats_by_arm.items():
        arm_label = (
            f"{arm} (B={st.iso_budget_cap_tokens})"
            if st.iso_budget_cap_tokens is not None
            else arm
        )
        lines.append(
            "| "
            f"{arm_label} | "
            f"{st.accuracy * 100:.1f}% ({st.correct_count}/{st.total_items}) | "
            f"{st.accuracy_delta * 100:+.1f} pp | "
            f"{st.mean_reasoning_tokens:.1f} | "
            f"{st.median_reasoning_tokens:.1f} | "
            f"{st.reasoning_tokens_saved_pct:+.1f}% | "
            f"{st.wall_latency_ms_p50:.2f} | "
            f"{st.wall_latency_ms_p95:.2f} | "
            f"{st.detector_eval_ms_p50:.3f} | "
            f"{st.detector_eval_ms_p99:.3f} | "
            f"{st.false_exit_rate * 100:.1f}% | "
            f"{st.harmful_exit_count} | "
            f"{st.pivot_protected_count} | "
            f"{st.exit_triggered_count} | "
            f"{st.fail_open_count} | "
            f"{st.error_count} |"
        )

    lines.extend(["", "## Per-Category Breakdown", ""])
    lines.append(
        "| Arm | Category | Accuracy | Mean R-Tok | Tok Saved % | "
        "Intervened | Pivots Prot | False Exit | Harmful Exits |"
    )
    lines.append(
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    )
    for arm, st in stats_by_arm.items():
        for cat_name, cat in st.categories.items():
            lines.append(
                "| "
                f"{arm} | "
                f"{cat_name} | "
                f"{cat['accuracy'] * 100:.1f}% ({cat['correct_count']}/{cat['total_items']}) | "
                f"{cat['mean_reasoning_tokens']:.1f} | "
                f"{cat['reasoning_tokens_saved_pct']:+.1f}% | "
                f"{cat['intervened_count']} | "
                f"{cat['pivot_protected_count']} | "
                f"{cat['false_exit_rate'] * 100:.1f}% | "
                f"{cat['harmful_exit_count']} |"
            )

    lines.append("")
    return "\n".join(lines)

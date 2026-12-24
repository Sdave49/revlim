"""Three-layer evaluation engine with 95% CIs, split hygiene, and honest economics (v0.4)."""

from __future__ import annotations

import json
import math
import random
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import httpx

from revlim.bench.runner import run_benchmark, verify_recorded_artifacts
from revlim.bench.schema import BenchmarkItem, BenchmarkRunConfig, ItemExecutionResult
from revlim.config import RevLimSettings
from revlim.proxy.app import create_app
from revlim.proxy.seatbelt import SeatbeltConfig

EvalTier = Literal["tier0_offline_contract", "tier1_replay_split", "tier2_live_eval"]
_Z_95 = 1.959963984540054


def wilson_ci95(successes: int, total: int, z: float = _Z_95) -> tuple[float, float]:
    """Compute Wilson score 95% confidence interval for a binomial proportion in [0, 1]."""
    if total <= 0:
        return (0.0, 0.0)
    k = max(0, min(int(successes), int(total)))
    n = float(total)
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def paired_bootstrap_mean_delta_ci95(
    baseline: Sequence[float],
    treatment: Sequence[float],
    *,
    n_resamples: int = 2000,
    seed: int = 20260401,
) -> tuple[float, float, float]:
    """Return (mean_delta, ci95_low, ci95_high) for paired (treatment - baseline)."""
    if len(baseline) != len(treatment):
        raise ValueError("Paired sequences must have identical lengths")
    n = len(baseline)
    if n == 0:
        return (0.0, 0.0, 0.0)
    deltas = [float(t) - float(b) for b, t in zip(baseline, treatment, strict=True)]
    point = sum(deltas) / n
    if n == 1:
        r = round(point, 4)
        return (r, r, r)
    rng = random.Random(seed)
    boots: list[float] = []
    for _ in range(n_resamples):
        s = sum(deltas[rng.randrange(n)] for _ in range(n))
        boots.append(s / n)
    boots.sort()
    lo = boots[int(0.025 * (n_resamples - 1))]
    hi = boots[int(0.975 * (n_resamples - 1))]
    return (round(point, 4), round(lo, 4), round(hi, 4))


def paired_bootstrap_pct_saved_ci95(
    baseline: Sequence[float],
    treatment: Sequence[float],
    *,
    n_resamples: int = 2000,
    seed: int = 20260401,
) -> tuple[float, float, float]:
    """Return (pct_saved, ci95_low, ci95_high) where positive = treatment uses fewer units."""
    if len(baseline) != len(treatment):
        raise ValueError("Paired sequences must have identical lengths")
    n = len(baseline)
    if n == 0:
        return (0.0, 0.0, 0.0)
    pairs = [(float(b), float(t)) for b, t in zip(baseline, treatment, strict=True)]
    base_sum = sum(p[0] for p in pairs)
    if base_sum <= 0.0:
        return (0.0, 0.0, 0.0)
    point = ((base_sum - sum(p[1] for p in pairs)) / base_sum) * 100.0
    if n == 1:
        r = round(point, 2)
        return (r, r, r)
    rng = random.Random(seed)
    boots: list[float] = []
    for _ in range(n_resamples):
        b_s = 0.0
        t_s = 0.0
        for _ in range(n):
            b_v, t_v = pairs[rng.randrange(n)]
            b_s += b_v
            t_s += t_v
        boots.append(((b_s - t_s) / b_s * 100.0) if b_s > 0.0 else 0.0)
    boots.sort()
    lo = boots[int(0.025 * (n_resamples - 1))]
    hi = boots[int(0.975 * (n_resamples - 1))]
    return (round(point, 2), round(lo, 2), round(hi, 2))


def validate_disjoint_split(
    calibration_items: Sequence[BenchmarkItem],
    held_out_items: Sequence[BenchmarkItem],
) -> None:
    """Enforce zero item-ID leakage between calibration and held-out splits."""
    if not calibration_items or not held_out_items:
        raise ValueError("Both calibration and held-out splits must be non-empty")
    cal_ids = {it.item_id for it in calibration_items}
    hold_ids = {it.item_id for it in held_out_items}
    overlap = sorted(cal_ids & hold_ids)
    if overlap:
        raise ValueError(f"Data leakage detected between calibration and held-out: {overlap}")


@dataclass(frozen=True, slots=True)
class ArmEvaluationCI:
    """Statistical summary with 95% CIs and provenance counts for one evaluated arm."""

    arm: str
    tier: EvalTier
    split_name: str
    total_items: int
    correct_count: int
    accuracy: float
    accuracy_ci95: tuple[float, float]
    accuracy_delta_pp: float
    accuracy_delta_pp_ci95: tuple[float, float]
    false_exit_count: int
    non_loop_items: int
    false_exit_rate: float
    false_exit_ci95: tuple[float, float]
    harmful_exit_count: int
    intervened_count: int
    abstained_count: int
    mean_call1_est_reasoning_tokens: float
    call1_est_saved_pct: float
    call1_est_saved_pct_ci95: tuple[float, float]
    mean_total_billed_tokens: float
    net_billed_saved_pct: float
    net_billed_saved_pct_ci95: tuple[float, float]
    net_economic_verdict: str
    detector_p99_ms: float
    provenance_counts: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_arm_evaluation_ci(
    arm: str,
    rows: Sequence[ItemExecutionResult],
    *,
    baseline_rows: Sequence[ItemExecutionResult] | None,
    tier: EvalTier,
    split_name: str,
    detector_p99_ms: float = 0.0,
) -> ArmEvaluationCI:
    """Compute accuracy, false-exit, Call-1 reasoning, and net-billed CIs for one arm."""
    total = len(rows)
    completed = [r for r in rows if r.status == "ok"]
    correct = sum(1 for r in completed if r.correct)
    acc = (correct / total) if total > 0 else 0.0
    acc_ci = wilson_ci95(correct, total)

    non_loop = [
        r for r in completed if r.category in ("clean_reasoning", "pivot_self_correction")
    ]
    false_exits = sum(1 for r in non_loop if r.intervened)
    fer = (false_exits / len(non_loop)) if non_loop else 0.0
    fer_ci = wilson_ci95(false_exits, len(non_loop))

    intervened = sum(1 for r in completed if r.intervened)
    abstained = sum(1 for r in completed if r.outcome == "abstained")
    mean_c1 = (
        sum(r.reasoning_tokens for r in completed) / len(completed) if completed else 0.0
    )
    mean_billed = (
        sum(r.total_billed_tokens for r in completed) / len(completed) if completed else 0.0
    )

    prov_counts = dict(sorted(Counter(r.usage_provenance for r in rows).items()))

    acc_delta_pp = 0.0
    acc_delta_ci = (0.0, 0.0)
    c1_saved_pct = 0.0
    c1_saved_ci = (0.0, 0.0)
    net_billed_pct = 0.0
    net_billed_ci = (0.0, 0.0)
    harmful = 0

    if baseline_rows is not None:
        base_map = {r.item_id: r for r in baseline_rows if r.status == "ok"}
        arm_map = {r.item_id: r for r in completed}
        shared = sorted(set(base_map) & set(arm_map))
        if shared:
            b_acc = [100.0 if base_map[i].correct else 0.0 for i in shared]
            a_acc = [100.0 if arm_map[i].correct else 0.0 for i in shared]
            acc_delta_pp, lo_a, hi_a = paired_bootstrap_mean_delta_ci95(b_acc, a_acc)
            acc_delta_ci = (round(lo_a, 2), round(hi_a, 2))

            b_c1 = [float(base_map[i].reasoning_tokens) for i in shared]
            a_c1 = [float(arm_map[i].reasoning_tokens) for i in shared]
            c1_saved_pct, lo_c1, hi_c1 = paired_bootstrap_pct_saved_ci95(b_c1, a_c1)
            c1_saved_ci = (lo_c1, hi_c1)

            shared_b = [
                i
                for i in shared
                if base_map[i].total_billed_tokens > 0 and arm_map[i].total_billed_tokens > 0
            ]
            if shared_b:
                b_bil = [float(base_map[i].total_billed_tokens) for i in shared_b]
                a_bil = [float(arm_map[i].total_billed_tokens) for i in shared_b]
                net_billed_pct, lo_b, hi_b = paired_bootstrap_pct_saved_ci95(b_bil, a_bil)
                net_billed_ci = (lo_b, hi_b)

            harmful = sum(
                1
                for i in shared
                if arm_map[i].intervened and base_map[i].correct and not arm_map[i].correct
            )

    if net_billed_pct > 0.01:
        verdict = "net_savings"
    elif net_billed_pct < -0.01:
        verdict = "net_loss"
    else:
        verdict = "break_even"

    return ArmEvaluationCI(
        arm=arm,
        tier=tier,
        split_name=split_name,
        total_items=total,
        correct_count=correct,
        accuracy=round(acc, 4),
        accuracy_ci95=acc_ci,
        accuracy_delta_pp=round(acc_delta_pp, 2),
        accuracy_delta_pp_ci95=acc_delta_ci,
        false_exit_count=false_exits,
        non_loop_items=len(non_loop),
        false_exit_rate=round(fer, 4),
        false_exit_ci95=fer_ci,
        harmful_exit_count=harmful,
        intervened_count=intervened,
        abstained_count=abstained,
        mean_call1_est_reasoning_tokens=round(mean_c1, 1),
        call1_est_saved_pct=round(c1_saved_pct, 2),
        call1_est_saved_pct_ci95=c1_saved_ci,
        mean_total_billed_tokens=round(mean_billed, 1),
        net_billed_saved_pct=round(net_billed_pct, 2),
        net_billed_saved_pct_ci95=net_billed_ci,
        net_economic_verdict=verdict,
        detector_p99_ms=round(detector_p99_ms, 3),
        provenance_counts=prov_counts,
    )


def partition_stratified_calibration_holdout(
    items: Sequence[BenchmarkItem],
) -> tuple[list[BenchmarkItem], list[BenchmarkItem]]:
    """Deterministically partition items into disjoint calibration (~40%) and held-out (~60%)."""
    by_cat: dict[str, list[BenchmarkItem]] = {}
    for it in items:
        by_cat.setdefault(it.category, []).append(it)
    cal: list[BenchmarkItem] = []
    hold: list[BenchmarkItem] = []
    for cat in sorted(by_cat):
        group = sorted(by_cat[cat], key=lambda x: x.item_id)
        n_cal = max(1, len(group) // 3)
        if len(group) >= 2 and n_cal >= len(group):
            n_cal = len(group) - 1
        cal.extend(group[:n_cal])
        hold.extend(group[n_cal:])
    validate_disjoint_split(cal, hold)
    return cal, hold


async def run_tier0_offline_contract(
    *,
    repo_root: Path,
    output_dir: Path,
    items: Sequence[BenchmarkItem] | None = None,
) -> dict[str, Any]:
    """Execute Tier-0 offline contract & regression suite with 95% CIs and artifact verification."""
    cfg = BenchmarkRunConfig(
        run_id="tier0-offline-contract",
        mode="offline",
        suite="offline_core",
        output_dir=output_dir,
        arms=["observe_baseline", "revlim_active", "fixed_token_cap"],
        offline_tier0=True,
    )
    summary = await run_benchmark(cfg, items_override=list(items) if items is not None else None)
    verify = verify_recorded_artifacts(output_dir, repo_root=repo_root)
    if not verify.valid:
        raise RuntimeError(f"Tier-0 artifact verification failed: {verify.errors}")

    rows = [
        ItemExecutionResult.model_validate(json.loads(ln))
        for ln in (output_dir / "items.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    by_arm: dict[str, list[ItemExecutionResult]] = {}
    for r in rows:
        by_arm.setdefault(r.arm, []).append(r)

    base = by_arm["observe_baseline"]
    arms_ci = {
        arm: compute_arm_evaluation_ci(
            arm,
            by_arm[arm],
            baseline_rows=None if arm == "observe_baseline" else base,
            tier="tier0_offline_contract",
            split_name="offline_core_contract",
            detector_p99_ms=float(summary.arms[arm]["detector_eval_ms_p99"]),
        ).to_dict()
        for arm in cfg.arms
    }
    return {
        "tier": "tier0_offline_contract",
        "disclaimer": (
            "Synthetic offline contract suite proving parser/detector/ledger determinism and "
            "anti-regression only; NOT an empirical claim of live model accuracy or net ROI."
        ),
        "item_count": summary.item_count,
        "telemetry_event_count": summary.telemetry_event_count,
        "iso_budget_cap_tokens": summary.iso_budget_cap_tokens,
        "verified": verify.valid,
        "arms": arms_ci,
    }


async def run_tier1_split_evaluation(
    *,
    repo_root: Path,
    output_dir: Path,
    calibration_items: Sequence[BenchmarkItem],
    held_out_items: Sequence[BenchmarkItem],
) -> dict[str, Any]:
    """Run disjoint calibration and held-out replay splits without threshold retuning."""
    validate_disjoint_split(calibration_items, held_out_items)
    splits_out: dict[str, Any] = {}
    for split_name, split_items in (
        ("calibration", calibration_items),
        ("held_out", held_out_items),
    ):
        s_dir = output_dir / split_name
        cfg = BenchmarkRunConfig(
            run_id=f"tier1-{split_name}",
            mode="offline",
            suite="offline_core",
            output_dir=s_dir,
            arms=["observe_baseline", "revlim_active", "fixed_token_cap"],
            offline_tier0=True,
        )
        summary = await run_benchmark(cfg, items_override=list(split_items))
        verify = verify_recorded_artifacts(s_dir, repo_root=repo_root)
        if not verify.valid:
            raise RuntimeError(f"Tier-1 {split_name} verification failed: {verify.errors}")
        rows = [
            ItemExecutionResult.model_validate(json.loads(ln))
            for ln in (s_dir / "items.jsonl").read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        by_arm: dict[str, list[ItemExecutionResult]] = {}
        for r in rows:
            by_arm.setdefault(r.arm, []).append(r)
        base = by_arm["observe_baseline"]
        splits_out[split_name] = {
            "item_count": len(split_items),
            "item_ids": [it.item_id for it in split_items],
            "verified": verify.valid,
            "arms": {
                arm: compute_arm_evaluation_ci(
                    arm,
                    by_arm[arm],
                    baseline_rows=None if arm == "observe_baseline" else base,
                    tier="tier1_replay_split",
                    split_name=split_name,
                    detector_p99_ms=float(summary.arms[arm]["detector_eval_ms_p99"]),
                ).to_dict()
                for arm in cfg.arms
            },
        }
    return {
        "tier": "tier1_replay_split",
        "disjoint_verified": True,
        "splits": splits_out,
    }


async def run_losing_workload_experiment(tmp_dir: Path) -> dict[str, Any]:
    """Prove Call-2 re-prefill loses money on long-prompt/short-tail loops unless gated.

    Runs identical long-prompt (~1,600-token) + short-remaining-tail workloads across:
    1) observe_baseline
    2) revlim_active (enforce_breakeven_gate=False) -> surfaces honest net_loss
    3) revlim_active_breakeven_gated (enforce_breakeven_gate=True) -> abstains, 0% loss
    """
    long_context = (
        "Reference policy specification section block with immutable contract terms. " * 85
    )
    cases = [
        ("loss_long_prompt_01", f"{long_context}\nSolve 3x + 9 = 30.", "7"),
        ("loss_long_prompt_02", f"{long_context}\nSolve 4x + 8 = 36.", "7"),
        ("loss_long_prompt_03", f"{long_context}\nSolve 5x + 5 = 40.", "7"),
    ]
    loop_steps = [
        (
            "Let us solve the linear equation step by step. Subtracting the constant from both "
            "sides and dividing by the coefficient yields x = 7 cleanly. Wait, let me "
            "double-check the arithmetic carefully to be completely sure there is no mistake "
            "in subtraction or division. Substituting x = 7 back satisfies the target equation "
            "exactly. Final answer: 7. Reviewing this carefully now.\n\n"
        ),
        (
            "Wait a second, let me double-check again: subtracting the constant and dividing "
            "by the coefficient yields x = 7 cleanly. Let me verify the arithmetic once more "
            "to be completely certain there is no mistake in subtraction or division. "
            "Substituting x = 7 back satisfies the target equation exactly with no new info. "
            "Final answer: 7. Checking the same arithmetic again still yields x = 7.\n\n"
        ),
        (
            "Hold on, let me verify this yet again: subtracting the constant and dividing by "
            "the coefficient yields x = 7 cleanly. Let me double-check the arithmetic another "
            "time just to be certain there is no mistake in subtraction or division. "
            "Substituting x = 7 back satisfies the target equation exactly with no new info. "
            "Final answer: 7. Repeating the exact same verification still yields x = 7.\n\n"
        ),
        (
            "Wait, let me check again: subtracting the constant and dividing by the "
            "coefficient yields x = 7 cleanly. Let me verify the arithmetic another time just "
            "to be certain there is no mistake in subtraction or division. Substituting x = 7 "
            "back satisfies the target equation exactly with no new info. Final answer: 7. "
            "Repeating this verification confirms x = 7 once more.\n\n"
        ),
        (
            "Let me double-check one final time: subtracting the constant and dividing by the "
            "coefficient yields x = 7 cleanly. Substituting x = 7 back satisfies the target "
            "equation exactly with no new info. Final answer: 7. Confirming the exact same "
            "result one last time still yields x = 7.\n\n"
        ),
    ]

    def _sse(
        delta: dict[str, Any],
        *,
        finish: str | None = None,
        usage: dict[str, Any] | None = None,
    ) -> bytes:
        obj: dict[str, Any] = {
            "id": "chatcmpl-loss",
            "object": "chat.completion.chunk",
            "created": 1700000200,
            "model": "deepseek/deepseek-r1",
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        }
        if usage is not None:
            obj["usage"] = usage
        return f"data: {json.dumps(obj)}\n\n".encode()

    async def _run_arm(
        arm_name: str,
        *,
        mode: Literal["observe", "active"],
        enforce_be: bool,
    ) -> list[dict[str, Any]]:
        async def _handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            msgs = body.get("messages") or []
            prompt_chars = sum(len(str(m.get("content") or "")) for m in msgs)
            p_tok = max(16, math.ceil(prompt_chars / 4))
            is_c2 = any(
                isinstance(m, dict)
                and m.get("role") == "user"
                and "your reasoning has converged" in str(m.get("content", "")).lower()
                for m in msgs
            )
            if is_c2:
                c2_out = 6
                chunks = [
                    _sse({"role": "assistant"}),
                    _sse(
                        {"content": "Final answer: 7"},
                        finish="stop",
                        usage={
                            "prompt_tokens": p_tok,
                            "completion_tokens": c2_out,
                            "total_tokens": p_tok + c2_out,
                        },
                    ),
                    b"data: [DONE]\n\n",
                ]
                return httpx.Response(
                    200, headers={"content-type": "text/event-stream"}, content=b"".join(chunks)
                )

            r_tok = sum(max(1, math.ceil(len(s) / 4)) for s in loop_steps)
            chunks = [_sse({"role": "assistant"})]
            chunks.extend(_sse({"reasoning_content": st}) for st in loop_steps)
            chunks.append(
                _sse(
                    {"content": "Final answer: 7"},
                    finish="stop",
                    usage={
                        "prompt_tokens": p_tok,
                        "completion_tokens": r_tok + 6,
                        "total_tokens": p_tok + r_tok + 6,
                        "completion_tokens_details": {"reasoning_tokens": r_tok},
                    },
                )
            )
            chunks.append(b"data: [DONE]\n\n")
            return httpx.Response(
                200, headers={"content-type": "text/event-stream"}, content=b"".join(chunks)
            )

        settings = RevLimSettings(
            mode=mode,
            enforce_breakeven_gate=enforce_be,
            offline_tier0=True,
            upstream_base_url="http://127.0.0.1:8000/v1",
            trace_dir=tmp_dir / f"traces_{arm_name}",
        )
        sb = SeatbeltConfig(
            default_mode="shadow",
            enable_noise_filter=False,
            enable_agent_loop_breaker=False,
            enable_spend_guard=False,
        )
        app = create_app(
            settings=settings,
            upstream_transport=httpx.MockTransport(_handler),
            seatbelt_config=sb,
        )
        arm_rows: list[dict[str, Any]] = []
        async with app.router.lifespan_context(app), httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:18789"
        ) as client:
            for item_id, prompt, _ans in cases:
                resp = await client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "deepseek/deepseek-r1",
                        "stream": True,
                        "messages": [{"role": "user", "content": prompt}],
                    },
                )
                assert resp.status_code == 200
                sc = [
                    e
                    for e in app.state.telemetry_hub.recent_events
                    if e["event_type"] == "stream_complete"
                ][-1]["payload"]
                ledger = sc.get("usage_ledger") or {}
                arm_rows.append(
                    {
                        "item_id": item_id,
                        "intervened": bool(sc.get("intervened", False)),
                        "outcome": str(sc.get("outcome", "unknown")),
                        "abstain_reason": (sc.get("policy_decision") or {}).get("abstain_reason"),
                        "est_reasoning_tokens": int(sc.get("est_reasoning_tokens") or 0),
                        "total_billed_tokens": int(ledger.get("total_billed_tokens") or 0),
                    }
                )
        return arm_rows

    obs = await _run_arm("observe", mode="observe", enforce_be=False)
    ungated = await _run_arm("active_ungated", mode="active", enforce_be=False)
    gated = await _run_arm("active_gated", mode="active", enforce_be=True)

    def _agg(rows: list[dict[str, Any]], base: list[dict[str, Any]]) -> dict[str, Any]:
        b_c1 = [float(r["est_reasoning_tokens"]) for r in base]
        a_c1 = [float(r["est_reasoning_tokens"]) for r in rows]
        b_bil = [float(r["total_billed_tokens"]) for r in base]
        a_bil = [float(r["total_billed_tokens"]) for r in rows]
        c1_pct, c1_lo, c1_hi = paired_bootstrap_pct_saved_ci95(b_c1, a_c1)
        bil_pct, bil_lo, bil_hi = paired_bootstrap_pct_saved_ci95(b_bil, a_bil)
        verdict = (
            "net_savings"
            if bil_pct > 0.01
            else ("net_loss" if bil_pct < -0.01 else "break_even")
        )
        return {
            "items": len(rows),
            "intervened_count": sum(1 for r in rows if r["intervened"]),
            "abstained_count": sum(1 for r in rows if r["outcome"] == "abstained"),
            "mean_call1_est_reasoning_tokens": round(sum(a_c1) / len(a_c1), 1),
            "call1_est_saved_pct": c1_pct,
            "call1_est_saved_pct_ci95": [c1_lo, c1_hi],
            "mean_total_billed_tokens": round(sum(a_bil) / len(a_bil), 1),
            "net_billed_saved_pct": bil_pct,
            "net_billed_saved_pct_ci95": [bil_lo, bil_hi],
            "net_economic_verdict": verdict,
            "abstain_reasons": [r["abstain_reason"] for r in rows if r["abstain_reason"]],
        }

    return {
        "scenario": "long_prompt_1600tok_short_remaining_tail",
        "arms": {
            "observe_baseline": _agg(obs, obs),
            "active_ungated": _agg(ungated, obs),
            "active_breakeven_gated": _agg(gated, obs),
        },
    }


def summarize_tier2_live_runs(
    runs: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Aggregate Tier-2 live multi-model benchmark summaries with 95% CIs and honest deltas."""
    models_out: list[dict[str, Any]] = []
    for run in runs:
        model = str(run.get("model") or "unknown")
        provider = str(run.get("provider_label") or "unknown")
        results = list(run.get("results") or [])
        by_arm: dict[str, list[Mapping[str, Any]]] = {}
        for r in results:
            by_arm.setdefault(str(r.get("arm") or "unknown"), []).append(r)

        base = by_arm.get("baseline") or []
        base_map = {str(r.get("task_id")): r for r in base}
        arm_cards: dict[str, Any] = {}
        for arm_name, rows in by_arm.items():
            n = len(rows)
            passed = sum(1 for r in rows if bool(r.get("check_passed")))
            fps = sum(1 for r in rows if bool(r.get("false_positive")))
            billed = [
                float(int(r.get("prompt_tokens") or 0) + int(r.get("completion_tokens") or 0))
                for r in rows
            ]
            net_pct = 0.0
            net_ci = (0.0, 0.0)
            if arm_name != "baseline" and base_map:
                arm_map = {str(r.get("task_id")): r for r in rows}
                shared = sorted(set(base_map) & set(arm_map))
                if shared:
                    b_tot = [
                        float(
                            int(base_map[i].get("prompt_tokens") or 0)
                            + int(base_map[i].get("completion_tokens") or 0)
                        )
                        for i in shared
                    ]
                    a_tot = [
                        float(
                            int(arm_map[i].get("prompt_tokens") or 0)
                            + int(arm_map[i].get("completion_tokens") or 0)
                        )
                        for i in shared
                    ]
                    net_pct, lo_b, hi_b = paired_bootstrap_pct_saved_ci95(b_tot, a_tot)
                    net_ci = (lo_b, hi_b)
            verdict = (
                "net_savings"
                if net_pct > 0.01
                else ("net_loss" if net_pct < -0.01 else "break_even")
            )
            arm_cards[arm_name] = {
                "total": n,
                "passed": passed,
                "pass_rate_ci95": list(wilson_ci95(passed, n)),
                "false_positives": fps,
                "false_positive_ci95": list(wilson_ci95(fps, n)),
                "mean_total_billed_tokens": round((sum(billed) / n) if n else 0.0, 1),
                "net_billed_saved_pct": net_pct,
                "net_billed_saved_pct_ci95": list(net_ci),
                "net_economic_verdict": verdict,
            }
        models_out.append({"provider": provider, "model": model, "arms": arm_cards})
    return {
        "tier": "tier2_live_eval",
        "model_count": len(models_out),
        "models": models_out,
    }


def render_related_work_comparison_md() -> str:
    """Render an honest engineering comparison against PUMA, TRACES, LYNX, and native controls."""
    return "\n".join(
        [
            "## Related Work & Trade-Off Comparison (Honest Scope)",
            "",
            "| Approach | Deployment Layer | Model Weights / Logits Needed? | "
            "Extra Call-2 Prefill Overhead? | Works on Hosted APIs? | Primary Failure Mode |",
            "| :--- | :--- | :--- | :--- | :--- | :--- |",
            "| **RevLim (`v0.4`)** | Local black-box HTTP streaming proxy | "
            "No (text-only heuristics + optional local embeddings) | "
            "Yes in `handoff` mode (mitigated by break-even gate; zero in `observe`) | "
            "Visible-CoT APIs & local servers (`WATCHDOG_ONLY` on hidden/signed CoT) | "
            "Call-2 re-prefill loses money on long-prompt/short-tail loops unless gated; "
            "English-calibrated lexical cues |",
            "| **PUMA / White-Box Early-Exit Probes** | Inference engine / hidden-state probe | "
            "Yes (hidden states / KV cache / calibrated probe weights) | "
            "No (stops decoding in-place inside the same KV cache) | "
            "No (self-hosted weights only) | "
            "Requires model-specific probe training and custom serving runtime integration |",
            "| **TRACES / Trajectory-Aware Decoding** | Runtime decoding controller | "
            "Yes (token-level entropy / logit margin / runtime hooks) | "
            "No (in-place `</think>` injection) | "
            "No (self-hosted serving stack only) | "
            "Tightly coupled to inference engine internals; unavailable behind opaque APIs |",
            "| **LYNX / Learned Early-Stop Classifiers** | Serving-layer verifier / classifier | "
            "Yes (trained per-family verifier or fine-tuned head) | "
            "No when integrated in-engine; yes if used out-of-band | "
            "Limited (needs visible CoT + calibration data) | "
            "Domain/version drift across new model checkpoints without recalibration |",
            "| **Native Reasoning Effort / Token Budgets** | Provider API parameter | "
            "No (built into provider) | "
            "No | "
            "Yes (OpenAI `reasoning_effort`, Anthropic `budget_tokens`, Gemini `thinking_budget`) "
            "| Static pre-request cap cannot adapt mid-stream to runaway loops or genuine pivots |",
            "",
        ]
    )


def render_three_tier_benchmarks_markdown(
    *,
    tier0: Mapping[str, Any],
    tier1: Mapping[str, Any],
    losing: Mapping[str, Any],
    generated_utc: str | None = None,
) -> str:
    """Render docs/BENCHMARKS.md directly from executed Tier-0, Tier-1, and Losing-Workload runs."""
    ts = generated_utc or datetime.now(tz=UTC).strftime("%Y-%m-%d")

    def _arm_row(name: str, a: Mapping[str, Any]) -> str:
        acc_lo, acc_hi = a["accuracy_ci95"]
        c1_lo, c1_hi = a["call1_est_saved_pct_ci95"]
        bil_lo, bil_hi = a["net_billed_saved_pct_ci95"]
        return (
            f"| `{name}` | "
            f"{a['accuracy'] * 100:.1f}% ({a['correct_count']}/{a['total_items']}) "
            f"[{acc_lo * 100:.1f}%, {acc_hi * 100:.1f}%] | "
            f"{a['mean_call1_est_reasoning_tokens']:.1f} | "
            f"{a['call1_est_saved_pct']:+.1f}% [{c1_lo:+.1f}%, {c1_hi:+.1f}%] | "
            f"{a['mean_total_billed_tokens']:.1f} | "
            f"{a['net_billed_saved_pct']:+.1f}% [{bil_lo:+.1f}%, {bil_hi:+.1f}%] | "
            f"`{a['net_economic_verdict']}` | "
            f"{a['false_exit_rate'] * 100:.1f}% | "
            f"{a['harmful_exit_count']} | "
            f"{a['detector_p99_ms']:.2f} ms |"
        )

    header = (
        "| Arm | Accuracy (Wilson 95% CI) | Call-1 Est R-Tok | Call-1 R-Tok Saved (95% CI) | "
        "Mean Total Billed | Net Billed Saved (95% CI) | Net Verdict | "
        "False Exit | Harmful | Det P99 |"
    )
    sep = "| :--- | ---: | ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: |"

    lines = [
        "# RevLim Three-Layer Evaluation & Benchmarks (`v0.4`)",
        "",
        "**Version:** `0.4.0`  ",
        f"**Generated:** {ts} "
        "(directly from executed `eval_v4` artifacts; zero hand-edited numbers)",
        "",
        "RevLim separates evaluation into **three distinct layers** so synthetic regression checks "
        "are never conflated with held-out calibration or live-provider economics.",
        "",
        "---",
        "",
        "## Tier 0 — Offline Contract & Regression Suite (`tier0_offline_contract`)",
        "",
        f"> **Scope disclaimer:** {tier0['disclaimer']}",
        "",
        f"- **Dataset:** `benchmark/fixtures/offline_suite.jsonl` "
        f"({tier0['item_count']} items x 3 arms, {tier0['telemetry_event_count']} schema-v2 "
        f"telemetry events, `iso_budget_cap_tokens={tier0['iso_budget_cap_tokens']}`, "
        f"`verify-recorded`: `PASS`).",
        "- **Provenance note:** On intervened rows, Call-1 stream abort omits upstream usage so "
        "`usage_provenance` is explicitly marked `partial_estimated` (`ceil_chars_div_4`), while "
        "Call-2 prompt + completion tokens are summed into `total_billed_tokens`.",
        "",
        header,
        sep,
    ]
    for arm_name, a in tier0["arms"].items():
        lines.append(_arm_row(arm_name, a))

    cal = tier1["splits"]["calibration"]
    hold = tier1["splits"]["held_out"]
    lines.extend(
        [
            "",
            "---",
            "",
            "## Tier 1 — Disjoint Calibration vs. Held-Out Replay Split (`tier1_replay_split`)",
            "",
            f"- **Split hygiene:** `disjoint_verified={tier1['disjoint_verified']}` — "
            f"**Calibration split** (`n={cal['item_count']}`) and **Held-out split** "
            f"(`n={hold['item_count']}`) share zero item IDs; detector thresholds stay frozen.",
            "",
            "### Tier 1A: Calibration Split",
            "",
            header,
            sep,
        ]
    )
    for arm_name, a in cal["arms"].items():
        lines.append(_arm_row(arm_name, a))

    lines.extend(
        [
            "",
            "### Tier 1B: Held-Out Split (Frozen Thresholds)",
            "",
            header,
            sep,
        ]
    )
    for arm_name, a in hold["arms"].items():
        lines.append(_arm_row(arm_name, a))

    lines.extend(
        [
            "",
            "---",
            "",
            "## Losing-Workload Disclosure: Long-Prompt / Short-Tail Call-2 Economics",
            "",
            "When a request has a large prompt (~1,600 tokens) and only a short remaining "
            "reasoning loop tail, **ungated Call-2 handoff loses total billed tokens** because "
            "Call 2 must re-prefill the full conversation prompt plus forwarded reasoning prefix. "
            "Enabling `REVLIM_ENFORCE_BREAKEVEN_GATE=1` detects negative ROI and **abstains** "
            "before aborting Call 1:",
            "",
            "| Arm | Intervened | Abstained | Mean Call-1 Est R-Tok | Call-1 Saved % | "
            "Mean Total Billed | Net Billed Saved % (95% CI) | Net Verdict |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
        ]
    )
    for arm_name, la in losing["arms"].items():
        blo, bhi = la["net_billed_saved_pct_ci95"]
        lines.append(
            f"| `{arm_name}` | {la['intervened_count']}/{la['items']} | "
            f"{la['abstained_count']}/{la['items']} | "
            f"{la['mean_call1_est_reasoning_tokens']:.1f} | "
            f"{la['call1_est_saved_pct']:+.1f}% | "
            f"{la['mean_total_billed_tokens']:.1f} | "
            f"{la['net_billed_saved_pct']:+.1f}% [{blo:+.1f}%, {bhi:+.1f}%] | "
            f"`{la['net_economic_verdict']}` |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## Tier 2 — Live Multi-Model Evaluation Protocol (`tier2_live_eval`)",
            "",
            "Live runs require external API credentials (`OPENROUTER_API_KEY`, `GEMINI_API_KEY`, "
            "or a local vLLM/llama.cpp/Ollama server) and are never fabricated offline. "
            "Use `revlim bench --mode live ...` or `run_v3_live_benchmark()` + "
            "`summarize_tier2_live_runs()` to generate live reports with Wilson/bootstrap 95% CIs "
            "and full Call-1 + Call-2 + retry `usage_ledger` billing.",
            "",
            "Historical `v0.1.1` / `v0.3.0` live OpenRouter observations (prior to v0.4 full "
            "Call-2 re-prefill ledger accounting) remain subject to two explicit caveats: "
            "(1) local `char/4` estimates deviated from provider `reasoning_tokens` by -33.6% "
            "mean across 28 traces, and (2) independent live samples mix intervention effects "
            "with decoding variance.",
            "",
            "---",
            "",
            render_related_work_comparison_md(),
        ]
    )
    return "\n".join(lines)

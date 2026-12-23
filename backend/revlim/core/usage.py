"""Per-call usage aggregation, provenance tracking, and net-economics math."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any


class UsageProvenance(StrEnum):
    """Explicit source status for reported token counts."""

    PROVIDER_EXACT = "provider_exact"
    ESTIMATED_CHAR4 = "estimated_char4"
    ESTIMATED_ABORTED_STREAM = "estimated_aborted_stream"
    PARTIAL_ESTIMATED = "partial_estimated"
    PARTIAL_MISSING = "partial_missing"
    MISSING = "missing"


def _read_nonneg_int(mapping: Mapping[str, Any] | None, key: str) -> tuple[int, bool]:
    """Read a non-negative integer field, rejecting booleans and non-finite floats."""
    if not isinstance(mapping, Mapping) or key not in mapping:
        return 0, False
    val = mapping.get(key)
    if isinstance(val, bool) or val is None:
        return 0, False
    if isinstance(val, int):
        return max(0, val), True
    if isinstance(val, float) and math.isfinite(val):
        return max(0, int(val)), True
    return 0, False


def _safe_nonneg_int(value: int | float | None) -> int:
    if isinstance(value, bool) or value is None:
        return 0
    if isinstance(value, int):
        return max(0, value)
    if isinstance(value, float) and math.isfinite(value):
        return max(0, int(value))
    return 0


def _merge_extra_int_details(
    raw_maps: Sequence[Mapping[str, Any] | None],
    section_key: str,
) -> dict[str, int]:
    """Sum nested integer usage detail counters across attempts when non-zero."""
    totals: dict[str, int] = {}
    for raw in raw_maps:
        if not isinstance(raw, Mapping):
            continue
        sec = raw.get(section_key)
        if not isinstance(sec, Mapping):
            continue
        for k, v in sec.items():
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                continue
            if isinstance(v, float) and not math.isfinite(v):
                continue
            iv = max(0, int(v))
            if iv > 0:
                totals[str(k)] = totals.get(str(k), 0) + iv
    return totals


@dataclass(frozen=True, slots=True)
class AttemptUsage:
    """Normalized usage for a single upstream HTTP call (Call 1, Call 2, or retry)."""

    stage: str
    prompt_tokens: int
    cached_input_tokens: int
    cache_write_tokens: int
    completion_tokens: int
    reasoning_tokens: int
    prompt_provenance: UsageProvenance
    completion_provenance: UsageProvenance
    est_reasoning_tokens: int
    estimation_method: str
    raw_usage: dict[str, Any] | None
    status_code: int | None = None
    latency_ms: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "prompt_tokens": self.prompt_tokens,
            "cached_input_tokens": self.cached_input_tokens,
            "cache_write_tokens": self.cache_write_tokens,
            "completion_tokens": self.completion_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "prompt_provenance": self.prompt_provenance.value,
            "completion_provenance": self.completion_provenance.value,
            "est_reasoning_tokens": self.est_reasoning_tokens,
            "estimation_method": self.estimation_method,
            "raw_usage": dict(self.raw_usage) if self.raw_usage is not None else None,
            "status_code": self.status_code,
            "latency_ms": self.latency_ms,
        }


def extract_attempt_usage(
    stage: str,
    raw_usage: Mapping[str, Any] | None,
    *,
    est_reasoning_tokens: int = 0,
    aborted: bool = False,
    status_code: int | None = None,
    latency_ms: float | None = None,
) -> AttemptUsage:
    """Normalize one upstream usage object while keeping exact vs estimated provenance."""
    raw_dict = dict(raw_usage) if isinstance(raw_usage, Mapping) else None
    est_r = _safe_nonneg_int(est_reasoning_tokens)

    prompt_tokens = 0
    cached_input_tokens = 0
    cache_write_tokens = 0
    prompt_present = False

    if raw_dict is not None:
        p_val, p_ok = _read_nonneg_int(raw_dict, "prompt_tokens")
        if p_ok:
            # OpenAI Chat Completions: prompt_tokens already includes cached_tokens.
            prompt_tokens = p_val
            prompt_present = True
            p_details = raw_dict.get("prompt_tokens_details")
            if isinstance(p_details, Mapping):
                cached_input_tokens, _ = _read_nonneg_int(p_details, "cached_tokens")
                cw_val, cw_ok = _read_nonneg_int(p_details, "cache_write_tokens")
                if not cw_ok:
                    cw_val, _ = _read_nonneg_int(p_details, "cache_creation_tokens")
                cache_write_tokens = cw_val
        else:
            in_val, in_ok = _read_nonneg_int(raw_dict, "input_tokens")
            if in_ok:
                prompt_present = True
                has_anthropic_cache = (
                    "cache_read_input_tokens" in raw_dict
                    or "cache_creation_input_tokens" in raw_dict
                )
                if has_anthropic_cache:
                    # Anthropic Messages: input_tokens excludes cache read/write buckets.
                    cached_input_tokens, _ = _read_nonneg_int(raw_dict, "cache_read_input_tokens")
                    cache_write_tokens, _ = _read_nonneg_int(
                        raw_dict, "cache_creation_input_tokens"
                    )
                    prompt_tokens = in_val + cached_input_tokens + cache_write_tokens
                else:
                    # OpenAI Responses: input_tokens includes input_tokens_details.cached_tokens.
                    prompt_tokens = in_val
                    in_details = raw_dict.get("input_tokens_details")
                    if isinstance(in_details, Mapping):
                        cached_input_tokens, _ = _read_nonneg_int(in_details, "cached_tokens")

    prompt_prov = UsageProvenance.PROVIDER_EXACT if prompt_present else UsageProvenance.MISSING

    comp_tokens = 0
    comp_present = False
    reasoning_tokens = 0
    if raw_dict is not None:
        c_val, c_ok = _read_nonneg_int(raw_dict, "completion_tokens")
        if not c_ok:
            c_val, c_ok = _read_nonneg_int(raw_dict, "output_tokens")
        if c_ok:
            comp_tokens = c_val
            comp_present = True
        c_details = raw_dict.get("completion_tokens_details")
        if not isinstance(c_details, Mapping):
            c_details = raw_dict.get("output_tokens_details")
        if isinstance(c_details, Mapping):
            reasoning_tokens, _ = _read_nonneg_int(c_details, "reasoning_tokens")

    est_method = "none"
    if comp_present:
        if comp_tokens == 0 and est_r > 0 and aborted:
            comp_tokens = est_r
            comp_prov = UsageProvenance.ESTIMATED_ABORTED_STREAM
            est_method = "ceil_chars_div_4"
        else:
            comp_prov = UsageProvenance.PROVIDER_EXACT
    elif est_r > 0:
        comp_tokens = est_r
        comp_prov = (
            UsageProvenance.ESTIMATED_ABORTED_STREAM
            if aborted
            else UsageProvenance.ESTIMATED_CHAR4
        )
        est_method = "ceil_chars_div_4"
    else:
        comp_prov = UsageProvenance.MISSING

    return AttemptUsage(
        stage=stage,
        prompt_tokens=prompt_tokens,
        cached_input_tokens=cached_input_tokens,
        cache_write_tokens=cache_write_tokens,
        completion_tokens=comp_tokens,
        reasoning_tokens=reasoning_tokens,
        prompt_provenance=prompt_prov,
        completion_provenance=comp_prov,
        est_reasoning_tokens=est_r,
        estimation_method=est_method,
        raw_usage=raw_dict,
        status_code=status_code,
        latency_ms=latency_ms,
    )


def _combine_prompt_provenance(attempts: Sequence[AttemptUsage]) -> UsageProvenance:
    if not attempts:
        return UsageProvenance.MISSING
    provs = {a.prompt_provenance for a in attempts}
    if provs == {UsageProvenance.PROVIDER_EXACT}:
        return UsageProvenance.PROVIDER_EXACT
    if UsageProvenance.PROVIDER_EXACT in provs:
        return UsageProvenance.PARTIAL_MISSING
    return UsageProvenance.MISSING


def _combine_completion_provenance(attempts: Sequence[AttemptUsage]) -> UsageProvenance:
    if not attempts:
        return UsageProvenance.MISSING
    provs = {a.completion_provenance for a in attempts}
    est_set = {
        UsageProvenance.ESTIMATED_CHAR4,
        UsageProvenance.ESTIMATED_ABORTED_STREAM,
    }
    if provs == {UsageProvenance.PROVIDER_EXACT}:
        return UsageProvenance.PROVIDER_EXACT
    if provs & est_set:
        if UsageProvenance.PROVIDER_EXACT in provs:
            return UsageProvenance.PARTIAL_ESTIMATED
        if provs == {UsageProvenance.ESTIMATED_ABORTED_STREAM}:
            return UsageProvenance.ESTIMATED_ABORTED_STREAM
        return UsageProvenance.ESTIMATED_CHAR4
    if UsageProvenance.PROVIDER_EXACT in provs:
        return UsageProvenance.PARTIAL_MISSING
    return UsageProvenance.MISSING


@dataclass(frozen=True, slots=True)
class LogicalUsageLedger:
    """Aggregated token ledger across Call 1, Call 2, and all upstream retry attempts."""

    attempts: tuple[AttemptUsage, ...]
    prompt_tokens_total: int
    cached_input_tokens_total: int
    cache_write_tokens_total: int
    completion_tokens_total: int
    exact_reasoning_tokens_total: int
    est_call1_reasoning_tokens: int
    wire_reasoning_tokens_total: int
    total_billed_tokens: int
    retry_count: int
    retry_tokens_total: int
    prompt_provenance: UsageProvenance
    completion_provenance: UsageProvenance
    estimation_method: str
    has_estimated_values: bool
    _prompt_details_merged: dict[str, int]
    _completion_details_merged: dict[str, int]

    def to_wire_usage(self) -> dict[str, Any] | None:
        """Return a clean OpenAI-compatible usage dict summing all upstream attempts."""
        if not self.attempts:
            return None
        merged: dict[str, Any] = {
            "prompt_tokens": self.prompt_tokens_total,
            "completion_tokens": self.completion_tokens_total,
            "total_tokens": self.total_billed_tokens,
        }
        p_details = dict(self._prompt_details_merged)
        if self.cached_input_tokens_total > 0:
            p_details["cached_tokens"] = self.cached_input_tokens_total
        if self.cache_write_tokens_total > 0:
            p_details["cache_write_tokens"] = self.cache_write_tokens_total
        if p_details:
            merged["prompt_tokens_details"] = p_details

        c_details = dict(self._completion_details_merged)
        if self.wire_reasoning_tokens_total > 0:
            c_details["reasoning_tokens"] = self.wire_reasoning_tokens_total
        if c_details:
            merged["completion_tokens_details"] = c_details
        return merged

    def to_dict(self) -> dict[str, Any]:
        return {
            "attempts": [a.to_dict() for a in self.attempts],
            "prompt_tokens_total": self.prompt_tokens_total,
            "cached_input_tokens_total": self.cached_input_tokens_total,
            "cache_write_tokens_total": self.cache_write_tokens_total,
            "completion_tokens_total": self.completion_tokens_total,
            "exact_reasoning_tokens_total": self.exact_reasoning_tokens_total,
            "est_call1_reasoning_tokens": self.est_call1_reasoning_tokens,
            "total_billed_tokens": self.total_billed_tokens,
            "retry_count": self.retry_count,
            "retry_tokens_total": self.retry_tokens_total,
            "prompt_provenance": self.prompt_provenance.value,
            "completion_provenance": self.completion_provenance.value,
            "estimation_method": self.estimation_method,
            "has_estimated_values": self.has_estimated_values,
        }


def aggregate_logical_usage(
    call1_usage: Mapping[str, Any] | None,
    call2_usage: Mapping[str, Any] | None,
    *,
    retries: Sequence[Mapping[str, Any]] = (),
    est_call1_reasoning_tokens: int = 0,
    call1_aborted: bool = False,
) -> LogicalUsageLedger:
    """Sum input, cached, output, and reasoning usage across Call 1, Call 2, and retries."""
    est_r = _safe_nonneg_int(est_call1_reasoning_tokens)
    attempts: list[AttemptUsage] = []
    raw_maps: list[Mapping[str, Any] | None] = []

    if call1_usage is not None or est_r > 0 or call1_aborted:
        a1 = extract_attempt_usage(
            "call_1",
            call1_usage,
            est_reasoning_tokens=est_r,
            aborted=call1_aborted,
        )
        attempts.append(a1)
        raw_maps.append(a1.raw_usage)

    if call2_usage is not None:
        a2 = extract_attempt_usage("call_2", call2_usage)
        attempts.append(a2)
        raw_maps.append(a2.raw_usage)

    retry_tokens = 0
    for idx, r_usage in enumerate(retries, start=1):
        ar = extract_attempt_usage(f"retry_{idx}", r_usage)
        attempts.append(ar)
        raw_maps.append(ar.raw_usage)
        retry_tokens += ar.prompt_tokens + ar.completion_tokens

    prompt_total = sum(a.prompt_tokens for a in attempts)
    cached_total = sum(a.cached_input_tokens for a in attempts)
    cache_write_total = sum(a.cache_write_tokens for a in attempts)
    comp_total = sum(a.completion_tokens for a in attempts)
    exact_reasoning_total = sum(a.reasoning_tokens for a in attempts)

    wire_r_total = 0
    for a in attempts:
        if a.stage == "call_1" and a.reasoning_tokens == 0 and est_r > 0:
            wire_r_total += est_r
        else:
            wire_r_total += a.reasoning_tokens

    prompt_prov = _combine_prompt_provenance(attempts)
    comp_prov = _combine_completion_provenance(attempts)
    has_est = any(
        a.completion_provenance
        in (UsageProvenance.ESTIMATED_CHAR4, UsageProvenance.ESTIMATED_ABORTED_STREAM)
        for a in attempts
    )
    est_method = "ceil_chars_div_4" if has_est else "none"

    p_details_merged = _merge_extra_int_details(raw_maps, "prompt_tokens_details")
    c_details_merged = _merge_extra_int_details(raw_maps, "completion_tokens_details")

    return LogicalUsageLedger(
        attempts=tuple(attempts),
        prompt_tokens_total=prompt_total,
        cached_input_tokens_total=cached_total,
        cache_write_tokens_total=cache_write_total,
        completion_tokens_total=comp_total,
        exact_reasoning_tokens_total=exact_reasoning_total,
        est_call1_reasoning_tokens=est_r,
        wire_reasoning_tokens_total=wire_r_total,
        total_billed_tokens=prompt_total + comp_total,
        retry_count=len(retries),
        retry_tokens_total=retry_tokens,
        prompt_provenance=prompt_prov,
        completion_provenance=comp_prov,
        estimation_method=est_method,
        has_estimated_values=has_est,
        _prompt_details_merged=p_details_merged,
        _completion_details_merged=c_details_merged,
    )


def compute_attempt_cost_usd(
    attempt: AttemptUsage,
    *,
    input_price_per_m: float,
    output_price_per_m: float,
    cached_input_price_per_m: float | None = None,
    cache_write_price_per_m: float | None = None,
) -> float:
    """Compute USD cost for one upstream attempt without double-charging cached tokens."""
    uncached_in = max(
        0,
        attempt.prompt_tokens - attempt.cached_input_tokens - attempt.cache_write_tokens,
    )
    cached_rate = (
        cached_input_price_per_m if cached_input_price_per_m is not None else input_price_per_m
    )
    write_rate = (
        cache_write_price_per_m if cache_write_price_per_m is not None else input_price_per_m
    )
    cost = (
        uncached_in * input_price_per_m
        + attempt.cached_input_tokens * cached_rate
        + attempt.cache_write_tokens * write_rate
        + attempt.completion_tokens * output_price_per_m
    ) / 1_000_000.0
    return round(max(0.0, cost), 10)


@dataclass(frozen=True, slots=True)
class NetEconomicDelta:
    """Full-request net delta comparing uninterrupted baseline against RevLim."""

    baseline_tokens: int
    revlim_tokens: int
    net_token_saved: int
    net_token_savings_pct: float | None
    baseline_cost_usd: float | None
    revlim_cost_usd: float | None
    net_cost_saved_usd: float | None
    net_cost_savings_pct: float | None
    baseline_latency_ms: float
    revlim_latency_ms: float
    net_latency_saved_ms: float
    net_latency_delta_pct: float | None
    verdict: str
    recommendation: str
    price_snapshot_id: str | None = None
    price_snapshot_date: str | None = None
    pricing_tier: str = "standard"
    cold_run: bool | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "baseline_tokens": self.baseline_tokens,
            "revlim_tokens": self.revlim_tokens,
            "net_token_saved": self.net_token_saved,
            "net_token_savings_pct": self.net_token_savings_pct,
            "baseline_cost_usd": self.baseline_cost_usd,
            "revlim_cost_usd": self.revlim_cost_usd,
            "net_cost_saved_usd": self.net_cost_saved_usd,
            "net_cost_savings_pct": self.net_cost_savings_pct,
            "baseline_latency_ms": self.baseline_latency_ms,
            "revlim_latency_ms": self.revlim_latency_ms,
            "net_latency_saved_ms": self.net_latency_saved_ms,
            "net_latency_delta_pct": self.net_latency_delta_pct,
            "verdict": self.verdict,
            "recommendation": self.recommendation,
            "price_snapshot_id": self.price_snapshot_id,
            "price_snapshot_date": self.price_snapshot_date,
            "pricing_tier": self.pricing_tier,
            "cold_run": self.cold_run,
        }


def compute_net_economic_delta(
    *,
    baseline_tokens: int,
    revlim_tokens: int,
    baseline_latency_ms: float,
    revlim_latency_ms: float,
    baseline_cost_usd: float | None = None,
    revlim_cost_usd: float | None = None,
    price_snapshot_id: str | None = None,
    price_snapshot_date: str | None = None,
    pricing_tier: str = "standard",
    cold_run: bool | None = None,
) -> NetEconomicDelta:
    """Compute honest net token, USD cost, and latency deltas including losses."""
    b_tok = _safe_nonneg_int(baseline_tokens)
    r_tok = _safe_nonneg_int(revlim_tokens)
    net_tok = b_tok - r_tok
    net_tok_pct = round((net_tok / b_tok) * 100.0, 2) if b_tok > 0 else None

    b_lat = max(0.0, float(baseline_latency_ms))
    r_lat = max(0.0, float(revlim_latency_ms))
    net_lat = round(b_lat - r_lat, 2)
    net_lat_pct = round((net_lat / b_lat) * 100.0, 2) if b_lat > 0.0 else None

    net_cost: float | None = None
    net_cost_pct: float | None = None
    if baseline_cost_usd is not None and revlim_cost_usd is not None:
        net_cost = round(float(baseline_cost_usd) - float(revlim_cost_usd), 10)
        if baseline_cost_usd > 0.0:
            net_cost_pct = round((net_cost / float(baseline_cost_usd)) * 100.0, 2)
        if net_cost > 1e-12:
            verdict = "net_savings"
        elif net_cost < -1e-12:
            verdict = "net_loss"
        else:
            verdict = "break_even"
    elif b_tok == 0 and r_tok == 0:
        verdict = "unpriced"
    elif net_tok > 0:
        verdict = "net_savings"
    elif net_tok < 0:
        verdict = "net_loss"
    else:
        verdict = "break_even"

    recommendation = "eligible_for_eval" if verdict == "net_savings" else "stay_in_observe"

    return NetEconomicDelta(
        baseline_tokens=b_tok,
        revlim_tokens=r_tok,
        net_token_saved=net_tok,
        net_token_savings_pct=net_tok_pct,
        baseline_cost_usd=baseline_cost_usd,
        revlim_cost_usd=revlim_cost_usd,
        net_cost_saved_usd=net_cost,
        net_cost_savings_pct=net_cost_pct,
        baseline_latency_ms=b_lat,
        revlim_latency_ms=r_lat,
        net_latency_saved_ms=net_lat,
        net_latency_delta_pct=net_lat_pct,
        verdict=verdict,
        recommendation=recommendation,
        price_snapshot_id=price_snapshot_id,
        price_snapshot_date=price_snapshot_date,
        pricing_tier=pricing_tier,
        cold_run=cold_run,
    )


@dataclass(frozen=True, slots=True)
class HandoffBreakevenEstimate:
    """Predicted economic outcome of triggering a two-call Call-2 hand-off."""

    call2_prefill_tokens: int
    predicted_added_cost_usd: float
    predicted_saved_cost_usd: float
    predicted_net_savings_usd: float
    worth_intervening: bool
    reason: str


def estimate_handoff_breakeven(
    *,
    prompt_tokens: int,
    retained_reasoning_tokens: int,
    est_remaining_reasoning_tokens: int,
    est_call2_output_tokens: int,
    input_price_per_m: float,
    output_price_per_m: float,
    cached_input_price_per_m: float | None = None,
    assumed_cache_hit_ratio: float = 0.0,
) -> HandoffBreakevenEstimate:
    """Estimate whether Call-2 re-prefill costs less than remaining Call-1 generation."""
    prefill = _safe_nonneg_int(prompt_tokens) + _safe_nonneg_int(retained_reasoning_tokens)
    rem_r = _safe_nonneg_int(est_remaining_reasoning_tokens)
    c2_out = _safe_nonneg_int(est_call2_output_tokens)
    hit_ratio = min(1.0, max(0.0, float(assumed_cache_hit_ratio)))
    cached_rate = (
        cached_input_price_per_m if cached_input_price_per_m is not None else input_price_per_m
    )

    eff_in_rate = (1.0 - hit_ratio) * input_price_per_m + hit_ratio * cached_rate
    added_cost = (prefill * eff_in_rate + c2_out * output_price_per_m) / 1_000_000.0
    saved_cost = (rem_r * output_price_per_m) / 1_000_000.0
    net = saved_cost - added_cost

    if output_price_per_m <= 0.0 and input_price_per_m <= 0.0:
        # Local/free models: break even strictly on token/compute proxy.
        worth = rem_r > (prefill * (1.0 - hit_ratio) + c2_out)
        reason = "token_compute_positive" if worth else "call2_prefill_exceeds_saved_tokens"
    elif net > 0.0:
        worth = True
        reason = "predicted_cost_positive"
    else:
        worth = False
        reason = "call2_prefill_exceeds_saved_cost"

    return HandoffBreakevenEstimate(
        call2_prefill_tokens=prefill,
        predicted_added_cost_usd=round(added_cost, 10),
        predicted_saved_cost_usd=round(saved_cost, 10),
        predicted_net_savings_usd=round(net, 10),
        worth_intervening=worth,
        reason=reason,
    )

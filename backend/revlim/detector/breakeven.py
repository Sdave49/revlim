"""Conservative cost and latency break-even ROI gate for Call-2 triggers."""

from __future__ import annotations

import math
from dataclasses import dataclass

from revlim.core.pricing import PricingCatalog


def _check_finite_nonneg(value: float, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
    ):
        raise ValueError(f"{name} must be finite and >= 0, got {value!r}")
    return float(value)


@dataclass(frozen=True, slots=True)
class BreakEvenConfig:
    """Thresholds controlling when a Call-2 interruption is net beneficial."""

    cost_safety_margin: float = 1.25
    min_saved_ms: float = 250.0
    min_expected_remaining_tokens: int = 160
    inplace_overhead_ms: float = 50.0
    require_cost_win: bool = True
    require_latency_win: bool = True

    def __post_init__(self) -> None:
        margin = _check_finite_nonneg(
            self.cost_safety_margin, "cost_safety_margin"
        )
        if margin < 1.0:
            raise ValueError("cost_safety_margin must be >= 1.0")
        _check_finite_nonneg(self.min_saved_ms, "min_saved_ms")
        _check_finite_nonneg(self.inplace_overhead_ms, "inplace_overhead_ms")
        if (
            isinstance(self.min_expected_remaining_tokens, bool)
            or self.min_expected_remaining_tokens < 0
        ):
            raise ValueError("min_expected_remaining_tokens must be >= 0")


@dataclass(frozen=True, slots=True)
class BreakEvenInput:
    """Per-trigger inputs estimated right before firing Call-2."""

    model: str
    prompt_tokens: int
    prefix_reasoning_tokens: int
    expected_remaining_loop_tokens: int
    call2_output_tokens_est: int = 128
    prompt_cached: bool = False
    supports_inplace_close: bool = False
    ema_ttft_ms: float = 650.0
    ema_tokens_per_sec: float = 45.0
    is_free_or_local: bool | None = None


@dataclass(frozen=True, slots=True)
class BreakEvenDecision:
    """Audit-ready verdict from the Call-2 break-even gate."""

    allow: bool
    reason: str
    cost_ok: bool
    latency_ok: bool
    saved_output_usd: float
    call2_overhead_usd: float
    net_saved_usd: float
    saved_gen_ms: float
    call2_overhead_ms: float
    net_saved_ms: float


def _nonneg_int(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        return 0
    return max(0, value)


def evaluate_call2_breakeven(
    params: BreakEvenInput,
    *,
    pricing: PricingCatalog | None = None,
    config: BreakEvenConfig | None = None,
) -> BreakEvenDecision:
    """Decide whether interrupting Call-1 for Call-2 is conservatively net positive.

    For fresh Call-2 HTTP calls, overhead conservatively charges prompt prefill
    (at cached or uncached read rate), forwarded reasoning prefix (uncached),
    and estimated Call-2 final answer tokens.
    """
    cfg = config or BreakEvenConfig()
    cat = pricing or PricingCatalog()

    rem_tok = _nonneg_int(params.expected_remaining_loop_tokens)
    if rem_tok < cfg.min_expected_remaining_tokens:
        return BreakEvenDecision(
            allow=False,
            reason="tail_too_short",
            cost_ok=False,
            latency_ok=False,
            saved_output_usd=0.0,
            call2_overhead_usd=0.0,
            net_saved_usd=0.0,
            saved_gen_ms=0.0,
            call2_overhead_ms=0.0,
            net_saved_ms=0.0,
        )

    tps = (
        float(params.ema_tokens_per_sec)
        if not isinstance(params.ema_tokens_per_sec, bool)
        and math.isfinite(params.ema_tokens_per_sec)
        and params.ema_tokens_per_sec > 0
        else 45.0
    )
    ttft_ms = (
        float(params.ema_ttft_ms)
        if not isinstance(params.ema_ttft_ms, bool)
        and math.isfinite(params.ema_ttft_ms)
        and params.ema_ttft_ms >= 0
        else 650.0
    )

    saved_output_usd = cat.estimate_output_tokens_usd(params.model, rem_tok)
    saved_gen_ms = (rem_tok / tps) * 1000.0

    # Local backends supporting in-place </think> skip fresh prefill + RTT.
    if params.supports_inplace_close:
        net_ms = saved_gen_ms - cfg.inplace_overhead_ms
        lat_ok = (not cfg.require_latency_win) or (net_ms >= cfg.min_saved_ms)
        return BreakEvenDecision(
            allow=lat_ok,
            reason="inplace_close_approved" if lat_ok else "negative_latency_roi",
            cost_ok=True,
            latency_ok=lat_ok,
            saved_output_usd=saved_output_usd,
            call2_overhead_usd=0.0,
            net_saved_usd=saved_output_usd,
            saved_gen_ms=saved_gen_ms,
            call2_overhead_ms=cfg.inplace_overhead_ms,
            net_saved_ms=net_ms,
        )

    prompt_tok = _nonneg_int(params.prompt_tokens)
    prefix_tok = _nonneg_int(params.prefix_reasoning_tokens)
    c2_out_tok = _nonneg_int(params.call2_output_tokens_est)

    price, _ = cat.resolve(params.model)
    inferred_free = price.input_per_1m == 0.0 and price.output_per_1m == 0.0
    is_free = (
        inferred_free
        if params.is_free_or_local is None
        else bool(params.is_free_or_local)
    )

    c2_prompt_usd = cat.estimate_input_tokens_usd(
        params.model, prompt_tok, cached=params.prompt_cached
    )
    c2_prefix_usd = cat.estimate_input_tokens_usd(
        params.model, prefix_tok, cached=False
    )
    c2_out_usd = cat.estimate_output_tokens_usd(params.model, c2_out_tok)
    overhead_usd = 0.0 if is_free else (c2_prompt_usd + c2_prefix_usd + c2_out_usd)
    net_usd = saved_output_usd - overhead_usd

    c2_overhead_ms = ttft_ms + (c2_out_tok / tps) * 1000.0
    net_ms = saved_gen_ms - c2_overhead_ms

    cost_ok = (
        True
        if is_free or not cfg.require_cost_win
        else saved_output_usd >= (overhead_usd * cfg.cost_safety_margin)
    )
    latency_ok = (not cfg.require_latency_win) or (net_ms >= cfg.min_saved_ms)

    if cost_ok and latency_ok:
        reason = "free_model_latency_approved" if is_free else "positive_roi_approved"
        allow = True
    elif not cost_ok and not latency_ok:
        reason = "negative_cost_and_latency_roi"
        allow = False
    elif not cost_ok:
        reason = "negative_cost_roi"
        allow = False
    else:
        reason = "negative_latency_roi"
        allow = False

    return BreakEvenDecision(
        allow=allow,
        reason=reason,
        cost_ok=cost_ok,
        latency_ok=latency_ok,
        saved_output_usd=saved_output_usd,
        call2_overhead_usd=overhead_usd,
        net_saved_usd=net_usd,
        saved_gen_ms=saved_gen_ms,
        call2_overhead_ms=c2_overhead_ms,
        net_saved_ms=net_ms,
    )

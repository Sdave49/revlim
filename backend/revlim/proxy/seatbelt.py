"""Unified fail-open RevLim v2.0 Seatbelt pipeline (Layers 1-4 + Receipts)."""

from __future__ import annotations

import math
import os
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from revlim.context import (
    CacheHealthConfig,
    CacheHealthMonitor,
    CacheHealthReport,
    NoiseFilter,
    NoiseFilterConfig,
    NoiseFilterResult,
    SpillStore,
)
from revlim.core import (
    CostBreakdown,
    FailOpenSupervisor,
    NormalizedRequestEnvelope,
    NormalizedUsage,
    PricingCatalog,
    ReceiptEvent,
    ReceiptLedger,
    ReceiptSummary,
    SessionStore,
    derive_session_key,
    format_cli_receipt,
    normalize_request,
    parse_usage,
)
from revlim.detector import (
    AgentLoopConfig,
    AgentLoopDecision,
    AgentLoopDetector,
    AgentLoopKind,
    CalibrationConfig,
    TokenCalibrator,
    build_circuit_breaker_response,
)
from revlim.routing import (
    BudgetDecision,
    FailoverRouter,
    SpendConfig,
    SpendGuard,
    build_budget_exceeded_response,
)

_WINDOW_MS: dict[str, int] = {
    "1h": 3_600_000,
    "today": 86_400_000,
    "24h": 86_400_000,
    "7d": 7 * 86_400_000,
    "30d": 30 * 86_400_000,
}


@dataclass(frozen=True, slots=True)
class SeatbeltConfig:
    """Top-level configuration for the unified RevLim v2.0 Seatbelt runtime."""

    default_mode: str = "shadow"
    db_path: str | Path = ":memory:"
    spill_dir: str | Path | None = None
    max_sessions: int = 256
    session_ttl_ms: int = 7_200_000
    enable_agent_loop_breaker: bool = True
    enable_noise_filter: bool = True
    enable_spend_guard: bool = True
    enable_cache_health: bool = True
    spend: SpendConfig = field(default_factory=SpendConfig)
    agent_loop: AgentLoopConfig = field(default_factory=AgentLoopConfig)
    noise_filter: NoiseFilterConfig = field(default_factory=NoiseFilterConfig)
    cache_health: CacheHealthConfig = field(default_factory=CacheHealthConfig)
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)

    def __post_init__(self) -> None:
        if self.default_mode not in ("shadow", "active"):
            raise ValueError("default_mode must be 'shadow' or 'active'")


@dataclass(frozen=True, slots=True)
class PreflightResult:
    """Decision bundle returned before forwarding an API request upstream."""

    mode: str
    session_id: str
    envelope: NormalizedRequestEnvelope
    forward_payload: dict[str, Any]
    short_circuit: bool
    short_circuit_status: int | None
    short_circuit_body: dict[str, Any] | None
    action: str
    budget_decision: BudgetDecision | None
    agent_loop_decision: AgentLoopDecision | None
    noise_result: NoiseFilterResult | None
    response_headers: dict[str, str]
    eval_ms: float


@dataclass(frozen=True, slots=True)
class PostflightResult:
    """Audit record returned after an upstream response completes."""

    usage: NormalizedUsage
    cost: CostBreakdown
    cache_report: CacheHealthReport | None
    receipt_event: ReceiptEvent | None
    eval_ms: float


class SeatbeltPipeline:
    """Thread-safe, fail-open coordinator across all RevLim v2.0 layers."""

    def __init__(
        self,
        config: SeatbeltConfig | None = None,
        *,
        pricing: PricingCatalog | None = None,
        failover_router: FailoverRouter | None = None,
    ) -> None:
        self._cfg = config or SeatbeltConfig()
        self._pricing = pricing or PricingCatalog()
        self._supervisor = FailOpenSupervisor()
        self._sessions = SessionStore(
            max_sessions=self._cfg.max_sessions,
            ttl_ms=self._cfg.session_ttl_ms,
        )
        self._ledger = ReceiptLedger(self._cfg.db_path)
        self._calibrator = TokenCalibrator(self._cfg.calibration)
        self._agent_loop = AgentLoopDetector(self._cfg.agent_loop)
        spill = (
            SpillStore(self._cfg.spill_dir)
            if self._cfg.spill_dir is not None
            else None
        )
        self._noise_filter = NoiseFilter(
            self._cfg.noise_filter, spill_store=spill
        )
        self._cache_health = CacheHealthMonitor(
            self._cfg.cache_health, pricing=self._pricing
        )
        self._spend_guard = SpendGuard(self._cfg.spend, pricing=self._pricing)
        self._spend_guard.seed_from_ledger(self._ledger)
        self._failover = failover_router

    @property
    def config(self) -> SeatbeltConfig:
        return self._cfg

    @property
    def pricing(self) -> PricingCatalog:
        return self._pricing

    @property
    def ledger(self) -> ReceiptLedger:
        return self._ledger

    @property
    def sessions(self) -> SessionStore:
        return self._sessions

    @property
    def calibrator(self) -> TokenCalibrator:
        return self._calibrator

    @property
    def spend_guard(self) -> SpendGuard:
        return self._spend_guard

    @property
    def supervisor(self) -> FailOpenSupervisor:
        return self._supervisor

    @property
    def failover_router(self) -> FailoverRouter | None:
        return self._failover

    def close(self) -> None:
        self._ledger.close()

    def __enter__(self) -> SeatbeltPipeline:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _resolve_mode(self, mode: str | None) -> str:
        val = (mode or self._cfg.default_mode).strip().lower()
        return "active" if val == "active" else "shadow"

    def _estimate_loop_savings(
        self,
        envelope: NormalizedRequestEnvelope,
        decision: AgentLoopDecision,
    ) -> tuple[int, float, float]:
        cpt = self._calibrator.effective_chars_per_token(
            envelope.model, kind="content"
        )
        est_in = (
            max(256, math.ceil(envelope.estimated_input_chars / cpt))
            if envelope.estimated_input_chars > 0
            else 512
        )
        est_out = 400
        calls = max(1, decision.estimated_wasted_calls)
        saved_tokens = calls * (est_in + est_out)
        in_usd = self._pricing.estimate_input_tokens_usd(
            envelope.model, calls * est_in, cached=False
        )
        out_usd = self._pricing.estimate_output_tokens_usd(
            envelope.model, calls * est_out
        )
        cal = self._calibrator.get(envelope.model)
        saved_ms = calls * (
            cal.ttft_ms + (est_out / max(1.0, cal.tokens_per_sec)) * 1000.0
        )
        return saved_tokens, in_usd + out_usd, saved_ms

    def preflight(
        self,
        payload: dict[str, Any],
        *,
        path: str = "/v1/chat/completions",
        headers: Mapping[str, str] | None = None,
        mode: str | None = None,
    ) -> PreflightResult:
        """Run supervised Layers 4, 2, and 3 pre-flight checks on a request."""
        t0 = time.perf_counter()
        eff_mode = self._resolve_mode(mode)
        shadow = eff_mode == "shadow"
        hdrs = headers or {}

        env_out = self._supervisor.run_sync(
            "envelope",
            lambda: normalize_request(payload, path=path),
            default=normalize_request({}, path=path),
        )
        env = env_out.value

        sid_out = self._supervisor.run_sync(
            "session_key",
            lambda: derive_session_key(hdrs, env),
            default="auto:failopen",
        )
        session_id = sid_out.value
        session = self._sessions.get_or_create(session_id)
        session.request_count += 1

        base_headers = {
            "X-RevLim-Mode": eff_mode,
            "X-RevLim-Session": session_id,
        }

        # 1. Layer 4: Spend Kill-Switch
        budget_dec: BudgetDecision | None = None
        if self._cfg.enable_spend_guard:
            cpt = self._calibrator.effective_chars_per_token(
                env.model, kind="content"
            )
            b_out = self._supervisor.run_sync(
                "spend_guard",
                lambda: self._spend_guard.check_request(
                    env,
                    session_id=session_id,
                    session=session,
                    shadow_mode=shadow,
                    chars_per_token=cpt,
                ),
                default=None,
            )
            budget_dec = b_out.value
            if budget_dec is not None and budget_dec.blocked:
                code, body = build_budget_exceeded_response(budget_dec, env)
                self._supervisor.run_sync(
                    "receipts",
                    lambda: self._ledger.record(
                        ReceiptEvent(
                            session_id=session_id,
                            protocol=env.protocol.value,
                            model=env.model,
                            mode=eff_mode,
                            saved_usd=budget_dec.estimated_request_usd,
                            intervened=True,
                            budget_blocked=True,
                        )
                    ),
                    default=None,
                )
                return PreflightResult(
                    mode=eff_mode,
                    session_id=session_id,
                    envelope=env,
                    forward_payload=payload,
                    short_circuit=True,
                    short_circuit_status=code,
                    short_circuit_body=body,
                    action="budget_blocked",
                    budget_decision=budget_dec,
                    agent_loop_decision=None,
                    noise_result=None,
                    response_headers={
                        **base_headers,
                        "X-RevLim-Action": "budget_blocked",
                    },
                    eval_ms=(time.perf_counter() - t0) * 1000.0,
                )

        # 2. Layer 2: Cross-Turn Agent Doom-Loop Breaker
        loop_dec: AgentLoopDecision | None = None
        if self._cfg.enable_agent_loop_breaker:
            l_out = self._supervisor.run_sync(
                "agent_loop",
                lambda: self._agent_loop.evaluate(env, session=session),
                default=None,
            )
            loop_dec = l_out.value
            if loop_dec is not None and loop_dec.should_break and not shadow:
                s_tok, s_usd, s_ms = self._estimate_loop_savings(env, loop_dec)
                body = build_circuit_breaker_response(loop_dec, env)
                self._supervisor.run_sync(
                    "receipts",
                    lambda: self._ledger.record(
                        ReceiptEvent(
                            session_id=session_id,
                            protocol=env.protocol.value,
                            model=env.model,
                            mode=eff_mode,
                            saved_usd=s_usd,
                            saved_tokens=s_tok,
                            saved_ms=s_ms,
                            loop_type="agent_doom",
                            intervened=True,
                        )
                    ),
                    default=None,
                )
                return PreflightResult(
                    mode=eff_mode,
                    session_id=session_id,
                    envelope=env,
                    forward_payload=payload,
                    short_circuit=True,
                    short_circuit_status=200,
                    short_circuit_body=body,
                    action=f"agent_loop:{loop_dec.kind.value}",
                    budget_decision=budget_dec,
                    agent_loop_decision=loop_dec,
                    noise_result=None,
                    response_headers={
                        **base_headers,
                        "X-RevLim-Action": f"agent_loop:{loop_dec.kind.value}",
                    },
                    eval_ms=(time.perf_counter() - t0) * 1000.0,
                )

        # 3. Layer 3: Cache-Safe Context Noise Filter
        forward_payload = payload
        noise_res: NoiseFilterResult | None = None
        if self._cfg.enable_noise_filter:
            n_out = self._supervisor.run_sync(
                "noise_filter",
                lambda: self._noise_filter.apply(
                    payload, env, session=session, shadow_mode=shadow
                ),
                default=None,
            )
            noise_res = n_out.value
            if noise_res is not None and noise_res.modified:
                forward_payload = noise_res.payload

        action = "pass"
        if noise_res is not None and noise_res.modified:
            action = "noise_trimmed"
        elif shadow and (
            (budget_dec is not None and budget_dec.would_block)
            or (loop_dec is not None and loop_dec.should_break)
            or (noise_res is not None and noise_res.blocks_would_trim > 0)
        ):
            action = "shadow_observed"

        return PreflightResult(
            mode=eff_mode,
            session_id=session_id,
            envelope=env,
            forward_payload=forward_payload,
            short_circuit=False,
            short_circuit_status=None,
            short_circuit_body=None,
            action=action,
            budget_decision=budget_dec,
            agent_loop_decision=loop_dec,
            noise_result=noise_res,
            response_headers={**base_headers, "X-RevLim-Action": action},
            eval_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def postflight(
        self,
        preflight: PreflightResult,
        *,
        raw_usage: dict[str, Any] | None = None,
        reasoning_chars: int = 0,
        content_chars: int = 0,
        ttft_ms: float | None = None,
        generation_ms: float = 0.0,
        reasoning_loop_caught: bool = False,
        output_loop_caught: bool = False,
        extra_saved_tokens: int = 0,
        extra_saved_ms: float = 0.0,
        failover_used: bool = False,
    ) -> PostflightResult:
        """Record usage, calibration, cache health, spend, and savings receipt."""
        t0 = time.perf_counter()
        env = preflight.envelope
        session = self._sessions.get_or_create(preflight.session_id)
        shadow = preflight.mode == "shadow"

        usage = self._supervisor.run_sync(
            "parse_usage",
            lambda: parse_usage(raw_usage, protocol=env.protocol),
            default=NormalizedUsage(),
        ).value

        cost = self._supervisor.run_sync(
            "pricing",
            lambda: self._pricing.estimate_cost(
                env.model, usage, protocol=env.protocol
            ),
            default=CostBreakdown(0.0, 0.0, 0.0, 0.0, 0.0, False),
        ).value

        # Update Layer 1 live calibration EMAs
        def _update_cal() -> None:
            if reasoning_chars > 0 and usage.reasoning_tokens > 0:
                self._calibrator.observe_reasoning_ratio(
                    env.model,
                    reasoning_chars=reasoning_chars,
                    reasoning_tokens=usage.reasoning_tokens,
                )
            vis_tok = max(0, usage.output_tokens - usage.reasoning_tokens)
            if content_chars > 0 and vis_tok > 0:
                self._calibrator.observe_content_ratio(
                    env.model,
                    content_chars=content_chars,
                    content_tokens=vis_tok,
                )
            self._calibrator.observe_latency(
                env.model,
                ttft_ms=ttft_ms,
                output_tokens=usage.output_tokens,
                generation_ms=generation_ms,
            )

        self._supervisor.run_sync("calibration", _update_cal, default=None)

        # Layer 3 Cache Health observation
        cache_rep: CacheHealthReport | None = None
        if self._cfg.enable_cache_health and usage.total_tokens > 0:
            cache_rep = self._supervisor.run_sync(
                "cache_health",
                lambda: self._cache_health.observe(env, usage, session=session),
                default=None,
            ).value

        # Layer 4 record actual spend
        if self._cfg.enable_spend_guard and cost.total_usd > 0.0:
            self._supervisor.run_sync(
                "spend_record",
                lambda: self._spend_guard.record_spend(
                    preflight.session_id, cost.total_usd, session=session
                ),
                default=None,
            )

        # Compute realized or shadow counterfactual savings
        cpt = self._calibrator.effective_chars_per_token(
            env.model, kind="content"
        )
        noise = preflight.noise_result
        active_trim_chars = noise.chars_saved if noise is not None else 0
        shadow_trim_chars = (
            noise.shadow_chars_would_save if noise is not None else 0
        )

        saved_tokens = max(0, int(extra_saved_tokens))
        saved_ms = max(0.0, float(extra_saved_ms))
        saved_usd = self._pricing.estimate_output_tokens_usd(
            env.model, saved_tokens
        )

        trim_chars = shadow_trim_chars if shadow else active_trim_chars
        if trim_chars > 0:
            trim_tok = max(1, math.ceil(trim_chars / cpt))
            saved_tokens += trim_tok
            saved_usd += self._pricing.estimate_input_tokens_usd(
                env.model, trim_tok, cached=False
            )

        loop_dec = preflight.agent_loop_decision
        agent_shadow_hit = (
            shadow
            and loop_dec is not None
            and loop_dec.should_break
            and loop_dec.kind != AgentLoopKind.NONE
        )
        if agent_shadow_hit and loop_dec is not None:
            l_tok, l_usd, l_ms = self._estimate_loop_savings(env, loop_dec)
            saved_tokens += l_tok
            saved_usd += l_usd
            saved_ms += l_ms

        loop_type = "none"
        if agent_shadow_hit:
            loop_type = "agent_doom"
        elif reasoning_loop_caught:
            loop_type = "reasoning"
        elif output_loop_caught:
            loop_type = "output"

        intervened = (not shadow) and (
            active_trim_chars > 0
            or reasoning_loop_caught
            or output_loop_caught
            or failover_used
        )
        shadow_would = shadow and (
            agent_shadow_hit
            or shadow_trim_chars > 0
            or reasoning_loop_caught
            or output_loop_caught
            or (
                preflight.budget_decision is not None
                and preflight.budget_decision.would_block
            )
        )

        ev = self._supervisor.run_sync(
            "receipts",
            lambda: self._ledger.record(
                ReceiptEvent(
                    session_id=preflight.session_id,
                    protocol=env.protocol.value,
                    model=env.model,
                    mode=preflight.mode,
                    actual_usd=cost.total_usd,
                    saved_usd=saved_usd,
                    saved_tokens=saved_tokens,
                    saved_ms=saved_ms,
                    input_tokens=usage.input_tokens,
                    output_tokens=usage.output_tokens,
                    cached_read_tokens=usage.cached_read_tokens,
                    cache_write_tokens=usage.cache_write_tokens,
                    cache_busted=(
                        cache_rep.cache_busted
                        if cache_rep is not None
                        else False
                    ),
                    loop_type=loop_type,
                    intervened=intervened,
                    shadow_would_intervene=shadow_would,
                    noise_chars_trimmed=active_trim_chars,
                    failover_used=failover_used,
                    budget_blocked=False,
                )
            ),
            default=None,
        ).value

        return PostflightResult(
            usage=usage,
            cost=cost,
            cache_report=cache_rep,
            receipt_event=ev,
            eval_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def receipt_summary(
        self,
        *,
        window: str = "today",
        session_id: str | None = None,
    ) -> ReceiptSummary:
        """Return aggregated Savings Receipt for the requested time window."""
        now_ms = int(time.time() * 1000)
        span_ms = _WINDOW_MS.get(window)
        since_ms = (now_ms - span_ms) if span_ms is not None else None
        label = window if span_ms is not None else "all_time"
        return self._ledger.summarize(
            since_ms=since_ms,
            session_id=session_id,
            window_label=label,
        )

    def format_receipt(
        self,
        *,
        window: str = "today",
        session_id: str | None = None,
    ) -> str:
        return format_cli_receipt(
            self.receipt_summary(window=window, session_id=session_id)
        )

    def status_snapshot(self) -> dict[str, Any]:
        """JSON-serializable runtime health snapshot for HUD and diagnostics."""
        spend = self._spend_guard.snapshot()
        today = self.receipt_summary(window="today")
        sup_stats = {
            name: {
                "calls": st.calls,
                "errors": st.errors,
                "circuit_opens": st.circuit_opens,
                "max_ms": round(st.max_ms, 3),
                "last_error": st.last_error,
            }
            for name, st in self._supervisor.snapshot().items()
        }
        failover_stats = (
            {
                name: {
                    "healthy": th.healthy,
                    "consecutive_failures": th.consecutive_failures,
                    "total_requests": th.total_requests,
                    "total_failures": th.total_failures,
                    "last_status": th.last_status,
                }
                for name, th in self._failover.health_snapshot().items()
            }
            if self._failover is not None
            else {}
        )
        return {
            "mode": self._cfg.default_mode,
            "active_sessions": self._sessions.active_count(),
            "spend": {
                "hourly_usd": round(spend.hourly_usd, 6),
                "daily_usd": round(spend.daily_usd, 6),
                "session_cap_usd": self._cfg.spend.session_cap_usd,
                "hourly_cap_usd": self._cfg.spend.hourly_cap_usd,
                "daily_cap_usd": self._cfg.spend.daily_cap_usd,
            },
            "receipt_today": {
                "requests_total": today.requests_total,
                "shadow_requests": today.shadow_requests,
                "active_requests": today.active_requests,
                "actual_spend_usd": round(today.actual_spend_usd, 6),
                "saved_usd": round(today.saved_usd, 6),
                "shadow_would_save_usd": round(today.shadow_would_save_usd, 6),
                "saved_tokens": today.saved_tokens,
                "shadow_would_save_tokens": today.shadow_would_save_tokens,
                "reasoning_loops_caught": today.reasoning_loops_caught,
                "agent_doom_loops_caught": today.agent_doom_loops_caught,
                "output_loops_caught": today.output_loops_caught,
                "noise_chars_trimmed": today.noise_chars_trimmed,
                "cache_hits": today.cache_hits,
                "cache_busts": today.cache_busts,
                "failovers": today.failovers,
                "budget_blocks": today.budget_blocks,
            },
            "supervisor": sup_stats,
            "failover_targets": failover_stats,
        }


def _parse_opt_env_float(name: str) -> float | None:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return None
    val = float(raw)
    if not math.isfinite(val) or val < 0:
        raise ValueError(f"{name} must be finite and >= 0, got {raw!r}")
    return val


def seatbelt_config_from_env() -> SeatbeltConfig:
    """Build SeatbeltConfig from REVLIM_SEATBELT_* env vars (shadow default)."""
    mode_raw = os.environ.get("REVLIM_SEATBELT_MODE", "shadow").strip().lower()
    mode = "active" if mode_raw == "active" else "shadow"
    db_raw = os.environ.get("REVLIM_SEATBELT_DB_PATH", "").strip()
    db_path: str | Path = db_raw if db_raw else ":memory:"
    spill_raw = os.environ.get("REVLIM_SEATBELT_SPILL_DIR", "").strip()
    spill_dir: str | Path | None = spill_raw if spill_raw else None
    spend = SpendConfig(
        session_cap_usd=_parse_opt_env_float("REVLIM_SEATBELT_SESSION_CAP_USD"),
        hourly_cap_usd=_parse_opt_env_float("REVLIM_SEATBELT_HOURLY_CAP_USD"),
        daily_cap_usd=_parse_opt_env_float("REVLIM_SEATBELT_DAILY_CAP_USD"),
    )
    return SeatbeltConfig(
        default_mode=mode,
        db_path=db_path,
        spill_dir=spill_dir,
        spend=spend,
    )

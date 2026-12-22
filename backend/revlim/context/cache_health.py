"""Prompt-cache health monitor and cache-bust cost estimator."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from revlim.core.envelope import (
    NormalizedRequestEnvelope,
    NormalizedUsage,
    ProtocolKind,
)
from revlim.core.pricing import PricingCatalog
from revlim.core.sessions import SessionState


class CacheBustReason(StrEnum):
    """Primary diagnosed cause of a prompt-cache collapse."""

    NONE = "none"
    SYSTEM_PROMPT_DRIFT = "system_prompt_drift"
    PREFIX_MUTATION_OR_TTL = "prefix_mutation_or_ttl"


@dataclass(frozen=True, slots=True)
class CacheHealthConfig:
    """Sensitivity bounds for diagnosing real prompt-cache busts."""

    min_baseline_cached_tokens: int = 1024
    drop_fraction_threshold: float = 0.50
    min_continuing_chars_ratio: float = 0.85

    def __post_init__(self) -> None:
        if self.min_baseline_cached_tokens < 1:
            raise ValueError("min_baseline_cached_tokens must be >= 1")
        if not (0.0 < self.drop_fraction_threshold < 1.0):
            raise ValueError("drop_fraction_threshold must be in (0, 1)")


@dataclass(frozen=True, slots=True)
class CacheHealthReport:
    """Per-request prompt-cache health verdict."""

    hit_ratio: float
    total_prompt_tokens: int
    cached_read_tokens: int
    cache_write_tokens: int
    cache_busted: bool
    bust_reason: CacheBustReason
    lost_cached_tokens: int
    estimated_bust_cost_usd: float
    session_hit_rate: float
    session_bust_count: int
    warning_message: str


class CacheHealthMonitor:
    """Tracks per-session prompt cache hit rates and alerts on cache busts."""

    def __init__(
        self,
        config: CacheHealthConfig | None = None,
        *,
        pricing: PricingCatalog | None = None,
    ) -> None:
        self._cfg = config or CacheHealthConfig()
        self._pricing = pricing or PricingCatalog()

    def observe(
        self,
        envelope: NormalizedRequestEnvelope,
        usage: NormalizedUsage,
        *,
        session: SessionState | None = None,
    ) -> CacheHealthReport:
        """Record one completed turn's cache telemetry and detect cache busts."""
        if envelope.protocol == ProtocolKind.ANTHROPIC_MESSAGES:
            total_in = (
                usage.input_tokens
                + usage.cached_read_tokens
                + usage.cache_write_tokens
            )
        else:
            total_in = max(
                usage.input_tokens,
                usage.cached_read_tokens + usage.cache_write_tokens,
            )

        hit_ratio = (
            (usage.cached_read_tokens / total_in) if total_in > 0 else 0.0
        )

        if session is None:
            return CacheHealthReport(
                hit_ratio=round(hit_ratio, 4),
                total_prompt_tokens=total_in,
                cached_read_tokens=usage.cached_read_tokens,
                cache_write_tokens=usage.cache_write_tokens,
                cache_busted=False,
                bust_reason=CacheBustReason.NONE,
                lost_cached_tokens=0,
                estimated_bust_cost_usd=0.0,
                session_hit_rate=round(hit_ratio, 4),
                session_bust_count=0,
                warning_message="",
            )

        st = session.custom_state.setdefault(
            "cache_health",
            {
                "turns": 0,
                "hit_turns": 0,
                "busts": 0,
                "prev_turn_count": 0,
                "prev_input_chars": 0,
                "prev_sys_hash": "",
                "prev_cached_read": 0,
            },
        )

        prev_turns = int(st["prev_turn_count"])
        prev_chars = int(st["prev_input_chars"])
        prev_sys = str(st["prev_sys_hash"])
        prev_cached = int(st["prev_cached_read"])

        is_continuing = (
            prev_turns > 0
            and envelope.turn_count >= prev_turns
            and envelope.estimated_input_chars
            >= int(prev_chars * self._cfg.min_continuing_chars_ratio)
        )

        cache_busted = False
        bust_reason = CacheBustReason.NONE
        lost_tokens = 0
        bust_cost_usd = 0.0
        warning = ""

        if (
            is_continuing
            and prev_cached >= self._cfg.min_baseline_cached_tokens
            and usage.cached_read_tokens
            < int(prev_cached * (1.0 - self._cfg.drop_fraction_threshold))
        ):
            cache_busted = True
            lost_tokens = max(0, prev_cached - usage.cached_read_tokens)
            sys_changed = bool(
                prev_sys and prev_sys != envelope.system_prompt_hash
            )
            bust_reason = (
                CacheBustReason.SYSTEM_PROMPT_DRIFT
                if sys_changed
                else CacheBustReason.PREFIX_MUTATION_OR_TTL
            )
            price, _ = self._pricing.resolve(envelope.model)
            re_rate = (
                price.cache_write_per_1m
                if usage.cache_write_tokens > 0
                else price.input_per_1m
            )
            delta_per_1m = max(0.0, re_rate - price.cached_read_per_1m)
            bust_cost_usd = (lost_tokens / 1_000_000.0) * delta_per_1m
            st["busts"] = int(st["busts"]) + 1
            cause_txt = (
                "system prompt changed mid-session"
                if sys_changed
                else "prefix mutated or cache TTL expired"
            )
            warning = (
                f"Prompt cache bust ({cause_txt}): cached reads dropped "
                f"{prev_cached:,} -> {usage.cached_read_tokens:,} tokens "
                f"(~${bust_cost_usd:.4f} extra prefill cost)."
            )

        st["turns"] = int(st["turns"]) + 1
        if usage.cached_read_tokens > 0:
            st["hit_turns"] = int(st["hit_turns"]) + 1
        st["prev_turn_count"] = envelope.turn_count
        st["prev_input_chars"] = envelope.estimated_input_chars
        st["prev_sys_hash"] = envelope.system_prompt_hash
        st["prev_cached_read"] = usage.cached_read_tokens
        session.last_cache_read_tokens = usage.cached_read_tokens

        sess_hit_rate = int(st["hit_turns"]) / max(1, int(st["turns"]))
        return CacheHealthReport(
            hit_ratio=round(hit_ratio, 4),
            total_prompt_tokens=total_in,
            cached_read_tokens=usage.cached_read_tokens,
            cache_write_tokens=usage.cache_write_tokens,
            cache_busted=cache_busted,
            bust_reason=bust_reason,
            lost_cached_tokens=lost_tokens,
            estimated_bust_cost_usd=bust_cost_usd,
            session_hit_rate=round(sess_hit_rate, 4),
            session_bust_count=int(st["busts"]),
            warning_message=warning,
        )

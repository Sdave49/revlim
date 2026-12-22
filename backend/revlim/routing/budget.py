"""Local per-session, hourly, and daily hard USD spend kill-switch."""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from revlim.core.envelope import NormalizedRequestEnvelope, ProtocolKind
from revlim.core.pricing import PricingCatalog
from revlim.core.receipts import ReceiptLedger
from revlim.core.sessions import SessionState

_HOUR_MS = 3_600_000
_DAY_MS = 86_400_000


def _validate_opt_cap(val: float | None, name: str) -> float | None:
    if val is None:
        return None
    if (
        isinstance(val, bool)
        or not isinstance(val, (int, float))
        or not math.isfinite(val)
        or val < 0
    ):
        raise ValueError(f"{name} must be finite and >= 0, got {val!r}")
    return float(val)


def _validate_nonneg_usd(val: float, name: str) -> float:
    if (
        isinstance(val, bool)
        or not isinstance(val, (int, float))
        or not math.isfinite(val)
        or val < 0
    ):
        raise ValueError(f"{name} must be finite and >= 0, got {val!r}")
    return float(val)


class BudgetScope(StrEnum):
    """Spend limit window that triggered a warning or block."""

    NONE = "none"
    SESSION = "session"
    HOURLY = "hourly"
    DAILY = "daily"


@dataclass(frozen=True, slots=True)
class SpendConfig:
    """Hard USD caps and behavior flags for SpendGuard."""

    session_cap_usd: float | None = None
    hourly_cap_usd: float | None = None
    daily_cap_usd: float | None = None
    warn_ratio: float = 0.80
    reserve_preflight_input: bool = True
    allow_free_models_when_capped: bool = True

    def __post_init__(self) -> None:
        _validate_opt_cap(self.session_cap_usd, "session_cap_usd")
        _validate_opt_cap(self.hourly_cap_usd, "hourly_cap_usd")
        _validate_opt_cap(self.daily_cap_usd, "daily_cap_usd")
        if (
            isinstance(self.warn_ratio, bool)
            or not isinstance(self.warn_ratio, (int, float))
            or not math.isfinite(self.warn_ratio)
            or not (0.0 < self.warn_ratio <= 1.0)
        ):
            raise ValueError("warn_ratio must be in (0, 1]")


@dataclass(frozen=True, slots=True)
class SpendSnapshot:
    """Current cumulative USD spend across all tracked windows."""

    session_usd: float
    hourly_usd: float
    daily_usd: float


@dataclass(frozen=True, slots=True)
class BudgetDecision:
    """Pre-flight budget verdict for one incoming LLM request."""

    allowed: bool
    blocked: bool
    would_block: bool
    shadow_only: bool
    exceeded_scope: BudgetScope
    warning_scope: BudgetScope
    estimated_request_usd: float
    session_usd: float
    hourly_usd: float
    daily_usd: float
    cap_usd: float | None
    reason: str
    message: str


class SpendGuard:
    """Thread-safe local USD spend limiter with rolling 1h/24h windows."""

    def __init__(
        self,
        config: SpendConfig | None = None,
        *,
        pricing: PricingCatalog | None = None,
    ) -> None:
        self._cfg = config or SpendConfig()
        self._pricing = pricing or PricingCatalog()
        self._lock = threading.RLock()
        self._events: deque[tuple[int, str, float]] = deque()
        self._session_totals: dict[str, float] = {}

    @property
    def config(self) -> SpendConfig:
        return self._cfg

    def _now_ms(self) -> int:
        return int(time.time() * 1000)

    def _prune_locked(self, now_ms: int) -> None:
        cutoff = now_ms - _DAY_MS
        while self._events and self._events[0][0] < cutoff:
            self._events.popleft()

    def _totals_locked(
        self,
        session_id: str,
        *,
        session: SessionState | None,
        now_ms: int,
    ) -> SpendSnapshot:
        self._prune_locked(now_ms)
        hour_cut = now_ms - _HOUR_MS
        hourly = 0.0
        daily = 0.0
        for ts, _sid, usd in self._events:
            daily += usd
            if ts >= hour_cut:
                hourly += usd
        sess_usd = (
            session.total_spend_usd
            if session is not None
            else self._session_totals.get(session_id, 0.0)
        )
        return SpendSnapshot(
            session_usd=sess_usd,
            hourly_usd=hourly,
            daily_usd=daily,
        )

    def snapshot(
        self,
        session_id: str = "",
        *,
        session: SessionState | None = None,
        now_ms: int | None = None,
    ) -> SpendSnapshot:
        ts = self._now_ms() if now_ms is None else int(now_ms)
        with self._lock:
            return self._totals_locked(session_id, session=session, now_ms=ts)

    def seed_from_ledger(
        self,
        ledger: ReceiptLedger,
        *,
        now_ms: int | None = None,
    ) -> SpendSnapshot:
        """Restore rolling 1h and 24h spend from SQLite WAL on proxy startup."""
        ts = self._now_ms() if now_ms is None else int(now_ms)
        h_sum = ledger.summarize(since_ms=ts - _HOUR_MS, window_label="1h")
        d_sum = ledger.summarize(since_ms=ts - _DAY_MS, window_label="24h")
        h_usd = max(0.0, float(h_sum.actual_spend_usd))
        d_usd = max(h_usd, float(d_sum.actual_spend_usd))
        older_usd = max(0.0, d_usd - h_usd)
        with self._lock:
            self._events.clear()
            if older_usd > 0.0:
                self._events.append(
                    (ts - _HOUR_MS - 1_000, "__ledger_24h__", older_usd)
                )
            if h_usd > 0.0:
                self._events.append((ts - 1_000, "__ledger_1h__", h_usd))
            return self._totals_locked("", session=None, now_ms=ts)

    def record_spend(
        self,
        session_id: str,
        usd: float,
        *,
        session: SessionState | None = None,
        now_ms: int | None = None,
    ) -> SpendSnapshot:
        """Record actual completed USD spend into rolling windows."""
        val = _validate_nonneg_usd(usd, "usd")
        ts = self._now_ms() if now_ms is None else int(now_ms)
        with self._lock:
            if val > 0.0:
                self._events.append((ts, session_id, val))
                if session is not None:
                    session.total_spend_usd += val
                else:
                    prev = self._session_totals.get(session_id, 0.0)
                    self._session_totals[session_id] = prev + val
            return self._totals_locked(session_id, session=session, now_ms=ts)

    def _estimate_preflight_usd(
        self,
        envelope: NormalizedRequestEnvelope,
        *,
        chars_per_token: float,
    ) -> tuple[float, bool]:
        price, _ = self._pricing.resolve(envelope.model)
        is_free = price.input_per_1m == 0.0 and price.output_per_1m == 0.0
        if is_free:
            return 0.0, True
        cpt = chars_per_token if chars_per_token > 0 else 4.0
        est_tokens = (
            max(1, math.ceil(envelope.estimated_input_chars / cpt))
            if envelope.estimated_input_chars > 0
            else 0
        )
        est_usd = self._pricing.estimate_input_tokens_usd(
            envelope.model, est_tokens, cached=False
        )
        return est_usd, False

    def check_request(
        self,
        envelope: NormalizedRequestEnvelope,
        *,
        session_id: str,
        session: SessionState | None = None,
        shadow_mode: bool = False,
        chars_per_token: float = 4.0,
        now_ms: int | None = None,
    ) -> BudgetDecision:
        """Evaluate whether a request fits within session/hourly/daily caps."""
        ts = self._now_ms() if now_ms is None else int(now_ms)
        est_usd, is_free = self._estimate_preflight_usd(
            envelope, chars_per_token=chars_per_token
        )
        with self._lock:
            snap = self._totals_locked(session_id, session=session, now_ms=ts)

        if is_free and self._cfg.allow_free_models_when_capped:
            return BudgetDecision(
                allowed=True,
                blocked=False,
                would_block=False,
                shadow_only=shadow_mode,
                exceeded_scope=BudgetScope.NONE,
                warning_scope=BudgetScope.NONE,
                estimated_request_usd=0.0,
                session_usd=snap.session_usd,
                hourly_usd=snap.hourly_usd,
                daily_usd=snap.daily_usd,
                cap_usd=None,
                reason="free_model_bypass",
                message="",
            )

        delta = est_usd if self._cfg.reserve_preflight_input else 0.0
        checks: tuple[tuple[BudgetScope, float, float | None], ...] = (
            (BudgetScope.SESSION, snap.session_usd, self._cfg.session_cap_usd),
            (BudgetScope.HOURLY, snap.hourly_usd, self._cfg.hourly_cap_usd),
            (BudgetScope.DAILY, snap.daily_usd, self._cfg.daily_cap_usd),
        )

        exceeded_scope = BudgetScope.NONE
        exceeded_cap: float | None = None
        exceeded_cur = 0.0
        warn_scope = BudgetScope.NONE

        for scope, cur, cap in checks:
            if cap is None:
                continue
            projected = cur + delta
            if cur >= cap or projected > cap:
                exceeded_scope = scope
                exceeded_cap = cap
                exceeded_cur = cur
                break
            if (
                cap > 0.0
                and (projected / cap) >= self._cfg.warn_ratio
                and warn_scope == BudgetScope.NONE
            ):
                warn_scope = scope

        if exceeded_scope != BudgetScope.NONE:
            cap_val = exceeded_cap if exceeded_cap is not None else 0.0
            msg = (
                f"RevLim {exceeded_scope.value} spend cap reached: "
                f"${exceeded_cur:.4f} spent (+${delta:.4f} est) vs "
                f"${cap_val:.2f} limit."
            )
            return BudgetDecision(
                allowed=shadow_mode,
                blocked=not shadow_mode,
                would_block=True,
                shadow_only=shadow_mode,
                exceeded_scope=exceeded_scope,
                warning_scope=exceeded_scope,
                estimated_request_usd=est_usd,
                session_usd=snap.session_usd,
                hourly_usd=snap.hourly_usd,
                daily_usd=snap.daily_usd,
                cap_usd=exceeded_cap,
                reason=f"{exceeded_scope.value}_cap_exceeded",
                message=msg,
            )

        warn_msg = (
            f"RevLim {warn_scope.value} spend nearing limit "
            f"(>={int(self._cfg.warn_ratio * 100)}%)."
            if warn_scope != BudgetScope.NONE
            else ""
        )
        return BudgetDecision(
            allowed=True,
            blocked=False,
            would_block=False,
            shadow_only=shadow_mode,
            exceeded_scope=BudgetScope.NONE,
            warning_scope=warn_scope,
            estimated_request_usd=est_usd,
            session_usd=snap.session_usd,
            hourly_usd=snap.hourly_usd,
            daily_usd=snap.daily_usd,
            cap_usd=None,
            reason="within_budget",
            message=warn_msg,
        )


def build_budget_exceeded_response(
    decision: BudgetDecision,
    envelope: NormalizedRequestEnvelope,
) -> tuple[int, dict[str, Any]]:
    """Build a protocol-native HTTP 429 budget-exceeded error payload."""
    meta = {
        "layer": "spend_kill_switch",
        "scope": decision.exceeded_scope.value,
        "cap_usd": decision.cap_usd,
        "session_usd": round(decision.session_usd, 6),
        "hourly_usd": round(decision.hourly_usd, 6),
        "daily_usd": round(decision.daily_usd, 6),
    }
    if envelope.protocol == ProtocolKind.ANTHROPIC_MESSAGES:
        return 429, {
            "type": "error",
            "error": {
                "type": "rate_limit_error",
                "message": decision.message,
            },
            "revlim_intervention": meta,
        }
    return 429, {
        "error": {
            "message": decision.message,
            "type": "revlim_budget_exceeded",
            "param": None,
            "code": "budget_cap_exceeded",
        },
        "revlim_intervention": meta,
    }

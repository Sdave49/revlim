"""Per-request RevLim-GSR overthinking detector state machine with fail-open guards."""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from revlim.detector.embedder import Embedder
from revlim.detector.geometry import (
    DEFAULT_GEOMETRY_WINDOW,
    GeometryMetrics,
    TrajectoryGeometry,
)
from revlim.detector.lexical import (
    DEFAULT_JACCARD_WINDOW,
    DEFAULT_RPDI_SURGE_THRESHOLD,
    DEFAULT_TRAILING_WORDS,
    LexicalAnalyzer,
    LexicalStepMetrics,
)
from revlim.detector.segmenter import (
    DEFAULT_MAX_CHARS,
    DEFAULT_MIN_CHARS,
    ReasoningSegmenter,
    SegmenterConfig,
)


class StepDecision(StrEnum):
    """Telemetry decision enum matching docs/TELEMETRY_SCHEMA.json ($defs.step_metrics)."""

    CONTINUE = "CONTINUE"
    PIVOT_PROTECTED = "PIVOT_PROTECTED"
    STRIKE_RECORDED = "STRIKE_RECORDED"
    CONVERGED_EXIT = "CONVERGED_EXIT"
    LOOP_BREAKER_EXIT = "LOOP_BREAKER_EXIT"
    FAIL_OPEN = "FAIL_OPEN"


@dataclass(frozen=True, slots=True)
class DetectorConfig:
    """Configuration thresholds and latency budgets for RevLim-GSR."""

    tools_present: bool = False
    grace_tokens: int = 256
    grace_tokens_with_tools: int = 512
    min_steps_before_exit: int = 3
    strikes_to_exit: int = 2
    strikes_to_exit_with_tools: int = 3
    loop_breaker_tokens: int = 1200
    soft_budget_ms: float = 15.0
    hard_budget_ms: float = 25.0
    identifier_novelty_pivot_threshold: float = 0.35
    rpdi_surge_threshold: float = DEFAULT_RPDI_SURGE_THRESHOLD
    trailing_words: int = DEFAULT_TRAILING_WORDS
    jaccard_window: int = DEFAULT_JACCARD_WINDOW
    geometry_window: int = DEFAULT_GEOMETRY_WINDOW
    segment_min_chars: int = DEFAULT_MIN_CHARS
    segment_max_chars: int = DEFAULT_MAX_CHARS
    phi_strike_threshold: float = 0.60
    phi_strong_threshold: float = 0.85
    phi_revisit_threshold: float = 0.40
    jaccard_strike_threshold: float = 0.20
    jaccard_strong_threshold: float = 0.45
    jaccard_revisit_threshold: float = 0.20
    q_ratio_strike_threshold: float = 0.65
    q_ratio_strong_threshold: float = 0.55
    enable_pivot_protection: bool = True
    chars_per_token: float = 4.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.chars_per_token) or self.chars_per_token <= 0.0:
            raise ValueError("chars_per_token must be finite and > 0")
        if self.soft_budget_ms <= 0.0 or self.hard_budget_ms < self.soft_budget_ms:
            raise ValueError("Latency budgets must satisfy 0 < soft_budget_ms <= hard_budget_ms")
        if self.min_steps_before_exit < 1:
            raise ValueError("min_steps_before_exit must be >= 1")
        if self.strikes_to_exit < 1 or self.strikes_to_exit_with_tools < 1:
            raise ValueError("strike thresholds must be >= 1")


def _safe_float(value: float, *, default: float, low: float, high: float | None = None) -> float:
    if not math.isfinite(value):
        return default
    bounded = max(low, float(value))
    if high is not None:
        bounded = min(high, bounded)
    return bounded


@dataclass(frozen=True, slots=True)
class StepMetrics:
    """Typed representation of docs/TELEMETRY_SCHEMA.json ($defs.step_metrics)."""

    step_index: int
    char_count: int
    est_tokens_total: int
    provisional_answer_seen: bool
    reflection_hit: bool
    rpdi_lex: float
    phi_max: float
    jaccard_max: float
    q_ratio: float
    k_rev: int
    identifier_novelty_ratio: float
    consecutive_strikes: int
    eval_ms: float
    decision: StepDecision
    pca_2d: tuple[float, float] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize strictly to the $defs.step_metrics JSON schema structure."""
        payload: dict[str, Any] = {
            "step_index": max(0, int(self.step_index)),
            "char_count": max(0, int(self.char_count)),
            "est_tokens_total": max(0, int(self.est_tokens_total)),
            "provisional_answer_seen": bool(self.provisional_answer_seen),
            "reflection_hit": bool(self.reflection_hit),
            "rpdi_lex": _safe_float(self.rpdi_lex, default=0.0, low=0.0),
            "phi_max": _safe_float(self.phi_max, default=0.0, low=-1.0, high=1.0),
            "jaccard_max": _safe_float(self.jaccard_max, default=0.0, low=0.0, high=1.0),
            "q_ratio": _safe_float(self.q_ratio, default=1.0, low=0.0, high=1.0),
            "k_rev": max(0, int(self.k_rev)),
            "identifier_novelty_ratio": _safe_float(
                self.identifier_novelty_ratio, default=0.0, low=0.0, high=1.0
            ),
            "consecutive_strikes": max(0, int(self.consecutive_strikes)),
            "eval_ms": _safe_float(self.eval_ms, default=0.0, low=0.0),
            "decision": str(self.decision),
        }
        if (
            self.pca_2d is not None
            and len(self.pca_2d) == 2
            and math.isfinite(self.pca_2d[0])
            and math.isfinite(self.pca_2d[1])
        ):
            payload["pca_2d"] = [float(self.pca_2d[0]), float(self.pca_2d[1])]
        return payload


def build_fail_open_metrics(
    *,
    step_index: int,
    char_count: int,
    est_tokens_total: int,
    eval_ms: float,
    provisional_answer_seen: bool = False,
) -> StepMetrics:
    """Construct schema-valid FAIL_OPEN metrics with pca_2d omitted."""
    return StepMetrics(
        step_index=max(0, int(step_index)),
        char_count=max(0, int(char_count)),
        est_tokens_total=max(0, int(est_tokens_total)),
        provisional_answer_seen=bool(provisional_answer_seen),
        reflection_hit=False,
        rpdi_lex=0.0,
        phi_max=0.0,
        jaccard_max=0.0,
        q_ratio=1.0,
        k_rev=0,
        identifier_novelty_ratio=0.0,
        consecutive_strikes=0,
        eval_ms=_safe_float(eval_ms, default=0.0, low=0.0),
        decision=StepDecision.FAIL_OPEN,
        pca_2d=None,
    )


@dataclass(frozen=True, slots=True)
class StepEvaluation:
    """Full step evaluation outcome returned by RevLimDetector."""

    metrics: StepMetrics
    passthrough_only: bool
    surge: bool = False
    answer_changed: bool = False
    fail_open_reason: str | None = None

    @property
    def should_exit(self) -> bool:
        """Return True if this step triggered CONVERGED_EXIT or LOOP_BREAKER_EXIT."""
        return self.metrics.decision in (
            StepDecision.CONVERGED_EXIT,
            StepDecision.LOOP_BREAKER_EXIT,
        )

    @property
    def event_type(self) -> str:
        """Return matching telemetry envelope event_type for this step decision."""
        if self.metrics.decision == StepDecision.FAIL_OPEN:
            return "fail_open"
        if self.metrics.decision == StepDecision.PIVOT_PROTECTED:
            return "pivot_protected"
        if self.should_exit:
            return "exit_triggered"
        return "step_evaluated"

    def to_step_metrics_dict(self) -> dict[str, Any]:
        """Return dict strictly conforming to docs/TELEMETRY_SCHEMA.json ($defs.step_metrics)."""
        return self.metrics.to_dict()

    def to_telemetry_envelope(self, *, request_id: str, timestamp_ms: int) -> dict[str, Any]:
        """Build a top-level telemetry envelope conforming to docs/TELEMETRY_SCHEMA.json."""
        return {
            "schema_version": "2.0.0",
            "event_type": self.event_type,
            "request_id": request_id,
            "timestamp_ms": max(0, int(timestamp_ms)),
            "payload": self.to_step_metrics_dict(),
        }


class RevLimDetector:
    """Per-request RevLim-GSR detector state machine."""

    def __init__(
        self,
        *,
        config: DetectorConfig | None = None,
        embedder: Embedder | None = None,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self.config = config or DetectorConfig()
        self._embedder = embedder or Embedder()
        self._clock = clock
        self._segmenter = ReasoningSegmenter(
            SegmenterConfig(
                min_chars=self.config.segment_min_chars,
                max_chars=self.config.segment_max_chars,
            )
        )
        self._lexical = LexicalAnalyzer(
            trailing_words=self.config.trailing_words,
            rpdi_surge_threshold=self.config.rpdi_surge_threshold,
            jaccard_window=self.config.jaccard_window,
        )
        self._geometry = TrajectoryGeometry(window_size=self.config.geometry_window)

        self._step_index: int = 0
        self._est_tokens_total: int = 0
        self._last_metrics: StepMetrics | None = None
        self._consecutive_strikes: int = 0
        self._passthrough_only: bool = False
        self._fail_open_reason: str | None = None

    @property
    def passthrough_only(self) -> bool:
        """Return True if fail-open latched for the remainder of the request."""
        return self._passthrough_only

    @property
    def consecutive_strikes(self) -> int:
        """Return current consecutive strike counter."""
        return self._consecutive_strikes

    @property
    def est_tokens_total(self) -> int:
        """Return cumulative estimated reasoning tokens processed."""
        return self._est_tokens_total

    @property
    def last_metrics(self) -> StepMetrics | None:
        """Return the most recent evaluated StepMetrics, if any."""
        return self._last_metrics

    def segmenter_delay_report(self) -> dict[str, int | float]:
        """Return peak buffering delay metrics from the underlying segmenter."""
        return self._segmenter.delay_report()

    @property
    def completed_steps(self) -> int:
        """Return total reasoning steps evaluated so far."""
        return self._step_index

    @property
    def provisional_answer_seen(self) -> bool:
        """Return whether a provisional answer cue has been latched."""
        return self._lexical.provisional_answer_seen

    def process_text(self, chunk: str) -> list[StepEvaluation]:
        """Feed a streaming chunk to the segmenter and evaluate any completed steps."""
        eval_start = self._clock()
        if self._passthrough_only:
            if not isinstance(chunk, str) or not chunk:
                return []
            step_idx = self._step_index
            self._step_index += 1
            char_len = len(chunk)
            self._est_tokens_total += max(1, math.ceil(char_len / self.config.chars_per_token))
            return [
                self._make_passthrough_eval(
                    step_index=step_idx,
                    char_count=char_len,
                    eval_start=eval_start,
                    reason=self._fail_open_reason or "passthrough_latched",
                )
            ]

        if not isinstance(chunk, str):
            return [
                self._latch_fail_open(
                    char_count=0,
                    eval_start=eval_start,
                    reason="invalid_chunk_type",
                )
            ]

        try:
            steps = self._segmenter.feed(chunk)
        except Exception as exc:
            return [
                self._latch_fail_open(
                    char_count=len(chunk),
                    eval_start=eval_start,
                    reason=f"segmenter_error:{type(exc).__name__}",
                )
            ]
        return [self.evaluate_step(step) for step in steps]

    def flush(self) -> list[StepEvaluation]:
        """Flush any buffered reasoning text on EOF and evaluate final step if present."""
        if self._passthrough_only:
            return []
        eval_start = self._clock()
        try:
            steps = self._segmenter.flush()
        except Exception as exc:
            return [
                self._latch_fail_open(
                    char_count=0,
                    eval_start=eval_start,
                    reason=f"segmenter_flush_error:{type(exc).__name__}",
                )
            ]
        return [self.evaluate_step(step) for step in steps]

    def evaluate_step(self, step_text: str) -> StepEvaluation:
        """Evaluate a single segmented reasoning step under strict fail-open budgets."""
        eval_start = self._clock()

        if not isinstance(step_text, str) or not step_text.strip():
            char_count = len(step_text) if isinstance(step_text, str) else 0
            return self._latch_fail_open(
                char_count=char_count,
                eval_start=eval_start,
                reason="empty_or_invalid_step",
            )

        char_count = len(step_text)
        step_tokens = max(1, math.ceil(char_count / self.config.chars_per_token))

        if self._passthrough_only:
            step_idx = self._step_index
            self._step_index += 1
            self._est_tokens_total += step_tokens
            return self._make_passthrough_eval(
                step_index=step_idx,
                char_count=char_count,
                eval_start=eval_start,
                reason=self._fail_open_reason or "passthrough_latched",
            )

        try:
            return self._evaluate_step_inner(
                step_text=step_text,
                char_count=char_count,
                step_tokens=step_tokens,
                eval_start=eval_start,
            )
        except Exception as exc:
            return self._latch_fail_open(
                char_count=char_count,
                eval_start=eval_start,
                extra_tokens=step_tokens,
                reason=f"detector_exception:{type(exc).__name__}",
            )

    def _evaluate_step_inner(
        self,
        *,
        step_text: str,
        char_count: int,
        step_tokens: int,
        eval_start: float,
    ) -> StepEvaluation:
        step_idx = self._step_index
        new_tokens_total = self._est_tokens_total + step_tokens
        soft_degraded = False

        lex = self._lexical.analyze_step(step_text, step_index=step_idx)
        elapsed = self._elapsed_ms(eval_start)
        if elapsed > self.config.hard_budget_ms:
            return self._latch_fail_open(
                char_count=char_count,
                eval_start=eval_start,
                extra_tokens=step_tokens,
                reason=f"hard_budget_exceeded:{elapsed:.3f}ms",
            )
        if elapsed > self.config.soft_budget_ms:
            soft_degraded = True

        vector = self._embedder.embed(step_text)
        elapsed = self._elapsed_ms(eval_start)
        if elapsed > self.config.hard_budget_ms:
            return self._latch_fail_open(
                char_count=char_count,
                eval_start=eval_start,
                extra_tokens=step_tokens,
                reason=f"hard_budget_exceeded:{elapsed:.3f}ms",
            )
        if elapsed > self.config.soft_budget_ms:
            soft_degraded = True

        geom = self._geometry.update(vector, compute_pca=not soft_degraded)
        if not geom.valid:
            return self._latch_fail_open(
                char_count=char_count,
                eval_start=eval_start,
                extra_tokens=step_tokens,
                reason="invalid_geometry_vector",
            )

        elapsed = self._elapsed_ms(eval_start)
        if elapsed > self.config.hard_budget_ms:
            return self._latch_fail_open(
                char_count=char_count,
                eval_start=eval_start,
                extra_tokens=step_tokens,
                reason=f"hard_budget_exceeded:{elapsed:.3f}ms",
            )
        if elapsed > self.config.soft_budget_ms:
            soft_degraded = True

        decision = self._decide_next_state(
            step_idx=step_idx,
            new_tokens_total=new_tokens_total,
            lex=lex,
            geom=geom,
        )

        # Final hard/soft budget check immediately before committing StepMetrics.
        elapsed = self._elapsed_ms(eval_start)
        if elapsed > self.config.hard_budget_ms:
            return self._latch_fail_open(
                char_count=char_count,
                eval_start=eval_start,
                extra_tokens=step_tokens,
                reason=f"hard_budget_exceeded:{elapsed:.3f}ms",
            )
        if elapsed > self.config.soft_budget_ms:
            soft_degraded = True

        self._step_index += 1
        self._est_tokens_total = new_tokens_total

        metrics = StepMetrics(
            step_index=step_idx,
            char_count=char_count,
            est_tokens_total=new_tokens_total,
            provisional_answer_seen=lex.provisional_answer_seen,
            reflection_hit=lex.reflection_hit,
            rpdi_lex=round(lex.rpdi_lex, 6),
            phi_max=round(geom.phi_max, 6),
            jaccard_max=round(lex.jaccard_max, 6),
            q_ratio=round(geom.q_ratio, 6),
            k_rev=geom.k_rev,
            identifier_novelty_ratio=round(lex.identifier_novelty_ratio, 6),
            consecutive_strikes=self._consecutive_strikes,
            eval_ms=round(elapsed, 6),
            decision=decision,
            pca_2d=None if soft_degraded else geom.pca_2d,
        )
        self._last_metrics = metrics
        return StepEvaluation(
            metrics=metrics,
            passthrough_only=False,
            surge=lex.surge,
            answer_changed=lex.answer_changed,
        )

    def _decide_next_state(
        self,
        *,
        step_idx: int,
        new_tokens_total: int,
        lex: LexicalStepMetrics,
        geom: GeometryMetrics,
    ) -> StepDecision:
        cfg = self.config

        lexical_loop = lex.reflection_hit or lex.surge
        # On orthogonal unit vectors [e1..e4], q_ratio == 1/3 and k_rev >= 1 even without loops.
        # Require revisit confirmation (elevated phi_max or jaccard_max) alongside stall/reversal.
        revisit_confirmed = (
            geom.phi_max >= cfg.phi_revisit_threshold
            or lex.jaccard_max >= cfg.jaccard_revisit_threshold
        )
        geom_overlap = (
            geom.phi_max >= cfg.phi_strike_threshold
            or lex.jaccard_max >= cfg.jaccard_strike_threshold
            or (
                (geom.q_ratio <= cfg.q_ratio_strike_threshold or geom.k_rev >= 1)
                and revisit_confirmed
            )
        )
        strong_oscillation = (
            (
                geom.phi_max >= cfg.phi_strong_threshold
                and geom.q_ratio <= cfg.q_ratio_strong_threshold
            )
            or (
                lex.jaccard_max >= cfg.jaccard_strong_threshold
                and geom.q_ratio <= cfg.q_ratio_strike_threshold
            )
            or (geom.k_rev >= 2 and geom.phi_max >= cfg.phi_strike_threshold)
        )
        strike_signal = (lexical_loop and geom_overlap) or strong_oscillation

        # Run genuine pivot protection BEFORE LOOP_BREAKER_EXIT so valid pivots past 1,200 survive.
        is_pivot = (
            cfg.enable_pivot_protection
            and step_idx >= 1
            and (
                lex.identifier_novelty_ratio >= cfg.identifier_novelty_pivot_threshold
                or lex.answer_changed
            )
        )
        if is_pivot:
            had_strikes = self._consecutive_strikes > 0
            self._consecutive_strikes = 0
            self._pre_prov_loop_strikes: int = 0
            if had_strikes or strike_signal or lexical_loop:
                return StepDecision.PIVOT_PROTECTED
            return StepDecision.CONTINUE

        loop_breaker_signal = (
            strike_signal
            or self._consecutive_strikes >= 1
            or geom.phi_max >= 0.72
            or lex.jaccard_max >= 0.25
            or (
                (geom.q_ratio <= 0.55 or geom.k_rev >= 1)
                and (geom.phi_max >= 0.50 or lex.jaccard_max >= 0.18)
            )
            or (lex.surge and revisit_confirmed)
        )
        if new_tokens_total >= cfg.loop_breaker_tokens:
            if lex.provisional_answer_seen:
                self._pre_prov_loop_strikes = 0
                if loop_breaker_signal:
                    return StepDecision.LOOP_BREAKER_EXIT
            else:
                strong_pre_prov = lexical_loop and (
                    geom.phi_max >= 0.72 or lex.jaccard_max >= 0.30
                )
                if strong_pre_prov:
                    self._pre_prov_loop_strikes += 1
                    if self._pre_prov_loop_strikes >= 2:
                        return StepDecision.LOOP_BREAKER_EXIT
                else:
                    self._pre_prov_loop_strikes = 0
        else:
            self._pre_prov_loop_strikes = 0

        grace_limit = cfg.grace_tokens_with_tools if cfg.tools_present else cfg.grace_tokens
        completed_steps = step_idx + 1
        grace_cleared = (
            new_tokens_total >= grace_limit
            and completed_steps >= cfg.min_steps_before_exit
            and lex.provisional_answer_seen
        )
        if not grace_cleared:
            self._consecutive_strikes = 0
            return StepDecision.CONTINUE

        if not strike_signal:
            self._consecutive_strikes = 0
            return StepDecision.CONTINUE

        self._consecutive_strikes += 1
        required_strikes = (
            cfg.strikes_to_exit_with_tools if cfg.tools_present else cfg.strikes_to_exit
        )
        if self._consecutive_strikes >= required_strikes:
            return StepDecision.CONVERGED_EXIT
        return StepDecision.STRIKE_RECORDED

    def _elapsed_ms(self, eval_start: float) -> float:
        return max(0.0, (self._clock() - eval_start) * 1000.0)

    def _latch_fail_open(
        self,
        *,
        char_count: int,
        reason: str,
        eval_start: float | None = None,
        extra_tokens: int = 0,
    ) -> StepEvaluation:
        self._passthrough_only = True
        self._fail_open_reason = reason
        self._consecutive_strikes = 0
        step_idx = self._step_index
        self._step_index += 1
        self._est_tokens_total += max(0, extra_tokens)
        return self._make_passthrough_eval(
            step_index=step_idx,
            char_count=char_count,
            eval_start=eval_start,
            reason=reason,
        )

    def _make_passthrough_eval(
        self,
        *,
        step_index: int,
        char_count: int,
        eval_start: float | None,
        reason: str,
    ) -> StepEvaluation:
        eval_ms = self._elapsed_ms(eval_start) if eval_start is not None else 0.0
        metrics = build_fail_open_metrics(
            step_index=step_index,
            char_count=char_count,
            est_tokens_total=self._est_tokens_total,
            eval_ms=round(eval_ms, 6),
            provisional_answer_seen=self._lexical.provisional_answer_seen,
        )
        return StepEvaluation(
            metrics=metrics,
            passthrough_only=True,
            fail_open_reason=reason,
        )

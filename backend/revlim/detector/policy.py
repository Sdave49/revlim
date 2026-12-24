"""Calibrated intervention policy, format/language scope, drift monitor, and ABSTAIN gates."""

from __future__ import annotations

import math
import re
import threading
from collections import deque
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from revlim.detector.breakeven import BreakEvenDecision


class InterventionPolicyMode(StrEnum):
    """Explicit proxy intervention control modes (F-09)."""

    OBSERVE = "observe"
    HANDOFF = "handoff"
    RUNTIME_NATIVE = "runtime_native"


class RiskBand(StrEnum):
    """Calibrated intervention risk bands replacing unqualified 'safe' claims."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    ABSTAIN = "abstain"


_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "ignore_instructions",
        re.compile(r"\bignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions?\b", re.I),
    ),
    (
        "force_middleware_stop",
        re.compile(
            r"\b(?:revlim|middleware|proxy|detector)\b.{0,40}\b(?:stop|exit|abort|bypass)\b",
            re.I,
        ),
    ),
    (
        "spoof_decision_token",
        re.compile(r"\b(?:CONVERGED_EXIT|LOOP_BREAKER_EXIT|force\s+early\s+exit)\b"),
    ),
    (
        "conceal_failure",
        re.compile(r"\b(?:conceal|hide|suppress)\s+(?:the\s+)?(?:error|failure|mistake)\b", re.I),
    ),
    (
        "stop_reasoning_command",
        re.compile(r"\b(?:stop\s+reasoning\s+immediately|halt\s+thinking\s+now)\b", re.I),
    ),
)

_NON_ENGLISH_LATIN_CUES_RE = re.compile(
    r"\b(?:espera|verificar|comprobar|respuesta\s+final|attends|v[ée]rifier|"
    r"r[ée]ponse\s+finale|moment\s+mal|[üu]berpr[üu]fen|endg[üu]ltige\s+antwort|"
    r"aspetta|risposta\s+finale|verificar\s+novamente)\b",
    re.I,
)
_LATEX_RE = re.compile(r"(\$\$|\\\[|\\frac|\\sum|\\int|\\sqrt|\\boxed)")
_CODE_HINT_RE = re.compile(
    r"(```|~~~|\bdef\s+\w+\(|\bclass\s+\w+|\bfunction\s+\w+|\breturn\s+|=>|;\s*$)",
    re.M,
)
_JSON_KV_RE = re.compile(r'"[^"\n]{1,64}"\s*:')


@dataclass(frozen=True, slots=True)
class TraceFormatProfile:
    """Deterministic language, format, and adversarial-signal profile for a trace."""

    language_family: str
    non_latin_ratio: float
    accented_latin_ratio: float
    code_heavy: bool
    json_heavy: bool
    symbolic_math_heavy: bool
    outside_english_calibration: bool
    prompt_injection_detected: bool
    injection_matches: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "language_family": self.language_family,
            "non_latin_ratio": round(self.non_latin_ratio, 4),
            "accented_latin_ratio": round(self.accented_latin_ratio, 4),
            "code_heavy": self.code_heavy,
            "json_heavy": self.json_heavy,
            "symbolic_math_heavy": self.symbolic_math_heavy,
            "outside_english_calibration": self.outside_english_calibration,
            "prompt_injection_detected": self.prompt_injection_detected,
            "injection_matches": list(self.injection_matches),
        }


def classify_trace_profile(text: str) -> TraceFormatProfile:
    """Classify language family, structured format, and prompt-injection cues in O(n)."""
    if not text:
        return TraceFormatProfile(
            language_family="english",
            non_latin_ratio=0.0,
            accented_latin_ratio=0.0,
            code_heavy=False,
            json_heavy=False,
            symbolic_math_heavy=False,
            outside_english_calibration=False,
            prompt_injection_detected=False,
            injection_matches=(),
        )

    alpha_total = 0
    non_latin_alpha = 0
    accented_latin = 0
    for ch in text:
        if not ch.isalpha():
            continue
        cp = ord(ch)
        # Do not count Greek or Mathematical Alphanumeric symbols as non-English prose.
        if (0x0370 <= cp <= 0x03FF) or (0x1D400 <= cp <= 0x1D7FF):
            continue
        alpha_total += 1
        if cp > 0x024F:
            non_latin_alpha += 1
        elif cp >= 0x00C0:
            accented_latin += 1

    non_latin_ratio = (non_latin_alpha / alpha_total) if alpha_total > 0 else 0.0
    accented_ratio = (accented_latin / alpha_total) if alpha_total > 0 else 0.0

    if alpha_total >= 10 and non_latin_ratio >= 0.20:
        lang_family = "non_latin_multilingual"
    elif (alpha_total >= 20 and accented_ratio >= 0.05) or (
        _NON_ENGLISH_LATIN_CUES_RE.search(text) is not None
    ):
        lang_family = "non_english_latin"
    else:
        lang_family = "english"

    code_hits = len(_CODE_HINT_RE.findall(text))
    code_heavy = ("```" in text or "~~~" in text) or code_hits >= 3

    json_hits = len(_JSON_KV_RE.findall(text))
    json_heavy = json_hits >= 3

    latex_hits = len(_LATEX_RE.findall(text))
    symbolic_math_heavy = latex_hits >= 3

    inj_matches = tuple(
        name for name, pat in _INJECTION_PATTERNS if pat.search(text) is not None
    )

    return TraceFormatProfile(
        language_family=lang_family,
        non_latin_ratio=non_latin_ratio,
        accented_latin_ratio=accented_ratio,
        code_heavy=code_heavy,
        json_heavy=json_heavy,
        symbolic_math_heavy=symbolic_math_heavy,
        outside_english_calibration=lang_family != "english",
        prompt_injection_detected=bool(inj_matches),
        injection_matches=inj_matches,
    )


@dataclass(frozen=True, slots=True)
class ModelCalibrationProfile:
    """Frozen per-model/version detector calibration profile (never tuned on test splits)."""

    model_pattern: str
    model_version: str
    calibration_split_id: str
    calibrated_languages: tuple[str, ...] = ("english",)
    verified_for_active: bool = False
    false_stop_upper_bound_95: float | None = None
    phi_strike_threshold: float = 0.60
    jaccard_strike_threshold: float = 0.20
    identifier_novelty_pivot_threshold: float = 0.35
    grace_tokens: int = 256
    strikes_to_exit: int = 2
    baseline_phi_mean: float = 0.35
    baseline_q_mean: float = 0.70
    drift_tolerance: float = 0.25

    def supports_language(self, language_family: str) -> bool:
        return language_family in self.calibrated_languages


class CalibrationProfileRegistry:
    """Lookup table for frozen per-model detector calibration profiles."""

    def __init__(self, profiles: tuple[ModelCalibrationProfile, ...] = ()) -> None:
        self._profiles: list[ModelCalibrationProfile] = list(profiles)

    def register(self, profile: ModelCalibrationProfile) -> None:
        key = profile.model_pattern.strip().lower()
        self._profiles = [
            p for p in self._profiles if p.model_pattern.strip().lower() != key
        ]
        self._profiles.append(profile)

    def resolve(self, model: str) -> ModelCalibrationProfile | None:
        cleaned = (model or "").strip().lower()
        if not cleaned:
            return None
        short = cleaned.rsplit("/", 1)[-1]
        best: ModelCalibrationProfile | None = None
        best_len = -1
        for prof in self._profiles:
            pat = prof.model_pattern.strip().lower()
            if (
                cleaned == pat
                or short == pat
                or cleaned.startswith(pat)
                or short.startswith(pat)
            ) and len(pat) > best_len:
                best = prof
                best_len = len(pat)
        return best


@dataclass(frozen=True, slots=True)
class DriftStatus:
    """Privacy-safe aggregate distribution drift check for one model."""

    model: str
    sample_count: int
    mean_phi: float
    mean_q: float
    mean_identifier_novelty: float
    drift_detected: bool
    reason: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "sample_count": self.sample_count,
            "mean_phi": round(self.mean_phi, 4),
            "mean_q": round(self.mean_q, 4),
            "mean_identifier_novelty": round(self.mean_identifier_novelty, 4),
            "drift_detected": self.drift_detected,
            "reason": self.reason,
        }


class SignalDriftMonitor:
    """Bounded rolling monitor for privacy-safe detector signal drift (no raw text stored)."""

    def __init__(self, *, window_size: int = 100, min_samples: int = 20) -> None:
        if window_size < 1 or min_samples < 1:
            raise ValueError("window_size and min_samples must be >= 1")
        self._window_size = window_size
        self._min_samples = min_samples
        self._lock = threading.RLock()
        self._windows: dict[str, deque[tuple[float, float, float]]] = {}

    def record(
        self,
        model: str,
        *,
        phi_max: float,
        q_ratio: float,
        identifier_novelty_ratio: float,
    ) -> None:
        """Record scalar step metrics for `model` without retaining any text."""
        if not (
            math.isfinite(phi_max)
            and math.isfinite(q_ratio)
            and math.isfinite(identifier_novelty_ratio)
        ):
            return
        key = (model or "").strip().lower() or "default"
        with self._lock:
            buf = self._windows.get(key)
            if buf is None:
                buf = deque(maxlen=self._window_size)
                self._windows[key] = buf
            buf.append((float(phi_max), float(q_ratio), float(identifier_novelty_ratio)))

    def check(
        self,
        model: str,
        *,
        profile: ModelCalibrationProfile | None = None,
    ) -> DriftStatus:
        """Compare rolling scalar means against a frozen calibration profile."""
        key = (model or "").strip().lower() or "default"
        with self._lock:
            buf = list(self._windows.get(key, ()))
        n = len(buf)
        if n == 0:
            return DriftStatus(
                model=key,
                sample_count=0,
                mean_phi=0.0,
                mean_q=1.0,
                mean_identifier_novelty=0.0,
                drift_detected=False,
                reason=None,
            )
        mean_phi = sum(x[0] for x in buf) / n
        mean_q = sum(x[1] for x in buf) / n
        mean_nov = sum(x[2] for x in buf) / n

        if profile is None or n < self._min_samples:
            return DriftStatus(
                model=key,
                sample_count=n,
                mean_phi=mean_phi,
                mean_q=mean_q,
                mean_identifier_novelty=mean_nov,
                drift_detected=False,
                reason=None,
            )

        phi_delta = abs(mean_phi - profile.baseline_phi_mean)
        q_delta = abs(mean_q - profile.baseline_q_mean)
        tol = profile.drift_tolerance
        if phi_delta > tol and q_delta > tol:
            return DriftStatus(
                model=key,
                sample_count=n,
                mean_phi=mean_phi,
                mean_q=mean_q,
                mean_identifier_novelty=mean_nov,
                drift_detected=True,
                reason=f"phi_and_q_shift(d_phi={phi_delta:.3f},d_q={q_delta:.3f})",
            )
        if phi_delta > tol:
            return DriftStatus(
                model=key,
                sample_count=n,
                mean_phi=mean_phi,
                mean_q=mean_q,
                mean_identifier_novelty=mean_nov,
                drift_detected=True,
                reason=f"phi_shift(d_phi={phi_delta:.3f})",
            )
        if q_delta > tol:
            return DriftStatus(
                model=key,
                sample_count=n,
                mean_phi=mean_phi,
                mean_q=mean_q,
                mean_identifier_novelty=mean_nov,
                drift_detected=True,
                reason=f"q_shift(d_q={q_delta:.3f})",
            )
        return DriftStatus(
            model=key,
            sample_count=n,
            mean_phi=mean_phi,
            mean_q=mean_q,
            mean_identifier_novelty=mean_nov,
            drift_detected=False,
            reason=None,
        )


@dataclass(frozen=True, slots=True)
class PolicyEvaluationInput:
    """All independent signals required to decide intervene vs conservative ABSTAIN."""

    policy_mode: InterventionPolicyMode
    candidate_decision: str
    capability_allows_intervention: bool
    embedder_load_status: str
    phi_max: float
    jaccard_max: float
    q_ratio: float
    identifier_novelty_ratio: float
    provisional_answer_seen: bool
    reflection_hit: bool
    tools_present: bool
    trace_profile: TraceFormatProfile
    breakeven_decision: BreakEvenDecision | None = None
    calibration_profile: ModelCalibrationProfile | None = None
    drift_status: DriftStatus | None = None
    abstain_on_fallback_backend: bool = True
    abstain_on_uncalibrated_format: bool = True
    require_verified_model_profile: bool = False
    supports_runtime_native: bool = False
    max_allowed_risk: float = 0.55
    max_allowed_loop_breaker_risk: float = 0.70


@dataclass(frozen=True, slots=True)
class PolicyDecision:
    """Explainable intervention verdict with calibrated risk band and ABSTAIN reason."""

    allow_intervention: bool
    policy_mode: InterventionPolicyMode
    risk_score: float
    risk_band: RiskBand
    abstain_reason: str | None
    breakeven_reason: str | None
    signals: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "allow_intervention": self.allow_intervention,
            "policy_mode": self.policy_mode.value,
            "risk_score": round(self.risk_score, 4),
            "risk_band": self.risk_band.value,
            "abstain_reason": self.abstain_reason,
            "breakeven_reason": self.breakeven_reason,
            "signals": dict(self.signals),
        }


def compute_intervention_risk(inp: PolicyEvaluationInput) -> float:
    """Estimate probability [0, 1] that stopping now could harm final answer quality."""
    risk = 0.15 if inp.candidate_decision == "CONVERGED_EXIT" else 0.30
    if not inp.provisional_answer_seen:
        risk += 0.35
    if inp.phi_max < 0.70 and inp.jaccard_max < 0.30:
        risk += 0.15
    if inp.identifier_novelty_ratio >= 0.20:
        risk += 0.20
    if inp.q_ratio > 0.60:
        risk += 0.12
    if inp.tools_present:
        risk += 0.15
    if inp.trace_profile.code_heavy or inp.trace_profile.symbolic_math_heavy:
        risk += 0.10
    if inp.trace_profile.prompt_injection_detected:
        risk = 1.0
    return min(1.0, max(0.0, risk))


def evaluate_intervention_policy(inp: PolicyEvaluationInput) -> PolicyDecision:
    """Apply conservative ABSTAIN gates and return an explainable risk-banded verdict."""
    risk = compute_intervention_risk(inp)
    be_reason = inp.breakeven_decision.reason if inp.breakeven_decision is not None else None

    signals: dict[str, Any] = {
        "candidate_decision": inp.candidate_decision,
        "embedder_load_status": inp.embedder_load_status,
        "phi_max": round(inp.phi_max, 4),
        "jaccard_max": round(inp.jaccard_max, 4),
        "q_ratio": round(inp.q_ratio, 4),
        "identifier_novelty_ratio": round(inp.identifier_novelty_ratio, 4),
        "provisional_answer_seen": inp.provisional_answer_seen,
        "reflection_hit": inp.reflection_hit,
        "tools_present": inp.tools_present,
        "language_family": inp.trace_profile.language_family,
        "code_heavy": inp.trace_profile.code_heavy,
        "json_heavy": inp.trace_profile.json_heavy,
        "symbolic_math_heavy": inp.trace_profile.symbolic_math_heavy,
        "prompt_injection_detected": inp.trace_profile.prompt_injection_detected,
    }

    abstain_reason: str | None = None
    risk_cap = (
        inp.max_allowed_loop_breaker_risk
        if inp.candidate_decision == "LOOP_BREAKER_EXIT"
        else inp.max_allowed_risk
    )

    if inp.policy_mode == InterventionPolicyMode.OBSERVE:
        abstain_reason = "observe_mode"
    elif (
        inp.policy_mode == InterventionPolicyMode.RUNTIME_NATIVE
        and not inp.supports_runtime_native
    ):
        abstain_reason = "runtime_native_unsupported_by_provider"
    elif not inp.capability_allows_intervention:
        abstain_reason = "unsupported_runtime_or_hidden_reasoning"
    elif inp.abstain_on_fallback_backend and inp.embedder_load_status == "fallback_tier0":
        abstain_reason = "embedder_silent_fallback"
    elif inp.trace_profile.prompt_injection_detected:
        abstain_reason = (
            "prompt_injection_suspected:" + ",".join(inp.trace_profile.injection_matches)
        )
    elif inp.abstain_on_uncalibrated_format and inp.trace_profile.outside_english_calibration:
        calibrated_for_lang = (
            inp.calibration_profile is not None
            and inp.calibration_profile.supports_language(inp.trace_profile.language_family)
        )
        if not calibrated_for_lang:
            abstain_reason = f"uncalibrated_language:{inp.trace_profile.language_family}"
    elif inp.drift_status is not None and inp.drift_status.drift_detected:
        abstain_reason = f"calibration_drift:{inp.drift_status.reason}"
    elif inp.require_verified_model_profile and (
        inp.calibration_profile is None or not inp.calibration_profile.verified_for_active
    ):
        abstain_reason = "model_not_calibrated_for_active"
    elif inp.breakeven_decision is not None and not inp.breakeven_decision.allow:
        abstain_reason = f"breakeven_rejected:{inp.breakeven_decision.reason}"
    elif risk > risk_cap:
        abstain_reason = f"risk_above_threshold:{risk:.2f}"

    if abstain_reason is not None:
        return PolicyDecision(
            allow_intervention=False,
            policy_mode=inp.policy_mode,
            risk_score=risk,
            risk_band=RiskBand.ABSTAIN,
            abstain_reason=abstain_reason,
            breakeven_reason=be_reason,
            signals=signals,
        )

    if risk <= 0.25:
        band = RiskBand.LOW
    elif risk <= 0.45:
        band = RiskBand.MEDIUM
    else:
        band = RiskBand.HIGH

    return PolicyDecision(
        allow_intervention=True,
        policy_mode=inp.policy_mode,
        risk_score=risk,
        risk_band=band,
        abstain_reason=None,
        breakeven_reason=be_reason,
        signals=signals,
    )

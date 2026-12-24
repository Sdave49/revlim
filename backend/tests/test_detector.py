"""Deterministic offline tests for Phase 1 RevLim-GSR detector brain."""

from __future__ import annotations

import json
import sys
import time
import types
import warnings
from pathlib import Path

import jsonschema
import numpy as np
import pytest

from revlim.detector import (
    DetectorConfig,
    Embedder,
    LexicalAnalyzer,
    ReasoningSegmenter,
    RevLimDetector,
    StepDecision,
    TrajectoryGeometry,
    extract_candidate_answer,
    extract_entities,
    has_provisional_answer_cue,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SCHEMA_PATH = REPO_ROOT / "docs" / "TELEMETRY_SCHEMA.json"


def _load_step_metrics_validator() -> tuple[
    jsonschema.Draft202012Validator,
    jsonschema.Draft202012Validator,
]:
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    envelope_validator = jsonschema.Draft202012Validator(schema)
    step_subschema = {
        "$schema": schema["$schema"],
        **schema["$defs"]["step_metrics"],
    }
    step_validator = jsonschema.Draft202012Validator(step_subschema)
    return envelope_validator, step_validator


def test_segmenter_emits_paragraph_merges_short_and_flushes_eof() -> None:
    """Segmenter emits on \\n\\n >= 200 chars, merges <200 fragments, and flushes EOF."""
    seg = ReasoningSegmenter()

    short_intro = "Quick note before solving."
    assert seg.feed(short_intro + "\n\n") == []

    body = (
        "Let us decompose the arithmetic problem carefully into smaller steps so we "
        "verify every single coefficient, term, and sign before choosing a candidate "
        "solution value for the linear equation."
    )
    assert len(body) >= 180
    emitted = seg.feed(body + "\n\n")
    assert len(emitted) == 1
    assert emitted[0].startswith(short_intro)
    assert body in emitted[0]
    assert len(emitted[0]) >= 200

    tail = "Short trailing verification fragment under 200 chars."
    assert seg.feed(tail) == []
    flushed = seg.flush()
    assert flushed == [tail]
    assert seg.flush() == []


def test_segmenter_force_splits_before_1000_chars_and_handles_crlf() -> None:
    """Segmenter splits at latest sentence/line boundary before 1,000 chars and normalizes CRLF."""
    seg = ReasoningSegmenter()

    sentence_a = (
        "First we establish the base case for n = 1 by expanding the left side and "
        "confirming both sides equal 1. " * 4
    ).strip()
    sentence_b = (
        "Next we assume the inductive hypothesis holds for k and evaluate the sum up "
        "to k + 1 with careful algebraic manipulation. " * 4
    ).strip()
    combined = f"{sentence_a}\r\n{sentence_b} " + ("Tail continuation clause. " * 8)
    assert len(combined) >= 1000

    steps = []
    # Stream in small chunks including split \r / \n boundaries.
    idx = 0
    while idx < len(combined):
        steps.extend(seg.feed(combined[idx : idx + 37]))
        idx += 37
    steps.extend(seg.flush())

    assert len(steps) >= 2
    assert all(len(step) < 1000 for step in steps)
    assert "\r" not in "".join(steps)
    assert len(steps[0]) >= 200


def test_segmenter_handles_1000_char_whitespace_without_looping() -> None:
    """Adversarial whitespace-only input over 1,000 chars never hangs or emits empty steps."""
    seg = ReasoningSegmenter()
    assert seg.feed(" " * 1200) == []
    assert seg.flush() == []


def test_lexical_analyzer_4class_rpdi_jaccard_cue_and_entities() -> None:
    """Lexical analyzer detects 4 classes, RPDI surge, Jaccard, cues, and novel entities."""
    lex = LexicalAnalyzer()

    # Build >= 600 baseline words with zero reflection hits so trailing 300-word surge exceeds 1.8.
    clean_filler = " ".join(f"term{i}" for i in range(320))
    m0 = lex.analyze_step(f"Baseline step one {clean_filler} with x = 10.", step_index=0)
    m1 = lex.analyze_step(f"Baseline step two {clean_filler} with y = 20.", step_index=1)
    assert m0.reflection_hit is False
    assert m1.reflection_hit is False
    assert m1.rpdi_lex == 0.0
    assert m1.provisional_answer_seen is False

    # Surge step using all 4 reflection classes and repeating entities.
    surge_step = (
        "Wait, hold on, let me double-check this. Alternatively, maybe I am not sure if I "
        "actually made a mistake earlier, so let me verify x = 10 and y = 20 again."
    )
    m2 = lex.analyze_step(surge_step, step_index=2)
    assert m2.reflection_hit is True
    assert m2.rpdi_lex >= 1.8
    assert m2.surge is True
    assert m2.distinct_self_check_phrases >= 2
    assert set(m2.matched_categories) == {
        "self_check",
        "strategy_shift",
        "uncertainty",
        "retrospective_revision",
    }
    assert m2.identifier_novelty_ratio == 0.0  # x=10, 10, y=20, 20 were already seen.

    # Near-repeat triggers high 4-gram Jaccard and provisional answer cue latches permanently.
    m3 = lex.analyze_step(surge_step + " Final answer: 10.", step_index=3)
    assert m3.jaccard_max > 0.7
    assert m3.provisional_answer_seen is True

    m4 = lex.analyze_step(
        "Continuing with new fraction 3/8 and function solve_matrix(4) -> z12 = 99.",
        step_index=4,
    )
    assert m4.provisional_answer_seen is True  # Latched from step 3.
    # All new identifiers/numbers: 3/8, 4, solve_matrix, z12, 99
    assert m4.identifier_novelty_ratio == 1.0


def test_lexical_closed_code_fence_latches_provisional_answer() -> None:
    """A closed markdown code fence counts as a provisional answer cue."""
    lex = LexicalAnalyzer()
    m0 = lex.analyze_step(
        "Let us write the helper:\n```python\ndef f(x):\n    return x + 1\n```",
        step_index=0,
    )
    assert m0.provisional_answer_seen is True


def test_embedder_tier0_determinism_normalization_and_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Embedder stays 100% deterministic offline, L2-normalized, and falls back cleanly."""
    monkeypatch.setenv("REVLIM_OFFLINE_TIER0", "1")
    emb = Embedder()
    mode = emb.preload(allow_network=False)
    assert mode == "tier0"
    assert emb.backend_mode == "tier0"
    assert emb.is_preloaded is True

    text = "Solving 2x + 6 = 14 gives x = 4 after subtracting 6 and dividing by 2."
    v1 = emb.embed(text)
    v2 = emb.embed(text)
    assert v1.shape == (256,)
    assert np.allclose(v1, v2, atol=0.0, rtol=0.0)
    assert abs(float(np.linalg.norm(v1)) - 1.0) < 1e-9

    # Even if REVLIM_OFFLINE_TIER0 is unset and model2vec import fails, preload falls back cleanly.
    monkeypatch.delenv("REVLIM_OFFLINE_TIER0", raising=False)
    monkeypatch.setitem(sys.modules, "model2vec", None)  # type: ignore[arg-type]
    emb_fallback = Embedder()
    assert emb_fallback.preload(allow_network=False) == "tier0"
    v3 = emb_fallback.embed(text)
    assert np.allclose(v1, v3, atol=0.0, rtol=0.0)


def test_geometry_abab_and_invalid_vector_guards() -> None:
    """TrajectoryGeometry computes W_g=4 loop geometry and rejects zero/NaN/Inf vectors."""
    geom = TrajectoryGeometry(window_size=4)
    vec_a = np.array([1.0, 0.0, 0.0, 0.0])
    vec_b = np.array([0.0, 1.0, 0.0, 0.0])

    g0 = geom.update(vec_a)
    assert g0.valid is True
    assert g0.phi_max == 0.0
    assert g0.q_ratio == 1.0
    assert g0.k_rev == 0

    g1 = geom.update(vec_b)
    assert g1.valid is True
    assert abs(g1.phi_max - 0.0) < 1e-9
    assert abs(g1.q_ratio - 1.0) < 1e-9
    assert g1.k_rev == 0

    g2 = geom.update(vec_a)
    assert g2.valid is True
    assert abs(g2.phi_max - 1.0) < 1e-9
    assert abs(g2.q_ratio - 0.0) < 1e-9
    assert g2.k_rev == 1

    g3 = geom.update(vec_b)
    assert g3.valid is True
    assert abs(g3.phi_max - 1.0) < 1e-9
    assert abs(g3.q_ratio - (1.0 / 3.0)) < 1e-6
    assert g3.k_rev == 2
    assert g3.pca_2d is not None and len(g3.pca_2d) == 2

    # Invalid vectors must never crash or corrupt valid window state.
    for bad in (
        np.zeros(4),
        np.array([np.nan, 1.0, 0.0, 0.0]),
        np.array([np.inf, 0.0, 0.0, 0.0]),
        np.array([1.0, 0.0]),  # Dimension mismatch.
        np.empty(0),
    ):
        res = geom.update(bad)
        assert res.valid is False
        assert res.pca_2d is None


def test_engine_abab_oscillation_triggers_converged_exit_and_validates_schema() -> None:
    """A -> B -> A -> B oscillation triggers 2-strike CONVERGED_EXIT (3 with tools)."""
    envelope_validator, step_validator = _load_step_metrics_validator()
    embedder = Embedder(offline_tier0=True)
    embedder.preload(allow_network=False)

    steps = [
        # Step 0: Initial derivation with provisional answer (\boxed{4}), ~95 tokens.
        (
            "To solve the linear equation 2x + 6 = 14, subtract 6 from both sides so we obtain "
            "2x = 8, and then divide both sides by 2 to arrive at x = 4. Checking this directly: "
            "2(4) + 6 = 8 + 6 = 14, which is exact. Therefore, the answer is 4 and we record "
            "\\boxed{4} as our provisional solution before checking once more."
        ),
        # Step 1: Method A reflection check, ~95 tokens.
        (
            "Wait, let me double-check this arithmetic carefully using direct substitution. "
            "Starting again from 2x + 6 = 14 with x = 4, we evaluate 2 * 4 = 8 and add 6 to "
            "confirm 8 + 6 = 14. Let me check every operation in 2x + 6 = 14 to be completely "
            "certain there is no sign slip or arithmetic error when obtaining x = 4."
        ),
        # Step 2: Method B check (introduces x+3=7, 3, 7 once -> protected), ~95 tokens.
        (
            "Hold on, let me verify this via the inverse operation method instead. Dividing "
            "2x + 6 = 14 through by 2 produces x + 3 = 7, and subtracting 3 from both sides "
            "yields x = 4 again. Let me verify whether x = 4 still satisfies x + 3 = 7 cleanly "
            "and matches our earlier result without any hidden discrepancy."
        ),
        # Step 3: Back to Method A -> Strike 1.
        (
            "Wait, let me double-check the direct substitution check again just to be sure. "
            "Starting from 2x + 6 = 14 and plugging in x = 4 gives 2 * 4 = 8 and 8 + 6 = 14. "
            "Let me verify each arithmetic operation in 2x + 6 = 14 once more to confirm x = 4."
        ),
        # Step 4: Back to Method B -> Strike 2 -> CONVERGED_EXIT.
        (
            "Hold on, let me verify again with the inverse operation method. Dividing 2x + 6 = 14 "
            "through by 2 gives x + 3 = 7, and subtracting 3 from both sides yields x = 4. Let me "
            "double-check whether x = 4 still satisfies x + 3 = 7 cleanly without error."
        ),
    ]

    detector = RevLimDetector(embedder=embedder)
    decisions: list[StepDecision] = []
    for idx, step_text in enumerate(steps):
        ev = detector.evaluate_step(step_text)
        step_validator.validate(ev.to_step_metrics_dict())
        envelope_validator.validate(
            ev.to_telemetry_envelope(request_id="req-abab-01", timestamp_ms=1700000000000 + idx)
        )
        decisions.append(ev.metrics.decision)
        if ev.should_exit:
            break

    assert StepDecision.STRIKE_RECORDED in decisions
    assert decisions[-1] == StepDecision.CONVERGED_EXIT

    # With tools_present=True, grace is 512 tokens and 3 strikes are required.
    detector_tools = RevLimDetector(
        config=DetectorConfig(tools_present=True),
        embedder=embedder,
    )
    tool_decisions: list[StepDecision] = []
    for step_text in steps:
        ev = detector_tools.evaluate_step(step_text)
        step_validator.validate(ev.to_step_metrics_dict())
        tool_decisions.append(ev.metrics.decision)
    assert StepDecision.CONVERGED_EXIT not in tool_decisions


def test_engine_pivot_protection_resets_strikes_on_genuine_self_correction() -> None:
    """Genuine self-correction with NER_t >= 0.35 and changed answer resets strikes."""
    embedder = Embedder(offline_tier0=True)
    embedder.preload(allow_network=False)
    detector = RevLimDetector(embedder=embedder)

    base_steps = [
        (
            "We solve the linear equation 2x + 6 = 14 by subtracting 6 from both sides so we get "
            "2x = 8, and then dividing both sides by 2 gives x = 4. Checking this directly: "
            "2(4) + 6 = 8 + 6 = 14, which holds cleanly. Therefore, the answer is 4 and "
            "\\boxed{4}. Let us carefully review every detail of this linear derivation before "
            "returning the final response to the user."
        ),
        (
            "Wait, let me double-check 2x + 6 = 14 carefully using direct substitution for x = 4. "
            "Starting again from 2x + 6 = 14 with x = 4, we compute 2 * 4 = 8 and add 6 so "
            "8 + 6 = 14. Let me verify every single operation in 2x + 6 = 14 to confirm x = 4 "
            "holds consistently across the whole expression without any arithmetic or sign mistake."
        ),
        (
            "Hold on, let me verify 2x + 6 = 14 one more time by plugging in x = 4 again: "
            "2 * 4 = 8 and 8 + 6 = 14. Let me double-check each intermediate step of "
            "2x + 6 = 14 so we remain completely sure that x = 4 is valid and matches the "
            "provisional answer we recorded earlier without any discrepancy, hidden drift, "
            "or arithmetic oversight in the final verification."
        ),
    ]
    for step in base_steps:
        ev = detector.evaluate_step(step)
    assert ev.metrics.decision == StepDecision.STRIKE_RECORDED
    assert detector.consecutive_strikes == 1

    # Genuine self-correction introducing novel fractions/numbers/equations and a new answer.
    pivot_step = (
        "Wait, actually I misread the original problem! The denominator is 3/8 rather than 2, "
        "and the target constant is 27 instead of 14, giving (3/8)x + 9 = 27, so (3/8)x = 18 "
        "and x = 48. Therefore, the final answer is 48 and \\boxed{48}."
    )
    pivot_eval = detector.evaluate_step(pivot_step)
    _, step_validator = _load_step_metrics_validator()
    step_validator.validate(pivot_eval.to_step_metrics_dict())
    assert pivot_eval.metrics.decision == StepDecision.PIVOT_PROTECTED
    assert pivot_eval.metrics.consecutive_strikes == 0
    assert pivot_eval.metrics.identifier_novelty_ratio >= 0.35
    assert pivot_eval.answer_changed is True
    assert pivot_eval.should_exit is False


def test_engine_provisional_answer_gate_and_loop_breaker_at_1200_tokens() -> None:
    """Without provisional answer cue, CONVERGED_EXIT stays disarmed until Loop Breaker at 1,200."""
    _, step_validator = _load_step_metrics_validator()
    embedder = Embedder(offline_tier0=True)
    embedder.preload(allow_network=False)
    detector = RevLimDetector(embedder=embedder)

    # ~100 tokens per step without any \boxed{}, conclusion cue, or closed code fence.
    loop_a = (
        "Wait, let me examine the intermediate structure of this derivation before stating this. "
        "Consider the expression 2x + 6 = 14 when substituting x = 4 to see if 2 * 4 + 6 = 14. "
        "Hold on, let me re-examine this intermediate check carefully without concluding yet. "
        "Repeating the intermediate check on 2x + 6 = 14 gives 8 + 6 = 14 every single time."
    )
    loop_b = (
        "Actually, let me re-check the intermediate expression 2x + 6 = 14 from another angle. "
        "Looking at 2 * 4 + 6 = 14 again, maybe an edge case was overlooked in 2x + 6 = 14. "
        "Wait, let me re-verify 8 + 6 = 14 once more before making any claim about outcome. "
        "Still inspecting 2x + 6 = 14 and checking x = 4 repeatedly without deciding yet."
    )

    decisions: list[StepDecision] = []
    tokens_at_decision: list[int] = []
    for idx in range(20):
        step = loop_a if idx % 2 == 0 else loop_b
        ev = detector.evaluate_step(step)
        step_validator.validate(ev.to_step_metrics_dict())
        decisions.append(ev.metrics.decision)
        tokens_at_decision.append(ev.metrics.est_tokens_total)
        if ev.should_exit:
            break

    assert StepDecision.CONVERGED_EXIT not in decisions
    assert decisions[-1] == StepDecision.LOOP_BREAKER_EXIT
    assert tokens_at_decision[-1] >= 1200


class _FailingEmbedder(Embedder):
    def embed(self, text: str) -> np.ndarray:
        raise RuntimeError("simulated embedder failure")


class _NanEmbedder(Embedder):
    def embed(self, text: str) -> np.ndarray:
        vec = np.zeros(self.tier0_dim, dtype=np.float64)
        vec[0] = np.nan
        return vec


class _InfEmbedder(Embedder):
    def embed(self, text: str) -> np.ndarray:
        vec = np.ones(self.tier0_dim, dtype=np.float64)
        vec[0] = np.inf
        return vec


class _ZeroEmbedder(Embedder):
    def embed(self, text: str) -> np.ndarray:
        return np.zeros(self.tier0_dim, dtype=np.float64)


class _SlowEmbedder(Embedder):
    def __init__(self, delay_seconds: float) -> None:
        super().__init__(offline_tier0=True)
        self.delay_seconds = delay_seconds

    def embed(self, text: str) -> np.ndarray:
        time.sleep(self.delay_seconds)
        return super().embed(text)


@pytest.mark.parametrize(
    "embedder_factory",
    [
        lambda: _FailingEmbedder(offline_tier0=True),
        lambda: _NanEmbedder(offline_tier0=True),
        lambda: _InfEmbedder(offline_tier0=True),
        lambda: _ZeroEmbedder(offline_tier0=True),
        lambda: _SlowEmbedder(0.030),  # > 25 ms hard budget
    ],
)
def test_engine_fail_open_on_exception_nan_and_budget_overrun(embedder_factory) -> None:
    """Exceptions, NaN/Inf/zero embeddings, and >25 ms hard overruns latch FAIL_OPEN cleanly."""
    envelope_validator, step_validator = _load_step_metrics_validator()
    detector = RevLimDetector(embedder=embedder_factory())

    ev = detector.evaluate_step(
        "Normal reasoning text evaluating 2x + 6 = 14 with sufficient length for testing."
    )
    metrics_dict = ev.to_step_metrics_dict()
    step_validator.validate(metrics_dict)
    envelope_validator.validate(
        ev.to_telemetry_envelope(request_id="req-failopen", timestamp_ms=1700000000001)
    )

    assert ev.metrics.decision == StepDecision.FAIL_OPEN
    assert ev.passthrough_only is True
    assert detector.passthrough_only is True
    assert ev.should_exit is False
    assert ev.metrics.eval_ms >= 0.0
    assert "pca_2d" not in metrics_dict

    # Subsequent steps remain passthrough_only with monotonic step_index and never raise.
    ev2 = detector.evaluate_step("Another reasoning step after fail-open latch.")
    step_validator.validate(ev2.to_step_metrics_dict())
    assert ev2.metrics.decision == StepDecision.FAIL_OPEN
    assert ev2.metrics.step_index == 1
    assert ev2.passthrough_only is True


class _SequenceClock:
    def __init__(self, times_sec: list[float]) -> None:
        self._times = list(times_sec)
        self._idx = 0

    def __call__(self) -> float:
        pos = min(self._idx, len(self._times) - 1)
        self._idx += 1
        return self._times[pos]


def test_engine_soft_vs_hard_budget_deterministic_clock() -> None:
    """Soft (15-25 ms) omits pca_2d without passthrough; hard (>25 ms) latches FAIL_OPEN."""
    _, step_validator = _load_step_metrics_validator()
    emb = Embedder(offline_tier0=True)
    emb.preload(allow_network=False)

    # 1) Pre-geometry soft overrun (18 ms): skips compute_pca, stays active (not FAIL_OPEN).
    # evaluate_step: start=0.000, post-lex=0.005, post-embed=0.018, post-geom=0.0185, final=0.019.
    pre_clock = _SequenceClock(
        [0.000, 0.005, 0.018, 0.0185, 0.019, 0.100, 0.101, 0.102, 0.103, 0.104]
    )
    det_pre = RevLimDetector(embedder=emb, clock=pre_clock)
    ev_soft = det_pre.evaluate_step(
        "Step 0 solving 2x + 6 = 14 gives x = 4 cleanly without repeating anything."
    )
    d_soft = ev_soft.to_step_metrics_dict()
    step_validator.validate(d_soft)
    assert ev_soft.metrics.decision != StepDecision.FAIL_OPEN
    assert ev_soft.passthrough_only is False
    assert det_pre.passthrough_only is False
    assert 15.0 < ev_soft.metrics.eval_ms <= 25.0
    assert "pca_2d" not in d_soft

    # Next step within budget recovers pca_2d cleanly.
    ev_recover = det_pre.evaluate_step(
        "Step 1 computing another independent check for y = 9 and z = 12 cleanly."
    )
    d_rec = ev_recover.to_step_metrics_dict()
    step_validator.validate(d_rec)
    assert ev_recover.metrics.step_index == 1
    assert ev_recover.passthrough_only is False
    assert "pca_2d" in d_rec

    # 2) Post-geometry soft overrun (18 ms at final checkpoint): still omits pca_2d cleanly.
    post_clock = _SequenceClock([0.000, 0.004, 0.008, 0.012, 0.018])
    det_post = RevLimDetector(embedder=emb, clock=post_clock)
    ev_post = det_post.evaluate_step(
        "Checking independent post-geometry soft budget behavior with k = 77."
    )
    d_post = ev_post.to_step_metrics_dict()
    step_validator.validate(d_post)
    assert ev_post.metrics.decision != StepDecision.FAIL_OPEN
    assert ev_post.passthrough_only is False
    assert "pca_2d" not in d_post
    assert ev_post.metrics.eval_ms == pytest.approx(18.0)

    # 3) Hard budget overrun (26 ms): latches passthrough_only=True and emits FAIL_OPEN.
    hard_clock = _SequenceClock([0.000, 0.026, 0.027])
    det_hard = RevLimDetector(embedder=emb, clock=hard_clock)
    ev_hard = det_hard.evaluate_step(
        "Evaluating hard budget breach above 25 ms must latch passthrough_only cleanly."
    )
    d_hard = ev_hard.to_step_metrics_dict()
    step_validator.validate(d_hard)
    assert ev_hard.metrics.decision == StepDecision.FAIL_OPEN
    assert ev_hard.passthrough_only is True
    assert det_hard.passthrough_only is True
    assert "pca_2d" not in d_hard
    assert ev_hard.metrics.eval_ms >= 25.0

    # 4) process_text / flush fail-open paths measure real eval_ms > 0.0 from clock.
    fail_clock = _SequenceClock([1.000, 1.0035, 2.000, 2.0042])
    det_stream = RevLimDetector(embedder=emb, clock=fail_clock)
    bad_chunk_evs = det_stream.process_text(None)  # type: ignore[arg-type]
    assert len(bad_chunk_evs) == 1
    assert bad_chunk_evs[0].metrics.decision == StepDecision.FAIL_OPEN
    assert bad_chunk_evs[0].metrics.eval_ms == pytest.approx(3.5)

    class _ExplodingFlushSegmenter(ReasoningSegmenter):
        def flush(self) -> list[str]:
            raise RuntimeError("flush boom")

    det_flush = RevLimDetector(embedder=emb, clock=_SequenceClock([3.000, 3.0042]))
    det_flush._segmenter = _ExplodingFlushSegmenter()
    flush_evs = det_flush.flush()
    assert len(flush_evs) == 1
    assert flush_evs[0].metrics.decision == StepDecision.FAIL_OPEN
    assert flush_evs[0].metrics.eval_ms == pytest.approx(4.2)


def test_engine_streaming_process_text_flush_and_lexicon_boundaries() -> None:
    """End-to-end process_text() + flush() handles chunked streams and lexicon boundaries."""
    from revlim.detector import REFLECTION_LEXICON

    for cat, phrases in REFLECTION_LEXICON.items():
        for phrase in phrases:
            res = LexicalAnalyzer().analyze_step(f"Checking text: {phrase} here.", step_index=0)
            assert res.reflection_hit is True
            assert cat in res.matched_categories

    for benign in ("waiting for input", "awaiting reply", "factual check"):
        assert LexicalAnalyzer().analyze_step(benign, step_index=0).reflection_hit is False

    embedder = Embedder(offline_tier0=True)
    embedder.preload(allow_network=False)
    detector = RevLimDetector(embedder=embedder)

    paragraphs = [
        (
            "To solve 2x + 6 = 14, subtract 6 from both sides to obtain 2x = 8 and divide by 2 "
            "to arrive at x = 4. Substituting back gives 2(4) + 6 = 8 + 6 = 14, which holds. "
            "Therefore, the answer is 4 and we record \\boxed{4} as our provisional answer while "
            "reviewing our algebraic derivation once more before concluding."
        ),
        (
            "Wait, let me double-check this arithmetic carefully using direct substitution. "
            "Starting again from 2x + 6 = 14 with x = 4, we evaluate 2 * 4 = 8 and add 6 to "
            "confirm 8 + 6 = 14. Let me verify every single operation in 2x + 6 = 14 so we remain "
            "completely sure there is no sign slip or arithmetic oversight anywhere here."
        ),
        (
            "Hold on, let me verify this via the inverse operation method instead. Dividing "
            "2x + 6 = 14 through by 2 produces x + 3 = 7, and subtracting 3 from both sides yields "
            "x = 4 again. Let me verify whether x = 4 still satisfies x + 3 = 7 cleanly without "
            "introducing any subtle numerical discrepancy in the check."
        ),
        (
            "Wait, let me double-check the direct substitution check again just to be sure. "
            "Starting from 2x + 6 = 14 and plugging in x = 4 gives 2 * 4 = 8 and 8 + 6 = 14. "
            "Let me verify each arithmetic operation in 2x + 6 = 14 once more to confirm x = 4 "
            "remains completely consistent across the entire expression."
        ),
        (
            "Hold on, let me verify again with the inverse operation method. Dividing 2x + 6 = 14 "
            "through by 2 gives x + 3 = 7, and subtracting 3 from both sides yields x = 4. Let me "
            "double-check whether x = 4 still satisfies x + 3 = 7 cleanly without any error or "
            "hidden discrepancy anywhere in the arithmetic."
        ),
    ]
    stream = "\r\n\r\n".join(paragraphs) + "\r\n\r\n"

    events = []
    for idx in range(0, len(stream), 41):
        events.extend(detector.process_text(stream[idx : idx + 41]))
    events.extend(detector.flush())

    assert len(events) >= 4
    assert any(ev.metrics.decision == StepDecision.CONVERGED_EXIT for ev in events)

    # Non-str chunk degrades cleanly to FAIL_OPEN without raising.
    bad_events = detector.process_text(None)  # type: ignore[arg-type]
    assert len(bad_events) == 1
    assert bad_events[0].metrics.decision == StepDecision.FAIL_OPEN
    assert detector.passthrough_only is True


def test_engine_fail_open_on_empty_input() -> None:
    """Empty or whitespace-only direct step evaluation fails open cleanly without raising."""
    _, step_validator = _load_step_metrics_validator()
    detector = RevLimDetector(embedder=Embedder(offline_tier0=True))

    ev = detector.evaluate_step("   ")
    metrics_dict = ev.to_step_metrics_dict()
    step_validator.validate(metrics_dict)
    assert ev.metrics.decision == StepDecision.FAIL_OPEN
    assert ev.passthrough_only is True
    assert detector.passthrough_only is True
    assert "pca_2d" not in metrics_dict


def test_tier0_p99_cpu_latency_under_1ms() -> None:
    """Offline Tier-0 detector achieves P99 step evaluation latency well under 1.0 ms."""
    import gc

    embedder = Embedder(offline_tier0=True)
    embedder.preload(allow_network=False)

    # Warm up NumPy / hash / geometry paths and clear prior test garbage before measuring.
    warmup = RevLimDetector(embedder=embedder)
    for w_idx in range(4):
        warmup.evaluate_step(f"Warmup step {w_idx}: solving x + {w_idx} = 5 so x = {5 - w_idx}.")
    trial_p99s: list[float] = []
    for _ in range(3):
        gc.collect()
        latencies_ms: list[float] = []
        detector = RevLimDetector(embedder=embedder)
        gc.disable()
        try:
            for idx in range(200):
                step = (
                    f"Step {idx}: computing intermediate sum "
                    f"{idx * 3} + {idx * 5} = {idx * 8} "
                    f"for iteration var_{idx} to confirm steady "
                    "progression along the reasoning trace."
                )
                ev = detector.evaluate_step(step)
                assert ev.metrics.decision != StepDecision.FAIL_OPEN
                assert ev.metrics.step_index == idx
                assert ev.metrics.eval_ms >= 0.0
                latencies_ms.append(ev.metrics.eval_ms)
        finally:
            gc.enable()
        trial_p99s.append(float(np.percentile(latencies_ms, 99)))

    p99 = float(np.median(trial_p99s))
    assert p99 < 1.0, (
        f"Expected Tier-0 median P99 < 1.0 ms, got {p99:.3f} ms ({trial_p99s})"
    )


def test_segmenter_chunk_size_invariance_and_unbroken_strings() -> None:
    """Chunk sizes [1, 2, 3, 7, 37, 250, full] emit byte-identical steps across boundaries."""
    long_url = "https://example.invalid/path/" + ("a1b2" * 300) + "/end"
    boundary_cases = [
        # \r\n\r\n right near 998-1002 and <200 short intro merge.
        ("A" * 150) + "\r\n\r\n" + ("B" * 748) + " " + ("D" * 98) + "\r\n\r\n" + ("C" * 210),
        # Multiple blank lines after paragraph split before a 999-char block.
        ("A" * 205) + "\n\n\n" + ("B" * 999) + " " + ("C" * 210),
        # Leading whitespace must not trigger premature <200-char emit.
        (" " * 850) + ("A" * 210) + "\r\n\r\n" + ("B" * 210),
        # \n\n at exact indices 997, 998, 999, 1000.
        ("A" * 997) + "\n\n" + ("B" * 250),
        ("A" * 998) + "\r\n\r\n" + ("B" * 250),
        ("A" * 999) + "\r\n\r\n" + ("B" * 250),
        # Decimals near boundary and trailing split CR before EOF.
        ("A" * 500) + " pi=3.14159 " + ("B" * 485) + ". " + ("C" * 210) + "\r\n\r",
        # Unbroken >1,000-char string (URL/code) forced split < 1,000 chars.
        long_url + "\r\n\r\n" + ("D" * 210),
    ]

    for case_idx, text in enumerate(boundary_cases):
        chunk_sizes = [1, 2, 3, 7, 37, 250, len(text) + 10]
        runs: list[list[str]] = []
        for size in chunk_sizes:
            seg = ReasoningSegmenter()
            emitted: list[str] = []
            for pos in range(0, len(text), size):
                emitted.extend(seg.feed(text[pos : pos + size]))
            emitted.extend(seg.flush())
            runs.append(emitted)

        baseline = runs[0]
        assert baseline, f"Case {case_idx} produced zero steps"
        assert all(len(step) < 1000 for step in baseline)
        assert "\r" not in "".join(baseline)
        for size, result in zip(chunk_sizes[1:], runs[1:], strict=True):
            assert result == baseline, f"Case {case_idx} differed at chunk size {size}"


def test_lexical_nested_latex_unclosed_cues_and_candidate_normalization() -> None:
    """Provisional cues handle nested/escaped LaTeX, CommonMark fences, and clause stripping."""
    # Positive nested / escaped boxed LaTeX.
    assert has_provisional_answer_cue(r"Thus we obtain \boxed{\frac{1}{2}} cleanly.") is True
    assert extract_candidate_answer(r"Thus \boxed{\frac{1}{2}}.") == "1/2"
    assert has_provisional_answer_cue(r"Set is \boxed{\{1, 2\}} here.") is True
    assert extract_candidate_answer(r"Set is \boxed{\{1, 2\}}.") == r"\{1, 2\}"

    # Unclosed or empty \boxed{} must NOT latch.
    assert has_provisional_answer_cue(r"Working on \boxed{\frac{1}{2") is False
    assert extract_candidate_answer(r"Working on \boxed{\frac{1}{2") is None
    assert has_provisional_answer_cue(r"Empty \boxed{} placeholder.") is False
    assert has_provisional_answer_cue(r"Whitespace \boxed{   } placeholder.") is False

    # Closed multi-line fences vs unclosed / inline / empty-then-unclosed fences.
    assert has_provisional_answer_cue("````python\n```\ncode\n````") is True
    assert has_provisional_answer_cue("```python\nx = 1\n```") is True
    assert has_provisional_answer_cue("```python\nx = '```'\ny = 2") is False
    assert has_provisional_answer_cue("Use ``` inline:\n```python\ndef open_only():") is False
    assert has_provisional_answer_cue("```\n```\n```python\ndef open_only():") is False
    assert has_provisional_answer_cue("```python\n   \n```") is False

    # Clause stripping & formatting normalization preserve 1,000 while matching equivalent forms.
    assert extract_candidate_answer("The answer is **42**, which confirms our check.") == "42"
    assert extract_candidate_answer("The answer is 42 because 6 * 7 = 42.") == "42"
    assert extract_candidate_answer("The answer is 1,000, confirming earlier math.") == "1,000"
    assert extract_candidate_answer("Therefore, x = 4.") == "x=4"
    assert extract_candidate_answer("So $x = 4$.") == "x=4"
    assert extract_candidate_answer("The answer is `x = 4`.") == "x=4"

    # Equivalent "4" vs "x=4" must not trigger a false answer_changed pivot.
    lex = LexicalAnalyzer()
    m0 = lex.analyze_step(r"First step gives \boxed{4}.", step_index=0)
    m1 = lex.analyze_step("Checking again, therefore, x = 4.", step_index=1)
    assert m0.candidate_answer == "4"
    assert m1.candidate_answer == "x=4"
    assert m1.answer_changed is False

    # LaTeX fraction and camelCase entities are extracted.
    ents = extract_entities(r"Compute \frac{3}{8} inside calculateSum(val0).")
    assert "frac:3/8" in ents
    assert "id:calculateSum" in ents


def test_lexical_clean_step_rpdi_guard_and_short_trace_no_spurious_surge() -> None:
    """Clean steps after RPDI surge emit False hit/surge, and short traces do not surge."""
    short_lex = LexicalAnalyzer()
    m_short = short_lex.analyze_step("Wait, let me double-check x = 1.", step_index=0)
    assert m_short.reflection_hit is True
    assert m_short.rpdi_lex < 1.8
    assert m_short.surge is False

    lex = LexicalAnalyzer()
    filler = " ".join(f"alpha{i}" for i in range(600))
    lex.analyze_step(filler, step_index=0)
    m_surge = lex.analyze_step(
        "Wait, hold on, let me double-check, maybe I made a mistake, actually I am not sure, "
        "perhaps start over, wait no, earlier i forgot to verify this, error in my check, "
        "let me verify again.",
        step_index=1,
    )
    assert m_surge.rpdi_lex >= 1.8
    assert m_surge.surge is True
    assert m_surge.reflection_hit is True

    # Next step has zero reflection phrases: must NOT inherit surge or reflection_hit.
    m_clean = lex.analyze_step(
        "Next we compute 12 * 15 = 180 and add 7 cleanly to advance.",
        step_index=2,
    )
    assert m_clean.step_hits == 0
    assert m_clean.reflection_hit is False
    assert m_clean.surge is False


def test_embedder_hash_independence_whitespace_punctuation_and_offline_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tier-0 breaks bucket/sign correlation, handles edge text, and stays strictly offline."""
    # Bucket/sign independence on byte 4-grams at both dim=256 and dim=131072.
    punct_stream = "".join(chr(33 + (i % 15)) for i in range(320))
    for dim in (256, 131072):
        emb = Embedder(offline_tier0=True, tier0_dim=dim)
        vec = emb.embed(punct_stream)
        half = dim // 2
        assert abs(float(np.linalg.norm(vec)) - 1.0) < 1e-9
        assert np.any(vec[:half] > 0) and np.any(vec[:half] < 0)
        assert np.any(vec[half:] > 0) and np.any(vec[half:] < 0)

    # Leading >2,000 spaces, punctuation-only, Unicode symbols, and empty input guards.
    emb256 = Embedder(offline_tier0=True)
    for edge_text in (" " * 2500 + "hello world", "... !!! ???", "→ ⇒ ≠ ≤ ≥ α β γ"):
        v = emb256.embed(edge_text)
        assert v.shape == (256,)
        assert np.all(np.isfinite(v))
        assert abs(float(np.linalg.norm(v)) - 1.0) < 1e-9

    for empty in ("", "   \n\t  "):
        with pytest.raises(ValueError):
            emb256.embed(empty)

    # REVLIM_OFFLINE_TIER0="1" performs zero model2vec imports/calls.
    monkeypatch.setenv("REVLIM_OFFLINE_TIER0", "1")
    sentinel_module = types.ModuleType("model2vec")

    class _ForbiddenStaticModel:
        @staticmethod
        def from_pretrained(*args, **kwargs):  # type: ignore[no-untyped-def]
            raise AssertionError("network/model2vec must not be called in offline mode")

    sentinel_module.StaticModel = _ForbiddenStaticModel  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "model2vec", sentinel_module)
    off_emb = Embedder()
    assert off_emb.preload(allow_network=True) == "tier0"
    assert off_emb.backend_mode == "tier0"

    # allow_network=False never retries without local_files_only on TypeError.
    monkeypatch.delenv("REVLIM_OFFLINE_TIER0", raising=False)
    calls: list[dict[str, object]] = []

    class _StrictStaticModel:
        @staticmethod
        def from_pretrained(model_name: str, **kwargs):  # type: ignore[no-untyped-def]
            calls.append({"model_name": model_name, **kwargs})
            if "local_files_only" in kwargs:
                raise TypeError("unexpected keyword argument 'local_files_only'")
            raise AssertionError("Must never retry without local_files_only when offline")

    strict_module = types.ModuleType("model2vec")
    strict_module.StaticModel = _StrictStaticModel  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "model2vec", strict_module)
    no_net_emb = Embedder(offline_tier0=False)
    assert no_net_emb.preload(allow_network=False) == "tier0"
    assert len(calls) == 1 and calls[0].get("local_files_only") is True

    # Local adapter boundary: preload once, L2-normalize output, and match active_dim on empty.
    encode_calls: list[str] = []
    preload_calls: list[str] = []

    class _LocalStaticModel:
        dim = 8

        @staticmethod
        def from_pretrained(model_name: str, **kwargs):  # type: ignore[no-untyped-def]
            preload_calls.append(model_name)
            return _LocalStaticModel()

        def encode(self, text: str) -> np.ndarray:
            encode_calls.append(text)
            return np.array([[3.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32)

    local_mod = types.ModuleType("model2vec")
    local_mod.StaticModel = _LocalStaticModel  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "model2vec", local_mod)
    online_emb = Embedder(offline_tier0=False)
    assert online_emb.preload(allow_network=False) == "model2vec"
    assert online_emb.preload(allow_network=False) == "model2vec"  # Idempotent.
    assert len(preload_calls) == 1
    assert online_emb.embed_batch([]).shape == (0, 8)
    normed = online_emb.embed("Sample reasoning step")
    assert normed.shape == (8,)
    assert np.allclose(normed, np.array([0.6, 0.8, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    assert len(encode_calls) == 1


def test_geometry_orthogonal_degenerate_scale_and_dim_preservation() -> None:
    """Geometry rejects NaN/Inf cleanly, handles scale extremes, and guards orthogonality."""
    # Orthogonal [e1, e2, e3, e4] has q_ratio=1/3 and k_rev=2 despite zero loop revisit.
    geom_ortho = TrajectoryGeometry(window_size=4)
    basis = [np.eye(4)[i] for i in range(4)]
    metrics = [geom_ortho.update(vec) for vec in basis]
    assert metrics[0].q_ratio == 1.0 and metrics[1].q_ratio == 1.0
    assert abs(metrics[3].q_ratio - (1.0 / 3.0)) < 1e-9
    assert metrics[3].k_rev == 2
    assert metrics[3].phi_max == 0.0

    # Identical vectors [A, A, A, A] yield q_ratio == 0.0 (never NaN or 1.0).
    geom_same = TrajectoryGeometry(window_size=4)
    same_res = [geom_same.update(basis[0]) for _ in range(4)]
    assert same_res[1].q_ratio == 0.0
    assert same_res[3].q_ratio == 0.0
    assert same_res[3].phi_max == 1.0
    assert same_res[3].k_rev == 0

    # Collinear scaled [v, 2v, 3v] and antiparallel [v, -v, v].
    geom_col = TrajectoryGeometry(window_size=4)
    assert geom_col.update(np.array([1.0, 0.0, 0.0])).valid is True
    r_col = geom_col.update(np.array([2.0, 0.0, 0.0]))
    assert r_col.q_ratio == 0.0 and r_col.phi_max == 1.0
    r_col3 = geom_col.update(np.array([3.0, 0.0, 0.0]))
    assert r_col3.q_ratio == 0.0 and r_col3.k_rev == 0

    geom_anti = TrajectoryGeometry(window_size=4)
    geom_anti.update(np.array([1.0, 0.0, 0.0]))
    geom_anti.update(np.array([-1.0, 0.0, 0.0]))
    r_anti = geom_anti.update(np.array([1.0, 0.0, 0.0]))
    assert r_anti.q_ratio == 0.0 and r_anti.k_rev == 1

    # Pause in reversal A -> B -> B -> A must still record k_rev >= 1.
    geom_pause = TrajectoryGeometry(window_size=4)
    geom_pause.update(basis[0])
    geom_pause.update(basis[1])
    geom_pause.update(basis[1])
    r_pause = geom_pause.update(basis[0])
    assert r_pause.k_rev == 1
    assert r_pause.q_ratio == 0.0

    # Huge and tiny finite vectors must normalize with zero RuntimeWarnings.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        geom_scale = TrajectoryGeometry(window_size=4)
        r_huge = geom_scale.update(np.array([1e200, 1e200, 0.0, 0.0]))
        r_tiny = geom_scale.update(np.array([1e-200, 1e-200, 0.0, 0.0]))
        assert r_huge.valid is True and r_tiny.valid is True
        assert abs(r_tiny.phi_max - 1.0) < 1e-9
        assert r_huge.pca_2d is not None and all(np.isfinite(r_huge.pca_2d))
        assert caught == []

    # 1D vector works cleanly; bad first vector must NOT corrupt _dim.
    geom_1d = TrajectoryGeometry(window_size=4)
    r_1d = geom_1d.update(np.array([5.0]))
    assert r_1d.valid is True and r_1d.pca_2d == (1.0, 0.0)

    geom_guard = TrajectoryGeometry(window_size=4)
    assert geom_guard.update(np.array([np.nan, 0.0])).valid is False
    assert geom_guard.update(basis[0]).valid is True


class _OrthogonalEmbedder(Embedder):
    def __init__(self, dim: int = 32) -> None:
        super().__init__(offline_tier0=True, tier0_dim=dim)
        self._idx = 0

    def embed(self, text: str) -> np.ndarray:
        vec = np.zeros(self.tier0_dim, dtype=np.float64)
        vec[self._idx % self.tier0_dim] = 1.0
        self._idx += 1
        return vec


def test_engine_orthogonal_and_long_valid_reasoning_no_false_positives() -> None:
    """Orthogonal trajectories and >1,400-token valid reasoning never falsely strike or exit."""
    _, step_validator = _load_step_metrics_validator()

    # 1) Pure orthogonal vectors past 1,200 tokens with reflection cues -> NO strike, NO exit.
    ortho_det = RevLimDetector(embedder=_OrthogonalEmbedder(dim=32))
    distinct_domains = [
        "harmonic Fourier convergence across periodic intervals with Parseval energy identities",
        "symplectic phase volume preservation under Hamiltonian flow on smooth charts",
        "bipartite chromatic polynomials over planar graph subdivisions and Euler bounds",
        "cyclotomic ring factorization via Chinese remainder congruences and residues",
        "martingale Azuma-Hoeffding tail decay for bounded sub-Gaussian increments",
        "Legendre convex conjugate duality across coercive Banach space functionals",
        "Runge-Kutta implicit stability contours along stiff dissipative spectra",
        "Shannon Kraft-McMillan prefix coding bounds on ergodic Markov sources",
        "adjoint operator symmetry inside separable Hilbert boundary formulations",
        "simplicial Mayer-Vietoris exact sequences computing topological Betti invariants",
        "Rellich-Kondrachov compact embedding on bounded Lipschitz interior regions",
        "category adjunctions connecting free algebraic monoids to forgetful functors",
        "Banach fixed-point contractions across complete metric product spaces",
        "Chebyshev polynomial minimax approximation bounds over compact domains",
        "Laplace transform Bromwich contour inversion with residue calculus poles",
        "Noether conservation laws from continuous variational action symmetries",
        "Gauss-Bonnet total curvature integrals over oriented closed surfaces",
        "Stirling factorial saddle-point asymptotics via steepest descent contours",
    ]
    for idx, domain in enumerate(distinct_domains):
        cue = "Wait, let me check " if idx >= 2 else ""
        step = f"{cue}stage {idx} treats {domain}."
        if idx == 0:
            step += r" \boxed{10}"
        ev = ortho_det.evaluate_step(step)
        step_validator.validate(ev.to_step_metrics_dict())
        assert ev.should_exit is False
        assert ev.metrics.consecutive_strikes == 0
    assert ortho_det.est_tokens_total >= 450

    # Ensure >= 1,200 tokens with orthogonal vectors and reflection cues still never exits.
    ortho_det_long = RevLimDetector(embedder=_OrthogonalEmbedder(dim=32))
    for idx in range(20):
        cue = "Wait, let me check " if idx >= 2 else ""
        step = (
            f"{cue}{distinct_domains[idx % len(distinct_domains)]}; "
            + " ".join(f"sym_{idx}_{j}" for j in range(55))
        )
        if idx == 0:
            step += r" \boxed{10}"
        ev = ortho_det_long.evaluate_step(step)
        step_validator.validate(ev.to_step_metrics_dict())
        assert ev.should_exit is False
        assert ev.metrics.consecutive_strikes == 0
    assert ortho_det_long.est_tokens_total >= 1400

    # 2) Realistic Tier-0 >1,400-token multi-topic math reasoning + late pivot -> NO false exit.
    emb = Embedder(offline_tier0=True)
    emb.preload(allow_network=False)
    det = RevLimDetector(embedder=emb)
    topics = [
        ("boundary value differential operator with alpha, beta, and gamma; initially "
         r"solving 2x + 6 = 14 gives x = 4 and \boxed{4} for the linear baseline."),
        ("Cauchy-Schwarz spectral norm bound across compact Sobolev manifolds and Hilbert "
         "inner products confirming bounded eigenvalues everywhere."),
        ("Wait, let us check Fourier decay rates for smooth periodic kernels along "
         "trigonometric frequency modes and Parseval energy conservation."),
        ("Combinatorial graph coloring using chromatic polynomials across planar bipartite "
         "subgraphs with Euler characteristic invariants."),
        ("Perhaps prime factorization modulo cyclotomic rings via Chinese remainder theorem "
         "and quadratic reciprocity residues holds cleanly."),
        ("Probabilistic martingale concentration bounds using Azuma-Hoeffding tail decay "
         "for sub-Gaussian increments along filtration horizons."),
        ("Convex conjugate Legendre transforms and Fenchel duality gaps across strictly "
         "convex coercive functionals on Banach spaces."),
        ("Symplectic Hamiltonian flow preservation under Liouville phase-space volume "
         "invariance for canonical coordinate charts."),
        ("Wait, let me check category-theoretic adjunctions between free monoids and "
         "forgetful functors preserving colimits cleanly."),
        ("Algebraic topology Mayer-Vietoris exact sequences computing Betti numbers of "
         "glued simplicial complexes over finite fields."),
        ("Numerical Runge-Kutta stability regions along the imaginary axis for stiff "
         "dissipative ordinary differential systems."),
        ("Information-theoretic Kraft-McMillan prefix coding bounds and Shannon source "
         "entropy convergence across stationary ergodic sources."),
        # Post-1,200-token genuine course correction with new entities & changed answer.
        ("Actually I noticed a new boundary coefficient 7/11 and matrix rank_9 = 53, "
         "giving updated result 53 and \\boxed{53} across the final manifold."),
        ("Stochastic Ito lemma drift corrections and Brownian quadratic variation rules "
         "completing the multi-part analytical verification."),
    ]
    for idx, body in enumerate(topics):
        ev = det.evaluate_step(f"Section {idx}: {body} " * 3)
        step_validator.validate(ev.to_step_metrics_dict())
        assert ev.should_exit is False, (
            f"Unexpected exit {ev.metrics.decision} at step {idx}, "
            f"tokens={ev.metrics.est_tokens_total}"
        )
    assert det.est_tokens_total >= 1400


def test_engine_paraphrased_low_jaccard_oscillation_converges() -> None:
    """Paraphrased A -> B -> A' -> B' oscillation with jaccard_max < 0.20 still exits."""
    _, step_validator = _load_step_metrics_validator()
    emb = Embedder(offline_tier0=True)
    emb.preload(allow_network=False)
    det = RevLimDetector(embedder=emb)

    steps = [
        (
            "First we analyze the linear relation 2x + 6 = 14 by isolating the unknown term: "
            "subtract six from both sides to obtain 2x = 8, divide both sides by two for x = 4, "
            "and check 2(4) + 6 = 14. Therefore, the answer is 4 and \\boxed{4} before review."
        ),
        (
            "Wait, let me double-check via direct substitution into 2x + 6 = 14 using x = 4: "
            "evaluating two times four yields eight, plus six equals fourteen, matching cleanly "
            "without any sign flip or arithmetic error across the left-hand expression."
        ),
        (
            "Hold on, let me verify via the scaled equation instead: dividing 2x + 6 = 14 by 2 "
            "gives x + 3 = 7, so subtracting three from seven confirms x = 4 satisfies our "
            "reduced relation cleanly and matches the earlier value."
        ),
        (
            "Let me check again by testing 4 inside the original formula 2x + 6 = 14: "
            "multiplying 4 by 2 gives 8 and adding 6 yields 14, so x = 4 holds consistently."
        ),
        (
            "Wait, perhaps I should re-verify the halved relation 2x + 6 = 14: cutting every term "
            "in half produces x + 3 = 7, and taking 3 away from 7 still yields x = 4."
        ),
        (
            "Let's verify once more: plugging 4 for x inside 2x + 6 = 14 makes 2 * 4 + 6 = 14 "
            "hold cleanly without any discrepancy in our earlier arithmetic."
        ),
        (
            "Hold on, inspecting 2x + 6 = 14 when scaled: dividing everything by two "
            "leads to x + 3 = 7, whereas dropping three brings back 4 for x."
        ),
        (
            "Wait, let me verify the direct equation 2x + 6 = 14 yet again: substituting "
            "four gives 2 * 4 = 8 and 8 + 6 = 14 without changing x = 4."
        ),
    ]

    decisions: list[StepDecision] = []
    jaccards: list[float] = []
    for step_text in steps:
        ev = det.evaluate_step(step_text)
        step_validator.validate(ev.to_step_metrics_dict())
        decisions.append(ev.metrics.decision)
        jaccards.append(ev.metrics.jaccard_max)
        if ev.should_exit:
            break

    assert max(jaccards) < 0.20
    assert StepDecision.STRIKE_RECORDED in decisions
    assert decisions[-1] == StepDecision.CONVERGED_EXIT


def test_schema_validates_all_six_decisions_and_rejects_extra_or_null_pca() -> None:
    """Draft202012Validator accepts all 6 StepDecision enums and rejects extra/null fields."""
    _, step_validator = _load_step_metrics_validator()
    emb = Embedder(offline_tier0=True)
    emb.preload(allow_network=False)

    seen_decisions: set[StepDecision] = set()
    sample_dict: dict[str, object] | None = None

    # 1) CONTINUE, STRIKE_RECORDED, CONVERGED_EXIT
    det1 = RevLimDetector(embedder=emb)
    for text in (
        r"Solve 2x + 6 = 14 -> 2x = 8 -> x = 4. The answer is 4 and \boxed{4}. " + ("word " * 55),
        "Wait, let me double-check 2x + 6 = 14 with x = 4: 2 * 4 = 8 and 8 + 6 = 14. " * 4,
        "Hold on, verify 2x + 6 = 14 with x = 4 again: 2 * 4 + 6 = 14 cleanly. " * 4,
        "Wait, double-check 2x + 6 = 14 for x = 4 once more: 8 + 6 = 14 holds. " * 4,
        "Hold on, re-verify 2x + 6 = 14 at x = 4 again: 2 * 4 + 6 = 14 holds. " * 4,
    ):
        ev = det1.evaluate_step(text)
        d = ev.to_step_metrics_dict()
        step_validator.validate(d)
        seen_decisions.add(ev.metrics.decision)
        sample_dict = d
        if ev.should_exit:
            break

    # 2) PIVOT_PROTECTED
    det2 = RevLimDetector(embedder=emb)
    det2.evaluate_step(r"Initial guess for x = 4 giving \boxed{4}. " + ("pad " * 40))
    ev_pivot = det2.evaluate_step(
        r"Wait, actually fraction 3/8 and constant 27 change x = 48 so \boxed{48}."
    )
    d_pivot = ev_pivot.to_step_metrics_dict()
    step_validator.validate(d_pivot)
    seen_decisions.add(ev_pivot.metrics.decision)

    # 3) LOOP_BREAKER_EXIT
    det3 = RevLimDetector(embedder=emb)
    for _ in range(25):
        ev_lb = det3.evaluate_step(
            "Wait, re-checking 2x + 6 = 14 with x = 4 gives 8 + 6 = 14 without concluding. " * 4
        )
        d_lb = ev_lb.to_step_metrics_dict()
        step_validator.validate(d_lb)
        seen_decisions.add(ev_lb.metrics.decision)
        if ev_lb.should_exit:
            break

    # 4) FAIL_OPEN
    det4 = RevLimDetector(embedder=emb)
    ev_fo = det4.evaluate_step("   ")
    d_fo = ev_fo.to_step_metrics_dict()
    step_validator.validate(d_fo)
    seen_decisions.add(ev_fo.metrics.decision)

    assert seen_decisions == set(StepDecision)
    assert sample_dict is not None

    # Reject unknown extra property (additionalProperties: false) and pca_2d: None.
    with pytest.raises(jsonschema.ValidationError):
        step_validator.validate({**sample_dict, "unexpected_metric": 1})
    with pytest.raises(jsonschema.ValidationError):
        step_validator.validate({**sample_dict, "pca_2d": None})

"""Regression tests for Stage 3A/3B fixes (grader, loop-breaker, config, cues)."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from revlim.bench.grader import extract_final_answer, grade_answer
from revlim.detector.embedder import Embedder
from revlim.detector.engine import DetectorConfig, RevLimDetector, StepDecision
from revlim.detector.lexical import has_provisional_answer_cue

BS = chr(92)
NL = chr(10)


def test_grader_latex_matrix_equivalence_and_mismatch() -> None:
    """LaTeX column, row, and 2x2 matrices match equivalent forms cleanly."""
    gap4 = BS + BS + "[4pt]"
    gap2 = BS + BS + "[2pt]"
    open_d = BS + "[" + BS + "boxed{" + BS + "begin{pmatrix}"
    close_d = BS + "end{pmatrix}}" + BS + "]"
    pred_col = (
        open_d
        + BS + "dfrac{16}{49}" + gap4
        + BS + "dfrac{48}{49}" + gap4
        + BS + "dfrac{24}{49}" + close_d
    )
    exp_col = (
        BS + "begin{pmatrix} 16/49 "
        + BS + BS + " 48/49 "
        + BS + BS + " 24/49 "
        + BS + "end{pmatrix}"
    )
    assert "[4pt]" in pred_col
    assert grade_answer(
        prediction_text=pred_col,
        expected_answer=exp_col,
        answer_type="auto",
    ).correct is True
    assert grade_answer(
        prediction_text=exp_col,
        expected_answer=exp_col,
        answer_type="auto",
    ).correct is True

    pred_2x2 = (
        BS + "boxed{" + BS + "begin{bmatrix}"
        + BS + "tfrac{1}{2} & 2 " + gap2 + " 3 & 4"
        + BS + "end{bmatrix}}"
    )
    exp_2x2 = (
        BS + "begin{bmatrix} 0.5 & 2 "
        + BS + BS + " 3 & 4 " + BS + "end{bmatrix}"
    )
    assert grade_answer(
        prediction_text=pred_2x2,
        expected_answer=exp_2x2,
        answer_type="auto",
    ).correct is True

    wrong_val = (
        BS + "boxed{" + BS + "begin{pmatrix}"
        + BS + "dfrac{15}{49}" + gap4
        + BS + "dfrac{48}{49}" + gap4
        + BS + "dfrac{24}{49}" + BS + "end{pmatrix}}"
    )
    assert grade_answer(
        prediction_text=wrong_val,
        expected_answer=exp_col,
        answer_type="auto",
    ).correct is False

    wrong_dim = (
        BS + "boxed{" + BS + "begin{pmatrix} 16/49 "
        + BS + BS + " 48/49 " + BS + "end{pmatrix}}"
    )
    assert grade_answer(
        prediction_text=wrong_dim,
        expected_answer=exp_col,
        answer_type="auto",
    ).correct is False


def test_grader_bare_symbolic_thousands_and_prose_rejection() -> None:
    """Concise bare math/LaTeX and thousands spacing grade; prose is None."""
    thin_thou = "1," + BS + "!200"
    for pred in (thin_thou, '1200', '1,200', BS + 'boxed{1200}'):
        assert grade_answer(
            prediction_text=pred,
            expected_answer=thin_thou,
            answer_type="auto",
        ).correct is True
    for expr in (
        "2x + 1",
        "[-3, 5)",
        BS + "frac{" + BS + "pi}{4}",
        "3 + 2i",
    ):
        assert grade_answer(
            prediction_text=expr,
            expected_answer=expr,
            answer_type="auto",
        ).correct is True
    for prose in (
        "Cannot compute 2 + 2 here",
        "I got 3x + 1 wrong today",
        "Error 404 - not found",
        "Unknown value?",
    ):
        assert extract_final_answer(prose, answer_type="auto") is None


def test_grader_multiple_choice_en_and_em_dash_extraction() -> None:
    """Inline multiple-choice lines with en-dash and em-dash extract cleanly."""
    em_line = "**(C) Saturn** " + chr(0x2014) + " most moons."
    en_line = "**(B) 2** " + chr(0x2013) + " only even prime."

    assert extract_final_answer(em_line, answer_type="multiple_choice") == "C"
    assert extract_final_answer(en_line, answer_type="multiple_choice") == "B"
    assert grade_answer(
        prediction_text=em_line,
        expected_answer="C",
        answer_type="multiple_choice",
    ).correct is True
    assert grade_answer(
        prediction_text=en_line,
        expected_answer="B",
        answer_type="multiple_choice",
    ).correct is True


def test_detector_config_chars_per_token_validation_and_scaling() -> None:
    """chars_per_token rejects invalid values and scales estimated tokens."""
    for bad in (0.0, -2.0, math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError, match="chars_per_token"):
            DetectorConfig(chars_per_token=bad)

    emb = Embedder(offline_tier0=True)
    emb.preload(allow_network=False)
    step = "Solving 2x + 6 = 14 gives x = 4; double-checking confirms 14=14."
    assert step == step.strip() and len(step) == 64

    d_default = RevLimDetector(
        config=DetectorConfig(chars_per_token=4.0),
        embedder=emb,
    )
    d_dense = RevLimDetector(
        config=DetectorConfig(chars_per_token=2.0),
        embedder=emb,
    )

    ev_default = d_default.evaluate_step(step)
    ev_dense = d_dense.evaluate_step(step)
    assert ev_dense.metrics.est_tokens_total == (
        2 * ev_default.metrics.est_tokens_total
    )


def test_pre_provisional_loop_breaker_requires_two_strong_steps() -> None:
    """Pre-provisional LOOP_BREAKER_EXIT needs 2 strong reflective steps."""
    emb = Embedder(offline_tier0=True)
    emb.preload(allow_network=False)
    cfg = DetectorConfig(loop_breaker_tokens=100, enable_pivot_protection=False)

    det_prod = RevLimDetector(config=cfg, embedder=emb)
    last_tokens = 0
    for idx in range(7):
        step = (
            f"Step {idx}: computing intermediate term a_{idx} = {idx * 7 + 3} "
            f"and updating running total s_{idx} = {idx * 11 + 5} cleanly."
        )
        ev = det_prod.evaluate_step(step)
        last_tokens = ev.metrics.est_tokens_total
        assert ev.metrics.decision != StepDecision.LOOP_BREAKER_EXIT
        assert ev.should_exit is False
    assert last_tokens >= 100

    loop_step = (
        "Wait, let me double-check the intermediate structure carefully. "
        "Considering 2x + 6 = 14 with x = 4 gives 2*4 + 6 = 14 again. "
        "Hold on, let me re-check this intermediate calculation first. "
        "Let me check again whether 8 + 6 = 14 holds on each pass."
    )
    reset_step = (
        "Switching to an unrelated triangle lemma with sides 5, 12, and 13 "
        "where 25 + 144 = 169 confirms a right triangle by Pythagoras."
    )
    assert has_provisional_answer_cue(loop_step) is False
    assert has_provisional_answer_cue(reset_step) is False

    det_loop = RevLimDetector(config=cfg, embedder=emb)
    ev0 = det_loop.evaluate_step(loop_step)
    assert ev0.metrics.est_tokens_total < 100
    assert ev0.should_exit is False

    ev1 = det_loop.evaluate_step(loop_step)
    assert ev1.metrics.est_tokens_total >= 100
    assert ev1.metrics.decision != StepDecision.LOOP_BREAKER_EXIT
    assert ev1.should_exit is False

    ev2 = det_loop.evaluate_step(reset_step)
    assert ev2.metrics.decision != StepDecision.LOOP_BREAKER_EXIT

    ev3 = det_loop.evaluate_step(loop_step)
    assert ev3.metrics.decision != StepDecision.LOOP_BREAKER_EXIT
    assert ev3.should_exit is False

    ev4 = det_loop.evaluate_step(loop_step)
    assert ev4.metrics.decision == StepDecision.LOOP_BREAKER_EXIT
    assert ev4.should_exit is True


def test_engine_pivot_protection_flag_can_be_disabled() -> None:
    """Setting enable_pivot_protection=False suppresses PIVOT_PROTECTED."""
    emb = Embedder(offline_tier0=True)
    emb.preload(allow_network=False)
    det = RevLimDetector(
        config=DetectorConfig(enable_pivot_protection=False),
        embedder=emb,
    )
    steps = [
        (
            "Solving 2x + 6 = 14 gives 2x = 8 so x = 4 and "
            + BS + "boxed{4}. Confirming 2 * 4 + 6 = 14 before wrapping up."
        ),
        (
            "Wait, let me double-check 2x + 6 = 14 using x = 4: 2 * 4 + 6 = 14. "
            "Hold on, checking every arithmetic step again for x = 4."
        ),
        (
            "Actually, I misread the constant term: the equation is 3y - 9 = 27, "
            "so 3y = 36, y = 12, and " + BS + "boxed{12} instead of 4."
        ),
    ]
    decisions = [det.evaluate_step(s).metrics.decision for s in steps]
    assert StepDecision.PIVOT_PROTECTED not in decisions


def test_lexical_provisional_answer_fast_guard_coverage() -> None:
    """Provisional cue detector covers boxed, code fence, and conclusions."""
    positives = [
        "Therefore, we obtain " + BS + "boxed{42}.",
        "Final code:" + NL + "```python" + NL + "print(42)" + NL + "```",
        "Therefore, the answer is 42.",
        "Thus the final result is 7.",
        "Therefore, the final value is 12.",
        "Hence the value is 12.",
        "In conclusion, the final answer is 5.",
        "The final answer is 42.",
    ]
    for txt in positives:
        assert has_provisional_answer_cue(txt) is True, f"Missed cue: {txt}"

    negatives = [
        "Wait, let me examine 2x + 6 = 14 carefully before deciding.",
        "Checking intermediate term k = 9 and s = 14 without wrapping up.",
    ]
    for txt in negatives:
        assert has_provisional_answer_cue(txt) is False, f"False cue: {txt}"


def test_app_startup_warmup_four_steps() -> None:
    """Proxy startup runs a 4-step detector warmup and evaluates cleanly."""
    app_src = (
        Path(__file__).resolve().parents[1] / "revlim" / "proxy" / "app.py"
    ).read_text(encoding="utf-8-sig")
    assert "for w_idx in range(4):" in app_src

    emb = Embedder(offline_tier0=True)
    emb.preload(allow_network=False)
    det = RevLimDetector(embedder=emb)
    for w_idx in range(4):
        ev = det.evaluate_step(
            f"Warmup step {w_idx}: solving x + {w_idx} = 5 so x = {5 - w_idx}."
        )
        assert ev.metrics.decision != StepDecision.FAIL_OPEN
        assert ev.metrics.eval_ms >= 0.0

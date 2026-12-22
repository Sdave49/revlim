"""Milestone 2 adversarial tests for Layer 1 upgrades."""

from __future__ import annotations

import json
import math
import statistics
import time
from pathlib import Path

import pytest

from revlim.core.pricing import PricingCatalog
from revlim.detector import (
    BreakEvenConfig,
    BreakEvenInput,
    CalibrationConfig,
    DetectorConfig,
    Embedder,
    OutputGuard,
    OutputLoopKind,
    RevLimDetector,
    TokenCalibrator,
    evaluate_call2_breakeven,
)


def test_calibration_ema_convergence_outliers_and_persistence(
    tmp_path: Path,
) -> None:
    cal = TokenCalibrator(CalibrationConfig(default_cpt=4.0, max_models=2))
    model = "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free"

    # Cold start returns default 4.0
    assert cal.effective_chars_per_token(model) == 4.0

    # Reject short noise, bool, invalid types, and absurd ratios
    assert cal.observe_reasoning_ratio(
        model, reasoning_chars=20, reasoning_tokens=5
    ) is False
    assert cal.observe_reasoning_ratio(
        model, reasoning_chars=True, reasoning_tokens=50
    ) is False
    assert cal.observe_reasoning_ratio(
        model, reasoning_chars=200, reasoning_tokens=2000
    ) is False
    assert cal.observe_reasoning_ratio(
        model, reasoning_chars=8000, reasoning_tokens=25
    ) is False
    assert cal.get(model).reasoning_samples == 0

    # Real Nemotron-like ratio (~2.67 chars/tok) converges rapidly
    for _ in range(4):
        assert cal.observe_reasoning_ratio(
            model, reasoning_chars=2670, reasoning_tokens=1000
        ) is True
    snap = cal.get(model)
    assert snap.reasoning_samples == 4
    assert abs(snap.reasoning_cpt - 2.67) < 0.25
    assert cal.estimate_tokens(model, 2670) > 850

    # Content ratio tracks independently
    assert cal.observe_content_ratio(
        model, content_chars=400, content_tokens=100
    ) is True
    assert math.isclose(
        cal.effective_chars_per_token(model, kind="content"), 4.0, rel_tol=1e-6
    )

    # Latency + throughput EMA
    assert cal.observe_latency(
        model, ttft_ms=1200.0, output_tokens=200, generation_ms=2000.0
    ) is True
    assert cal.get(model).ttft_ms > 650.0
    assert cal.get(model).tokens_per_sec > 45.0

    # Save & reload roundtrip (atomic JSON write)
    cal_file = tmp_path / "cal.json"
    cal.save_json(cal_file)
    cal2 = TokenCalibrator(CalibrationConfig(max_models=2))
    assert cal2.load_json(cal_file) == 1
    assert math.isclose(
        cal2.effective_chars_per_token(model),
        cal.effective_chars_per_token(model),
        rel_tol=1e-3,
    )

    # Bounded LRU eviction keeps max_models=2
    cal2.observe_reasoning_ratio("m2", reasoning_chars=300, reasoning_tokens=100)
    cal2.observe_reasoning_ratio("m3", reasoning_chars=300, reasoning_tokens=100)
    assert len(cal2.to_dict()) == 2
    assert model not in cal2.to_dict()

    with pytest.raises(ValueError, match="default_cpt"):
        CalibrationConfig(default_cpt=math.nan)


def test_breakeven_gate_cost_cache_free_and_inplace_paths() -> None:
    cat = PricingCatalog()

    # 1. Uncached 25K coding prompt with tiny 300-tok remaining loop -> BLOCK
    neg = evaluate_call2_breakeven(
        BreakEvenInput(
            model="claude-sonnet-4-6",
            prompt_tokens=25_000,
            prefix_reasoning_tokens=800,
            expected_remaining_loop_tokens=300,
            prompt_cached=False,
        ),
        pricing=cat,
    )
    assert neg.allow is False
    assert neg.cost_ok is False
    assert neg.net_saved_usd < 0.0
    assert neg.reason in ("negative_cost_roi", "negative_cost_and_latency_roi")

    # 2. Same 25K prompt WITH cache hit and 2K runaway loop -> APPROVE
    pos = evaluate_call2_breakeven(
        BreakEvenInput(
            model="claude-sonnet-4-6",
            prompt_tokens=25_000,
            prefix_reasoning_tokens=800,
            expected_remaining_loop_tokens=2_000,
            prompt_cached=True,
        ),
        pricing=cat,
    )
    assert pos.allow is True
    assert pos.cost_ok is True and pos.latency_ok is True
    assert pos.net_saved_usd > 0.0
    assert pos.reason == "positive_roi_approved"

    # 3. Free model skips cost failure, relies on latency ROI
    free_ok = evaluate_call2_breakeven(
        BreakEvenInput(
            model="nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
            prompt_tokens=10_000,
            prefix_reasoning_tokens=1_200,
            expected_remaining_loop_tokens=900,
            ema_ttft_ms=1200.0,
            ema_tokens_per_sec=45.0,
        ),
        pricing=cat,
    )
    assert free_ok.allow is True
    assert free_ok.reason == "free_model_latency_approved"

    free_slow = evaluate_call2_breakeven(
        BreakEvenInput(
            model="nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
            prompt_tokens=10_000,
            prefix_reasoning_tokens=500,
            expected_remaining_loop_tokens=250,
            ema_ttft_ms=3000.0,
            ema_tokens_per_sec=120.0,
        ),
        pricing=cat,
    )
    assert free_slow.allow is False
    assert free_slow.reason == "negative_latency_roi"

    # 4. Local in-place </think> skips Call-2 prefill cost and RTT
    inplace = evaluate_call2_breakeven(
        BreakEvenInput(
            model="ollama/qwen3:14b",
            prompt_tokens=40_000,
            prefix_reasoning_tokens=2_000,
            expected_remaining_loop_tokens=250,
            supports_inplace_close=True,
        ),
        pricing=cat,
    )
    assert inplace.allow is True
    assert inplace.call2_overhead_usd == 0.0
    assert inplace.reason == "inplace_close_approved"

    # 5. Tiny tail always blocked
    short = evaluate_call2_breakeven(
        BreakEvenInput(
            model="ollama/qwen3:14b",
            prompt_tokens=100,
            prefix_reasoning_tokens=100,
            expected_remaining_loop_tokens=80,
            supports_inplace_close=True,
        ),
        pricing=cat,
    )
    assert short.allow is False
    assert short.reason == "tail_too_short"

    with pytest.raises(ValueError, match="cost_safety_margin"):
        BreakEvenConfig(cost_safety_margin=0.9)


def test_output_guard_detects_all_four_loop_modes() -> None:
    guard = OutputGuard()

    # Mode 1: Exact char cycle streamed in small deltas
    phrase = "I understand your concern. "
    hit_char = None
    stream_txt = phrase * 14
    for i in range(0, len(stream_txt), 12):
        ev = guard.feed(stream_txt[i : i + 12])
        if ev.should_stop:
            hit_char = ev
            break
    assert hit_char is not None
    assert hit_char.reason == OutputLoopKind.EXACT_CHAR_CYCLE

    # Mode 2: Multi-line periodic cycle (2-line table spam)
    guard.reset()
    row_pair = (
        "| Service Alpha | status=OK | latency=12ms |\n"
        "| Service Beta  | status=OK | latency=18ms |\n"
    )
    hit_line = None
    for _ in range(5):
        ev = guard.feed(row_pair)
        if ev.should_stop:
            hit_line = ev
            break
    assert hit_line is not None
    assert hit_line.reason == OutputLoopKind.DUPLICATE_LINE_LOOP

    # Mode 3: Repeated paragraph separated by a different paragraph
    guard.reset()
    para_a = (
        "The configuration file looks completely valid after checking every "
        "field and restarting the local worker daemon twice cleanly.\n\n"
    )
    para_b = (
        "Let us now inspect another unrelated module inside the telemetry "
        "pipeline before trying the integration script again.\n\n"
    )
    hit_para = None
    for chunk in (para_a, para_b, para_a, para_b, para_a):
        ev = guard.feed(chunk)
        if ev.should_stop:
            hit_para = ev
            break
    assert hit_para is not None
    assert hit_para.reason == OutputLoopKind.PARAGRAPH_LOOP

    # Mode 4: Drifting 5-gram shingle saturation on one long paragraph
    guard.reset()
    tags = [
        "one", "two", "three", "one", "four", "two",
        "five", "one", "six", "three", "two", "four",
    ]
    base = (
        "The final verification result indicates the exact same status value "
        "should be returned for checking case "
    )
    blob = " ".join(f"{base}{t}." for t in tags * 2)
    ev_soup = guard.feed(blob)
    assert ev_soup.should_stop is True
    assert ev_soup.reason == OutputLoopKind.NGRAM_SHINGLE_SATURATION


def test_output_guard_spares_tables_dividers_and_split_code_fences() -> None:
    guard = OutputGuard()

    # Large metrics table with unique rows + separators
    table = [
        "| Model | Tok/s | P50 ms | Savings |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for i in range(30):
        row = f"| model-variant-{i:02d} | {40 + i} | {0.4 + i * 0.02:.2f} | {i}% |"
        table.append(row)
    table.append("-" * 120)
    ev_t = guard.feed("\n".join(table) + "\n")
    assert ev_t.should_stop is False

    # Split triple-backtick code fence across deltas with repetitive test stubs
    guard.feed("Here are the tests:\n\n``")
    ev_open = guard.feed("`python\n")
    assert guard.in_code_fence is True
    assert ev_open.should_stop is False
    for i in range(10):
        ev_c = guard.feed(
            f"def test_case_{i:02d}():\n"
            f"    val = compute_step({i})\n"
            "    return None\n\n"
        )
        assert ev_c.should_stop is False
    guard.feed("```\nDone.\n")
    assert guard.in_code_fence is False


def test_layer1_latency_bounds_and_v011_detector_coexistence() -> None:
    guard = OutputGuard()
    cal = TokenCalibrator()
    cat = PricingCatalog()
    timings_ms: list[float] = []

    for i in range(500):
        t0 = time.perf_counter()
        guard.feed(f"Unique prose update number {i} describing step details. ")
        cal.observe_reasoning_ratio(
            "m-bench", reasoning_chars=2600 + (i % 90), reasoning_tokens=1000
        )
        evaluate_call2_breakeven(
            BreakEvenInput(
                model="claude-sonnet-4-6",
                prompt_tokens=4000,
                prefix_reasoning_tokens=600,
                expected_remaining_loop_tokens=1200,
                prompt_cached=True,
                ema_ttft_ms=cal.get("m-bench").ttft_ms,
                ema_tokens_per_sec=cal.get("m-bench").tokens_per_sec,
            ),
            pricing=cat,
        )
        timings_ms.append((time.perf_counter() - t0) * 1000.0)

    med_ms = statistics.median(timings_ms)
    assert med_ms < 1.0, f"Layer 1 median latency too high: {med_ms:.3f} ms"
    assert guard.tail_length <= 3200

    # Confirm v0.1.1 detector exports and runtime still work cleanly
    emb = Embedder(offline_tier0=True)
    emb.preload(allow_network=False)
    det = RevLimDetector(embedder=emb, config=DetectorConfig())
    ev = det.evaluate_step("Solving x + 2 = 5 yields x = 3.")
    assert ev.should_exit is False
    assert json.dumps(cal.to_dict()).startswith("{")

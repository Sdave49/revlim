from __future__ import annotations

import importlib
import types

import pytest

from revlim.core.usage import (
    UsageProvenance,
    aggregate_logical_usage,
    compute_attempt_cost_usd,
    compute_net_economic_delta,
    estimate_handoff_breakeven,
    extract_attempt_usage,
)
from revlim.detector.embedder import Embedder, EmbedderLoadError
from revlim.proxy.adapters import _merge_usage


def test_merge_usage_sums_call1_and_call2_prompt_and_cached_tokens() -> None:
    c1 = {
        "prompt_tokens": 1200,
        "completion_tokens": 300,
        "prompt_tokens_details": {"cached_tokens": 400},
        "completion_tokens_details": {"reasoning_tokens": 250},
    }
    c2 = {
        "prompt_tokens": 1520,
        "completion_tokens": 40,
        "prompt_tokens_details": {"cached_tokens": 900},
        "completion_tokens_details": {"reasoning_tokens": 10},
    }
    merged = _merge_usage(c1, c2, est_call1_reasoning_tokens=999)
    assert merged is not None
    assert merged["prompt_tokens"] == 2720
    assert merged["completion_tokens"] == 340
    assert merged["total_tokens"] == 3060
    assert merged["prompt_tokens_details"]["cached_tokens"] == 1300
    assert merged["completion_tokens_details"]["reasoning_tokens"] == 260


def test_merge_usage_includes_retries_and_aborted_call1_estimate() -> None:
    c2 = {"prompt_tokens": 500, "completion_tokens": 25}
    r1 = {"prompt_tokens": 100, "completion_tokens": 12}
    ledger = aggregate_logical_usage(
        None,
        c2,
        retries=(r1,),
        est_call1_reasoning_tokens=180,
        call1_aborted=True,
    )
    assert ledger.prompt_tokens_total == 600
    assert ledger.completion_tokens_total == 217
    assert ledger.total_billed_tokens == 817
    assert ledger.retry_count == 1
    assert ledger.retry_tokens_total == 112
    assert ledger.has_estimated_values is True
    assert ledger.prompt_provenance == UsageProvenance.PARTIAL_MISSING
    assert ledger.completion_provenance == UsageProvenance.PARTIAL_ESTIMATED
    assert ledger.attempts[0].completion_provenance == UsageProvenance.ESTIMATED_ABORTED_STREAM
    assert ledger.attempts[0].estimation_method == "ceil_chars_div_4"

    merged = _merge_usage(None, c2, est_call1_reasoning_tokens=180, retries=(r1,))
    assert merged is not None
    assert merged["total_tokens"] == 817


def test_merge_usage_none_when_all_missing_and_rejects_booleans() -> None:
    assert _merge_usage(None, None, est_call1_reasoning_tokens=0) is None
    att = extract_attempt_usage(
        "call_1",
        {"prompt_tokens": True, "completion_tokens": False},
    )
    assert att.prompt_tokens == 0
    assert att.completion_tokens == 0
    assert att.prompt_provenance == UsageProvenance.MISSING
    assert att.completion_provenance == UsageProvenance.MISSING


def test_anthropic_usage_includes_cache_read_and_write_without_double_charge() -> None:
    att = extract_attempt_usage(
        "call_1",
        {
            "input_tokens": 200,
            "cache_read_input_tokens": 800,
            "cache_creation_input_tokens": 100,
            "output_tokens": 50,
        },
    )
    assert att.prompt_tokens == 1100
    assert att.cached_input_tokens == 800
    assert att.cache_write_tokens == 100
    cost = compute_attempt_cost_usd(
        att,
        input_price_per_m=3.0,
        cached_input_price_per_m=0.3,
        cache_write_price_per_m=3.75,
        output_price_per_m=15.0,
    )
    # (200*3 + 800*0.3 + 100*3.75 + 50*15) / 1e6 = 1965 / 1e6
    assert abs(cost - 0.001965) < 1e-12


def test_net_economic_delta_surfaces_losses_honestly() -> None:
    loss = compute_net_economic_delta(
        baseline_tokens=1500,
        revlim_tokens=2200,
        baseline_cost_usd=0.012,
        revlim_cost_usd=0.018,
        baseline_latency_ms=3000.0,
        revlim_latency_ms=4200.0,
        price_snapshot_id="test-2026-12",
        price_snapshot_date="2026-12-23",
    )
    assert loss.verdict == "net_loss"
    assert loss.recommendation == "stay_in_observe"
    assert loss.net_token_saved == -700
    assert loss.net_cost_saved_usd is not None and loss.net_cost_saved_usd < 0
    assert loss.net_latency_saved_ms == -1200.0

    win = compute_net_economic_delta(
        baseline_tokens=4000,
        revlim_tokens=2000,
        baseline_cost_usd=0.04,
        revlim_cost_usd=0.02,
        baseline_latency_ms=5000.0,
        revlim_latency_ms=3200.0,
    )
    assert win.verdict == "net_savings"
    assert win.recommendation == "eligible_for_eval"
    assert win.net_cost_savings_pct == 50.0


def test_handoff_breakeven_gate_blocks_long_prompt_short_reasoning() -> None:
    bad = estimate_handoff_breakeven(
        prompt_tokens=20000,
        retained_reasoning_tokens=400,
        est_remaining_reasoning_tokens=200,
        est_call2_output_tokens=60,
        input_price_per_m=3.0,
        output_price_per_m=15.0,
        assumed_cache_hit_ratio=0.0,
    )
    assert bad.worth_intervening is False
    assert bad.reason == "call2_prefill_exceeds_saved_cost"

    good = estimate_handoff_breakeven(
        prompt_tokens=200,
        retained_reasoning_tokens=200,
        est_remaining_reasoning_tokens=1800,
        est_call2_output_tokens=50,
        input_price_per_m=1.0,
        output_price_per_m=10.0,
    )
    assert good.worth_intervening is True
    assert good.reason == "predicted_cost_positive"


def test_embedder_auto_fallback_is_explicit_and_semantic_fails_loud(monkeypatch) -> None:
    orig_import = importlib.import_module

    def _missing_model2vec(name: str, package: str | None = None):
        if name == "model2vec":
            raise ImportError("No module named 'model2vec'")
        return orig_import(name, package)

    monkeypatch.setattr(importlib, "import_module", _missing_model2vec)

    auto_emb = Embedder(offline_tier0=False, backend_preference="auto")
    assert auto_emb.preload(allow_network=False) == "tier0"
    st = auto_emb.status()
    assert st["load_status"] == "fallback_tier0"
    assert st["fallback_reason"] is not None
    assert "model2vec_not_installed" in st["fallback_reason"]

    sem_emb = Embedder(offline_tier0=False, backend_preference="semantic")
    with pytest.raises(EmbedderLoadError, match=r"revlim\[semantic\]"):
        sem_emb.preload(allow_network=False)
    assert sem_emb.load_status == "failed"
    # Second preload call must still fail loudly instead of silently returning tier0.
    with pytest.raises(EmbedderLoadError):
        sem_emb.preload(allow_network=False)


def test_embedder_semantic_rejects_offline_tier0_and_loads_mock_model(monkeypatch) -> None:
    sem_offline = Embedder(offline_tier0=True, backend_preference="semantic")
    with pytest.raises(EmbedderLoadError, match="offline_tier0"):
        sem_offline.preload()

    t0 = Embedder(backend_preference="tier0")
    assert t0.preload() == "tier0"
    assert t0.load_status == "tier0_requested"
    assert t0.fallback_reason is None

    seen_kwargs: dict[str, object] = {}

    class _FakeStaticModel:
        dim = 128

        @classmethod
        def from_pretrained(cls, model_name: str, **kwargs: object) -> _FakeStaticModel:
            seen_kwargs["model_name"] = model_name
            seen_kwargs.update(kwargs)
            return cls()

        def encode(self, text: str) -> list[float]:
            return [1.0] * 128

    fake_mod = types.SimpleNamespace(StaticModel=_FakeStaticModel)
    orig_import = importlib.import_module

    def _fake_import(name: str, package: str | None = None):
        if name == "model2vec":
            return fake_mod
        return orig_import(name, package)

    monkeypatch.setattr(importlib, "import_module", _fake_import)
    monkeypatch.setattr(importlib.metadata, "version", lambda _pkg: "0.9.9-test")

    emb = Embedder(offline_tier0=False, backend_preference="semantic")
    assert emb.preload(allow_network=False) == "model2vec"
    assert seen_kwargs.get("local_files_only") is True
    st = emb.status()
    assert st["active_backend"] == "model2vec"
    assert st["active_dim"] == 128
    assert st["model_version"] == "0.9.9-test"
    assert st["load_status"] == "loaded"
    assert st["fallback_reason"] is None


def test_doctor_reports_embedder_fallback_and_semantic_errors(monkeypatch) -> None:
    from revlim.cli import collect_doctor_report, format_doctor_text

    orig_import = importlib.import_module

    def _missing_model2vec(name: str, package: str | None = None):
        if name == "model2vec":
            raise ImportError("No module named 'model2vec'")
        return orig_import(name, package)

    monkeypatch.setattr(importlib, "import_module", _missing_model2vec)

    # 1. Default auto mode discloses Tier-0 fallback without crashing doctor.
    monkeypatch.delenv("REVLIM_EMBEDDER", raising=False)
    monkeypatch.setenv("REVLIM_OFFLINE_TIER0", "0")
    r_auto = collect_doctor_report()
    assert r_auto["embedder_ok"] is True
    assert r_auto["embedder_backend"] == "tier0"
    assert r_auto["embedder_status"]["load_status"] == "fallback_tier0"
    assert "model2vec_not_installed" in (r_auto["embedder_status"]["fallback_reason"] or "")
    t_auto = format_doctor_text(r_auto)
    assert "Embedder backend: tier0" in t_auto
    assert "fallback_tier0" in t_auto

    # 2. Explicit tier0 mode reports tier0_requested with no fallback reason.
    monkeypatch.setenv("REVLIM_EMBEDDER", "tier0")
    r_t0 = collect_doctor_report()
    assert r_t0["embedder_ok"] is True
    assert r_t0["embedder_status"]["load_status"] == "tier0_requested"
    assert r_t0["embedder_status"]["fallback_reason"] is None

    # 3. Explicit semantic mode without model2vec marks doctor status=error with install hint.
    monkeypatch.setenv("REVLIM_EMBEDDER", "semantic")
    r_sem = collect_doctor_report()
    assert r_sem["embedder_ok"] is False
    assert r_sem["status"] == "error"
    assert r_sem["embedder_backend"] == "none"
    assert r_sem["embedder_status"]["load_status"] == "failed"
    assert "revlim[semantic]" in (r_sem["embedder_error"] or "")
    assert "Embedder error:" in format_doctor_text(r_sem)

    # 4. Explicit semantic + offline_tier0 fails loudly instead of silently downgrading.
    monkeypatch.setenv("REVLIM_OFFLINE_TIER0", "1")
    r_conflict = collect_doctor_report()
    assert r_conflict["embedder_ok"] is False
    assert r_conflict["status"] == "error"
    assert "offline_tier0" in (r_conflict["embedder_error"] or "")

    # 5. Invalid REVLIM_EMBEDDER value reports invalid_config cleanly without traceback.
    monkeypatch.setenv("REVLIM_EMBEDDER", "bogus_backend")
    monkeypatch.setenv("REVLIM_OFFLINE_TIER0", "0")
    r_bad = collect_doctor_report()
    assert r_bad["embedder_ok"] is False
    assert r_bad["status"] == "error"
    assert r_bad["embedder_status"]["load_status"] == "invalid_config"


def test_telemetry_schema_v2_uses_identifier_novelty_ratio() -> None:
    import json
    from pathlib import Path

    from revlim.detector.engine import build_fail_open_metrics
    from revlim.proxy.telemetry import SCHEMA_VERSION

    assert SCHEMA_VERSION == "2.0.0"
    schema_p = Path(__file__).resolve().parents[2] / "docs" / "TELEMETRY_SCHEMA.json"
    raw = schema_p.read_text(encoding="utf-8")
    assert "ner_ratio" not in raw
    schema = json.loads(raw)
    assert schema["properties"]["schema_version"]["const"] == "2.0.0"
    step_req = schema["$defs"]["step_metrics"]["required"]
    assert "identifier_novelty_ratio" in step_req

    m = build_fail_open_metrics(
        step_index=0,
        char_count=10,
        est_tokens_total=3,
        eval_ms=0.1,
    ).to_dict()
    assert "identifier_novelty_ratio" in m
    assert "ner_ratio" not in m


def test_settings_embedder_normalization_and_aborted_merge_flag() -> None:
    from pydantic import ValidationError

    from revlim.config import RevLimSettings

    s = RevLimSettings(offline_tier0=True, embedder="model2vec")  # type: ignore[arg-type]
    assert s.embedder == "semantic"

    with pytest.raises(ValidationError):
        RevLimSettings(offline_tier0=True, embedder="invalid_backend")  # type: ignore[arg-type]

    merged = _merge_usage(
        None,
        {"prompt_tokens": 120, "completion_tokens": 15},
        est_call1_reasoning_tokens=80,
        call1_aborted=True,
    )
    assert merged is not None
    assert merged["prompt_tokens"] == 120
    assert merged["completion_tokens"] == 95
    assert merged["total_tokens"] == 215


@pytest.mark.anyio
async def test_offline_bench_exposes_per_call_ledger_and_honest_net_billed_delta(
    tmp_path,
) -> None:
    import json
    from pathlib import Path

    from revlim.bench.runner import run_benchmark, verify_recorded_artifacts
    from revlim.bench.schema import BenchmarkItem, BenchmarkRunConfig

    repo_root = Path(__file__).resolve().parents[2]
    fixture_path = repo_root / "benchmark" / "fixtures" / "offline_suite.jsonl"
    subset = [
        BenchmarkItem.model_validate(json.loads(ln))
        for ln in fixture_path.read_text(encoding="utf-8").splitlines()[:4]
        if ln.strip()
    ]
    out_dir = tmp_path / "p1_ledger_check"
    summary = await run_benchmark(
        BenchmarkRunConfig(
            run_id="p1-ledger",
            mode="offline",
            suite="offline_core",
            output_dir=out_dir,
            arms=["observe_baseline", "revlim_active"],
            offline_tier0=True,
        ),
        items_override=subset,
    )
    assert verify_recorded_artifacts(out_dir, repo_root=repo_root).valid is True

    rows = [
        json.loads(ln)
        for ln in (out_dir / "items.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    obs_rows = [r for r in rows if r["arm"] == "observe_baseline"]
    act_rows = [r for r in rows if r["arm"] == "revlim_active"]

    assert all(r["usage_provenance"] == "provider_exact" for r in obs_rows)
    assert all(r["exact_usage_reasoning_tokens"] > 0 for r in obs_rows)

    intervened_act = [r for r in act_rows if r["intervened"]]
    assert len(intervened_act) >= 1
    for r in intervened_act:
        assert r["usage_provenance"] == "partial_estimated"
        assert r["exact_usage_reasoning_tokens"] == 0
        assert r["est_reasoning_tokens"] > 0
        assert r["reasoning_estimation_method"] == "ceil_chars_div_4"
        ledger = r["usage_ledger"]
        assert ledger is not None
        stages = [a["stage"] for a in ledger["attempts"]]
        assert stages == ["call_1", "call_2"]
        assert ledger["has_estimated_values"] is True
        assert ledger["total_billed_tokens"] == r["total_billed_tokens"]

    act_stats = summary.arms["revlim_active"]
    assert act_stats["mean_total_billed_tokens"] > 0
    assert act_stats["net_economic_verdict"] in ("net_savings", "net_loss", "break_even")

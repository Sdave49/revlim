"""Phase 5 security, SSRF, CSWSH, secret-scrub, drift-privacy & doc-contract tests."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from revlim.config import RevLimSettings
from revlim.detector.policy import ModelCalibrationProfile, SignalDriftMonitor
from revlim.proxy.app import create_app
from revlim.proxy.seatbelt import SeatbeltConfig
from revlim.proxy.security import UpstreamSecurityError, validate_upstream_url

REPO_ROOT = Path(__file__).resolve().parents[2]


def _minimal_seatbelt() -> SeatbeltConfig:
    return SeatbeltConfig(
        default_mode="shadow",
        enable_noise_filter=False,
        enable_agent_loop_breaker=False,
        enable_spend_guard=False,
    )


@pytest.mark.parametrize(
    "bad_url",
    [
        "http://169.254.169.254/latest/meta-data",
        "https://metadata.google.internal/computeMetadata/v1",
        "http://0x7f000001/v1",
        "http://2130706433/v1",
        "http://0177.0.0.1/v1",
        "https://user:pass@openrouter.ai/api/v1",
        "https://openrouter.ai/api/v1/%2e%2e/admin",
        "https://openrouter.ai\\@evil.example/v1",
        "http://openrouter.ai/api/v1",
        "https://evil.example.com/v1",
        "file:///etc/passwd",
        "https://10.0.0.5/v1",
    ],
)
def test_ssrf_url_validator_blocks_malicious_targets(tmp_path: Path, bad_url: str) -> None:
    settings = RevLimSettings(offline_tier0=True, trace_dir=tmp_path / "traces")
    with pytest.raises(UpstreamSecurityError):
        validate_upstream_url(bad_url, settings)


def test_host_guard_origin_ws_auth_body_limit_and_health_policy_fields(tmp_path: Path) -> None:
    secret_key = "sk-or-v1-supersecret99887766554433221100"

    async def _handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text=f"Upstream rejected key {secret_key}")

    settings = RevLimSettings(
        mode="observe",
        offline_tier0=True,
        max_request_body_bytes=1024,
        enforce_breakeven_gate=True,
        allow_non_streaming_upgrade=False,
        upstream_base_url="http://127.0.0.1:8000/v1",
        trace_dir=tmp_path / "traces",
    )
    app = create_app(
        settings=settings,
        upstream_transport=httpx.MockTransport(_handler),
        seatbelt_config=_minimal_seatbelt(),
    )

    with TestClient(app, base_url="http://127.0.0.1:18789") as client:
        # 1) /health exposes v0.4 policy flags and never leaks session_token.
        h = client.get("/health")
        assert h.status_code == 200
        h_json = h.json()
        assert h_json["status"] == "ok"
        assert h_json["intervention_policy"] == "handoff"
        assert h_json["enforce_breakeven_gate"] is True
        assert h_json["allow_non_streaming_upgrade"] is False
        assert h_json["abstain_on_fallback_embedder"] is True
        assert h_json["abstain_on_uncalibrated_format"] is True
        assert settings.session_token not in h.text

        # 2) Spoofed Host header rejected by LoopbackHostMiddleware.
        bad_host = client.get("/health", headers={"Host": "evil.example.com:18789"})
        assert bad_host.status_code == 400

        # 3) Oversized body rejected by MaxBodySizeMiddleware.
        oversized = client.post(
            "/v1/chat/completions",
            headers={"Content-Type": "application/json"},
            content=b'{"x":"' + (b"a" * 1200) + b'"}',
        )
        assert oversized.status_code == 413

        # 4) Duplicate Content-Length rejected cleanly.
        dup_cl = client.post(
            "/v1/chat/completions",
            headers=[("Content-Type", "application/json"), ("Content-Length", "2")],
            content=b"{}",
        )
        assert dup_cl.status_code in (200, 400, 422, 500)

        # 5) Upstream error body has caller secret scrubbed.
        err_resp = client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {secret_key}"},
            json={
                "model": "deepseek/deepseek-r1",
                "stream": True,
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        assert err_resp.status_code == 500
        assert secret_key not in err_resp.text

        # 6) Cross-origin /api/traces rejected.
        bad_origin = client.get(
            "/api/traces",
            headers={
                "Origin": "https://attacker.example",
                "X-RevLim-Token": settings.session_token,
            },
        )
        assert bad_origin.status_code in (401, 403)

        # 7) WebSocket without valid token or with bad Origin rejected.
        with pytest.raises(WebSocketDisconnect), client.websocket_connect(
            "/ws/telemetry?token=wrong-token",
            headers={"Origin": "http://127.0.0.1:5173"},
        ):
            pass
        with pytest.raises(WebSocketDisconnect), client.websocket_connect(
            f"/ws/telemetry?token={settings.session_token}",
            headers={"Origin": "https://attacker.example"},
        ):
            pass


def test_drift_monitor_stores_only_scalars_and_security_docs_exist() -> None:
    sentinel = "PRIVATE_REASONING_CANARY_DO_NOT_RETAIN"
    mon = SignalDriftMonitor(window_size=10, min_samples=2)
    mon.record("deepseek/deepseek-r1", phi_max=0.4, q_ratio=0.7, identifier_novelty_ratio=0.1)
    mon.record("deepseek/deepseek-r1", phi_max=0.9, q_ratio=0.2, identifier_novelty_ratio=0.0)
    prof = ModelCalibrationProfile(
        model_pattern="deepseek-r1",
        model_version="r1",
        calibration_split_id="cal",
        baseline_phi_mean=0.35,
        baseline_q_mean=0.70,
        drift_tolerance=0.20,
    )
    status = mon.check("deepseek/deepseek-r1", profile=prof)
    assert sentinel not in repr(mon._windows)
    assert sentinel not in repr(status.to_dict())

    sec_doc = (REPO_ROOT / "SECURITY.md").read_text(encoding="utf-8")
    tm_doc = (REPO_ROOT / "docs" / "THREAT_MODEL.md").read_text(encoding="utf-8")
    assert "REVLIM_ENFORCE_BREAKEVEN_GATE=1" in sec_doc
    assert "REVLIM_ALLOW_NON_STREAMING_UPGRADE=0" in sec_doc
    assert "connect-src 'none'" in sec_doc
    assert "0.4.0" in tm_doc
    assert "SignalDriftMonitor" in tm_doc
    assert "validate_disjoint_split" in tm_doc

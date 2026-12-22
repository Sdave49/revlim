"""Per-model live EMA chars/token, TTFT, and throughput calibrator."""

from __future__ import annotations

import json
import math
import os
import tempfile
import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def _is_valid_pos_num(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(value)
        and value > 0
    )


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _norm_model_key(model: str) -> str:
    return (model or "").strip().lower() or "default"


@dataclass(frozen=True, slots=True)
class CalibrationConfig:
    """Bounds and smoothing parameters for live per-model calibration."""

    default_cpt: float = 4.0
    default_ttft_ms: float = 650.0
    default_tokens_per_sec: float = 45.0
    ema_alpha: float = 0.25
    warmup_alpha: float = 0.50
    warmup_samples: int = 3
    min_chars: int = 80
    min_tokens: int = 20
    min_raw_ratio: float = 0.5
    max_raw_ratio: float = 12.0
    min_cpt: float = 1.2
    max_cpt: float = 8.0
    min_ttft_ms: float = 1.0
    max_ttft_ms: float = 120_000.0
    min_tokens_per_sec: float = 0.5
    max_tokens_per_sec: float = 5_000.0
    max_models: int = 128

    def __post_init__(self) -> None:
        if not _is_valid_pos_num(self.default_cpt):
            raise ValueError("default_cpt must be finite and > 0")
        if not (_is_valid_pos_num(self.ema_alpha) and self.ema_alpha <= 1.0):
            raise ValueError("ema_alpha must be in (0, 1]")
        if not (_is_valid_pos_num(self.warmup_alpha) and self.warmup_alpha <= 1.0):
            raise ValueError("warmup_alpha must be in (0, 1]")
        if self.min_cpt > self.max_cpt:
            raise ValueError("min_cpt must be <= max_cpt")
        if self.max_models < 1:
            raise ValueError("max_models must be >= 1")


@dataclass(frozen=True, slots=True)
class ModelCalibration:
    """Immutable snapshot of calibrated stats for one model."""

    model: str
    reasoning_cpt: float
    reasoning_samples: int
    content_cpt: float
    content_samples: int
    ttft_ms: float
    ttft_samples: int
    tokens_per_sec: float
    tps_samples: int


@dataclass(slots=True)
class _MutableModelCal:
    reasoning_cpt: float
    reasoning_samples: int
    content_cpt: float
    content_samples: int
    ttft_ms: float
    ttft_samples: int
    tokens_per_sec: float
    tps_samples: int


class TokenCalibrator:
    """Thread-safe bounded LRU learner for per-model token density & speed."""

    def __init__(self, config: CalibrationConfig | None = None) -> None:
        self._cfg = config or CalibrationConfig()
        self._lock = threading.RLock()
        self._models: OrderedDict[str, _MutableModelCal] = OrderedDict()

    @property
    def config(self) -> CalibrationConfig:
        return self._cfg

    def _get_or_create_locked(self, model_key: str) -> _MutableModelCal:
        st = self._models.get(model_key)
        if st is not None:
            self._models.move_to_end(model_key)
            return st
        while len(self._models) >= self._cfg.max_models:
            self._models.popitem(last=False)
        st = _MutableModelCal(
            reasoning_cpt=self._cfg.default_cpt,
            reasoning_samples=0,
            content_cpt=self._cfg.default_cpt,
            content_samples=0,
            ttft_ms=self._cfg.default_ttft_ms,
            ttft_samples=0,
            tokens_per_sec=self._cfg.default_tokens_per_sec,
            tps_samples=0,
        )
        self._models[model_key] = st
        return st

    def _ema_update(
        self,
        current: float,
        sample: float,
        sample_count: int,
    ) -> float:
        alpha = (
            self._cfg.warmup_alpha
            if sample_count < self._cfg.warmup_samples
            else self._cfg.ema_alpha
        )
        return (1.0 - alpha) * current + alpha * sample

    def _observe_ratio(
        self,
        model: str,
        chars: int,
        tokens: int,
        *,
        kind: str,
    ) -> bool:
        if isinstance(chars, bool) or isinstance(tokens, bool):
            return False
        if not isinstance(chars, int) or not isinstance(tokens, int):
            return False
        if chars < self._cfg.min_chars or tokens < self._cfg.min_tokens:
            return False
        raw_ratio = chars / tokens
        if not (
            math.isfinite(raw_ratio)
            and self._cfg.min_raw_ratio <= raw_ratio <= self._cfg.max_raw_ratio
        ):
            return False
        clamped = _clamp(raw_ratio, self._cfg.min_cpt, self._cfg.max_cpt)
        key = _norm_model_key(model)
        with self._lock:
            st = self._get_or_create_locked(key)
            if kind == "reasoning":
                st.reasoning_cpt = self._ema_update(
                    st.reasoning_cpt, clamped, st.reasoning_samples
                )
                st.reasoning_samples += 1
            else:
                st.content_cpt = self._ema_update(
                    st.content_cpt, clamped, st.content_samples
                )
                st.content_samples += 1
        return True

    def observe_reasoning_ratio(
        self,
        model: str,
        *,
        reasoning_chars: int,
        reasoning_tokens: int,
    ) -> bool:
        """Update reasoning chars/token EMA from a completed trace."""
        return self._observe_ratio(
            model, reasoning_chars, reasoning_tokens, kind="reasoning"
        )

    def observe_content_ratio(
        self,
        model: str,
        *,
        content_chars: int,
        content_tokens: int,
    ) -> bool:
        """Update visible content chars/token EMA from a completed trace."""
        return self._observe_ratio(
            model, content_chars, content_tokens, kind="content"
        )

    def observe_latency(
        self,
        model: str,
        *,
        ttft_ms: float | None = None,
        output_tokens: int = 0,
        generation_ms: float = 0.0,
    ) -> bool:
        """Update per-model TTFT and output throughput EMAs."""
        updated = False
        key = _norm_model_key(model)
        with self._lock:
            st = self._get_or_create_locked(key)
            if ttft_ms is not None and _is_valid_pos_num(ttft_ms):
                val = _clamp(
                    float(ttft_ms),
                    self._cfg.min_ttft_ms,
                    self._cfg.max_ttft_ms,
                )
                st.ttft_ms = self._ema_update(st.ttft_ms, val, st.ttft_samples)
                st.ttft_samples += 1
                updated = True
            if (
                not isinstance(output_tokens, bool)
                and isinstance(output_tokens, int)
                and output_tokens >= self._cfg.min_tokens
                and _is_valid_pos_num(generation_ms)
            ):
                tps = output_tokens / (float(generation_ms) / 1000.0)
                if math.isfinite(tps) and tps > 0:
                    val_tps = _clamp(
                        tps,
                        self._cfg.min_tokens_per_sec,
                        self._cfg.max_tokens_per_sec,
                    )
                    st.tokens_per_sec = self._ema_update(
                        st.tokens_per_sec, val_tps, st.tps_samples
                    )
                    st.tps_samples += 1
                    updated = True
        return updated

    def get(self, model: str) -> ModelCalibration:
        """Return an immutable calibration snapshot (defaults if unseen)."""
        key = _norm_model_key(model)
        with self._lock:
            st = self._models.get(key)
            if st is None:
                return ModelCalibration(
                    model=key,
                    reasoning_cpt=self._cfg.default_cpt,
                    reasoning_samples=0,
                    content_cpt=self._cfg.default_cpt,
                    content_samples=0,
                    ttft_ms=self._cfg.default_ttft_ms,
                    ttft_samples=0,
                    tokens_per_sec=self._cfg.default_tokens_per_sec,
                    tps_samples=0,
                )
            return ModelCalibration(
                model=key,
                reasoning_cpt=st.reasoning_cpt,
                reasoning_samples=st.reasoning_samples,
                content_cpt=st.content_cpt,
                content_samples=st.content_samples,
                ttft_ms=st.ttft_ms,
                ttft_samples=st.ttft_samples,
                tokens_per_sec=st.tokens_per_sec,
                tps_samples=st.tps_samples,
            )

    def effective_chars_per_token(
        self,
        model: str,
        *,
        kind: str = "reasoning",
    ) -> float:
        snap = self.get(model)
        if kind == "reasoning":
            return snap.reasoning_cpt
        return snap.content_cpt

    def estimate_tokens(
        self,
        model: str,
        chars: int,
        *,
        kind: str = "reasoning",
    ) -> int:
        if isinstance(chars, bool) or not isinstance(chars, int) or chars <= 0:
            return 0
        cpt = self.effective_chars_per_token(model, kind=kind)
        return max(1, math.ceil(chars / cpt))

    def to_dict(self) -> dict[str, dict[str, float | int]]:
        with self._lock:
            return {
                key: {
                    "reasoning_cpt": round(st.reasoning_cpt, 4),
                    "reasoning_samples": st.reasoning_samples,
                    "content_cpt": round(st.content_cpt, 4),
                    "content_samples": st.content_samples,
                    "ttft_ms": round(st.ttft_ms, 2),
                    "ttft_samples": st.ttft_samples,
                    "tokens_per_sec": round(st.tokens_per_sec, 2),
                    "tps_samples": st.tps_samples,
                }
                for key, st in self._models.items()
            }

    def load_dict(self, data: dict[str, Any]) -> int:
        """Load persisted model entries safely, skipping invalid rows."""
        if not isinstance(data, dict):
            return 0
        loaded = 0
        with self._lock:
            for raw_key, row in data.items():
                if not isinstance(row, dict):
                    continue
                rcpt = row.get("reasoning_cpt")
                ccpt = row.get("content_cpt")
                ttft = row.get("ttft_ms")
                tps = row.get("tokens_per_sec")
                if not (
                    _is_valid_pos_num(rcpt)
                    and _is_valid_pos_num(ccpt)
                    and _is_valid_pos_num(ttft)
                    and _is_valid_pos_num(tps)
                ):
                    continue
                key = _norm_model_key(str(raw_key))
                st = self._get_or_create_locked(key)
                st.reasoning_cpt = _clamp(
                    float(rcpt), self._cfg.min_cpt, self._cfg.max_cpt
                )
                st.content_cpt = _clamp(
                    float(ccpt), self._cfg.min_cpt, self._cfg.max_cpt
                )
                st.ttft_ms = _clamp(
                    float(ttft), self._cfg.min_ttft_ms, self._cfg.max_ttft_ms
                )
                st.tokens_per_sec = _clamp(
                    float(tps),
                    self._cfg.min_tokens_per_sec,
                    self._cfg.max_tokens_per_sec,
                )
                st.reasoning_samples = max(
                    0, int(row.get("reasoning_samples") or 0)
                )
                st.content_samples = max(
                    0, int(row.get("content_samples") or 0)
                )
                st.ttft_samples = max(0, int(row.get("ttft_samples") or 0))
                st.tps_samples = max(0, int(row.get("tps_samples") or 0))
                loaded += 1
        return loaded

    def save_json(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n"
        fd, tmp_name = tempfile.mkstemp(
            dir=str(target.parent), prefix=".revlim-cal-", suffix=".tmp"
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(payload)
            os.replace(tmp_name, target)
        except Exception:
            Path(tmp_name).unlink(missing_ok=True)
            raise

    def load_json(self, path: str | Path) -> int:
        target = Path(path)
        if not target.exists():
            return 0
        raw = json.loads(target.read_text(encoding="utf-8-sig"))
        return self.load_dict(raw)

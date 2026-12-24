"""Protocol-aware local model pricing catalog for RevLim v2.0."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

from revlim.core.envelope import NormalizedUsage, ProtocolKind


@dataclass(frozen=True, slots=True)
class ModelPrice:
    """USD per 1M tokens for input, cached read, cache write, and output."""

    input_per_1m: float
    output_per_1m: float
    cached_read_per_1m: float
    cache_write_per_1m: float
    source: str = "builtin"

    def __post_init__(self) -> None:
        for name in (
            "input_per_1m",
            "output_per_1m",
            "cached_read_per_1m",
            "cache_write_per_1m",
        ):
            val = getattr(self, name)
            if (
                isinstance(val, bool)
                or not isinstance(val, (int, float))
                or not math.isfinite(val)
                or val < 0
            ):
                raise ValueError(f"{name} must be finite and >= 0, got {val!r}")


@dataclass(frozen=True, slots=True)
class CostBreakdown:
    """Computed USD cost breakdown for one LLM request."""

    input_usd: float
    cached_read_usd: float
    cache_write_usd: float
    output_usd: float
    total_usd: float
    price_known: bool


_FREE_PRICE = ModelPrice(0.0, 0.0, 0.0, 0.0, source="free_or_local")
_FALLBACK_PRICE = ModelPrice(1.00, 4.00, 0.10, 1.25, source="fallback_estimate")

# Ordered from more specific prefixes to broader family prefixes.
_BUILTIN_PRICES: tuple[tuple[str, ModelPrice], ...] = (
    ("claude-opus-4", ModelPrice(15.00, 75.00, 1.50, 18.75)),
    ("claude-sonnet-5", ModelPrice(2.00, 10.00, 0.20, 2.50)),
    ("claude-sonnet-4", ModelPrice(3.00, 15.00, 0.30, 3.75)),
    ("claude-3-7-sonnet", ModelPrice(3.00, 15.00, 0.30, 3.75)),
    ("claude-3-5-sonnet", ModelPrice(3.00, 15.00, 0.30, 3.75)),
    ("claude-haiku-4", ModelPrice(0.80, 4.00, 0.08, 1.00)),
    ("claude-3-5-haiku", ModelPrice(0.80, 4.00, 0.08, 1.00)),
    ("gpt-6-luna", ModelPrice(0.10, 0.50, 0.01, 0.125)),
    ("gpt-5", ModelPrice(1.25, 10.00, 0.125, 1.5625)),
    ("gpt-4.1-mini", ModelPrice(0.40, 1.60, 0.10, 0.40)),
    ("gpt-4.1-nano", ModelPrice(0.10, 0.40, 0.025, 0.10)),
    ("gpt-4.1", ModelPrice(2.00, 8.00, 0.50, 2.00)),
    ("gpt-4o-mini", ModelPrice(0.15, 0.60, 0.075, 0.15)),
    ("gpt-4o", ModelPrice(2.50, 10.00, 1.25, 2.50)),
    ("o4-mini", ModelPrice(1.10, 4.40, 0.275, 1.10)),
    ("o3-mini", ModelPrice(1.10, 4.40, 0.55, 1.10)),
    ("o3", ModelPrice(2.00, 8.00, 0.50, 2.00)),
    # Promotional rate through 2026-12-31 (scheduled to double 2027-01-01).
    ("gemini-3.8-flash", ModelPrice(0.75, 3.75, 0.075, 0.75)),
    ("gemini-2.5-pro", ModelPrice(1.25, 10.00, 0.3125, 1.25)),
    ("gemini-2.5-flash", ModelPrice(0.30, 2.50, 0.075, 0.30)),
    ("deepseek-r1", ModelPrice(0.55, 2.19, 0.14, 0.55)),
    ("deepseek-v4", ModelPrice(0.30, 1.20, 0.006, 0.30)),
    ("deepseek-v3", ModelPrice(0.27, 1.10, 0.07, 0.27)),
    ("deepseek-chat", ModelPrice(0.27, 1.10, 0.07, 0.27)),
    ("nemotron-3-nano", ModelPrice(0.20, 0.80, 0.05, 0.20)),
    ("grok-4", ModelPrice(2.00, 6.00, 0.50, 2.00)),
    ("glm-5", ModelPrice(1.40, 4.40, 0.26, 1.40)),
    ("qwen3", ModelPrice(0.25, 1.00, 0.06, 0.25)),
)


def _normalize_model_key(model: str) -> str:
    clean = (model or "").strip().lower()
    if "/" in clean:
        clean = clean.rsplit("/", 1)[-1]
    return clean


class PricingCatalog:
    """Resolves token pricing and calculates protocol-accurate USD costs."""

    def __init__(self, overrides: dict[str, ModelPrice] | None = None) -> None:
        self._overrides: dict[str, ModelPrice] = {}
        if overrides:
            for k, v in overrides.items():
                self._overrides[k.strip().lower()] = v

    @classmethod
    def from_json_file(cls, path: Path) -> PricingCatalog:
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(raw, dict):
            raise ValueError("Pricing override JSON must be an object")
        overrides: dict[str, ModelPrice] = {}
        for model_key, spec in raw.items():
            if not isinstance(spec, dict):
                continue
            in_p = float(spec["input_per_1m"])
            out_p = float(spec["output_per_1m"])
            cr_p = float(spec.get("cached_read_per_1m", in_p * 0.1))
            cw_p = float(spec.get("cache_write_per_1m", in_p * 1.25))
            overrides[str(model_key)] = ModelPrice(
                input_per_1m=in_p,
                output_per_1m=out_p,
                cached_read_per_1m=cr_p,
                cache_write_per_1m=cw_p,
                source="custom_override",
            )
        return cls(overrides=overrides)

    @staticmethod
    def is_free_or_local(model: str) -> bool:
        """Return True for explicitly free-tier or local self-hosted model identifiers."""
        raw = (model or "").strip().lower()
        return (
            raw.endswith(":free")
            or raw == "openrouter/free"
            or raw.startswith(("ollama/", "local/", "vllm/", "lmstudio/"))
        )

    def resolve(self, model: str) -> tuple[ModelPrice, bool]:
        raw = (model or "").strip().lower()
        if not raw:
            return _FALLBACK_PRICE, False
        if self.is_free_or_local(raw):
            return _FREE_PRICE, True

        short = _normalize_model_key(raw)
        for key in (raw, short):
            if key in self._overrides:
                return self._overrides[key], True
        for ov_k, ov_p in self._overrides.items():
            if short.startswith(ov_k) or raw.startswith(ov_k):
                return ov_p, True
        for prefix, price in _BUILTIN_PRICES:
            if short.startswith(prefix) or prefix in short:
                return price, True
        return _FALLBACK_PRICE, False

    def estimate_cost(
        self,
        model: str,
        usage: NormalizedUsage,
        *,
        protocol: ProtocolKind = ProtocolKind.OPENAI_CHAT,
    ) -> CostBreakdown:
        price, known = self.resolve(model)
        if protocol == ProtocolKind.ANTHROPIC_MESSAGES:
            uncached_in = usage.input_tokens
        else:
            uncached_in = max(
                0,
                usage.input_tokens
                - usage.cached_read_tokens
                - usage.cache_write_tokens,
            )

        in_usd = (uncached_in / 1_000_000.0) * price.input_per_1m
        cr_usd = (usage.cached_read_tokens / 1_000_000.0) * price.cached_read_per_1m
        cw_usd = (usage.cache_write_tokens / 1_000_000.0) * price.cache_write_per_1m
        out_usd = (usage.output_tokens / 1_000_000.0) * price.output_per_1m
        total = in_usd + cr_usd + cw_usd + out_usd
        return CostBreakdown(
            input_usd=in_usd,
            cached_read_usd=cr_usd,
            cache_write_usd=cw_usd,
            output_usd=out_usd,
            total_usd=total,
            price_known=known,
        )

    def estimate_output_tokens_usd(self, model: str, tokens: int) -> float:
        if tokens <= 0:
            return 0.0
        price, _ = self.resolve(model)
        return (tokens / 1_000_000.0) * price.output_per_1m

    def estimate_input_tokens_usd(
        self,
        model: str,
        tokens: int,
        *,
        cached: bool = False,
    ) -> float:
        if tokens <= 0:
            return 0.0
        price, _ = self.resolve(model)
        rate = price.cached_read_per_1m if cached else price.input_per_1m
        return (tokens / 1_000_000.0) * rate

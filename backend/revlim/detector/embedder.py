"""Preloadable model2vec embedder with deterministic Tier-0 pure-Python/NumPy fallback."""

from __future__ import annotations

import importlib
import importlib.metadata
import math
import os
import re
import zlib
from typing import Any

import numpy as np

DEFAULT_MODEL_NAME = "minishlab/blink-8M"
DEFAULT_TIER0_DIM = 256
_TOKEN_BYTES_RE = re.compile(rb"[a-z0-9_]+|[+\-*/=<>]+")
_MAX_TIER0_CHARS = 2000


_VALID_BACKEND_PREFS = frozenset({"auto", "tier0", "semantic"})


class EmbedderLoadError(RuntimeError):
    """Raised when an explicitly requested semantic embedder backend cannot be loaded."""


def _normalize_backend_pref(raw: str) -> str:
    clean = raw.strip().lower()
    if clean == "model2vec":
        return "semantic"
    if clean not in _VALID_BACKEND_PREFS:
        raise ValueError(
            f"Invalid embedder backend preference {raw!r}; expected auto, tier0, or semantic"
        )
    return clean


def get_embedder_backend_preference() -> str:
    """Read REVLIM_EMBEDDER ('auto', 'tier0', or 'semantic') from the environment."""
    raw = os.environ.get("REVLIM_EMBEDDER", "").strip()
    if not raw:
        return "auto"
    return _normalize_backend_pref(raw)


def is_offline_tier0_enabled() -> bool:
    """Return True when REVLIM_OFFLINE_TIER0 forces deterministic offline Tier-0 mode."""
    raw = os.environ.get("REVLIM_OFFLINE_TIER0", "").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def _fmix32_bucket(val: int) -> int:
    val &= 0xFFFFFFFF
    val ^= val >> 16
    val = (val * 0x85EBCA6B) & 0xFFFFFFFF
    val ^= val >> 13
    val = (val * 0xC2B2AE35) & 0xFFFFFFFF
    val ^= val >> 16
    return val


def _fmix32_sign(val: int) -> int:
    val = (val + 0x9E3779B9) & 0xFFFFFFFF
    val ^= val >> 15
    val = (val * 0x2C1B3C6D) & 0xFFFFFFFF
    val ^= val >> 12
    val = (val * 0x297A2D39) & 0xFFFFFFFF
    val ^= val >> 15
    return val


def l2_normalize(vector: np.ndarray) -> np.ndarray:
    """Validate finiteness and return an explicit L2-normalized 1D float64 vector."""
    arr = np.asarray(vector, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("embedding vector must be a non-empty 1D array")
    if not np.all(np.isfinite(arr)):
        raise ValueError("embedding vector contains NaN or Inf")
    norm = float(np.linalg.norm(arr))
    if not math.isfinite(norm) or norm <= 1e-12:
        raise ValueError("embedding vector has zero or non-finite L2 norm")
    return arr / norm


class Embedder:
    """Embedding provider that preloads model2vec or falls back cleanly to Tier-0 hashing."""

    def __init__(
        self,
        *,
        model_name: str = DEFAULT_MODEL_NAME,
        offline_tier0: bool | None = None,
        tier0_dim: int = DEFAULT_TIER0_DIM,
        backend_preference: str | None = None,
    ) -> None:
        if tier0_dim < 16:
            raise ValueError("tier0_dim must be >= 16")
        self.model_name = model_name
        self._offline_override = offline_tier0
        self._backend_pref_override: str | None = (
            _normalize_backend_pref(backend_preference)
            if backend_preference is not None
            else None
        )
        self.tier0_dim = tier0_dim
        self._tier0_mask: int | None = (
            tier0_dim - 1 if (tier0_dim & (tier0_dim - 1)) == 0 else None
        )
        self._tok_hash_cache: dict[bytes, tuple[int, int, bool]] = {}
        self._gram4_cache: dict[bytes, tuple[int, float]] = {}
        self._model: object | None = None
        self._model_dim: int | None = None
        self._model_version: str | None = None
        self._load_status: str = "not_preloaded"
        self._fallback_reason: str | None = None
        self._preloaded: bool = False

    @property
    def backend_preference(self) -> str:
        """Return requested backend ('auto', 'tier0', or 'semantic')."""
        if self._backend_pref_override is not None:
            return self._backend_pref_override
        if self._offline_override is True:
            return "tier0"
        return get_embedder_backend_preference()

    @property
    def offline_tier0(self) -> bool:
        """Return True if offline Tier-0 mode is active via config or environment."""
        if self._offline_override is not None:
            return self._offline_override
        return is_offline_tier0_enabled()

    @property
    def backend_mode(self) -> str:
        """Return active embedding backend ('model2vec' or 'tier0')."""
        return "model2vec" if (self._model is not None and not self.offline_tier0) else "tier0"

    @property
    def model_version(self) -> str | None:
        """Return installed model2vec package version when semantic backend is loaded."""
        return self._model_version

    @property
    def load_status(self) -> str:
        """Return explicit load state (not_preloaded/loaded/tier0_requested/fallback/failed)."""
        return self._load_status

    @property
    def fallback_reason(self) -> str | None:
        """Return human-readable reason when semantic backend did not load."""
        return self._fallback_reason

    @property
    def active_dim(self) -> int:
        """Return active embedding dimension for the selected backend."""
        if self.backend_mode == "model2vec" and self._model_dim is not None:
            return self._model_dim
        return self.tier0_dim

    @property
    def is_preloaded(self) -> bool:
        """Return True once preload() has been called."""
        return self._preloaded

    def status(self) -> dict[str, Any]:
        """Return diagnostic snapshot for doctor, /health, startup logs, and manifests."""
        active = self.backend_mode
        return {
            "requested_backend": self.backend_preference,
            "active_backend": active,
            "model_name": self.model_name if active == "model2vec" else None,
            "configured_model_name": self.model_name,
            "model_version": self._model_version if active == "model2vec" else None,
            "active_dim": self.active_dim,
            "load_status": self._load_status,
            "fallback_reason": self._fallback_reason,
            "offline_tier0": self.offline_tier0,
            "is_preloaded": self._preloaded,
        }

    def preload(self, *, allow_network: bool = True, force: bool = False) -> str:
        """Preload model2vec once at startup or select Tier-0; fail loud if semantic required."""
        pref = self.backend_preference
        if self._preloaded and not force:
            if pref == "semantic" and self._load_status == "failed":
                raise EmbedderLoadError(
                    f"Semantic backend failed to load: {self._fallback_reason}"
                )
            if self.offline_tier0 or pref == "tier0":
                self._model = None
                self._model_dim = None
                self._model_version = None
            return self.backend_mode

        self._preloaded = True
        self._model = None
        self._model_dim = None
        self._model_version = None
        self._fallback_reason = None

        if pref == "tier0":
            self._load_status = "tier0_requested"
            return "tier0"

        if self.offline_tier0:
            if pref == "semantic":
                self._load_status = "failed"
                self._fallback_reason = "offline_tier0_enabled"
                raise EmbedderLoadError(
                    "Explicit semantic backend ('model2vec') requested, but offline_tier0 is "
                    "enabled. Unset REVLIM_OFFLINE_TIER0 or switch to --embedder tier0."
                )
            self._load_status = "tier0_requested"
            return "tier0"

        try:
            module = importlib.import_module("model2vec")
        except ImportError as exc:
            self._fallback_reason = f"model2vec_not_installed: {exc}"
            if pref == "semantic":
                self._load_status = "failed"
                raise EmbedderLoadError(
                    "Explicit semantic backend requested, but optional dependency 'model2vec' "
                    "is not installed. Install it with: pip install 'revlim[semantic]'"
                ) from exc
            self._load_status = "fallback_tier0"
            return "tier0"

        try:
            static_model_cls = module.StaticModel
            if allow_network:
                self._model = static_model_cls.from_pretrained(self.model_name)
            else:
                # Strictly never retry without local_files_only when allow_network=False.
                self._model = static_model_cls.from_pretrained(
                    self.model_name,
                    local_files_only=True,
                )
        except Exception as exc:
            scope = "offline" if not allow_network else "online"
            self._model = None
            self._fallback_reason = (
                f"model_load_failed_{scope} ({self.model_name}): {type(exc).__name__}: {exc}"
            )
            if pref == "semantic":
                self._load_status = "failed"
                raise EmbedderLoadError(
                    f"Explicit semantic backend failed to load '{self.model_name}' "
                    f"({scope}): {type(exc).__name__}: {exc}"
                ) from exc
            self._load_status = "fallback_tier0"
            return "tier0"

        self._model_dim = self._infer_model_dim(self._model)
        try:
            self._model_version = importlib.metadata.version("model2vec")
        except importlib.metadata.PackageNotFoundError:
            self._model_version = "unknown"
        self._load_status = "loaded"
        return self.backend_mode

    @staticmethod
    def _infer_model_dim(model: object | None) -> int | None:
        if model is None:
            return None
        for attr in ("dim", "embedding_dim"):
            val = getattr(model, attr, None)
            if isinstance(val, int) and val > 0:
                return val
        emb = getattr(model, "embedding", None)
        shape = getattr(emb, "shape", None)
        if isinstance(shape, tuple) and len(shape) >= 2 and isinstance(shape[-1], int):
            return int(shape[-1])
        return None

    def embed(self, text: str) -> np.ndarray:
        """Return an L2-normalized embedding vector without per-request model loading."""
        if not isinstance(text, str) or not text.strip():
            raise ValueError("input text must be a non-empty string")

        if self._model is not None and not self.offline_tier0:
            return self._encode_model2vec(text)
        return self._tier0_embed(text)

    def embed_batch(self, texts: list[str]) -> np.ndarray:
        """Return a stacked 2D matrix of L2-normalized embeddings."""
        if not texts:
            return np.empty((0, self.active_dim), dtype=np.float64)
        return np.vstack([self.embed(item) for item in texts])

    def _encode_model2vec(self, text: str) -> np.ndarray:
        raw = self._model.encode(text)
        arr = np.asarray(raw, dtype=np.float64)
        if arr.ndim == 2 and arr.shape[0] == 1:
            arr = arr[0]
        normed = l2_normalize(arr)
        self._model_dim = int(normed.shape[0])
        return normed

    def _tier0_embed(self, text: str) -> np.ndarray:
        lowered = text.lower()
        if (
            lowered.isascii()
            and "  " not in lowered
            and "\t" not in lowered
            and "\n" not in lowered
            and "\r" not in lowered
            and "\v" not in lowered
            and "\f" not in lowered
        ):
            clipped = lowered.strip()[:_MAX_TIER0_CHARS].strip()
        else:
            clipped = " ".join(lowered.split())[:_MAX_TIER0_CHARS].strip()
        raw_bytes = clipped.encode("utf-8")
        tokens = _TOKEN_BYTES_RE.findall(raw_bytes)
        dim = self.tier0_dim
        acc = [0.0] * dim
        crc32 = zlib.crc32

        mask = self._tier0_mask
        tok_cache = self._tok_hash_cache
        gram_cache = self._gram4_cache
        bigram_cache = getattr(self, "_bigram_cache", None)
        if bigram_cache is None:
            bigram_cache = {}
            self._bigram_cache = bigram_cache
        tok_get = tok_cache.get
        gram_get = gram_cache.get
        bg_get = bigram_cache.get
        log = math.log

        seen_counts: dict[bytes, int] = {}
        seen_get = seen_counts.get
        prev_h = -1
        for tok in tokens:
            cached_t = tok_get(tok)
            if cached_t is None:
                h_t = crc32(tok, 0x11111111)
                hb_u = ((h_t ^ (h_t >> 16)) * 0x85EBCA6B) & 0xFFFFFFFF
                hb_u ^= hb_u >> 13
                hs_u = ((hb_u + 0x9E3779B9) * 0x2C1B3C6D) & 0xFFFFFFFF
                u_idx = hb_u & mask if mask is not None else hb_u % dim
                u_pos = (hs_u & 0x80000000) == 0
                if len(tok_cache) < 4096:
                    tok_cache[tok] = (h_t, u_idx, u_pos)
            else:
                h_t, u_idx, u_pos = cached_t
            prev_c = seen_get(tok)
            if prev_c is None:
                seen_counts[tok] = 1
                acc[u_idx] += 1.5 if u_pos else -1.5
            else:
                new_c = prev_c + 1
                seen_counts[tok] = new_c
                inc = 1.5 * (log(new_c) - log(prev_c))
                acc[u_idx] += inc if u_pos else -inc
            if prev_h != -1:
                bg_key = (prev_h << 32) | h_t
                cached_bg = bg_get(bg_key)
                if cached_bg is None:
                    hb = ((prev_h * 0x9E3779B1) ^ (h_t + 0x22222222)) & 0xFFFFFFFF
                    hb = ((hb ^ (hb >> 16)) * 0x85EBCA6B) & 0xFFFFFFFF
                    hb ^= hb >> 13
                    hs = ((hb + 0x9E3779B9) * 0x2C1B3C6D) & 0xFFFFFFFF
                    b_idx = hb & mask if mask is not None else hb % dim
                    b_delta = 1.2 if (hs & 0x80000000) == 0 else -1.2
                    if len(bigram_cache) < 8192:
                        bigram_cache[bg_key] = (b_idx, b_delta)
                else:
                    b_idx, b_delta = cached_bg
                acc[b_idx] += b_delta
            prev_h = h_t

        n_bytes = len(raw_bytes)
        if n_bytes >= 4:
            stride = 2 if n_bytes <= 48 else (4 if n_bytes <= 384 else max(4, n_bytes // 96))
            for idx in range(0, n_bytes - 3, stride):
                chunk = raw_bytes[idx : idx + 4]
                cached_g = gram_get(chunk)
                if cached_g is not None:
                    b_idx, delta = cached_g
                else:
                    hb = crc32(chunk, 0x33333333)
                    hb = ((hb ^ (hb >> 16)) * 0x85EBCA6B) & 0xFFFFFFFF
                    hb ^= hb >> 13
                    hs = ((hb + 0x9E3779B9) * 0x2C1B3C6D) & 0xFFFFFFFF
                    b_idx = hb & mask if mask is not None else hb % dim
                    delta = 0.6 if (hs & 0x80000000) == 0 else -0.6
                    if len(gram_cache) < 8192:
                        gram_cache[chunk] = (b_idx, delta)
                acc[b_idx] += delta
        elif raw_bytes:
            hb = _fmix32_bucket(crc32(raw_bytes, 0x33333333))
            hs = ((hb + 0x9E3779B9) * 0x2C1B3C6D) & 0xFFFFFFFF
            acc[hb % dim] += 0.6 if (hs >> 31) == 0 else -0.6

        arr = np.asarray(acc, dtype=np.float64)
        norm = math.sqrt(float(np.dot(arr, arr)))
        if not math.isfinite(norm) or norm <= 1e-12:
            # Deterministic fallback unit vector only when non-empty input suffers cancellation.
            if not raw_bytes:
                raise ValueError("embedding vector has zero or non-finite L2 norm")
            fb_b = _fmix32_bucket(crc32(raw_bytes, 0x7F4A7C15)) % dim
            fb_s = 1.0 if (_fmix32_sign(crc32(raw_bytes, 0x517CC1B7)) & 1) == 0 else -1.0
            fallback = np.zeros(dim, dtype=np.float64)
            fallback[fb_b] = fb_s
            return fallback
        arr /= norm
        return arr

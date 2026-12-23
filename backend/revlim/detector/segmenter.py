"""Streaming reasoning text segmenter for RevLim-GSR."""

from __future__ import annotations

import math
import re
import time
from collections.abc import Callable
from dataclasses import dataclass

DEFAULT_MIN_CHARS = 200
DEFAULT_MAX_CHARS = 1000
_ASCII_BOUNDARY_CHARS = frozenset({".", "?", "!", "\n"})
_MULTILINGUAL_BOUNDARY_CHARS = frozenset({"。", "？", "！", "；", "।", "؟", "．"})
_BOUNDARY_CHARS = _ASCII_BOUNDARY_CHARS | _MULTILINGUAL_BOUNDARY_CHARS
_FENCE_LINE_RE = re.compile(r"^\s*(?:`{3,}|~{3,})")


@dataclass(frozen=True, slots=True)
class SegmenterConfig:
    """Boundaries and format protections governing streaming reasoning segmentation."""

    min_chars: int = DEFAULT_MIN_CHARS
    max_chars: int = DEFAULT_MAX_CHARS
    hard_max_chars: int | None = None
    protect_structured_blocks: bool = True
    multilingual_boundaries: bool = True
    chars_per_token: float = 4.0

    def __post_init__(self) -> None:
        if self.min_chars < 1:
            raise ValueError("min_chars must be >= 1")
        if self.max_chars <= self.min_chars:
            raise ValueError("max_chars must be > min_chars")
        if self.hard_max_chars is not None and self.hard_max_chars < self.max_chars:
            raise ValueError("hard_max_chars must be >= max_chars")
        if not math.isfinite(self.chars_per_token) or self.chars_per_token <= 0.0:
            raise ValueError("chars_per_token must be finite and > 0")

    @property
    def effective_hard_max_chars(self) -> int:
        """Return absolute upper bound (defaults to max_chars unless hard_max_chars is set)."""
        if self.hard_max_chars is not None:
            return self.hard_max_chars
        return self.max_chars


def _has_open_code_fence(text: str) -> bool:
    """Return True when markdown fenced code blocks (``` or ~~~) are currently unclosed."""
    open_char: str | None = None
    open_len = 0
    for line in text.splitlines():
        m = _FENCE_LINE_RE.match(line)
        if not m:
            continue
        marker = m.group(0).lstrip()
        ch = marker[0]
        mlen = len(marker)
        if open_char is None:
            open_char = ch
            open_len = mlen
        elif ch == open_char and mlen >= open_len and line.strip() == ch * len(line.strip()):
            open_char = None
            open_len = 0
    return open_char is not None


def _has_open_latex_block(text: str) -> bool:
    """Return True when display-math delimiters ($$ or \\[...\\]) are currently unclosed."""
    dd_count = 0
    i = 0
    n = len(text)
    while i < n - 1:
        if text[i] == "\\":
            i += 2
            continue
        if text[i] == "$" and text[i + 1] == "$":
            dd_count += 1
            i += 2
            continue
        i += 1
    if dd_count % 2 == 1:
        return True

    open_br = 0
    i = 0
    while i < n - 1:
        if text[i] == "\\":
            nxt = text[i + 1]
            if nxt == "[":
                open_br += 1
                i += 2
                continue
            if nxt == "]":
                open_br = max(0, open_br - 1)
                i += 2
                continue
            i += 2
            continue
        i += 1
    return open_br > 0


def _has_open_json_block(text: str) -> bool:
    """Return True when a standalone JSON object/array started at a line boundary is unclosed."""
    stripped = text.lstrip()
    if not stripped:
        return False
    # Only engage JSON protection when text actually opens a JSON object/array cleanly
    # at start-of-buffer or start-of-line to avoid false positives on math braces.
    start_idx = -1
    if stripped[0] in ("{", "["):
        start_idx = len(text) - len(stripped)
    else:
        for marker in ("\n{", "\n["):
            pos = text.find(marker)
            if pos != -1 and (start_idx == -1 or pos + 1 < start_idx):
                start_idx = pos + 1
    if start_idx == -1:
        return False

    depth = 0
    in_str = False
    escaped = False
    saw_json_clue = False
    for ch in text[start_idx:]:
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
            saw_json_clue = True
        elif ch in ("{", "["):
            depth += 1
        elif ch in ("}", "]"):
            depth = max(0, depth - 1)
    return depth > 0 and saw_json_clue


def _is_inside_protected_block(text: str) -> bool:
    """Return True when splitting at the end of `text` would sever code, LaTeX, or JSON."""
    if _has_open_code_fence(text):
        return True
    if _has_open_latex_block(text):
        return True
    return _has_open_json_block(text)


class ReasoningSegmenter:
    """Incremental buffer that splits reasoning tokens into bounded evaluation steps.

    Rules:
    - Emit on ``\\n\\n`` once the buffered candidate has at least ``min_chars`` (200),
      skipping paragraph breaks inside open code fences, LaTeX display blocks, or JSON.
    - Force-split at the latest sentence/line boundary (ASCII or multilingual CJK/Arabic/Indic
      terminators) before ``max_chars`` (1,000), or up to ``hard_max_chars`` (2,000) when
      protecting an open structured block.
    - Merge ``<min_chars`` fragments into the subsequent step.
    - Flush any remaining non-empty text cleanly on EOF.
    - Track maximum buffering delay in characters, estimated tokens, and milliseconds.
    """

    def __init__(
        self,
        config: SegmenterConfig | None = None,
        *,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.config = config or SegmenterConfig()
        self._clock = clock or time.perf_counter
        self._buffer: str = ""
        self._pending_cr: bool = False
        self._buffer_started_at: float | None = None
        self._max_buffered_chars: int = 0
        self._max_step_delay_ms: float = 0.0

    @property
    def buffered_chars(self) -> int:
        """Return the current buffered character count."""
        return len(self._buffer)

    @property
    def max_buffered_chars(self) -> int:
        """Return peak buffered character count observed before emission."""
        return self._max_buffered_chars

    @property
    def max_buffered_est_tokens(self) -> int:
        """Return peak estimated detection delay in tokens (char/cpt heuristic)."""
        if self._max_buffered_chars <= 0:
            return 0
        return max(1, math.ceil(self._max_buffered_chars / self.config.chars_per_token))

    @property
    def max_step_delay_ms(self) -> float:
        """Return maximum wall delay (ms) between first buffered char and step emission."""
        return self._max_step_delay_ms

    def delay_report(self) -> dict[str, int | float]:
        """Return structured maximum detection delay metrics (F-08)."""
        return {
            "max_buffered_chars": self._max_buffered_chars,
            "max_buffered_est_tokens": self.max_buffered_est_tokens,
            "max_step_delay_ms": round(self._max_step_delay_ms, 3),
        }

    def reset(self) -> None:
        """Clear all buffered text and reset delay counters."""
        self._buffer = ""
        self._pending_cr = False
        self._buffer_started_at = None
        self._max_buffered_chars = 0
        self._max_step_delay_ms = 0.0

    def feed(self, chunk: str) -> list[str]:
        """Append a streaming text chunk and return zero or more completed steps."""
        if not chunk:
            return []
        normalized = self._normalize_newlines(chunk)
        if not normalized:
            return []
        was_empty = not self._buffer
        if was_empty:
            normalized = normalized.lstrip()
            if not normalized:
                return []
            self._buffer_started_at = self._clock()
        self._buffer += normalized
        if len(self._buffer) > self._max_buffered_chars:
            self._max_buffered_chars = len(self._buffer)
        return self._drain_ready_steps()

    def flush(self) -> list[str]:
        """Flush buffered text on EOF, returning any final non-empty reasoning step."""
        if self._pending_cr:
            self._pending_cr = False
            if self._buffer:
                self._buffer += "\n"

        steps = self._drain_ready_steps()
        tail = self._buffer.strip()
        self._buffer = ""
        if tail:
            self._record_emission_delay()
            steps.append(tail)
        self._buffer_started_at = None
        return steps

    def _record_emission_delay(self) -> None:
        if self._buffer_started_at is not None:
            delay_ms = max(0.0, (self._clock() - self._buffer_started_at) * 1000.0)
            if delay_ms > self._max_step_delay_ms:
                self._max_step_delay_ms = delay_ms
        self._buffer_started_at = self._clock() if self._buffer else None

    def _normalize_newlines(self, chunk: str) -> str:
        text = chunk
        if self._pending_cr:
            self._pending_cr = False
            if text.startswith("\n"):
                text = text[1:]
            text = "\n" + text

        if text.endswith("\r"):
            self._pending_cr = True
            text = text[:-1]

        return text.replace("\r\n", "\n").replace("\r", "\n")

    def _drain_ready_steps(self) -> list[str]:
        steps: list[str] = []
        min_chars = self.config.min_chars
        max_chars = self.config.max_chars
        hard_max = self.config.effective_hard_max_chars
        protect = self.config.protect_structured_blocks

        while self._buffer:
            protected_past_soft = (
                protect
                and hard_max > max_chars
                and len(self._buffer) >= max_chars
                and _is_inside_protected_block(self._buffer[:max_chars])
            )
            para_window = hard_max if protected_past_soft else max_chars
            emitted = self._try_emit_paragraph(
                min_chars=min_chars,
                window_limit=para_window,
                protect=protect,
            )
            if emitted is not None:
                self._record_emission_delay()
                steps.append(emitted)
                continue

            if protected_past_soft:
                if len(self._buffer) >= hard_max:
                    forced = self._force_split(min_chars=min_chars, max_chars=hard_max)
                    if forced:
                        self._record_emission_delay()
                        steps.append(forced)
                    continue
                break

            if len(self._buffer) >= max_chars:
                forced = self._force_split(min_chars=min_chars, max_chars=max_chars)
                if forced:
                    self._record_emission_delay()
                    steps.append(forced)
                continue

            break

        return steps

    def _try_emit_paragraph(
        self,
        *,
        min_chars: int,
        window_limit: int,
        protect: bool,
    ) -> str | None:
        search_from = 0
        while True:
            idx = self._buffer.find("\n\n", search_from)
            # Only match \n\n fully visible within the active trigger window so
            # single-block and 1-char streaming observe identical paragraph boundaries.
            if idx == -1 or idx + 2 > window_limit:
                return None

            raw_prefix = self._buffer[:idx]
            candidate = raw_prefix.strip()
            if len(candidate) >= min_chars and (
                not protect or not _is_inside_protected_block(raw_prefix)
            ):
                self._buffer = self._buffer[idx + 2 :].lstrip()
                return candidate

            # Keep <min_chars fragments or open structured blocks merged with following text.
            search_from = idx + 2

    def _force_split(self, *, min_chars: int, max_chars: int) -> str:
        limit = max_chars - 1
        window = self._buffer[:max_chars]
        split_at = self._find_force_split_index(
            window=window,
            min_chars=min_chars,
            limit=limit,
            multilingual=self.config.multilingual_boundaries,
        )
        step = self._buffer[:split_at].strip()
        self._buffer = self._buffer[split_at:].lstrip()
        return step

    @staticmethod
    def _find_force_split_index(
        *,
        window: str,
        min_chars: int,
        limit: int,
        multilingual: bool = True,
    ) -> int:
        boundary_set = _BOUNDARY_CHARS if multilingual else _ASCII_BOUNDARY_CHARS

        # Pass 1: clean sentence/line boundaries (ASCII + whitespace, newline, or CJK/Indic/Arabic).
        for idx in range(limit - 1, min_chars - 2, -1):
            ch = window[idx]
            is_space_after = idx + 1 < len(window) and window[idx + 1].isspace()
            is_clean_boundary = (
                ch == "\n"
                or (multilingual and ch in _MULTILINGUAL_BOUNDARY_CHARS)
                or (ch in _ASCII_BOUNDARY_CHARS and is_space_after)
            )
            if is_clean_boundary and len(window[: idx + 1].strip()) >= min_chars:
                return idx + 1

        # Pass 2: any sentence/line boundary before limit yielding >= min_chars.
        for idx in range(limit - 1, min_chars - 2, -1):
            ch = window[idx]
            if ch in boundary_set and len(window[: idx + 1].strip()) >= min_chars:
                return idx + 1

        # Pass 3: latest whitespace boundary before limit yielding >= min_chars.
        for idx in range(limit - 1, min_chars - 2, -1):
            if window[idx].isspace() and len(window[:idx].strip()) >= min_chars:
                return idx

        # Final fallback: hard cap strictly before max_chars.
        return limit

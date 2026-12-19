"""Streaming reasoning text segmenter for RevLim-GSR."""

from __future__ import annotations

from dataclasses import dataclass

DEFAULT_MIN_CHARS = 200
DEFAULT_MAX_CHARS = 1000
_BOUNDARY_CHARS = frozenset({".", "?", "!", "\n"})


@dataclass(frozen=True, slots=True)
class SegmenterConfig:
    """Boundaries governing streaming reasoning segmentation."""

    min_chars: int = DEFAULT_MIN_CHARS
    max_chars: int = DEFAULT_MAX_CHARS

    def __post_init__(self) -> None:
        if self.min_chars < 1:
            raise ValueError("min_chars must be >= 1")
        if self.max_chars <= self.min_chars:
            raise ValueError("max_chars must be > min_chars")


class ReasoningSegmenter:
    """Incremental buffer that splits reasoning tokens into bounded evaluation steps.

    Rules:
    - Emit on ``\\n\\n`` once the buffered candidate has at least ``min_chars`` (200).
    - Force-split at the latest sentence/line boundary (``.``, ``?``, ``!``, ``\\n``)
      before ``max_chars`` (1,000), falling back to whitespace or hard length cap.
    - Merge ``<200`` character fragments into the subsequent step.
    - Flush any remaining non-empty text cleanly on EOF.
    """

    def __init__(self, config: SegmenterConfig | None = None) -> None:
        self.config = config or SegmenterConfig()
        self._buffer: str = ""
        self._pending_cr: bool = False

    @property
    def buffered_chars(self) -> int:
        """Return the current buffered character count."""
        return len(self._buffer)

    def reset(self) -> None:
        """Clear all buffered text."""
        self._buffer = ""
        self._pending_cr = False

    def feed(self, chunk: str) -> list[str]:
        """Append a streaming text chunk and return zero or more completed steps."""
        if not chunk:
            return []
        normalized = self._normalize_newlines(chunk)
        if not normalized:
            return []
        if not self._buffer:
            normalized = normalized.lstrip()
            if not normalized:
                return []
        self._buffer += normalized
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
            steps.append(tail)
        return steps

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

        while self._buffer:
            emitted = self._try_emit_paragraph(min_chars=min_chars, max_chars=max_chars)
            if emitted is not None:
                steps.append(emitted)
                continue

            if len(self._buffer) >= max_chars:
                forced = self._force_split(min_chars=min_chars, max_chars=max_chars)
                if forced:
                    steps.append(forced)
                continue

            break

        return steps

    def _try_emit_paragraph(self, *, min_chars: int, max_chars: int) -> str | None:
        search_from = 0
        while True:
            idx = self._buffer.find("\n\n", search_from)
            # Only match \n\n fully visible within the max_chars trigger window so
            # single-block and 1-char streaming observe identical paragraph boundaries.
            if idx == -1 or idx + 2 > max_chars:
                return None

            candidate = self._buffer[:idx].strip()
            if len(candidate) >= min_chars:
                self._buffer = self._buffer[idx + 2 :].lstrip()
                return candidate

            # Keep <200 char fragments merged with following content.
            search_from = idx + 2

    def _force_split(self, *, min_chars: int, max_chars: int) -> str:
        limit = max_chars - 1
        window = self._buffer[:max_chars]
        split_at = self._find_force_split_index(
            window=window,
            min_chars=min_chars,
            limit=limit,
        )
        step = self._buffer[:split_at].strip()
        self._buffer = self._buffer[split_at:].lstrip()
        return step

    @staticmethod
    def _find_force_split_index(*, window: str, min_chars: int, limit: int) -> int:
        # Prefer sentence/line boundaries followed by whitespace so decimals like 3.14 stay intact.
        for idx in range(limit - 1, min_chars - 2, -1):
            ch = window[idx]
            is_space_after = idx + 1 < len(window) and window[idx + 1].isspace()
            is_clean_boundary = ch == "\n" or (ch in _BOUNDARY_CHARS and is_space_after)
            if is_clean_boundary and len(window[: idx + 1].strip()) >= min_chars:
                return idx + 1

        # Second pass: any sentence/line boundary before limit yielding >= min_chars.
        for idx in range(limit - 1, min_chars - 2, -1):
            ch = window[idx]
            if ch in _BOUNDARY_CHARS and len(window[: idx + 1].strip()) >= min_chars:
                return idx + 1

        # Third pass: latest whitespace boundary before limit yielding >= min_chars.
        for idx in range(limit - 1, min_chars - 2, -1):
            if window[idx].isspace() and len(window[:idx].strip()) >= min_chars:
                return idx

        # Final fallback: hard cap strictly before max_chars.
        return limit

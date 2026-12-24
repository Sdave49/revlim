"""Universal streaming visible-output degeneration guard for all models."""

from __future__ import annotations

import hashlib
import re
import time
from collections import deque
from dataclasses import dataclass
from enum import StrEnum

_DIVIDER_OR_SPACE_RE = re.compile(r"^[\s|\-:=+*#`~_.]+$")
_TRIVIAL_LINE_RE = re.compile(r"^[\s|\-:=+*#`~_{}\[\]().,;]+$")
_FENCE_RE = re.compile(r"^\s*(?:```|~~~)")
_WORD_RE = re.compile(r"[a-z0-9]+")


class OutputLoopKind(StrEnum):
    """Classification of detected visible-output degeneration."""

    NONE = "none"
    EXACT_CHAR_CYCLE = "exact_char_cycle"
    DUPLICATE_LINE_LOOP = "duplicate_line_loop"
    PARAGRAPH_LOOP = "paragraph_loop"
    NGRAM_SHINGLE_SATURATION = "ngram_shingle_saturation"


@dataclass(frozen=True, slots=True)
class OutputGuardConfig:
    """Thresholds tuned to catch runaway loops while sparing tables and code."""

    max_tail_chars: int = 3200
    scan_stride_chars: int = 64
    min_char_cycle_span: int = 240
    max_char_period: int = 180
    min_line_chars: int = 20
    max_consecutive_lines: int = 5
    max_line_period: int = 8
    min_line_cycles: int = 3
    max_lines_window: int = 48
    min_paragraph_chars: int = 60
    min_paragraph_repeats: int = 3
    max_paragraphs_window: int = 32
    shingle_size: int = 5
    min_shingles: int = 100
    max_unique_shingle_ratio: float = 0.35
    fence_extra_repeats: int = 2


@dataclass(frozen=True, slots=True)
class OutputGuardEvent:
    """Result returned by OutputGuard.feed()."""

    should_stop: bool
    reason: OutputLoopKind
    confidence: float
    detail: str
    repeated_span_chars: int
    chars_seen: int
    eval_ms: float


def _detect_exact_char_cycle(
    tail: str,
    *,
    min_span_chars: int,
    max_period: int,
    in_code_fence: bool,
    fence_extra: int,
) -> tuple[bool, int, int]:
    """Detect repeating trailing substring cycles without regex backtracking."""
    n_total = len(tail)
    if n_total < min_span_chars:
        return False, 0, 0

    candidates: list[int] = [n_total]
    sp_idx = tail.rfind(" ")
    if sp_idx > min_span_chars:
        candidates.append(sp_idx + 1)
    nl_idx = tail.rfind("\n")
    if nl_idx > min_span_chars:
        candidates.append(nl_idx + 1)

    for end in candidates:
        max_p = min(max_period, end // 3)
        for p in range(1, max_p + 1):
            unit = tail[end - p : end]
            if tail[end - 2 * p : end - p] != unit:
                continue
            if _DIVIDER_OR_SPACE_RE.fullmatch(unit):
                continue
            reps = 2
            pos = end - 3 * p
            while pos >= 0 and tail[pos : pos + p] == unit:
                reps += 1
                pos -= p
            if p <= 4:
                need_reps = 40
            elif p <= 12:
                need_reps = 12 + (fence_extra if in_code_fence else 0)
            else:
                need_reps = 6 + (fence_extra if in_code_fence else 0)
            span = reps * p
            if reps >= need_reps and span >= min_span_chars:
                return True, p, span
    return False, 0, 0


class OutputGuard:
    """Streaming detector for repeating text, lines, paragraphs, and token soup."""

    def __init__(self, config: OutputGuardConfig | None = None) -> None:
        self._cfg = config or OutputGuardConfig()
        self._tail = ""
        self._prose_tail = ""
        self._line_buf = ""
        self._in_code_fence = False
        self._chars_seen = 0
        self._chars_since_scan = 0
        self._recent_lines: deque[tuple[str, bool]] = deque(
            maxlen=self._cfg.max_lines_window
        )
        self._para_lines: list[str] = []
        self._para_in_fence = False
        self._para_hashes: deque[str] = deque(
            maxlen=self._cfg.max_paragraphs_window
        )

    @property
    def tail_length(self) -> int:
        return len(self._tail)

    @property
    def in_code_fence(self) -> bool:
        return self._in_code_fence

    def reset(self) -> None:
        self._tail = ""
        self._prose_tail = ""
        self._line_buf = ""
        self._in_code_fence = False
        self._chars_seen = 0
        self._chars_since_scan = 0
        self._recent_lines.clear()
        self._para_lines.clear()
        self._para_in_fence = False
        self._para_hashes.clear()

    def _event(
        self,
        t0: float,
        *,
        stop: bool = False,
        reason: OutputLoopKind = OutputLoopKind.NONE,
        confidence: float = 0.0,
        detail: str = "",
        span: int = 0,
    ) -> OutputGuardEvent:
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return OutputGuardEvent(
            should_stop=stop,
            reason=reason,
            confidence=confidence,
            detail=detail,
            repeated_span_chars=span,
            chars_seen=self._chars_seen,
            eval_ms=dt_ms,
        )

    def _finalize_paragraph(self, t0: float) -> OutputGuardEvent | None:
        if not self._para_lines:
            return None
        was_fence = self._para_in_fence
        joined = " ".join(self._para_lines)
        self._para_lines.clear()
        norm = " ".join(joined.strip().split()).lower()
        min_len = 120 if was_fence else self._cfg.min_paragraph_chars
        if len(norm) < min_len:
            return None
        digest = hashlib.sha256(
            norm.encode("utf-8", errors="replace")
        ).hexdigest()[:16]
        self._para_hashes.append(digest)
        hits = self._para_hashes.count(digest)
        need = self._cfg.min_paragraph_repeats + (
            1 if was_fence else 0
        )
        if hits >= need:
            return self._event(
                t0,
                stop=True,
                reason=OutputLoopKind.PARAGRAPH_LOOP,
                confidence=min(1.0, 0.78 + 0.07 * (hits - need)),
                detail=f"Paragraph repeated {hits} times (hash={digest[:8]})",
                span=len(norm) * hits,
            )
        return None

    def _check_line_loop(self, t0: float) -> OutputGuardEvent | None:
        lines = list(self._recent_lines)
        m = len(lines)
        if m < self._cfg.min_line_cycles:
            return None
        last_txt, last_fence = lines[-1]
        consec = 1
        idx = m - 2
        while idx >= 0 and lines[idx][0] == last_txt:
            consec += 1
            idx -= 1
        need_consec = self._cfg.max_consecutive_lines + (
            self._cfg.fence_extra_repeats if last_fence else 0
        )
        if consec >= need_consec:
            return self._event(
                t0,
                stop=True,
                reason=OutputLoopKind.DUPLICATE_LINE_LOOP,
                confidence=0.92,
                detail=f"Identical line repeated {consec} times",
                span=len(last_txt) * consec,
            )

        texts = [item[0] for item in lines]
        max_p = min(self._cfg.max_line_period, m // 3)
        for p in range(2, max_p + 1):
            unit = texts[-p:]
            if texts[-2 * p : -p] != unit:
                continue
            reps = 2
            pos = m - 3 * p
            while pos >= 0 and texts[pos : pos + p] == unit:
                reps += 1
                pos -= p
            any_fence = any(item[1] for item in lines[-p:])
            need_reps = self._cfg.min_line_cycles + (
                1 if any_fence else 0
            )
            span = sum(len(s) for s in unit) * reps
            if reps >= need_reps and span >= 6 * self._cfg.min_line_chars:
                return self._event(
                    t0,
                    stop=True,
                    reason=OutputLoopKind.DUPLICATE_LINE_LOOP,
                    confidence=0.94,
                    detail=f"Line cycle period={p} repeated {reps} times",
                    span=span,
                )
        return None

    def _process_completed_line(
        self,
        raw_line: str,
        t0: float,
    ) -> OutputGuardEvent | None:
        if _FENCE_RE.match(raw_line):
            para_ev = self._finalize_paragraph(t0)
            self._in_code_fence = not self._in_code_fence
            self._para_in_fence = self._in_code_fence
            return para_ev

        if not self._in_code_fence:
            self._prose_tail = (self._prose_tail + raw_line + "\n")[
                -self._cfg.max_tail_chars :
            ]

        norm = " ".join(raw_line.strip().split())
        if not norm:
            return self._finalize_paragraph(t0)

        if not self._para_lines:
            self._para_in_fence = self._in_code_fence
        self._para_lines.append(raw_line)

        if len(norm) >= self._cfg.min_line_chars and not _TRIVIAL_LINE_RE.fullmatch(
            norm
        ):
            self._recent_lines.append((norm, self._in_code_fence))
            line_ev = self._check_line_loop(t0)
            if line_ev is not None:
                return line_ev
        return None

    def _check_shingle_saturation(self, t0: float) -> OutputGuardEvent | None:
        if self._in_code_fence or len(self._prose_tail) < 1200:
            return None
        words = _WORD_RE.findall(self._prose_tail[-2000:].lower())
        k = self._cfg.shingle_size
        total = len(words) - k + 1
        if total < self._cfg.min_shingles:
            return None
        unique = len({tuple(words[i : i + k]) for i in range(total)})
        ratio = unique / total
        if ratio <= self._cfg.max_unique_shingle_ratio:
            return self._event(
                t0,
                stop=True,
                reason=OutputLoopKind.NGRAM_SHINGLE_SATURATION,
                confidence=round(min(0.95, 1.0 - ratio), 3),
                detail=(
                    f"Unique {k}-gram ratio dropped to {ratio:.2f} "
                    f"({unique}/{total})"
                ),
                span=len(self._prose_tail[-2000:]),
            )
        return None

    def feed(self, delta: str) -> OutputGuardEvent:
        """Ingest a streamed visible-output delta and return loop status."""
        t0 = time.perf_counter()
        if not delta:
            return self._event(t0)

        self._chars_seen += len(delta)
        self._chars_since_scan += len(delta)
        self._tail = (self._tail + delta)[-self._cfg.max_tail_chars :]
        self._line_buf += delta

        while "\n" in self._line_buf:
            raw_line, self._line_buf = self._line_buf.split("\n", 1)
            ev = self._process_completed_line(raw_line, t0)
            if ev is not None:
                return ev

        should_scan = (
            self._chars_since_scan >= self._cfg.scan_stride_chars
            or len(delta) >= self._cfg.scan_stride_chars
            or "\n" in delta
        )
        if not should_scan:
            return self._event(t0)
        self._chars_since_scan = 0

        if not self._in_code_fence and "\n" not in self._tail:
            self._prose_tail = self._tail[-self._cfg.max_tail_chars :]

        hit, period, span = _detect_exact_char_cycle(
            self._tail,
            min_span_chars=self._cfg.min_char_cycle_span,
            max_period=self._cfg.max_char_period,
            in_code_fence=self._in_code_fence,
            fence_extra=self._cfg.fence_extra_repeats,
        )
        if hit:
            return self._event(
                t0,
                stop=True,
                reason=OutputLoopKind.EXACT_CHAR_CYCLE,
                confidence=0.96,
                detail=f"Repeating char cycle period={period} span={span}",
                span=span,
            )

        shingle_ev = self._check_shingle_saturation(t0)
        if shingle_ev is not None:
            return shingle_ev

        return self._event(t0)

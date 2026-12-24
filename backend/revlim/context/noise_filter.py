"""Cache-safe deterministic tool-output noise trimmer and local spill store."""

from __future__ import annotations

import copy
import json
import os
import re
import tempfile
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from revlim.core.envelope import (
    NormalizedRequestEnvelope,
    ProtocolKind,
    ToolResultEvent,
)
from revlim.core.sessions import SessionState

_HEX_ID_RE = re.compile(r"^[0-9a-f]{16,32}$")

_LOCK_OR_BUNDLE_TOKENS = (
    "package-lock.json",
    "yarn.lock",
    "pnpm-lock.yaml",
    "cargo.lock",
    "poetry.lock",
    "uv.lock",
    "composer.lock",
    "gemfile.lock",
    ".min.js",
    ".min.css",
    ".bundle.js",
    "/dist/",
    "/build/",
    "/node_modules/",
)

_ERR_LINE_TOKENS = (
    "traceback (most recent call last)",
    "assertionerror",
    "syntaxerror",
    "typeerror",
    "valueerror",
    "keyerror",
    "attributeerror",
    "importerror",
    "modulenotfounderror",
    "runtimeerror",
    "error:",
    "fatal:",
    "panic:",
    "failed",
    "npm err!",
    "e       ",
)


@dataclass(frozen=True, slots=True)
class NoiseFilterConfig:
    """Deterministic trimming bounds and safety ratios."""

    min_chars_to_trim: int = 4000
    max_trimmed_chars: int = 3200
    min_chars_saved: int = 500
    min_reduction_ratio: float = 0.20
    head_lines: int = 20
    tail_lines: int = 30
    max_error_lines: int = 48
    minified_avg_line_chars: int = 350

    def __post_init__(self) -> None:
        if self.min_chars_to_trim < 200:
            raise ValueError("min_chars_to_trim must be >= 200")
        if self.max_trimmed_chars < 200:
            raise ValueError("max_trimmed_chars must be >= 200")
        if not (0.0 < self.min_reduction_ratio < 1.0):
            raise ValueError("min_reduction_ratio must be in (0, 1)")


@dataclass(frozen=True, slots=True)
class TrimmedBlockSummary:
    """Audit record for one tool result evaluated by NoiseFilter."""

    call_id: str
    tool_name: str
    target: str
    kind: str
    content_sha16: str
    original_chars: int
    trimmed_chars: int
    chars_saved: int
    applied: bool
    skipped_reason: str


@dataclass(frozen=True, slots=True)
class NoiseFilterResult:
    """Result returned by NoiseFilter.apply()."""

    payload: dict[str, Any]
    modified: bool
    shadow_only: bool
    blocks_trimmed: int
    blocks_would_trim: int
    blocks_skipped_cache_guard: int
    chars_saved: int
    shadow_chars_would_save: int
    summaries: tuple[TrimmedBlockSummary, ...]
    eval_ms: float


class SpillStore:
    """Bounded local disk archive storing full untrimmed tool outputs."""

    def __init__(
        self,
        spill_dir: str | Path,
        *,
        max_files: int = 200,
    ) -> None:
        if max_files < 1:
            raise ValueError("max_files must be >= 1")
        self._dir = Path(spill_dir)
        self._max_files = max_files
        self._lock = threading.RLock()

    @property
    def spill_dir(self) -> Path:
        return self._dir

    def write(self, sha16: str, raw_text: str) -> Path | None:
        if not _HEX_ID_RE.fullmatch(sha16):
            raise ValueError(f"Invalid spill id: {sha16!r}")
        with self._lock:
            self._dir.mkdir(parents=True, exist_ok=True)
            target = self._dir / f"{sha16}.txt"
            if target.exists():
                return target
            fd, tmp_name = tempfile.mkstemp(
                dir=str(self._dir), prefix=".spill-", suffix=".tmp"
            )
            try:
                with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
                    fh.write(raw_text)
                os.replace(tmp_name, target)
            except Exception:
                Path(tmp_name).unlink(missing_ok=True)
                raise
            self._prune_locked()
            return target

    def read(self, sha16: str) -> str | None:
        if not _HEX_ID_RE.fullmatch(sha16):
            return None
        target = self._dir / f"{sha16}.txt"
        if not target.exists():
            return None
        return target.read_text(encoding="utf-8", errors="replace")

    def _prune_locked(self) -> None:
        files = sorted(
            self._dir.glob("*.txt"),
            key=lambda p: p.stat().st_mtime_ns,
        )
        excess = len(files) - self._max_files
        for stale in files[: max(0, excess)]:
            stale.unlink(missing_ok=True)


def _classify_output_kind(text: str, target: str) -> str:
    low_t = (target or "").replace("\\", "/").lower()
    if any(tok in low_t for tok in _LOCK_OR_BUNDLE_TOKENS):
        return "lockfile_or_bundle"
    lines = text.splitlines()
    if lines and (len(text) / max(1, len(lines))) >= 350:
        stripped = text.lstrip()
        if stripped.startswith(("{", "[")):
            return "giant_json"
        return "minified_blob"
    stripped = text.lstrip()
    if stripped.startswith(("{", "[")) and text.rstrip().endswith(("}", "]")):
        return "giant_json"
    return "verbose_log"


def _is_error_line(line: str) -> bool:
    low = line.lower()
    return any(tok in low for tok in _ERR_LINE_TOKENS)


def _trim_lock_or_minified(
    text: str,
    *,
    max_body: int,
) -> str:
    head_n = max(120, max_body // 2 - 40)
    tail_n = max(120, max_body - head_n - 80)
    omitted = max(0, len(text) - head_n - tail_n)
    return (
        f"{text[:head_n]}\n"
        f"[... omitted {omitted:,} chars of lockfile/minified content ...]\n"
        f"{text[-tail_n:]}"
    )


def _trim_giant_json(text: str, *, max_body: int) -> str:
    summary = ""
    if len(text) <= 2_000_000:
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                keys = list(parsed.keys())[:12]
                summary = (
                    f"[JSON object: {len(parsed)} top-level keys; "
                    f"sample={keys}]\n"
                )
            elif isinstance(parsed, list):
                summary = f"[JSON array: {len(parsed)} items]\n"
        except (json.JSONDecodeError, ValueError):
            summary = ""
    avail = max(240, max_body - len(summary))
    return summary + _trim_lock_or_minified(text, max_body=avail)


def _trim_verbose_log(
    text: str,
    *,
    cfg: NoiseFilterConfig,
    max_body: int,
) -> str:
    lines = text.splitlines()
    n_lines = len(lines)
    if n_lines <= cfg.head_lines + cfg.tail_lines:
        return _trim_lock_or_minified(text, max_body=max_body)

    head_end = cfg.head_lines
    tail_start = n_lines - cfg.tail_lines

    keep_mid: set[int] = set()
    err_kept = 0
    for idx in range(head_end, tail_start):
        if _is_error_line(lines[idx]):
            for near in (idx - 1, idx, idx + 1):
                if head_end <= near < tail_start:
                    keep_mid.add(near)
            err_kept += 1
            if err_kept >= cfg.max_error_lines:
                break

    out_lines: list[str] = list(lines[:head_end])
    cursor = head_end
    for idx in sorted(keep_mid):
        if idx > cursor:
            out_lines.append(f"[... omitted {idx - cursor:,} lines ...]")
        out_lines.append(lines[idx])
        cursor = idx + 1
    if tail_start > cursor:
        out_lines.append(f"[... omitted {tail_start - cursor:,} lines ...]")
    out_lines.extend(lines[tail_start:])

    body = "\n".join(out_lines)
    if len(body) > max_body:
        head_n = max(180, max_body // 2 - 40)
        tail_n = max(180, max_body - head_n - 80)
        cut = max(0, len(body) - head_n - tail_n)
        body = (
            f"{body[:head_n]}\n"
            f"[... condensed {cut:,} extra chars ...]\n"
            f"{body[-tail_n:]}"
        )
    return body


def deterministic_trim_text(
    raw_text: str,
    *,
    sha16: str,
    target: str = "",
    config: NoiseFilterConfig | None = None,
) -> tuple[str, str]:
    """Deterministically compress raw_text purely from (raw_text, target, config)."""
    cfg = config or NoiseFilterConfig()
    kind = _classify_output_kind(raw_text, target)
    max_body = max(200, cfg.max_trimmed_chars - 160)

    if kind in ("lockfile_or_bundle", "minified_blob"):
        body = _trim_lock_or_minified(raw_text, max_body=max_body)
    elif kind == "giant_json":
        body = _trim_giant_json(raw_text, max_body=max_body)
    else:
        body = _trim_verbose_log(raw_text, cfg=cfg, max_body=max_body)

    header = (
        f"[RevLim trimmed {len(raw_text):,} -> {len(body):,} chars | "
        f"kind={kind} | ref=spill:{sha16}]"
    )
    return f"{header}\n{body}", kind


def _apply_replacement(
    payload: dict[str, Any],
    protocol: ProtocolKind,
    res: ToolResultEvent,
    new_text: str,
) -> bool:
    if protocol == ProtocolKind.OPENAI_CHAT:
        msgs = payload.get("messages")
        if not isinstance(msgs, list) or res.message_index >= len(msgs):
            return False
        msg = msgs[res.message_index]
        if not isinstance(msg, dict):
            return False
        content = msg.get("content")
        if isinstance(content, str):
            msg["content"] = new_text
            return True
        if isinstance(content, list):
            msg["content"] = [{"type": "text", "text": new_text}]
            return True
        return False

    if protocol == ProtocolKind.ANTHROPIC_MESSAGES:
        msgs = payload.get("messages")
        if not isinstance(msgs, list) or res.message_index >= len(msgs):
            return False
        msg = msgs[res.message_index]
        content = msg.get("content") if isinstance(msg, dict) else None
        if not isinstance(content, list) or res.block_index >= len(content):
            return False
        blk = content[res.block_index]
        if not isinstance(blk, dict):
            return False
        if isinstance(blk.get("content"), str):
            blk["content"] = new_text
            return True
        if isinstance(blk.get("content"), list):
            blk["content"] = [{"type": "text", "text": new_text}]
            return True
        return False

    if protocol == ProtocolKind.OPENAI_RESPONSES:
        inp = payload.get("input")
        if not isinstance(inp, list) or res.message_index >= len(inp):
            return False
        item = inp[res.message_index]
        if not isinstance(item, dict):
            return False
        if isinstance(item.get("output"), str):
            item["output"] = new_text
            return True
        if isinstance(item.get("output"), list):
            item["output"] = [{"type": "input_text", "text": new_text}]
            return True
        return False

    return False


class NoiseFilter:
    """Cache-safe deterministic context trimmer with local spill archival."""

    def __init__(
        self,
        config: NoiseFilterConfig | None = None,
        *,
        spill_store: SpillStore | None = None,
    ) -> None:
        self._cfg = config or NoiseFilterConfig()
        self._spill = spill_store

    @property
    def config(self) -> NoiseFilterConfig:
        return self._cfg

    def _session_cache(
        self,
        session: SessionState | None,
    ) -> OrderedDict[str, tuple[str, str]]:
        if session is None:
            return OrderedDict()
        bucket = session.custom_state.setdefault("noise_filter", {})
        cache = bucket.get("trimmed_cache")
        if not isinstance(cache, OrderedDict):
            cache = OrderedDict()
            bucket["trimmed_cache"] = cache
        return cache

    def apply(
        self,
        payload: dict[str, Any],
        envelope: NormalizedRequestEnvelope,
        *,
        session: SessionState | None = None,
        shadow_mode: bool = False,
    ) -> NoiseFilterResult:
        """Trim bloated tool outputs while preserving prompt-cache prefixes."""
        t0 = time.perf_counter()
        if not envelope.tool_results:
            return NoiseFilterResult(
                payload=payload,
                modified=False,
                shadow_only=shadow_mode,
                blocks_trimmed=0,
                blocks_would_trim=0,
                blocks_skipped_cache_guard=0,
                chars_saved=0,
                shadow_chars_would_save=0,
                summaries=(),
                eval_ms=(time.perf_counter() - t0) * 1000.0,
            )

        target_by_id = {
            tc.call_id: tc.target for tc in envelope.tool_calls if tc.call_id
        }
        trimmed_cache = self._session_cache(session)
        immutable_hashes = (
            session.immutable_tool_result_hashes if session is not None else set()
        )

        replacements: list[tuple[ToolResultEvent, str]] = []
        summaries: list[TrimmedBlockSummary] = []
        blocks_trimmed = 0
        blocks_would_trim = 0
        blocks_skipped_cache = 0
        chars_saved = 0
        shadow_chars_saved = 0

        for res in envelope.tool_results:
            sha32 = res.content_sha256
            sha16 = sha32[:16]
            target = target_by_id.get(res.call_id, "")
            orig_len = res.char_len

            if orig_len < self._cfg.min_chars_to_trim:
                if session is not None and sha32 not in trimmed_cache:
                    session.mark_tool_hash_immutable(sha32)
                continue

            # Rule 1: Never trim anything previously sent untrimmed in this session.
            if sha32 in immutable_hashes:
                blocks_skipped_cache += 1
                summaries.append(
                    TrimmedBlockSummary(
                        call_id=res.call_id,
                        tool_name=res.tool_name,
                        target=target,
                        kind="immutable_history",
                        content_sha16=sha16,
                        original_chars=orig_len,
                        trimmed_chars=orig_len,
                        chars_saved=0,
                        applied=False,
                        skipped_reason="already_sent_untrimmed",
                    )
                )
                continue

            cached_entry = trimmed_cache.get(sha32)
            already_trimmed = cached_entry is not None

            # Rule 2: Never trim a NEW block sitting behind a cache breakpoint.
            if res.before_cache_breakpoint and not already_trimmed:
                if session is not None:
                    session.mark_tool_hash_immutable(sha32)
                blocks_skipped_cache += 1
                summaries.append(
                    TrimmedBlockSummary(
                        call_id=res.call_id,
                        tool_name=res.tool_name,
                        target=target,
                        kind="cached_prefix",
                        content_sha16=sha16,
                        original_chars=orig_len,
                        trimmed_chars=orig_len,
                        chars_saved=0,
                        applied=False,
                        skipped_reason="before_cache_breakpoint",
                    )
                )
                continue

            if cached_entry is not None:
                trimmed_txt, kind = cached_entry
                trimmed_cache.move_to_end(sha32)
            else:
                trimmed_txt, kind = deterministic_trim_text(
                    res.content_text,
                    sha16=sha16,
                    target=target,
                    config=self._cfg,
                )

            saved = orig_len - len(trimmed_txt)
            min_need = max(
                self._cfg.min_chars_saved,
                int(orig_len * self._cfg.min_reduction_ratio),
            )
            if saved < min_need:
                if session is not None and not already_trimmed:
                    session.mark_tool_hash_immutable(sha32)
                summaries.append(
                    TrimmedBlockSummary(
                        call_id=res.call_id,
                        tool_name=res.tool_name,
                        target=target,
                        kind=kind,
                        content_sha16=sha16,
                        original_chars=orig_len,
                        trimmed_chars=orig_len,
                        chars_saved=0,
                        applied=False,
                        skipped_reason="insufficient_savings",
                    )
                )
                continue

            if shadow_mode and not already_trimmed:
                # Shadow mode sends raw text upstream -> lock hash immutable so
                # switching to active mid-session will never bust this cache prefix.
                if session is not None:
                    session.mark_tool_hash_immutable(sha32)
                blocks_would_trim += 1
                shadow_chars_saved += saved
                summaries.append(
                    TrimmedBlockSummary(
                        call_id=res.call_id,
                        tool_name=res.tool_name,
                        target=target,
                        kind=kind,
                        content_sha16=sha16,
                        original_chars=orig_len,
                        trimmed_chars=len(trimmed_txt),
                        chars_saved=saved,
                        applied=False,
                        skipped_reason="shadow_mode",
                    )
                )
                continue

            if not already_trimmed and self._spill is not None:
                self._spill.write(sha16, res.content_text)
            if session is not None and not already_trimmed:
                trimmed_cache[sha32] = (trimmed_txt, kind)
                while len(trimmed_cache) > 256:
                    trimmed_cache.popitem(last=False)
            replacements.append((res, trimmed_txt))
            blocks_trimmed += 1
            chars_saved += saved
            summaries.append(
                TrimmedBlockSummary(
                    call_id=res.call_id,
                    tool_name=res.tool_name,
                    target=target,
                    kind=kind,
                    content_sha16=sha16,
                    original_chars=orig_len,
                    trimmed_chars=len(trimmed_txt),
                    chars_saved=saved,
                    applied=True,
                    skipped_reason="",
                )
            )

        out_payload = payload
        modified = False
        if replacements:
            out_payload = copy.deepcopy(payload)
            for res, new_text in replacements:
                if _apply_replacement(
                    out_payload, envelope.protocol, res, new_text
                ):
                    modified = True

        return NoiseFilterResult(
            payload=out_payload,
            modified=modified,
            shadow_only=shadow_mode,
            blocks_trimmed=blocks_trimmed,
            blocks_would_trim=blocks_would_trim,
            blocks_skipped_cache_guard=blocks_skipped_cache,
            chars_saved=chars_saved,
            shadow_chars_would_save=shadow_chars_saved,
            summaries=tuple(summaries),
            eval_ms=(time.perf_counter() - t0) * 1000.0,
        )

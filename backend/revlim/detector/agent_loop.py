"""Layer 2 Cross-Turn Agent Doom-Loop Breaker for RevLim v2.0.

Detects repeating failures, A->B->A->B patch oscillations, exact tool spins,
and zero-progress edit churn across OpenAI Chat, OpenAI Responses, and
Anthropic Messages without requiring visible chain-of-thought.
"""

from __future__ import annotations

import hashlib
import re
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from revlim.config import scrub_secrets
from revlim.core.envelope import (
    NormalizedRequestEnvelope,
    ProtocolKind,
    ToolResultEvent,
)
from revlim.core.sessions import SessionState

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_ISO_TS_RE = re.compile(
    r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?Z?\b"
)
_TIME_RE = re.compile(r"\b\d{2}:\d{2}:\d{2}(?:\.\d+)?\b")
_DUR_RE = re.compile(r"\b\d+(?:\.\d+)?\s*(?:ms|s|sec|secs|seconds)\b", re.I)
_HEX_RE = re.compile(r"0x[0-9a-fA-F]{4,}")
_UUID_RE = re.compile(
    r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.I
)
_PID_RE = re.compile(r"\b(?:pid|port)[=:\s]+\d+\b", re.I)
_LINE_NO_RE = re.compile(r"(?:line\s+\d+|:\d+(?::\d+)?)", re.I)
_TMP_RE = re.compile(r"(?:tmp|temp)[_-]?[a-z0-9]{4,}", re.I)

_FAIL_COUNT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(\d+)\s+failed\b", re.I),
    re.compile(r"\bfound\s+(\d+)\s+errors?\b", re.I),
    re.compile(r"\b(\d+)\s+errors?\b", re.I),
    re.compile(r"\btests?:\s*(\d+)\s+failed\b", re.I),
    re.compile(r"\bfailures?\s*[:=]\s*(\d+)\b", re.I),
)

_ERR_LINE_HINTS = (
    "error",
    "exception",
    "failed",
    "assert",
    "traceback",
    "cannot ",
    "undefined",
    "not found",
    "exit code",
    "returncode",
)

_MUTATING_HINTS = (
    "edit",
    "write",
    "replace",
    "patch",
    "create",
    "update",
    "insert",
    "delete",
    "remove",
    "save",
    "modify",
    "apply",
)

_READ_HINTS = (
    "read",
    "view",
    "cat",
    "list",
    "ls",
    "glob",
    "grep",
    "search",
    "find",
    "rg",
    "stat",
    "inspect",
    "show",
)


class AgentLoopKind(StrEnum):
    """Classification of detected cross-turn agent doom loops."""

    NONE = "none"
    IDENTICAL_ERROR_REPEAT = "identical_error_repeat"
    ACTION_OSCILLATION = "action_oscillation"
    EXACT_TOOL_REPEAT = "exact_tool_repeat"
    EDIT_FAIL_CHURN = "edit_fail_churn"


@dataclass(frozen=True, slots=True)
class AgentLoopConfig:
    """Thresholds balancing aggressive loop catching with progress immunity."""

    window_steps: int = 24
    max_identical_errors: int = 3
    max_exact_mutating_repeats: int = 3
    max_exact_read_repeats: int = 4
    max_edit_churn: int = 4
    hard_edit_churn_ceiling: int = 6
    max_oscillation_period: int = 4
    max_session_steps: int = 128

    def __post_init__(self) -> None:
        if self.window_steps < 4:
            raise ValueError("window_steps must be >= 4")
        if self.max_identical_errors < 2:
            raise ValueError("max_identical_errors must be >= 2")
        if self.max_exact_mutating_repeats < 2:
            raise ValueError("max_exact_mutating_repeats must be >= 2")
        if self.max_exact_read_repeats < 2:
            raise ValueError("max_exact_read_repeats must be >= 2")
        if self.max_edit_churn < 2:
            raise ValueError("max_edit_churn must be >= 2")


@dataclass(frozen=True, slots=True)
class ToolStepRecord:
    """Normalized paired (tool_call, tool_result) step in an agent timeline."""

    event_key: str
    tool_name: str
    target: str
    args_hash: str
    is_mutating: bool
    is_read_only: bool
    has_result: bool
    is_error: bool
    error_fp: str
    failure_count: int | None


@dataclass(frozen=True, slots=True)
class AgentLoopDecision:
    """Audit-ready verdict from Layer 2 AgentLoopDetector."""

    should_break: bool
    kind: AgentLoopKind
    confidence: float
    tool_name: str
    target: str
    strike_count: int
    detail: str
    nudge_text: str
    estimated_wasted_calls: int
    eval_ms: float


def _normalize_tool_name(name: str) -> str:
    return (name or "unknown").strip().lower()


def _normalize_target(target: str) -> str:
    clean = (target or "").strip().strip("'\"")
    clean = clean.replace("\\", "/")
    if clean.startswith("./"):
        clean = clean[2:]
    clean = " ".join(clean.split())
    if len(clean) >= 2 and clean[1] == ":" and clean[0].isalpha():
        clean = clean[0].lower() + clean[1:]
    return clean[:160]


def _classify_tool_role(tool_name: str) -> tuple[bool, bool]:
    low = _normalize_tool_name(tool_name)
    is_mut = any(h in low for h in _MUTATING_HINTS)
    is_read = (not is_mut) and any(h in low for h in _READ_HINTS)
    return is_mut, is_read


def extract_failure_count(text: str) -> int | None:
    """Extract numeric failure/error count from test/compiler output if present."""
    if not text:
        return None
    sample = _ANSI_RE.sub("", text[-3000:])
    for pat in _FAIL_COUNT_PATTERNS:
        matches = pat.findall(sample)
        if matches:
            try:
                return max(0, int(matches[-1]))
            except ValueError:
                continue
    return None


def fingerprint_error(text: str) -> str:
    """Compute a noise-resistant error fingerprint ignoring volatile tokens."""
    if not text:
        return ""
    cleaned = _ANSI_RE.sub("", text[:6000])
    cleaned = _ISO_TS_RE.sub("<ts>", cleaned)
    cleaned = _TIME_RE.sub("<time>", cleaned)
    cleaned = _DUR_RE.sub("<dur>", cleaned)
    cleaned = _HEX_RE.sub("<hex>", cleaned)
    cleaned = _UUID_RE.sub("<uuid>", cleaned)
    cleaned = _PID_RE.sub("<pid>", cleaned)
    cleaned = _TMP_RE.sub("<tmp>", cleaned)

    lines = [
        " ".join(ln.strip().split())
        for ln in cleaned.splitlines()
        if ln.strip()
    ]
    key_lines = [
        _LINE_NO_RE.sub(":<ln>", ln).lower()
        for ln in lines
        if any(h in ln.lower() for h in _ERR_LINE_HINTS)
    ]
    core = "\n".join(key_lines[-4:]) if key_lines else "\n".join(
        _LINE_NO_RE.sub(":<ln>", ln).lower() for ln in lines[-3:]
    )
    return hashlib.sha256(
        core.encode("utf-8", errors="replace")
    ).hexdigest()[:16]


_ERR_CACHE_LOCK = threading.Lock()
_ERR_META_CACHE: OrderedDict[str, tuple[bool, str, int | None]] = OrderedDict()
_ERR_CACHE_MAX = 512


def _resolve_result_error_meta(
    res: ToolResultEvent,
) -> tuple[bool, str, int | None]:
    """Cache normalized error metadata by content SHA-256 for replayed logs."""
    key = f"{res.content_sha256}:{int(bool(res.is_error))}"
    with _ERR_CACHE_LOCK:
        hit = _ERR_META_CACHE.get(key)
        if hit is not None:
            _ERR_META_CACHE.move_to_end(key)
            return hit
    fail_cnt = extract_failure_count(res.content_text)
    is_err = bool(res.is_error) or (fail_cnt is not None and fail_cnt > 0)
    err_fp = fingerprint_error(res.content_text) if is_err else ""
    val = (is_err, err_fp, fail_cnt)
    with _ERR_CACHE_LOCK:
        _ERR_META_CACHE[key] = val
        while len(_ERR_META_CACHE) > _ERR_CACHE_MAX:
            _ERR_META_CACHE.popitem(last=False)
    return val


def _pair_envelope_steps(
    envelope: NormalizedRequestEnvelope,
) -> list[ToolStepRecord]:
    """Pair ToolCallEvents with their matching ToolResultEvents deterministically."""
    res_by_id: dict[str, ToolResultEvent] = {}
    unmatched_results: list[ToolResultEvent] = []
    for res in envelope.tool_results:
        if res.call_id:
            res_by_id[res.call_id] = res
        else:
            unmatched_results.append(res)

    steps: list[ToolStepRecord] = []
    unmatched_idx = 0

    for idx, call in enumerate(envelope.tool_calls):
        res = res_by_id.get(call.call_id) if call.call_id else None
        if res is None and not call.call_id and unmatched_idx < len(
            unmatched_results
        ):
            res = unmatched_results[unmatched_idx]
            unmatched_idx += 1

        tname = _normalize_tool_name(call.name)
        target = _normalize_target(call.target)
        is_mut, is_read = _classify_tool_role(tname)
        has_res = res is not None
        if res is not None:
            is_err, err_fp, fail_cnt = _resolve_result_error_meta(res)
        else:
            is_err, err_fp, fail_cnt = False, "", None
        res_sha = res.content_sha256[:12] if res is not None else "pending"
        ev_key = (
            f"id:{call.call_id}:{res_sha}"
            if call.call_id
            else f"pos:{idx}:{tname}:{call.args_hash}:{res_sha}"
        )
        steps.append(
            ToolStepRecord(
                event_key=ev_key,
                tool_name=tname,
                target=target,
                args_hash=call.args_hash,
                is_mutating=is_mut,
                is_read_only=is_read,
                has_result=has_res,
                is_error=is_err,
                error_fp=err_fp,
                failure_count=fail_cnt,
            )
        )

    return steps


def _is_strictly_improving(counts: list[int | None]) -> bool:
    """Return True when recent concrete failure counts strictly decrease."""
    concrete = [c for c in counts if c is not None]
    if len(concrete) < 2:
        return False
    tail = concrete[-3:]
    return all(tail[i] < tail[i - 1] for i in range(1, len(tail)))


def _build_nudge_text(
    kind: AgentLoopKind,
    *,
    tool_name: str,
    target: str,
    strike_count: int,
    detail: str,
) -> str:
    safe_target = scrub_secrets(target or "(unspecified)")[:120]
    safe_detail = scrub_secrets(detail)[:220]
    return (
        f"[RevLim Circuit Breaker: {kind.value}]\n"
        f"Paused automated loop after {strike_count} strikes on "
        f"`{tool_name}` (`{safe_target}`).\n"
        f"Reason: {safe_detail}\n"
        "Next step: stop repeating edits or commands, summarize the "
        "conflicting assumptions you hit, and ask the user for direction."
    )


class AgentLoopDetector:
    """Deterministic cross-turn agent doom-loop detector with progress immunity."""

    def __init__(self, config: AgentLoopConfig | None = None) -> None:
        self._cfg = config or AgentLoopConfig()

    @property
    def config(self) -> AgentLoopConfig:
        return self._cfg

    def _merge_with_session(
        self,
        env_steps: list[ToolStepRecord],
        envelope: NormalizedRequestEnvelope,
        session: SessionState | None,
    ) -> list[ToolStepRecord]:
        if session is None:
            return env_steps[-self._cfg.window_steps :]

        bucket = session.custom_state.setdefault(
            "agent_loop",
            {
                "steps": [],
                "seen_keys": set(),
                "last_turn_count": 0,
                "last_call_ids": set(),
            },
        )
        prev_turns = int(bucket.get("last_turn_count") or 0)
        # Reset session timeline if client started a fresh shorter conversation
        if (
            not envelope.is_stateful_upstream
            and prev_turns > 0
            and envelope.turn_count < prev_turns
        ):
            bucket["steps"] = []
            bucket["seen_keys"] = set()
            bucket["last_call_ids"] = set()

        stored: list[ToolStepRecord] = bucket["steps"]
        seen: set[str] = bucket["seen_keys"]

        for step in env_steps:
            if step.event_key in seen:
                continue
            # Replace an earlier pending entry for the same call_id once result arrives
            if step.event_key.startswith("id:") and step.has_result:
                cid_prefix = step.event_key.rsplit(":", 1)[0] + ":pending"
                if cid_prefix in seen:
                    seen.discard(cid_prefix)
                    stored[:] = [s for s in stored if s.event_key != cid_prefix]
            stored.append(step)
            seen.add(step.event_key)

        if len(stored) > self._cfg.max_session_steps:
            trimmed = stored[-self._cfg.max_session_steps :]
            bucket["steps"] = trimmed
            bucket["seen_keys"] = {s.event_key for s in trimmed}
            stored = trimmed

        bucket["last_turn_count"] = envelope.turn_count
        return stored[-self._cfg.window_steps :]

    def _no_loop(self, t0: float) -> AgentLoopDecision:
        return AgentLoopDecision(
            should_break=False,
            kind=AgentLoopKind.NONE,
            confidence=0.0,
            tool_name="",
            target="",
            strike_count=0,
            detail="",
            nudge_text="",
            estimated_wasted_calls=0,
            eval_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def _trigger(
        self,
        t0: float,
        *,
        kind: AgentLoopKind,
        confidence: float,
        tool_name: str,
        target: str,
        strike_count: int,
        detail: str,
        wasted: int,
    ) -> AgentLoopDecision:
        return AgentLoopDecision(
            should_break=True,
            kind=kind,
            confidence=confidence,
            tool_name=tool_name,
            target=target,
            strike_count=strike_count,
            detail=detail,
            nudge_text=_build_nudge_text(
                kind,
                tool_name=tool_name,
                target=target,
                strike_count=strike_count,
                detail=detail,
            ),
            estimated_wasted_calls=max(1, wasted),
            eval_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def _check_identical_errors(
        self,
        steps: list[ToolStepRecord],
        t0: float,
    ) -> AgentLoopDecision | None:
        err_steps = [s for s in steps if s.is_error and s.error_fp]
        if len(err_steps) < self._cfg.max_identical_errors:
            return None

        # Anchor on the most recent failing step so resolved old errors don't fire
        last = err_steps[-1]
        if steps[-1].has_result and not steps[-1].is_error and (
            steps[-1].tool_name == last.tool_name
            and steps[-1].target == last.target
        ):
            return None

        matches: list[ToolStepRecord] = []
        for step in reversed(steps):
            if step.tool_name == last.tool_name and step.target == last.target:
                if step.has_result and not step.is_error:
                    break
                if step.is_error and step.error_fp == last.error_fp:
                    matches.append(step)
        matches.reverse()

        if len(matches) < self._cfg.max_identical_errors:
            return None
        if _is_strictly_improving([m.failure_count for m in matches]):
            return None

        return self._trigger(
            t0,
            kind=AgentLoopKind.IDENTICAL_ERROR_REPEAT,
            confidence=0.95,
            tool_name=last.tool_name,
            target=last.target,
            strike_count=len(matches),
            detail=(
                f"Identical error fingerprint `{last.error_fp[:8]}` repeated "
                f"{len(matches)} times without improvement."
            ),
            wasted=len(matches) - 1,
        )

    def _check_oscillation(
        self,
        steps: list[ToolStepRecord],
        t0: float,
    ) -> AgentLoopDecision | None:
        if len(steps) < 4:
            return None

        # 1. Projected mutating oscillation (e.g. edit_A -> edit_B -> edit_A -> edit_B)
        muts = [s for s in steps if s.is_mutating]
        has_any_err = any(s.is_error for s in steps[-8:])
        if len(muts) >= 4 and has_any_err:
            m_keys = [(s.tool_name, s.target, s.args_hash) for s in muts]
            for period in (2, 3):
                if len(m_keys) < 2 * period:
                    continue
                cyc = m_keys[-period:]
                if (
                    m_keys[-2 * period : -period] == cyc
                    and len(set(cyc)) >= 2
                ):
                    tail = muts[-1]
                    return self._trigger(
                        t0,
                        kind=AgentLoopKind.ACTION_OSCILLATION,
                        confidence=0.94,
                        tool_name=tail.tool_name,
                        target=tail.target,
                        strike_count=2 * period,
                        detail=(
                            f"Mutating actions oscillating in period-{period} "
                            "cycle while failures persist."
                        ),
                        wasted=period,
                    )

        # 2. Raw full-stream cycle containing at least one error
        full_keys = [
            (s.tool_name, s.target, s.args_hash, s.is_error) for s in steps
        ]
        max_p = min(self._cfg.max_oscillation_period, len(full_keys) // 2)
        for period in range(2, max_p + 1):
            cyc = full_keys[-period:]
            if full_keys[-2 * period : -period] != cyc:
                continue
            if len(set(cyc)) < 2:
                continue
            if not any(item[3] for item in cyc):
                continue
            recent_counts = [
                s.failure_count for s in steps[-2 * period :] if s.is_error
            ]
            if _is_strictly_improving(recent_counts):
                continue
            tail = steps[-1]
            return self._trigger(
                t0,
                kind=AgentLoopKind.ACTION_OSCILLATION,
                confidence=0.92,
                tool_name=tail.tool_name,
                target=tail.target,
                strike_count=2 * period,
                detail=(
                    f"Tool sequence oscillating in period-{period} failing loop."
                ),
                wasted=period,
            )

        return None

    def _check_exact_tool_repeat(
        self,
        steps: list[ToolStepRecord],
        t0: float,
    ) -> AgentLoopDecision | None:
        if len(steps) < self._cfg.max_exact_mutating_repeats:
            return None
        last = steps[-1]
        key = (last.tool_name, last.args_hash)
        consec = 0
        for step in reversed(steps):
            if (step.tool_name, step.args_hash) == key:
                consec += 1
            else:
                break
        threshold = (
            self._cfg.max_exact_read_repeats
            if last.is_read_only
            else self._cfg.max_exact_mutating_repeats
        )
        if consec < threshold:
            return None
        if last.is_error:
            counts = [s.failure_count for s in steps[-consec:]]
            if _is_strictly_improving(counts):
                return None

        return self._trigger(
            t0,
            kind=AgentLoopKind.EXACT_TOOL_REPEAT,
            confidence=0.90,
            tool_name=last.tool_name,
            target=last.target,
            strike_count=consec,
            detail=(
                f"Identical tool call `{last.tool_name}` with unchanged args "
                f"repeated {consec} consecutive times."
            ),
            wasted=consec - 1,
        )

    def _check_edit_fail_churn(
        self,
        steps: list[ToolStepRecord],
        t0: float,
    ) -> AgentLoopDecision | None:
        muts = [s for s in steps if s.is_mutating and s.target]
        if len(muts) < self._cfg.max_edit_churn:
            return None
        target = muts[-1].target

        # Collect suffix since the last clean non-edit verification pass
        edits = 0
        fail_steps: list[ToolStepRecord] = []
        for step in reversed(steps):
            if step.is_mutating and step.target == target:
                edits += 1
            elif step.is_error:
                fail_steps.append(step)
            elif step.has_result and not step.is_read_only and not step.is_mutating:
                # A passing command/test breaks the churn streak
                break
        fail_steps.reverse()

        if edits < self._cfg.max_edit_churn or len(fail_steps) < 3:
            return None

        counts = [s.failure_count for s in fail_steps]
        if _is_strictly_improving(counts):
            return None

        concrete = [c for c in counts if c is not None]
        stagnant_counts = len(concrete) >= 3 and concrete[-1] >= concrete[-3]
        fps = [s.error_fp for s in fail_steps if s.error_fp]
        repeated_fp = len(fps) > len(set(fps))
        hit_ceiling = edits >= self._cfg.hard_edit_churn_ceiling

        if not (stagnant_counts or repeated_fp or hit_ceiling):
            return None

        return self._trigger(
            t0,
            kind=AgentLoopKind.EDIT_FAIL_CHURN,
            confidence=0.88,
            tool_name=muts[-1].tool_name,
            target=target,
            strike_count=edits,
            detail=(
                f"Edited `{target}` {edits} times across {len(fail_steps)} "
                "failing checks with no measurable reduction in failures."
            ),
            wasted=max(1, edits - 2),
        )

    def evaluate(
        self,
        envelope: NormalizedRequestEnvelope,
        *,
        session: SessionState | None = None,
    ) -> AgentLoopDecision:
        """Evaluate request tool history for cross-turn agent doom loops."""
        t0 = time.perf_counter()
        env_steps = _pair_envelope_steps(envelope)
        if not env_steps and session is None:
            return self._no_loop(t0)

        steps = self._merge_with_session(env_steps, envelope, session)
        if not steps:
            return self._no_loop(t0)

        for checker in (
            self._check_identical_errors,
            self._check_oscillation,
            self._check_exact_tool_repeat,
            self._check_edit_fail_churn,
        ):
            hit = checker(steps, t0)
            if hit is not None:
                return hit

        return self._no_loop(t0)


def build_circuit_breaker_response(
    decision: AgentLoopDecision,
    envelope: NormalizedRequestEnvelope,
) -> dict[str, Any]:
    """Build a protocol-native non-crashing circuit-breaker nudge response."""
    rid = f"revlim-cb-{uuid.uuid4().hex[:12]}"
    created = int(time.time())
    meta = {
        "layer": "agent_doom_loop",
        "kind": decision.kind.value,
        "tool_name": decision.tool_name,
        "target": decision.target,
        "strike_count": decision.strike_count,
        "confidence": decision.confidence,
    }
    text = decision.nudge_text

    if envelope.protocol == ProtocolKind.ANTHROPIC_MESSAGES:
        return {
            "id": f"msg_{rid}",
            "type": "message",
            "role": "assistant",
            "model": envelope.model or "revlim-circuit-breaker",
            "content": [{"type": "text", "text": text}],
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": 0, "output_tokens": 0},
            "revlim_intervention": meta,
        }

    if envelope.protocol == ProtocolKind.OPENAI_RESPONSES:
        return {
            "id": f"resp_{rid}",
            "object": "response",
            "created_at": created,
            "status": "completed",
            "model": envelope.model or "revlim-circuit-breaker",
            "output": [
                {
                    "id": f"msg_{rid}",
                    "type": "message",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": text}],
                }
            ],
            "usage": {
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
            },
            "revlim_intervention": meta,
        }

    return {
        "id": f"chatcmpl-{rid}",
        "object": "chat.completion",
        "created": created,
        "model": envelope.model or "revlim-circuit-breaker",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        },
        "revlim_intervention": meta,
    }

"""Multi-protocol request and usage normalization for RevLim v2.0.

Supports OpenAI Chat Completions (/v1/chat/completions), OpenAI Responses
(/v1/responses), and Anthropic Messages (/v1/messages).
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from revlim.config import scrub_secrets

_HOSTED_TOOL_PREFIXES = (
    "web_search",
    "file_search",
    "code_interpreter",
    "computer_use",
    "computer",
    "mcp",
    "image_generation",
    "bash_20",
    "text_editor_20",
    "str_replace_editor",
)

_TARGET_ARG_KEYS = (
    "path",
    "file_path",
    "filepath",
    "filename",
    "file",
    "command",
    "cmd",
    "query",
    "url",
    "pattern",
    "target",
)

_ERROR_HINTS = (
    "traceback (most recent call last)",
    "assertionerror",
    "syntaxerror",
    "typeerror",
    "valueerror",
    "modulenotfounderror",
    "importerror",
    "command failed",
    "exit code ",
    "exited with code ",
    "npm err!",
    "error:",
    "failed (",
    "compilation failed",
)


class ProtocolKind(StrEnum):
    """Supported upstream wire protocols."""

    OPENAI_CHAT = "openai_chat"
    OPENAI_RESPONSES = "openai_responses"
    ANTHROPIC_MESSAGES = "anthropic_messages"
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class ToolCallEvent:
    """Normalized assistant tool invocation extracted from request history."""

    call_id: str
    name: str
    arguments_raw: str
    target: str
    args_hash: str


@dataclass(frozen=True, slots=True)
class ToolResultEvent:
    """Normalized tool output item extracted from request history."""

    call_id: str
    tool_name: str
    content_text: str
    char_len: int
    is_error: bool
    content_sha256: str
    message_index: int
    block_index: int
    before_cache_breakpoint: bool


@dataclass(frozen=True, slots=True)
class NormalizedUsage:
    """Protocol-normalized token usage counters."""

    input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    cached_read_tokens: int = 0
    cache_write_tokens: int = 0
    total_tokens: int = 0


@dataclass(frozen=True, slots=True)
class NormalizedRequestEnvelope:
    """Immutable, protocol-agnostic summary of an incoming LLM API request."""

    protocol: ProtocolKind
    model: str
    stream: bool
    system_prompt_hash: str
    estimated_input_chars: int
    has_tools: bool
    has_hosted_tools: bool
    is_stateful_upstream: bool
    failover_eligible: bool
    has_explicit_cache_control: bool
    prompt_cache_key: str | None
    turn_count: int
    tool_calls: tuple[ToolCallEvent, ...]
    tool_results: tuple[ToolResultEvent, ...]
    last_user_text_preview: str


def _sha256_hex(text: str, length: int = 16) -> str:
    raw = text.encode("utf-8", errors="replace")
    return hashlib.sha256(raw).hexdigest()[:length]


def _safe_nonneg_int(value: Any) -> int:
    if isinstance(value, bool):
        return 0
    if isinstance(value, int):
        return max(0, value)
    if isinstance(value, float) and math.isfinite(value):
        return max(0, int(value))
    return 0


def _flatten_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                txt = item.get("text")
                if isinstance(txt, str):
                    parts.append(txt)
                elif isinstance(item.get("content"), (str, list)):
                    nested = _flatten_content(item["content"])
                    if nested:
                        parts.append(nested)
        return "\n".join(parts)
    if isinstance(content, dict):
        txt = content.get("text")
        if isinstance(txt, str):
            return txt
        return json.dumps(content, sort_keys=True, ensure_ascii=False)
    return ""


def _serialize_args(raw: Any) -> str:
    if isinstance(raw, str):
        return raw
    if isinstance(raw, (dict, list)):
        try:
            return json.dumps(raw, sort_keys=True, ensure_ascii=False)
        except (TypeError, ValueError):
            return str(raw)
    return ""


def _extract_target_from_args(args_raw: str) -> str:
    if not args_raw:
        return ""
    try:
        parsed = json.loads(args_raw)
    except (json.JSONDecodeError, TypeError):
        return args_raw.strip()[:120]
    if isinstance(parsed, dict):
        for key in _TARGET_ARG_KEYS:
            val = parsed.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()[:200]
    return ""


_NONZERO_FAIL_RE = re.compile(
    r"\b(?:([1-9]\d*)\s+(?:failed|errors?)"
    r"|found\s+([1-9]\d*)\s+errors?"
    r"|failures?\s*[:=]\s*([1-9]\d*))\b",
    re.IGNORECASE,
)


def _looks_like_tool_error(text: str) -> bool:
    if not text:
        return False
    low = text[:4000].lower()
    return (
        any(hint in low for hint in _ERROR_HINTS)
        or ("returncode=" in low and "returncode=0" not in low)
        or bool(_NONZERO_FAIL_RE.search(text[-4000:]))
    )


def _is_hosted_tool(tool: Any) -> bool:
    if not isinstance(tool, dict):
        return False
    t_type = str(tool.get("type") or "").strip().lower()
    if not t_type or t_type in ("function", "custom"):
        return False
    return any(t_type.startswith(pref) for pref in _HOSTED_TOOL_PREFIXES)


def _has_hosted_tools(tools: Any) -> bool:
    return isinstance(tools, list) and any(_is_hosted_tool(t) for t in tools)


def detect_protocol(path: str, payload: dict[str, Any]) -> ProtocolKind:
    """Identify the API wire protocol from HTTP path and JSON body shape."""
    clean_path = (path or "").split("?", 1)[0].rstrip("/").lower()
    if clean_path.endswith("/messages"):
        return ProtocolKind.ANTHROPIC_MESSAGES
    if clean_path.endswith("/responses"):
        return ProtocolKind.OPENAI_RESPONSES
    if clean_path.endswith("/chat/completions"):
        return ProtocolKind.OPENAI_CHAT

    if "input" in payload and "messages" not in payload:
        return ProtocolKind.OPENAI_RESPONSES
    if "anthropic_version" in payload or (
        "messages" in payload
        and "system" in payload
        and "max_tokens" in payload
    ):
        return ProtocolKind.ANTHROPIC_MESSAGES
    if "messages" in payload:
        return ProtocolKind.OPENAI_CHAT
    return ProtocolKind.UNKNOWN


def parse_usage(
    raw_usage: dict[str, Any] | None,
    protocol: ProtocolKind = ProtocolKind.OPENAI_CHAT,
) -> NormalizedUsage:
    """Normalize token usage across OpenAI Chat, Responses, and Anthropic."""
    if not isinstance(raw_usage, dict):
        return NormalizedUsage()

    if protocol == ProtocolKind.ANTHROPIC_MESSAGES or (
        "cache_read_input_tokens" in raw_usage
        or "cache_creation_input_tokens" in raw_usage
    ):
        in_tok = _safe_nonneg_int(raw_usage.get("input_tokens"))
        out_tok = _safe_nonneg_int(raw_usage.get("output_tokens"))
        c_read = _safe_nonneg_int(raw_usage.get("cache_read_input_tokens"))
        c_write = _safe_nonneg_int(raw_usage.get("cache_creation_input_tokens"))
        r_tok = _safe_nonneg_int(raw_usage.get("thinking_tokens"))
        tot = in_tok + c_read + c_write + out_tok
        return NormalizedUsage(
            input_tokens=in_tok,
            output_tokens=out_tok,
            reasoning_tokens=r_tok,
            cached_read_tokens=c_read,
            cache_write_tokens=c_write,
            total_tokens=tot,
        )

    in_tok = _safe_nonneg_int(
        raw_usage.get("prompt_tokens")
        if raw_usage.get("prompt_tokens") is not None
        else raw_usage.get("input_tokens")
    )
    out_tok = _safe_nonneg_int(
        raw_usage.get("completion_tokens")
        if raw_usage.get("completion_tokens") is not None
        else raw_usage.get("output_tokens")
    )
    in_det = raw_usage.get("prompt_tokens_details") or raw_usage.get(
        "input_tokens_details"
    )
    out_det = raw_usage.get("completion_tokens_details") or raw_usage.get(
        "output_tokens_details"
    )
    c_read = (
        _safe_nonneg_int(in_det.get("cached_tokens"))
        if isinstance(in_det, dict)
        else 0
    )
    c_write = (
        _safe_nonneg_int(in_det.get("cache_write_tokens"))
        if isinstance(in_det, dict)
        else 0
    )
    r_tok = (
        _safe_nonneg_int(out_det.get("reasoning_tokens"))
        if isinstance(out_det, dict)
        else 0
    )
    tot = _safe_nonneg_int(raw_usage.get("total_tokens")) or (in_tok + out_tok)
    return NormalizedUsage(
        input_tokens=in_tok,
        output_tokens=out_tok,
        reasoning_tokens=r_tok,
        cached_read_tokens=c_read,
        cache_write_tokens=c_write,
        total_tokens=tot,
    )


def _normalize_openai_chat(
    payload: dict[str, Any],
) -> tuple[
    str, int, bool, int, list[ToolCallEvent], list[ToolResultEvent], str
]:
    messages = payload.get("messages")
    if not isinstance(messages, list):
        return "", 0, False, 0, [], [], ""

    sys_parts: list[str] = []
    total_chars = 0
    has_cache_ctrl = False
    call_name_by_id: dict[str, str] = {}
    tool_calls: list[ToolCallEvent] = []
    tool_results: list[ToolResultEvent] = []
    last_user = ""

    max_bp: tuple[int, int] = (-1, -1)
    for m_idx, msg in enumerate(messages):
        if not isinstance(msg, dict):
            continue
        if msg.get("cache_control") is not None:
            max_bp = (m_idx, 1_000_000)
            has_cache_ctrl = True
        content = msg.get("content")
        if isinstance(content, list):
            for b_idx, blk in enumerate(content):
                if isinstance(blk, dict) and blk.get("cache_control") is not None:
                    max_bp = (m_idx, b_idx)
                    has_cache_ctrl = True

    for m_idx, msg in enumerate(messages):
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role") or "").lower()
        text = _flatten_content(msg.get("content"))
        total_chars += len(text)
        if role in ("system", "developer"):
            sys_parts.append(text)
        elif role == "user" and text.strip():
            last_user = text.strip()
        elif role == "assistant":
            tcs = msg.get("tool_calls")
            if isinstance(tcs, list):
                for tc in tcs:
                    if not isinstance(tc, dict):
                        continue
                    cid = str(tc.get("id") or "")
                    raw_fn = tc.get("function")
                    fn = raw_fn if isinstance(raw_fn, dict) else {}
                    name = str(fn.get("name") or tc.get("name") or "unknown")
                    args_raw = _serialize_args(fn.get("arguments"))
                    total_chars += len(name) + len(args_raw)
                    if cid:
                        call_name_by_id[cid] = name
                    tool_calls.append(
                        ToolCallEvent(
                            call_id=cid,
                            name=name,
                            arguments_raw=args_raw,
                            target=_extract_target_from_args(args_raw),
                            args_hash=_sha256_hex(f"{name}:{args_raw}"),
                        )
                    )
        elif role == "tool":
            cid = str(msg.get("tool_call_id") or "")
            tname = str(msg.get("name") or call_name_by_id.get(cid) or "unknown")
            before_bp = (m_idx, 0) <= max_bp
            tool_results.append(
                ToolResultEvent(
                    call_id=cid,
                    tool_name=tname,
                    content_text=text,
                    char_len=len(text),
                    is_error=_looks_like_tool_error(text),
                    content_sha256=_sha256_hex(text, 32),
                    message_index=m_idx,
                    block_index=0,
                    before_cache_breakpoint=before_bp,
                )
            )

    return (
        "\n".join(sys_parts),
        total_chars,
        has_cache_ctrl,
        len(messages),
        tool_calls,
        tool_results,
        last_user,
    )


def _normalize_anthropic_messages(
    payload: dict[str, Any],
) -> tuple[
    str, int, bool, int, list[ToolCallEvent], list[ToolResultEvent], str
]:
    sys_raw = payload.get("system")
    sys_text = _flatten_content(sys_raw)
    total_chars = len(sys_text)
    has_cache_ctrl = False

    if isinstance(sys_raw, list):
        for blk in sys_raw:
            if isinstance(blk, dict) and blk.get("cache_control") is not None:
                has_cache_ctrl = True

    messages = payload.get("messages")
    if not isinstance(messages, list):
        return sys_text, total_chars, has_cache_ctrl, 0, [], [], ""

    max_bp: tuple[int, int] = (-1, -1)
    for m_idx, msg in enumerate(messages):
        if not isinstance(msg, dict):
            continue
        content = msg.get("content")
        if isinstance(content, list):
            for b_idx, blk in enumerate(content):
                if isinstance(blk, dict) and blk.get("cache_control") is not None:
                    max_bp = (m_idx, b_idx)
                    has_cache_ctrl = True

    call_name_by_id: dict[str, str] = {}
    tool_calls: list[ToolCallEvent] = []
    tool_results: list[ToolResultEvent] = []
    last_user = ""

    for m_idx, msg in enumerate(messages):
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role") or "").lower()
        content = msg.get("content")
        if isinstance(content, str):
            total_chars += len(content)
            if role == "user" and content.strip():
                last_user = content.strip()
            continue
        if not isinstance(content, list):
            continue
        for b_idx, blk in enumerate(content):
            if not isinstance(blk, dict):
                continue
            b_type = str(blk.get("type") or "").lower()
            if b_type == "text":
                txt = str(blk.get("text") or "")
                total_chars += len(txt)
                if role == "user" and txt.strip():
                    last_user = txt.strip()
            elif b_type == "tool_use":
                cid = str(blk.get("id") or "")
                name = str(blk.get("name") or "unknown")
                args_raw = _serialize_args(blk.get("input"))
                total_chars += len(name) + len(args_raw)
                if cid:
                    call_name_by_id[cid] = name
                tool_calls.append(
                    ToolCallEvent(
                        call_id=cid,
                        name=name,
                        arguments_raw=args_raw,
                        target=_extract_target_from_args(args_raw),
                        args_hash=_sha256_hex(f"{name}:{args_raw}"),
                    )
                )
            elif b_type == "tool_result":
                cid = str(blk.get("tool_use_id") or "")
                txt = _flatten_content(blk.get("content"))
                total_chars += len(txt)
                explicit_err = bool(blk.get("is_error"))
                tool_results.append(
                    ToolResultEvent(
                        call_id=cid,
                        tool_name=call_name_by_id.get(cid, "unknown"),
                        content_text=txt,
                        char_len=len(txt),
                        is_error=explicit_err or _looks_like_tool_error(txt),
                        content_sha256=_sha256_hex(txt, 32),
                        message_index=m_idx,
                        block_index=b_idx,
                        before_cache_breakpoint=(m_idx, b_idx) <= max_bp,
                    )
                )

    return (
        sys_text,
        total_chars,
        has_cache_ctrl,
        len(messages),
        tool_calls,
        tool_results,
        last_user,
    )


def _normalize_openai_responses(
    payload: dict[str, Any],
) -> tuple[
    str, int, bool, int, list[ToolCallEvent], list[ToolResultEvent], str
]:
    inst_raw = payload.get("instructions")
    sys_parts: list[str] = []
    if inst_raw is not None:
        sys_parts.append(_flatten_content(inst_raw))

    inp = payload.get("input")
    total_chars = sum(len(s) for s in sys_parts)
    has_cache_ctrl = bool(payload.get("prompt_cache_options"))
    if isinstance(inp, str):
        total_chars += len(inp)
        return (
            "\n".join(sys_parts),
            total_chars,
            has_cache_ctrl,
            1,
            [],
            [],
            inp.strip(),
        )
    if not isinstance(inp, list):
        return "\n".join(sys_parts), total_chars, has_cache_ctrl, 0, [], [], ""

    max_bp: tuple[int, int] = (-1, -1)
    for i_idx, item in enumerate(inp):
        if not isinstance(item, dict):
            continue
        if item.get("prompt_cache_breakpoint") is not None:
            max_bp = (i_idx, 1_000_000)
            has_cache_ctrl = True
        content = item.get("content")
        if isinstance(content, list):
            for b_idx, blk in enumerate(content):
                if (
                    isinstance(blk, dict)
                    and blk.get("prompt_cache_breakpoint") is not None
                ):
                    max_bp = (i_idx, b_idx)
                    has_cache_ctrl = True

    call_name_by_id: dict[str, str] = {}
    tool_calls: list[ToolCallEvent] = []
    tool_results: list[ToolResultEvent] = []
    last_user = ""

    for i_idx, item in enumerate(inp):
        if not isinstance(item, dict):
            continue
        i_type = str(item.get("type") or "message").lower()
        if i_type == "function_call":
            cid = str(item.get("call_id") or item.get("id") or "")
            name = str(item.get("name") or "unknown")
            args_raw = _serialize_args(item.get("arguments"))
            total_chars += len(name) + len(args_raw)
            if cid:
                call_name_by_id[cid] = name
            tool_calls.append(
                ToolCallEvent(
                    call_id=cid,
                    name=name,
                    arguments_raw=args_raw,
                    target=_extract_target_from_args(args_raw),
                    args_hash=_sha256_hex(f"{name}:{args_raw}"),
                )
            )
        elif i_type == "function_call_output":
            cid = str(item.get("call_id") or "")
            out_txt = _flatten_content(item.get("output"))
            total_chars += len(out_txt)
            tool_results.append(
                ToolResultEvent(
                    call_id=cid,
                    tool_name=call_name_by_id.get(cid, "unknown"),
                    content_text=out_txt,
                    char_len=len(out_txt),
                    is_error=_looks_like_tool_error(out_txt),
                    content_sha256=_sha256_hex(out_txt, 32),
                    message_index=i_idx,
                    block_index=0,
                    before_cache_breakpoint=(i_idx, 0) <= max_bp,
                )
            )
        else:
            role = str(item.get("role") or "").lower()
            txt = _flatten_content(item.get("content"))
            total_chars += len(txt)
            if role in ("system", "developer"):
                sys_parts.append(txt)
            elif role == "user" and txt.strip():
                last_user = txt.strip()

    return (
        "\n".join(sys_parts),
        total_chars,
        has_cache_ctrl,
        len(inp),
        tool_calls,
        tool_results,
        last_user,
    )


def normalize_request(
    payload: dict[str, Any],
    *,
    path: str = "/v1/chat/completions",
) -> NormalizedRequestEnvelope:
    """Build a NormalizedRequestEnvelope from any supported LLM API payload."""
    if not isinstance(payload, dict):
        return NormalizedRequestEnvelope(
            protocol=ProtocolKind.UNKNOWN,
            model="",
            stream=False,
            system_prompt_hash=_sha256_hex(""),
            estimated_input_chars=0,
            has_tools=False,
            has_hosted_tools=False,
            is_stateful_upstream=False,
            failover_eligible=False,
            has_explicit_cache_control=False,
            prompt_cache_key=None,
            turn_count=0,
            tool_calls=(),
            tool_results=(),
            last_user_text_preview="",
        )

    protocol = detect_protocol(path, payload)
    model = str(payload.get("model") or "").strip()
    stream = bool(payload.get("stream", False))
    tools = payload.get("tools")
    has_tools = bool(isinstance(tools, list) and len(tools) > 0)
    hosted_tools = _has_hosted_tools(tools)

    if protocol == ProtocolKind.ANTHROPIC_MESSAGES:
        (
            sys_txt,
            in_chars,
            has_cc,
            turns,
            tcalls,
            tresults,
            last_u,
        ) = _normalize_anthropic_messages(payload)
    elif protocol == ProtocolKind.OPENAI_RESPONSES:
        (
            sys_txt,
            in_chars,
            has_cc,
            turns,
            tcalls,
            tresults,
            last_u,
        ) = _normalize_openai_responses(payload)
    else:
        (
            sys_txt,
            in_chars,
            has_cc,
            turns,
            tcalls,
            tresults,
            last_u,
        ) = _normalize_openai_chat(payload)

    if has_tools:
        in_chars += len(_serialize_args(tools))

    is_stateful = bool(
        payload.get("previous_response_id") or payload.get("conversation")
    )
    failover_ok = (
        protocol != ProtocolKind.UNKNOWN
        and not is_stateful
        and not hosted_tools
    )
    raw_cache_key = payload.get("prompt_cache_key")
    cache_key = (
        str(raw_cache_key).strip()[:128]
        if isinstance(raw_cache_key, str) and raw_cache_key.strip()
        else None
    )
    preview = scrub_secrets(last_u[:200]) if last_u else ""

    return NormalizedRequestEnvelope(
        protocol=protocol,
        model=model,
        stream=stream,
        system_prompt_hash=_sha256_hex(sys_txt),
        estimated_input_chars=in_chars,
        has_tools=has_tools,
        has_hosted_tools=hosted_tools,
        is_stateful_upstream=is_stateful,
        failover_eligible=failover_ok,
        has_explicit_cache_control=has_cc,
        prompt_cache_key=cache_key,
        turn_count=turns,
        tool_calls=tuple(tcalls),
        tool_results=tuple(tresults),
        last_user_text_preview=preview,
    )

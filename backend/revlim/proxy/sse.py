"""Incremental zero-drop SSE framing parser and non-streaming JSON reassembler."""

from __future__ import annotations

import codecs
import json
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, Literal

SSEFrameKind = Literal["data", "done", "comment", "empty", "malformed"]

_KNOWN_SSE_FIELDS: frozenset[bytes] = frozenset({b"data", b"event", b"id", b"retry"})
_MAX_INCOMPLETE_FRAME_BYTES = 2 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class SSEFrame:
    """Parsed SSE event retaining exact raw wire bytes for fail-open integrity."""

    kind: SSEFrameKind
    raw_bytes: bytes
    payload: dict[str, Any] | None = None
    event_name: str | None = None
    event_id: str | None = None
    error: str | None = None


class IncrementalSSEParser:
    """Incremental byte-level SSE parser supporting arbitrary UTF-8 and CRLF/LF splits."""

    def __init__(self, *, max_frame_bytes: int = _MAX_INCOMPLETE_FRAME_BYTES) -> None:
        self._max_frame_bytes = max_frame_bytes
        self._line_raw = bytearray()
        self._frame_raw = bytearray()
        self._frame_lines: list[bytes] = []
        self._pending_cr = False
        self._active_chunk: bytes = b""
        self._active_pos: int = 0

    def feed(self, chunk: bytes) -> Iterator[SSEFrame]:
        """Yield completed SSEFrames from raw chunk while preserving unconsumed tail."""
        if not chunk:
            return
        self._active_chunk = chunk
        self._active_pos = 0
        n = len(chunk)

        try:
            while self._active_pos < n:
                if self._pending_cr:
                    self._pending_cr = False
                    if chunk[self._active_pos] == 0x0A:  # '\n' completes '\r\n'
                        self._frame_raw.append(0x0A)
                        self._active_pos += 1
                    frame = self._complete_line()
                    if frame is not None:
                        yield frame
                    continue

                b = chunk[self._active_pos]
                if b == 0x0A:  # '\n'
                    self._frame_raw.append(0x0A)
                    self._active_pos += 1
                    frame = self._complete_line()
                    if frame is not None:
                        yield frame
                    continue

                if b == 0x0D:  # '\r'
                    self._frame_raw.append(0x0D)
                    self._active_pos += 1
                    if self._active_pos < n:
                        if chunk[self._active_pos] == 0x0A:
                            self._frame_raw.append(0x0A)
                            self._active_pos += 1
                        frame = self._complete_line()
                        if frame is not None:
                            yield frame
                    else:
                        self._pending_cr = True
                    continue

                next_lf = chunk.find(b"\n", self._active_pos)
                next_cr = chunk.find(b"\r", self._active_pos)
                if next_lf == -1 and next_cr == -1:
                    end = n
                elif next_lf == -1:
                    end = next_cr
                elif next_cr == -1:
                    end = next_lf
                else:
                    end = min(next_lf, next_cr)

                segment = chunk[self._active_pos : end]
                self._line_raw.extend(segment)
                self._frame_raw.extend(segment)
                self._active_pos = end

                if len(self._frame_raw) > self._max_frame_bytes:
                    oversized_raw = bytes(self._frame_raw)
                    self._reset_frame_buffers()
                    yield SSEFrame(
                        kind="malformed",
                        raw_bytes=oversized_raw,
                        error="sse_frame_too_large",
                    )
        finally:
            if self._active_pos >= n:
                self._active_chunk = b""
                self._active_pos = 0

    def take_remaining_chunk_bytes(self) -> bytes:
        """Return unconsumed bytes of the active chunk when switching mid-chunk to passthrough."""
        trailing = self._active_chunk[self._active_pos :] if self._active_chunk else b""
        leftover_frame = bytes(self._frame_raw)
        self._active_chunk = b""
        self._active_pos = 0
        self._reset_frame_buffers()
        return leftover_frame + trailing

    def finish(self) -> list[SSEFrame]:
        """Flush any trailing unterminated frame at upstream EOF."""
        frames: list[SSEFrame] = []
        if self._pending_cr:
            self._pending_cr = False
            frame = self._complete_line()
            if frame is not None:
                frames.append(frame)

        if self._line_raw:
            self._frame_lines.append(bytes(self._line_raw))
            self._line_raw.clear()

        if self._frame_lines or self._frame_raw:
            raw_bytes = bytes(self._frame_raw)
            lines = list(self._frame_lines)
            self._reset_frame_buffers()
            frames.append(self._parse_frame(lines, raw_bytes))
        return frames

    def _reset_frame_buffers(self) -> None:
        self._line_raw.clear()
        self._frame_raw.clear()
        self._frame_lines.clear()
        self._pending_cr = False

    def _complete_line(self) -> SSEFrame | None:
        if self._line_raw:
            self._frame_lines.append(bytes(self._line_raw))
            self._line_raw.clear()
            return None

        if not self._frame_lines:
            # Leading or extra blank lines: preserve raw bytes as empty frame.
            raw_bytes = bytes(self._frame_raw)
            self._frame_raw.clear()
            return SSEFrame(kind="empty", raw_bytes=raw_bytes)

        raw_bytes = bytes(self._frame_raw)
        lines = list(self._frame_lines)
        self._frame_raw.clear()
        self._frame_lines.clear()
        return self._parse_frame(lines, raw_bytes)

    @staticmethod
    def _parse_frame(lines: list[bytes], raw_bytes: bytes) -> SSEFrame:
        if not lines:
            return SSEFrame(kind="empty", raw_bytes=raw_bytes)

        data_decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        data_parts: list[str] = []
        has_data = False
        has_comment = False
        event_name: str | None = None
        event_id: str | None = None

        for raw_line in lines:
            if raw_line.startswith(b":"):
                has_comment = True
                continue
            colon_idx = raw_line.find(b":")
            if colon_idx == -1:
                return SSEFrame(
                    kind="malformed",
                    raw_bytes=raw_bytes,
                    error="non_sse_line_without_colon",
                )
            field = raw_line[:colon_idx]
            if field not in _KNOWN_SSE_FIELDS:
                return SSEFrame(
                    kind="malformed",
                    raw_bytes=raw_bytes,
                    error="unknown_sse_field",
                )
            value = raw_line[colon_idx + 1 :]
            if value.startswith(b" "):
                value = value[1:]

            if field == b"data":
                has_data = True
                data_parts.append(data_decoder.decode(value, final=False))
            elif field == b"event":
                event_name = value.decode("utf-8", errors="replace")
            elif field == b"id":
                event_id = value.decode("utf-8", errors="replace")

        if has_data:
            tail = data_decoder.decode(b"", final=True)
            if tail:
                data_parts.append(tail)
            data_text = "\n".join(data_parts)
            if data_text.strip() == "[DONE]":
                return SSEFrame(
                    kind="done",
                    raw_bytes=raw_bytes,
                    event_name=event_name,
                    event_id=event_id,
                )
            try:
                parsed = json.loads(data_text)
            except json.JSONDecodeError:
                return SSEFrame(
                    kind="malformed",
                    raw_bytes=raw_bytes,
                    event_name=event_name,
                    event_id=event_id,
                    error="invalid_json_payload",
                )
            if not isinstance(parsed, dict):
                return SSEFrame(
                    kind="malformed",
                    raw_bytes=raw_bytes,
                    event_name=event_name,
                    event_id=event_id,
                    error="non_object_json_payload",
                )
            return SSEFrame(
                kind="data",
                raw_bytes=raw_bytes,
                payload=parsed,
                event_name=event_name,
                event_id=event_id,
            )

        if has_comment:
            return SSEFrame(kind="comment", raw_bytes=raw_bytes)
        return SSEFrame(kind="empty", raw_bytes=raw_bytes)


class StreamReassembler:
    """Reassembles emitted SSE delta chunks into a single OpenAI chat.completion JSON object."""

    def __init__(self, *, fallback_id: str, fallback_created: int, fallback_model: str) -> None:
        self.id: str = fallback_id
        self.created: int = fallback_created
        self.model: str = fallback_model
        self.system_fingerprint: str | None = None
        self.role: str = "assistant"
        self.content_parts: list[str] = []
        self.reasoning_parts: list[str] = []
        self.tool_calls_by_index: dict[int, dict[str, Any]] = {}
        self.function_call: dict[str, Any] | None = None
        self.finish_reason: str | None = None
        self.usage: dict[str, Any] | None = None
        self._parser = IncrementalSSEParser()

    def feed_sse_bytes(self, chunk: bytes) -> None:
        """Ingest raw outbound SSE bytes produced by the proxy pipeline."""
        for frame in self._parser.feed(chunk):
            if frame.kind == "data" and frame.payload is not None:
                self.ingest_chunk_json(frame.payload)

    def finish(self) -> None:
        """Flush any trailing frame in the reassembler parser."""
        for frame in self._parser.finish():
            if frame.kind == "data" and frame.payload is not None:
                self.ingest_chunk_json(frame.payload)

    def ingest_chunk_json(self, chunk_json: dict[str, Any]) -> None:
        """Merge a single SSE chat.completion.chunk payload."""
        chunk_id = chunk_json.get("id")
        if isinstance(chunk_id, str) and chunk_id:
            self.id = chunk_id
        created = chunk_json.get("created")
        if isinstance(created, int):
            self.created = created
        model = chunk_json.get("model")
        if isinstance(model, str) and model:
            self.model = model
        fp = chunk_json.get("system_fingerprint")
        if isinstance(fp, str) and fp:
            self.system_fingerprint = fp

        usage = chunk_json.get("usage")
        if isinstance(usage, dict):
            self.usage = dict(usage)

        choices = chunk_json.get("choices")
        if not isinstance(choices, list) or not choices:
            return
        first = choices[0]
        if not isinstance(first, dict):
            return

        fr = first.get("finish_reason")
        if isinstance(fr, str) and fr:
            self.finish_reason = fr

        delta = first.get("delta")
        if not isinstance(delta, dict):
            return

        role = delta.get("role")
        if isinstance(role, str) and role:
            self.role = role

        content = delta.get("content")
        if isinstance(content, str) and content:
            self.content_parts.append(content)

        # Single-source reasoning priority to prevent double-counting.
        reasoning_piece = extract_chat_reasoning_delta(delta)
        if reasoning_piece:
            self.reasoning_parts.append(reasoning_piece)

        tool_calls = delta.get("tool_calls")
        if isinstance(tool_calls, list):
            for tc_delta in tool_calls:
                if not isinstance(tc_delta, dict):
                    continue
                raw_idx = tc_delta.get("index")
                if raw_idx is None:
                    idx = 0
                elif isinstance(raw_idx, int) and not isinstance(raw_idx, bool) and raw_idx >= 0:
                    idx = raw_idx
                else:
                    continue
                entry = self.tool_calls_by_index.setdefault(
                    idx,
                    {
                        "id": "",
                        "type": "function",
                        "function": {"name": "", "arguments": ""},
                    },
                )
                tc_id = tc_delta.get("id")
                if isinstance(tc_id, str) and tc_id:
                    entry["id"] = tc_id
                tc_type = tc_delta.get("type")
                if isinstance(tc_type, str) and tc_type:
                    entry["type"] = tc_type
                fn = tc_delta.get("function")
                if isinstance(fn, dict):
                    fn_name = fn.get("name")
                    if isinstance(fn_name, str) and fn_name:
                        entry["function"]["name"] += fn_name
                    fn_args = fn.get("arguments")
                    if isinstance(fn_args, str) and fn_args:
                        entry["function"]["arguments"] += fn_args

        fc = delta.get("function_call")
        if isinstance(fc, dict):
            if self.function_call is None:
                self.function_call = {"name": "", "arguments": ""}
            fn_name = fc.get("name")
            if isinstance(fn_name, str) and fn_name:
                self.function_call["name"] += fn_name
            fn_args = fc.get("arguments")
            if isinstance(fn_args, str) and fn_args:
                self.function_call["arguments"] += fn_args

    def to_chat_completion(self) -> dict[str, Any]:
        """Build final OpenAI chat.completion JSON response."""
        tool_calls = [
            self.tool_calls_by_index[idx] for idx in sorted(self.tool_calls_by_index.keys())
        ]
        content_text = "".join(self.content_parts)
        has_tools_or_fc = bool(tool_calls or self.function_call)
        message: dict[str, Any] = {
            "role": self.role,
            "content": None if (not content_text and has_tools_or_fc) else content_text,
        }
        if self.reasoning_parts:
            message["reasoning_content"] = "".join(self.reasoning_parts)
        if tool_calls:
            message["tool_calls"] = tool_calls
        if self.function_call is not None:
            message["function_call"] = self.function_call

        result: dict[str, Any] = {
            "id": self.id,
            "object": "chat.completion",
            "created": self.created,
            "model": self.model,
            "choices": [
                {
                    "index": 0,
                    "message": message,
                    "finish_reason": self.finish_reason or "stop",
                }
            ],
        }
        if self.system_fingerprint is not None:
            result["system_fingerprint"] = self.system_fingerprint
        if self.usage is not None:
            result["usage"] = self.usage
        return result


def extract_chat_reasoning_delta(delta: dict[str, Any]) -> str:
    """Extract reasoning text from a chat delta using single-source priority."""
    rc = delta.get("reasoning_content")
    if isinstance(rc, str) and rc:
        return rc
    r = delta.get("reasoning")
    if isinstance(r, str) and r:
        return r
    thk = delta.get("thinking")
    if isinstance(thk, str) and thk:
        return thk
    details = delta.get("reasoning_details")
    if isinstance(details, list) and details:
        parts: list[str] = []
        for item in details:
            if not isinstance(item, dict):
                continue
            item_type = str(item.get("type") or "")
            if item_type == "reasoning.summary":
                summary = item.get("summary")
                if isinstance(summary, str) and summary:
                    parts.append(summary)
            else:
                text = item.get("text")
                if isinstance(text, str) and text:
                    parts.append(text)
        if parts:
            return "".join(parts)
    return ""


def extract_anthropic_thinking_delta(event: dict[str, Any]) -> str:
    """Extract Anthropic thinking text while ignoring signature_delta payloads."""
    if event.get("type") != "content_block_delta":
        return ""
    delta = event.get("delta")
    if not isinstance(delta, dict):
        return ""
    if delta.get("type") == "signature_delta":
        return ""
    thk = delta.get("thinking")
    return thk if isinstance(thk, str) and thk else ""


def extract_responses_reasoning_delta(event: dict[str, Any]) -> str:
    """Extract OpenAI Responses API reasoning text/summary delta strings."""
    ev_type = event.get("type")
    if ev_type not in (
        "response.reasoning_summary_text.delta",
        "response.reasoning_text.delta",
        "response.reasoning.delta",
    ):
        return ""
    delta = event.get("delta")
    return delta if isinstance(delta, str) and delta else ""


def build_anthropic_graceful_stop_sse(
    *,
    content_block_index: int = 0,
    stop_reason: str = "end_turn",
    output_tokens: int = 0,
    close_open_block: bool = True,
) -> bytes:
    """Build valid Anthropic SSE terminal events so SDKs stop cleanly without retrying."""
    frames: list[str] = []
    if close_open_block:
        blk_stop = json.dumps({"type": "content_block_stop", "index": content_block_index})
        frames.append(f"event: content_block_stop\ndata: {blk_stop}\n\n")
    msg_delta = json.dumps(
        {
            "type": "message_delta",
            "delta": {"stop_reason": stop_reason, "stop_sequence": None},
            "usage": {"output_tokens": max(0, int(output_tokens))},
        }
    )
    frames.append(f"event: message_delta\ndata: {msg_delta}\n\n")
    msg_stop = json.dumps({"type": "message_stop"})
    frames.append(f"event: message_stop\ndata: {msg_stop}\n\n")
    return "".join(frames).encode()


def build_responses_graceful_stop_sse(
    *,
    response_id: str,
    model: str,
    reason: str = "revlim_loop_stop",
    output_tokens: int = 0,
) -> bytes:
    """Build a valid OpenAI Responses API terminal incomplete SSE event."""
    payload = {
        "type": "response.incomplete",
        "response": {
            "id": response_id,
            "object": "response",
            "model": model,
            "status": "incomplete",
            "incomplete_details": {"reason": reason},
            "usage": {"output_tokens": max(0, int(output_tokens))},
        },
    }
    return f"event: response.incomplete\ndata: {json.dumps(payload)}\n\n".encode()

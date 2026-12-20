"""Deterministic, context-conditioned httpx.MockTransport for offline benchmark replay."""

from __future__ import annotations

import asyncio
import json
import math
import re
from collections.abc import AsyncIterator, Sequence
from typing import Any

import httpx

from revlim.bench.grader import _BOXED_OPEN_RE, _extract_balanced_group
from revlim.bench.schema import BenchmarkItem, OfflineTraceSpec

_CALL2_USER_MARKER = "Your reasoning has converged."
_REASONING_CUE_RE = re.compile(
    r"(?i)\b(?:provisional\s+answer|final\s+answer|final\s+value|the\s+answer|answer)\s*"
    r"(?:is|=|:)\s*([^\r\n.;]{1,128})"
)
_REASONING_ASSIGN_RE = re.compile(
    r"(?i)\b(?:x|y|z|n|k|answer|result|value)\s*=\s*"
    r"(-?[A-Za-z0-9_./+\\{}-]{1,64}|\([^()\r\n]{1,64}\))"
)


class _AsyncYieldByteStream(httpx.AsyncByteStream):
    """AsyncByteStream yielding chunks with an event-loop checkpoint so queues drain live."""

    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = chunks
        self.closed = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for chunk in self._chunks:
            await asyncio.sleep(0)
            yield chunk

    async def aclose(self) -> None:
        self.closed = True


def _sse_chunk(
    *,
    chunk_id: str,
    created: int,
    model: str,
    delta: dict[str, Any] | None = None,
    finish_reason: str | None = None,
    usage: dict[str, Any] | None = None,
) -> bytes:
    payload: dict[str, Any] = {
        "id": chunk_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [
            {
                "index": 0,
                "delta": delta if delta is not None else {},
                "finish_reason": finish_reason,
            }
        ],
    }
    if usage is not None:
        payload["usage"] = usage
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode()


def _is_call2_request(body: dict[str, Any]) -> bool:
    messages = body.get("messages")
    if not isinstance(messages, list) or len(messages) < 2:
        return False
    last_msg = messages[-1]
    if not isinstance(last_msg, dict):
        return False
    if last_msg.get("role") != "user":
        return False
    content = str(last_msg.get("content") or "")
    return _CALL2_USER_MARKER in content


def _extract_forwarded_reasoning(body: dict[str, Any]) -> str:
    messages = body.get("messages") or []
    parts: list[str] = []
    for msg in messages:
        if isinstance(msg, dict) and msg.get("role") == "assistant":
            text = str(msg.get("content") or "")
            if text:
                parts.append(text)
    combined = "\n".join(parts).strip()
    if combined.startswith("<think>"):
        combined = combined[len("<think>") :]
    if combined.endswith("</think>"):
        combined = combined[: -len("</think>")]
    return combined.strip()


def extract_candidate_from_reasoning_prefix(reasoning_prefix: str) -> str | None:
    """Extract the chronologically latest candidate answer present in Call-2's forwarded prefix."""
    if not reasoning_prefix.strip():
        return None
    explicit_candidates: list[tuple[int, int, str]] = []

    if "\\boxed" in reasoning_prefix:
        for match in _BOXED_OPEN_RE.finditer(reasoning_prefix):
            extracted = _extract_balanced_group(reasoning_prefix, match.end() - 1)
            if extracted is not None:
                inner, end_idx = extracted
                cleaned = inner.strip()
                if cleaned:
                    explicit_candidates.append((end_idx, 3, cleaned))

    for match in _REASONING_CUE_RE.finditer(reasoning_prefix):
        val = match.group(1).strip().rstrip(".,;:!?")
        if val:
            explicit_candidates.append((match.end(), 2, val))

    if explicit_candidates:
        # Pick latest explicit answer declaration; break exact ties: boxed > cue.
        explicit_candidates.sort(key=lambda entry: (entry[0], entry[1]))
        return explicit_candidates[-1][2]

    # Fall back to bare variable assignments only when no explicit boxed/cue answer exists.
    eq_matches = list(_REASONING_ASSIGN_RE.finditer(reasoning_prefix))
    if eq_matches:
        val = eq_matches[-1].group(1).strip().rstrip(".,;:!?")
        if val:
            return val
    return None


def _estimate_steps_tokens(steps: Sequence[str]) -> int:
    return sum(max(1, math.ceil(len(step.strip()) / 4)) for step in steps if step.strip())


def _extract_user_prompt(body: dict[str, Any]) -> str:
    messages = body.get("messages")
    if not isinstance(messages, list):
        return ""
    for msg in reversed(messages):
        if isinstance(msg, dict) and msg.get("role") == "user":
            return str(msg.get("content") or "")
    return ""


class ContextConditionedMockTransport(httpx.MockTransport):
    """Deterministic offline upstream transport conditioned strictly on HTTP payloads."""

    def __init__(self, items: Sequence[BenchmarkItem]) -> None:
        self._by_prompt_and_model: dict[tuple[str, str], BenchmarkItem] = {}
        self._by_prompt: dict[str, BenchmarkItem] = {}
        for item in items:
            self._by_prompt_and_model[(item.model, item.prompt)] = item
            self._by_prompt[item.prompt] = item
        self.call1_count = 0
        self.call2_count = 0
        super().__init__(self._handle_request)

    def _lookup_item(self, model: str, prompt: str) -> BenchmarkItem | None:
        found = self._by_prompt_and_model.get((model, prompt))
        if found is not None:
            return found
        return self._by_prompt.get(prompt)

    def _handle_request(self, request: httpx.Request) -> httpx.Response:
        try:
            body = json.loads(request.content.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return httpx.Response(400, json={"error": "invalid_json"})

        if not isinstance(body, dict):
            return httpx.Response(400, json={"error": "non_object_json"})

        if _is_call2_request(body):
            self.call2_count += 1
            return self._handle_call2(body)

        self.call1_count += 1
        return self._handle_call1(body)

    def _handle_call2(self, body: dict[str, Any]) -> httpx.Response:
        model = str(body.get("model") or "deepseek/deepseek-r1")
        forwarded_reasoning = _extract_forwarded_reasoning(body)
        candidate = extract_candidate_from_reasoning_prefix(forwarded_reasoning)
        if candidate is not None:
            answer_text = (
                f"Based on the reasoning above, the final answer is \\boxed{{{candidate}}}."
            )
        else:
            answer_text = "Reasoning ended before reaching a provisional answer."

        prompt_tokens = max(16, math.ceil(len(forwarded_reasoning) / 4))
        completion_tokens = max(4, math.ceil(len(answer_text) / 4))
        chunks = [
            _sse_chunk(
                chunk_id=f"c2-mock-{self.call2_count}",
                created=1_700_001_000 + self.call2_count,
                model=model,
                delta={"role": "assistant", "content": answer_text},
            ),
            _sse_chunk(
                chunk_id=f"c2-mock-{self.call2_count}",
                created=1_700_001_000 + self.call2_count,
                model=model,
                delta={},
                finish_reason="stop",
                usage={
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                    "completion_tokens_details": {"reasoning_tokens": 0},
                },
            ),
            b"data: [DONE]\n\n",
        ]
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream; charset=utf-8"},
            stream=_AsyncYieldByteStream(chunks),
        )

    def _handle_call1(self, body: dict[str, Any]) -> httpx.Response:
        model = str(body.get("model") or "")
        prompt = _extract_user_prompt(body)
        item = self._lookup_item(model, prompt)
        if item is None or item.offline_trace is None:
            return httpx.Response(404, json={"error": "offline_fixture_not_found"})

        trace: OfflineTraceSpec = item.offline_trace
        stream = bool(body.get("stream", False))
        reasoning_tokens = _estimate_steps_tokens(trace.call1_reasoning_steps)
        content_tokens = max(1, math.ceil(len(trace.call1_final_content) / 4)) if (
            trace.call1_final_content
        ) else 4
        prompt_tokens = max(12, math.ceil(len(prompt) / 4))
        usage = trace.call1_usage or {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": reasoning_tokens + content_tokens,
            "total_tokens": prompt_tokens + reasoning_tokens + content_tokens,
            "completion_tokens_details": {"reasoning_tokens": reasoning_tokens},
        }
        base_headers = dict(trace.openrouter_headers)
        chunk_id = f"c1-{item.item_id}"
        created = 1_700_000_000 + self.call1_count

        if not stream:
            joined_reasoning = "".join(trace.call1_reasoning_steps)
            message: dict[str, Any] = {
                "role": "assistant",
                "content": (
                    None
                    if (not trace.call1_final_content and trace.call1_tool_calls)
                    else (
                        f"<think>\n{joined_reasoning}\n</think>\n\n{trace.call1_final_content}"
                        if trace.inline_think
                        else trace.call1_final_content
                    )
                ),
            }
            if not trace.inline_think:
                if trace.reasoning_field == "reasoning_details":
                    message["reasoning_details"] = [
                        {"type": "reasoning.text", "text": joined_reasoning}
                    ]
                else:
                    message[trace.reasoning_field] = joined_reasoning
            if trace.encrypted_midstream:
                message["reasoning_details"] = [
                    {"type": "reasoning.encrypted", "signature": "sig_revlim_opaque_01"}
                ]
            if trace.call1_tool_calls:
                message["tool_calls"] = trace.call1_tool_calls

            payload = {
                "id": chunk_id,
                "object": "chat.completion",
                "created": created,
                "model": item.model,
                "choices": [
                    {
                        "index": 0,
                        "message": message,
                        "finish_reason": trace.call1_finish_reason,
                    }
                ],
                "usage": usage,
            }
            base_headers["content-type"] = "application/json"
            return httpx.Response(200, headers=base_headers, json=payload)

        chunks: list[bytes] = [
            _sse_chunk(
                chunk_id=chunk_id,
                created=created,
                model=item.model,
                delta={"role": "assistant"},
            )
        ]

        if trace.encrypted_midstream:
            chunks.append(
                _sse_chunk(
                    chunk_id=chunk_id,
                    created=created,
                    model=item.model,
                    delta={
                        "reasoning_details": [
                            {
                                "type": "reasoning.encrypted",
                                "signature": "sig_revlim_opaque_01",
                            }
                        ]
                    },
                )
            )

        if trace.inline_think:
            chunks.append(
                _sse_chunk(
                    chunk_id=chunk_id,
                    created=created,
                    model=item.model,
                    delta={"content": "<think>\n"},
                )
            )
            for step in trace.call1_reasoning_steps:
                chunks.append(
                    _sse_chunk(
                        chunk_id=chunk_id,
                        created=created,
                        model=item.model,
                        delta={"content": step},
                    )
                )
            chunks.append(
                _sse_chunk(
                    chunk_id=chunk_id,
                    created=created,
                    model=item.model,
                    delta={"content": "</think>\n\n"},
                )
            )
        else:
            for step in trace.call1_reasoning_steps:
                if trace.reasoning_field == "reasoning_details":
                    delta: dict[str, Any] = {
                        "reasoning_details": [{"type": "reasoning.text", "text": step}]
                    }
                else:
                    delta = {trace.reasoning_field: step}
                chunks.append(
                    _sse_chunk(
                        chunk_id=chunk_id,
                        created=created,
                        model=item.model,
                        delta=delta,
                    )
                )

        if trace.call1_tool_calls:
            for idx, tc in enumerate(trace.call1_tool_calls):
                fn = tc.get("function") or {}
                name = str(fn.get("name") or "")
                args_str = str(fn.get("arguments") or "{}")
                mid = max(1, len(args_str) // 2)
                chunks.append(
                    _sse_chunk(
                        chunk_id=chunk_id,
                        created=created,
                        model=item.model,
                        delta={
                            "tool_calls": [
                                {
                                    "index": idx,
                                    "id": tc.get("id", f"call_{idx}"),
                                    "type": "function",
                                    "function": {"name": name, "arguments": args_str[:mid]},
                                }
                            ]
                        },
                    )
                )
                chunks.append(
                    _sse_chunk(
                        chunk_id=chunk_id,
                        created=created,
                        model=item.model,
                        delta={
                            "tool_calls": [
                                {
                                    "index": idx,
                                    "function": {"arguments": args_str[mid:]},
                                }
                            ]
                        },
                    )
                )
            chunks.append(
                _sse_chunk(
                    chunk_id=chunk_id,
                    created=created,
                    model=item.model,
                    delta={},
                    finish_reason=trace.call1_finish_reason or "tool_calls",
                    usage=usage,
                )
            )
        else:
            chunks.append(
                _sse_chunk(
                    chunk_id=chunk_id,
                    created=created,
                    model=item.model,
                    delta={"content": trace.call1_final_content},
                    finish_reason=trace.call1_finish_reason,
                    usage=usage,
                )
            )

        chunks.append(b"data: [DONE]\n\n")
        base_headers["content-type"] = "text/event-stream; charset=utf-8"
        return httpx.Response(200, headers=base_headers, stream=_AsyncYieldByteStream(chunks))

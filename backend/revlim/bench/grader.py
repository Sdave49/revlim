"""Hardened deterministic answer extractor and grader (zero eval, bounded DoS protection)."""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, localcontext
from fractions import Fraction
from pathlib import Path
from typing import Any

MAX_SCAN_CHARS = 64_000
MAX_CANDIDATE_CHARS = 512
MAX_NUMERIC_CHARS = 64
MAX_DIGITS = 50
MAX_ABS_EXP = 300
MAX_EXP_DIGITS = 6
MAX_CODE_OUTPUT_BYTES = 65_536
DEFAULT_CODE_TIMEOUT_S = 5.0

_THINK_CLOSED_RE = re.compile(r"<think\b[^>]*>.*?</think>", re.IGNORECASE | re.DOTALL)
_THINK_OPEN_RE = re.compile(r"<think\b[^>]*>", re.IGNORECASE)
_BOXED_OPEN_RE = re.compile(r"\\boxed\s*\{")
_GSM8K_RE = re.compile(r"(?m)^[ \t]*####[ \t]*([^\r\n]{1,256})[ \t]*$")
_FINAL_CUE_RE = re.compile(
    r"(?i)(?:(?<!\w)(?:\*\*|__)[ \t]*"
    r"(?:final[ \t]+answer|final[ \t]+value|the[ \t]+(?:final[ \t]+)?answer|answer)"
    r"(?:[ \t]*(?:\*\*|__)(?:[ \t]+is\b(?:[ \t]*:)?|[ \t]*[:=])"
    r"|(?:[ \t]+is\b(?:[ \t]*:)?|[ \t]*[:=])(?:\*\*|__)?)"
    r"|\b(?:final[ \t]+answer|final[ \t]+value|the[ \t]+(?:final[ \t]+)?answer|answer)"
    r"(?:[ \t]+is\b(?:[ \t]*:)?|[ \t]*[:=]))\s*([^\r\n;]{1,256})"
)
_SOLUTION_CUE_RE = re.compile(
    r"(?i)(?:(?<!\w)(?:\*\*|__)[ \t]*"
    r"(?:the[ \t]+(?:final[ \t]+)?solution|final[ \t]+solution|solution)"
    r"(?:[ \t]*(?:\*\*|__)(?:[ \t]+is\b(?:[ \t]*:)?|[ \t]*[:=])"
    r"|(?:[ \t]+is\b(?:[ \t]*:)?|[ \t]*[:=])(?:\*\*|__)?)"
    r"|\b(?:the[ \t]+(?:final[ \t]+)?solution|final[ \t]+solution|solution)\b"
    r"(?:[ \t]+is\b(?:[ \t]*:)?|[ \t]*[:=]))\s*([^\r\n;]{1,256})"
)
_THEREFORE_EQ_RE = re.compile(
    r"(?i)\b(?:therefore|thus|hence|so),?\s+"
    r"(?:[A-Za-z_][A-Za-z0-9_]{0,16}\s*=\s*([^\r\n;]{1,128}))"
)
_VAR_ASSIGN_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]{0,16})\s*=\s*(.+)$")
_THOUSANDS_RE = re.compile(r"^[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?(?:[eE][+-]?\d+)?$")
_SCI_EXP_RE = re.compile(r"[eE]([+-]?\d+)$")
_DECIMAL_NUMBER_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")
_NONFINITE_TOKENS: frozenset[str] = frozenset(
    {
        "nan",
        "+nan",
        "-nan",
        "inf",
        "+inf",
        "-inf",
        "infinity",
        "+infinity",
        "-infinity",
        "\\infty",
        "+\\infty",
        "-\\infty",
        "∞",
        "+∞",
        "-∞",
    }
)
_MC_CUE_RE = re.compile(
    r"(?i:final\s+answer|the\s+(?:final\s+)?answer|answer|correct\s+(?:option|choice)|"
    r"option|choice)\s*(?:is|=|:)\s*"
    r"(?:\(([A-Za-z])\)(?![A-Za-z0-9])|([A-Z])(?![A-Za-z0-9]|\s+[a-z]))"
    r"(?!(?:\s*(?:/|&|,)\s*(?:(?i:or|and)\s+)?|\s+(?i:or|and|vs\.?)\s+)"
    r"(?:\([A-Ea-e]\)|[A-E])(?![A-Za-z0-9]))"
)
_MC_LINE_RE = re.compile(r"^\s*\(?([A-Z])\)?[.)]?\s*$")
_MC_BOXED_CHAR_RE = re.compile(r"^\(?([A-Za-z])\)?[.)]?$")
_CODE_FENCE_PY_RE = re.compile(r"```(?:python|py)\s*\r?\n(.*?)```", re.IGNORECASE | re.DOTALL)
_CODE_FENCE_ANY_RE = re.compile(r"```\s*\r?\n(.*?)```", re.DOTALL)


@dataclass(frozen=True, slots=True)
class GradeResult:
    """Structured deterministic grading verdict."""

    correct: bool
    extracted_prediction: str | None
    normalized_expected: str
    grade_reason: str


@dataclass(frozen=True, slots=True)
class _ParsedNumber:
    kind: str  # "int" | "frac" | "dec"
    fraction: Fraction


def _is_escaped(text: str, idx: int) -> bool:
    backslashes = 0
    pos = idx - 1
    while pos >= 0 and text[pos] == "\\":
        backslashes += 1
        pos -= 1
    return (backslashes % 2) == 1


def _strip_think_blocks(text: str) -> str:
    """Strip closed <think>...</think> blocks and ignore unclosed trailing <think> scratchpads."""
    cleaned = _THINK_CLOSED_RE.sub("", text)
    open_match = _THINK_OPEN_RE.search(cleaned)
    if open_match is not None:
        cleaned = cleaned[: open_match.start()]
    return cleaned


def _extract_balanced_group(text: str, open_brace_idx: int) -> tuple[str, int] | None:
    """Extract balanced `{...}` content starting at `open_brace_idx`, honoring `\\{` / `\\}`."""
    if open_brace_idx < 0 or open_brace_idx >= len(text) or text[open_brace_idx] != "{":
        return None
    depth = 1
    idx = open_brace_idx + 1
    chars: list[str] = []
    n = len(text)
    while idx < n and depth > 0:
        ch = text[idx]
        if ch == "{" and not _is_escaped(text, idx):
            depth += 1
            chars.append(ch)
        elif ch == "}" and not _is_escaped(text, idx):
            depth -= 1
            if depth > 0:
                chars.append(ch)
        else:
            chars.append(ch)
        idx += 1
    if depth != 0:
        return None
    return "".join(chars), idx


def _extract_last_boxed(text: str) -> str | None:
    """Return inner text of the last complete brace-balanced \\boxed{...}, or None."""
    last_val: str | None = None
    for match in _BOXED_OPEN_RE.finditer(text):
        open_idx = match.end() - 1
        extracted = _extract_balanced_group(text, open_idx)
        if extracted is not None:
            inner = extracted[0].strip()
            if inner:
                last_val = inner
    return last_val


def _strip_latex_text_wrappers(text: str) -> str:
    """Unwrap harmless LaTeX text/font wrappers like \\text{...}, \\mathrm{...}, \\left/\\right."""
    current = text
    for _ in range(4):
        prev = current
        for cmd in ("\\text", "\\mathrm", "\\textbf", "\\mathbf", "\\mathit", "\\mbox"):
            out: list[str] = []
            pos = 0
            n = len(current)
            while pos < n:
                idx = current.find(cmd, pos)
                if idx == -1:
                    out.append(current[pos:])
                    break
                after_cmd = idx + len(cmd)
                if after_cmd < n and current[after_cmd].isalpha():
                    out.append(current[pos:after_cmd])
                    pos = after_cmd
                    continue
                ws = after_cmd
                while ws < n and current[ws].isspace():
                    ws += 1
                if ws < n and current[ws] == "{":
                    grp = _extract_balanced_group(current, ws)
                    if grp is not None:
                        out.append(current[pos:idx])
                        out.append(grp[0])
                        pos = grp[1]
                        continue
                out.append(current[pos:after_cmd])
                pos = after_cmd
            current = "".join(out)
        for token in ("\\displaystyle", "\\left", "\\right"):
            current = current.replace(token, "")
        current = re.sub(r",\\[,;!: ]+(?=\d{3}(?!\d))", ",", current)
        for spacing in ("\\,", "\\;", "\\!", "\\:"):
            current = current.replace(spacing, " ")
        current = re.sub(r"(?<!\\)\\ ", " ", current)
        current = current.strip()
        if current == prev:
            break
    return current


def _strip_outer_delimiters(text: str) -> str:
    """Strip outer math/markdown wrappers iteratively without harming inner parentheses."""
    s = text.strip()
    for _ in range(6):
        prev = s
        s = s.strip()
        for left, right in (
            ("$$", "$$"),
            ("$", "$"),
            ("\\[", "\\]"),
            ("\\(", "\\)"),
            ("**", "**"),
            ("__", "__"),
            ("`", "`"),
        ):
            if s.startswith(left) and s.endswith(right) and len(s) >= len(left) + len(right):
                s = s[len(left) : len(s) - len(right)].strip()
        if s == prev:
            break
    return s


def _clean_extracted_candidate(raw: str, *, strip_trailing_punct: bool = True) -> str | None:
    s = raw.strip()
    if not s:
        return None
    if len(s) > MAX_CANDIDATE_CHARS:
        s = s[:MAX_CANDIDATE_CHARS]
    s = _strip_outer_delimiters(s)
    s = _strip_latex_text_wrappers(s)
    s = _strip_outer_delimiters(s)
    if strip_trailing_punct:
        s = s.rstrip(" \t\r\n.;:!?")
    s = _strip_outer_delimiters(s)
    s = " ".join(s.split())
    if not s or len(s) > MAX_CANDIDATE_CHARS:
        return None
    return s


def _replace_latex_fracs(expr: str) -> str | None:
    """Convert brace-balanced \\frac/\\dfrac/\\tfrac to (num)/(den) without regex DoS."""
    current = expr
    for _ in range(4):
        out: list[str] = []
        pos = 0
        n = len(current)
        changed = False
        while pos < n:
            matched_idx = -1
            matched_len = 0
            for cmd in ("\\dfrac", "\\tfrac", "\\frac"):
                idx = current.find(cmd, pos)
                if idx != -1 and (matched_idx == -1 or idx < matched_idx):
                    matched_idx = idx
                    matched_len = len(cmd)
            if matched_idx == -1:
                out.append(current[pos:])
                break
            after_cmd = matched_idx + matched_len
            if after_cmd < n and current[after_cmd].isalpha():
                out.append(current[pos:after_cmd])
                pos = after_cmd
                continue

            out.append(current[pos:matched_idx])
            cursor = after_cmd
            args: list[str] = []
            malformed = False
            for _arg_idx in range(2):
                while cursor < n and current[cursor].isspace():
                    cursor += 1
                if cursor >= n:
                    malformed = True
                    break
                if current[cursor] == "{":
                    grp = _extract_balanced_group(current, cursor)
                    if grp is None:
                        malformed = True
                        break
                    args.append(grp[0].strip())
                    cursor = grp[1]
                else:
                    args.append(current[cursor])
                    cursor += 1
            if malformed or len(args) != 2 or not args[0] or not args[1]:
                return None

            num, den = args[0], args[1]
            num_fmt = num if _DECIMAL_NUMBER_RE.match(num) else f"({num})"
            den_fmt = den if _DECIMAL_NUMBER_RE.match(den) else f"({den})"
            out.append(f"{num_fmt}/{den_fmt}")
            pos = cursor
            changed = True

        current = "".join(out)
        if not changed:
            break
    return current


def _strip_outer_parens(expr: str) -> str:
    s = expr.strip()
    while len(s) >= 2 and s[0] == "(" and s[-1] == ")":
        depth = 0
        matched_outer = True
        for idx, ch in enumerate(s):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0 and idx < len(s) - 1:
                    matched_outer = False
                    break
        if matched_outer and depth == 0:
            s = s[1:-1].strip()
        else:
            break
    return s


def _split_top_level_slash(expr: str) -> tuple[str, str] | None:
    depth_paren = 0
    depth_brace = 0
    slash_positions: list[int] = []
    for idx, ch in enumerate(expr):
        if ch == "(":
            depth_paren += 1
        elif ch == ")" and depth_paren > 0:
            depth_paren -= 1
        elif ch == "{":
            depth_brace += 1
        elif ch == "}" and depth_brace > 0:
            depth_brace -= 1
        elif ch == "/" and depth_paren == 0 and depth_brace == 0:
            slash_positions.append(idx)
    if len(slash_positions) != 1:
        return None
    split_idx = slash_positions[0]
    left = expr[:split_idx].strip()
    right = expr[split_idx + 1 :].strip()
    if not left or not right:
        return None
    return left, right


def _parse_atomic_number(token: str) -> _ParsedNumber | None:
    cleaned = token.strip()
    if not cleaned or len(cleaned) > MAX_NUMERIC_CHARS:
        return None
    if cleaned.lower() in _NONFINITE_TOKENS:
        return None
    if " " in cleaned:
        return None

    # Strip commas ONLY if the whole token matches strict thousands grouping.
    if "," in cleaned:
        if not _THOUSANDS_RE.match(cleaned):
            return None
        cleaned = cleaned.replace(",", "")

    if not _DECIMAL_NUMBER_RE.match(cleaned):
        return None

    digit_count = sum(1 for ch in cleaned if ch.isdigit())
    if digit_count == 0 or digit_count > MAX_DIGITS:
        return None

    exp_match = _SCI_EXP_RE.search(cleaned)
    has_exp = exp_match is not None
    if exp_match is not None:
        exp_raw = exp_match.group(1)
        exp_digits = exp_raw.lstrip("+-")
        if len(exp_digits) > MAX_EXP_DIGITS:
            return None
        exp_val = int(exp_raw)
        if abs(exp_val) > MAX_ABS_EXP:
            return None

    is_plain_int = ("." not in cleaned) and (not has_exp)
    if is_plain_int:
        try:
            int_val = int(cleaned)
        except ValueError:
            return None
        return _ParsedNumber(kind="int", fraction=Fraction(int_val, 1))

    try:
        with localcontext() as ctx:
            ctx.prec = 50
            ctx.Emax = 350
            ctx.Emin = -350
            dec_val = Decimal(cleaned)
            if not dec_val.is_finite():
                return None
            # -0.0 normalizes cleanly to Fraction(0, 1).
            if dec_val == 0:
                return _ParsedNumber(kind="dec", fraction=Fraction(0, 1))
            frac_val = Fraction(dec_val)
    except (InvalidOperation, ValueError, OverflowError):
        return None

    return _ParsedNumber(kind="dec", fraction=frac_val)


def _parse_numeric(expr: str, *, depth: int = 0) -> _ParsedNumber | None:
    """Safely parse bounded integers, decimals, scientific notation, and LaTeX/slash fractions."""
    if depth > 2:
        return None
    s = expr.strip()
    if not s or len(s) > MAX_CANDIDATE_CHARS:
        return None
    if s.lower() in _NONFINITE_TOKENS:
        return None

    converted = _replace_latex_fracs(s)
    if converted is None:
        return None
    s = _strip_outer_parens(converted.strip())
    if not s:
        return None

    # Handle unary sign before grouped fraction, e.g. -(1)/(2) or -(1/2).
    if s[0] in ("+", "-") and len(s) > 1:
        rest = s[1:].strip()
        if rest.startswith("(") or "/" in rest:
            sign = -1 if s[0] == "-" else 1
            sub = _parse_numeric(rest, depth=depth + 1)
            if sub is not None:
                return _ParsedNumber(kind=sub.kind, fraction=sub.fraction * sign)

    slash_split = _split_top_level_slash(s)
    if slash_split is not None:
        left_raw, right_raw = slash_split
        left = _parse_numeric(left_raw, depth=depth + 1)
        right = _parse_numeric(right_raw, depth=depth + 1)
        if left is None or right is None or right.fraction == 0:
            return None
        kind = "dec" if ("dec" in (left.kind, right.kind)) else "frac"
        return _ParsedNumber(kind=kind, fraction=left.fraction / right.fraction)

    return _parse_atomic_number(s)


def _numbers_equivalent(pred: _ParsedNumber, exp: _ParsedNumber) -> bool:
    if pred.kind == "int" and exp.kind == "int":
        return pred.fraction == exp.fraction
    if pred.kind in ("int", "frac") and exp.kind in ("int", "frac"):
        return pred.fraction == exp.fraction
    if pred.fraction == exp.fraction:
        return True
    if exp.fraction == 0:
        return abs(pred.fraction) <= Fraction(1, 10**9)
    tol = max(Fraction(1, 10**6), Fraction(1, 10**6) * abs(exp.fraction))
    return abs(pred.fraction - exp.fraction) <= tol


_STRICT_THOUSANDS_GROUP_RE = re.compile(
    r"^[+-]?(?:0|[1-9]\d{0,2})(?:,\d{3})+(?:\.\d+)?(?:[eE][+-]?\d+)?$"
)
_MAX_TUPLE_REGROUP_PARTS = 32


def _split_tuple_parts_raw(expr: str) -> tuple[str, list[str], list[bool]] | None:
    """Split `(a, b)`, `[a, b]`, or `{a, b}` at top-level commas, tracking post-comma spaces."""
    s = expr.strip().replace("\\{", "{").replace("\\}", "}")
    if len(s) < 3:
        return None
    pairs = {"(": ")", "[": "]", "{": "}"}
    open_ch = s[0]
    close_ch = pairs.get(open_ch)
    if close_ch is None or s[-1] != close_ch:
        return None

    # Ensure outer pair closes only at the end.
    depth = 0
    for idx, ch in enumerate(s):
        if ch in pairs:
            depth += 1
        elif ch in pairs.values():
            depth -= 1
            if depth == 0 and idx < len(s) - 1:
                return None
    if depth != 0:
        return None

    inner = s[1:-1]
    parts: list[str] = []
    space_after: list[bool] = []
    cur: list[str] = []
    d_paren = 0
    d_brack = 0
    d_brace = 0
    for idx, ch in enumerate(inner):
        if ch == "(":
            d_paren += 1
        elif ch == ")" and d_paren > 0:
            d_paren -= 1
        elif ch == "[":
            d_brack += 1
        elif ch == "]" and d_brack > 0:
            d_brack -= 1
        elif ch == "{":
            d_brace += 1
        elif ch == "}" and d_brace > 0:
            d_brace -= 1
        elif ch == "," and d_paren == 0 and d_brack == 0 and d_brace == 0:
            parts.append("".join(cur).strip())
            space_after.append(idx + 1 < len(inner) and inner[idx + 1].isspace())
            cur.clear()
            continue
        cur.append(ch)
    parts.append("".join(cur).strip())
    if len(parts) < 2 or any(not p for p in parts):
        return None
    return open_ch, parts, space_after


def _split_tuple_container(expr: str) -> tuple[str, list[str]] | None:
    """Split `(a, b)`, `[a, b]`, or `{a, b}` at top-level commas without stripping coordinates."""
    raw = _split_tuple_parts_raw(expr)
    if raw is None:
        return None
    open_ch, parts, space_after = raw
    if not any(space_after):
        return open_ch, parts
    # When spaced tuple separators exist, immediately merge unspaced thousands segments.
    merged: list[str] = [parts[0]]
    for idx, has_space in enumerate(space_after):
        nxt = parts[idx + 1]
        if (
            not has_space
            and re.fullmatch(r"[+-]?(?:\d{1,3}(?:,\d{3})*)", merged[-1])
            and re.fullmatch(r"\d{3}(?:\.\d+)?(?:[eE][+-]?\d+)?", nxt)
        ):
            merged[-1] = f"{merged[-1]},{nxt}"
        else:
            merged.append(nxt)
    if len(merged) < 2:
        return None
    return open_ch, merged


def _enumerate_thousands_regroupings(
    parts: list[str],
    space_after: list[bool],
    target_len: int,
) -> list[list[str]]:
    """Regroup adjacent unspaced thousands tokens to reach `target_len` tuple elements."""
    n = len(parts)
    if n <= target_len or target_len < 2 or n > _MAX_TUPLE_REGROUP_PARTS:
        return []

    results: list[list[str]] = []

    def _can_merge(start: int, end: int) -> str | None:
        if start == end:
            return parts[start]
        for k in range(start, end):
            if space_after[k]:
                return None
        joined = ",".join(parts[start : end + 1])
        if _STRICT_THOUSANDS_GROUP_RE.match(joined):
            return joined
        return None

    def _dfs(pos: int, acc: list[str]) -> None:
        if len(results) >= 8:
            return
        remaining_slots = target_len - len(acc)
        if remaining_slots == 0:
            if pos == n:
                results.append(list(acc))
            return
        if n - pos < remaining_slots:
            return
        for end in range(pos, n - remaining_slots + 1):
            merged = _can_merge(pos, end)
            if merged is None:
                if end > pos:
                    break
                continue
            acc.append(merged)
            _dfs(end + 1, acc)
            acc.pop()

    _dfs(0, [])
    return results


def _normalize_text_token(expr: str) -> str:
    s = _clean_extracted_candidate(expr) or ""
    s = s.replace("\\{", "{").replace("\\}", "}")
    return " ".join(s.lower().split())


# --- REVLIM_MATRIX_EQUIVALENCE ---
_MATRIX_ENV_RE = re.compile(
    r"\\begin\{(?:p|b|B|v|V|small)?matrix\}(.*?)\\end\{(?:p|b|B|v|V|small)?matrix\}",
    re.DOTALL,
)
_MATRIX_ROW_SEP_RE = re.compile(r"\\\\(?:\s*\[[^\]]*\])?")


def _extract_matrix_cells(expr: str) -> list[list[str]] | None:
    if not expr:
        return None
    m = _MATRIX_ENV_RE.search(expr)
    if m is None:
        return None
    body = m.group(1).strip()
    if not body:
        return None
    rows: list[list[str]] = []
    for raw_row in _MATRIX_ROW_SEP_RE.split(body):
        row_s = raw_row.strip()
        if not row_s:
            continue
        cells = [
            c.strip().replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
            for c in row_s.split('&')
        ]
        rows.append(cells)
    if not rows:
        return None
    if len(rows) == 1 and len(rows[0]) == 1 and '\\' not in body and '&' not in body:
        parts = [p.strip() for p in rows[0][0].split() if p.strip()]
        if len(parts) > 1:
            return [[p] for p in parts]
    return rows


def _matrices_equivalent(pred_raw: str, exp_raw: str, depth: int = 0) -> bool:
    p_rows = _extract_matrix_cells(pred_raw)
    e_rows = _extract_matrix_cells(exp_raw)
    if p_rows is None or e_rows is None:
        return False
    same_shape = len(p_rows) == len(e_rows) and all(
        len(a) == len(b) for a, b in zip(p_rows, e_rows, strict=True)
    )
    if same_shape:
        return all(
            _values_equivalent(pc, ec, depth=depth + 1)
            for pr, er in zip(p_rows, e_rows, strict=True)
            for pc, ec in zip(pr, er, strict=True)
        )
    p_flat = [c for r in p_rows for c in r]
    e_flat = [c for r in e_rows for c in r]
    if len(p_flat) != len(e_flat):
        return False
    return all(
        _values_equivalent(pc, ec, depth=depth + 1)
        for pc, ec in zip(p_flat, e_flat, strict=True)
    )


def _values_equivalent(pred_raw: str, exp_raw: str, *, depth: int = 0) -> bool:
    if depth > 2:
        return False
    pred_clean = _clean_extracted_candidate(pred_raw)
    exp_clean = _clean_extracted_candidate(exp_raw)
    if not pred_clean or not exp_clean:
        return False

    if _matrices_equivalent(pred_raw, exp_raw, depth=depth):
        return True
    if _matrices_equivalent(pred_clean, exp_clean, depth=depth):
        return True

    # Check coordinate/tuple/set containers first so "(1, 2)" never flattens to "(12)".
    pred_raw_tuple = _split_tuple_parts_raw(pred_clean)
    exp_raw_tuple = _split_tuple_parts_raw(exp_clean)
    if pred_raw_tuple is not None or exp_raw_tuple is not None:
        if pred_raw_tuple is None or exp_raw_tuple is None:
            return False
        pred_open, pred_parts, pred_spaces = pred_raw_tuple
        exp_open, exp_parts, exp_spaces = exp_raw_tuple
        if pred_open != exp_open:
            return False
        if len(pred_parts) == len(exp_parts):
            return all(
                _values_equivalent(p_item, e_item, depth=depth + 1)
                for p_item, e_item in zip(pred_parts, exp_parts, strict=True)
            )
        if len(pred_parts) > len(exp_parts):
            for candidate_parts in _enumerate_thousands_regroupings(
                pred_parts, pred_spaces, len(exp_parts)
            ):
                if all(
                    _values_equivalent(p_item, e_item, depth=depth + 1)
                    for p_item, e_item in zip(candidate_parts, exp_parts, strict=True)
                ):
                    return True
            return False
        for candidate_exp_parts in _enumerate_thousands_regroupings(
            exp_parts, exp_spaces, len(pred_parts)
        ):
            if all(
                _values_equivalent(p_item, e_item, depth=depth + 1)
                for p_item, e_item in zip(pred_parts, candidate_exp_parts, strict=True)
            ):
                return True
        return False

    exp_num = _parse_numeric(exp_clean)
    pred_candidate = pred_clean
    if exp_num is not None:
        var_match = _VAR_ASSIGN_RE.match(pred_candidate)
        if var_match is not None:
            pred_candidate = var_match.group(2).strip()
        pred_num = _parse_numeric(pred_candidate)
        if pred_num is not None:
            return _numbers_equivalent(pred_num, exp_num)
        return False

    # Both non-numeric (e.g., expressions or strings): compare normalized assignments or strings.
    exp_var = _VAR_ASSIGN_RE.match(exp_clean)
    pred_var = _VAR_ASSIGN_RE.match(pred_clean)
    if exp_var is not None and pred_var is not None:
        return (
            exp_var.group(1).lower() == pred_var.group(1).lower()
            and _values_equivalent(pred_var.group(2), exp_var.group(2), depth=depth + 1)
        )

    return _normalize_text_token(pred_clean) == _normalize_text_token(exp_clean)


def _extract_multiple_choice(text: str) -> str | None:
    if "\\boxed" in text:
        boxed = _extract_last_boxed(text)
        if boxed is not None:
            cleaned = _clean_extracted_candidate(boxed)
            if cleaned is not None:
                m_box = _MC_BOXED_CHAR_RE.match(cleaned)
                if m_box is not None:
                    return m_box.group(1).upper()

    cue_matches = list(_MC_CUE_RE.finditer(text))
    if cue_matches:
        last_match = cue_matches[-1]
        letter = last_match.group(1) or last_match.group(2)
        if letter:
            return letter.upper()

    for line in reversed(text.splitlines()):
        stripped = line.strip()
        if not stripped:
            continue
        m_line = _MC_LINE_RE.match(stripped)
        if m_line is not None:
            return m_line.group(1).upper()
        m_inline = re.match(
            r"^(?:\*\*|__)?\(([A-Ea-e])\)(?:\*\*|__)?(?:[\s.:\u2013\u2014-][^\r\n]{0,120})?$",
            stripped,
        )
        if (
            m_inline is not None
            and ";" not in stripped
            and len(re.findall(r"\([A-Ea-e]\)", stripped)) == 1
        ):
            return m_inline.group(1).upper()
        break
    return None


def _extract_cue_value(match: re.Match[str]) -> str | None:
    raw_val = match.group(1)
    prefix = match.group(0)[: match.start(1) - match.start(0)].lstrip()
    cleaned = _clean_extracted_candidate(raw_val)
    if cleaned is None:
        return None
    for marker in ("**", "__"):
        if (
            prefix.startswith(marker)
            and prefix.count(marker) == 1
            and cleaned.endswith(marker)
            and not cleaned.startswith(marker)
        ):
            cleaned = _clean_extracted_candidate(cleaned[: -len(marker)])
            if cleaned is None:
                return None
    return cleaned


_FALLBACK_PROSE_WORDS = frozenset({
    "the", "this", "that", "these", "those", "there", "here", "cannot",
    "could", "would", "should", "sorry", "unknown", "none", "error",
    "invalid", "please", "answer", "value", "result", "solution",
    "therefore", "thus", "hence", "because", "since", "where", "which",
    "with", "from", "have", "been", "being", "does", "dont", "cant",
    "wont", "not", "yes", "no", "maybe", "unclear", "impossible",
    "insufficient", "undefined", "step", "wrong", "found",
})
_FALLBACK_MATH_FUNCS = frozenset({
    "sin", "cos", "tan", "sec", "csc", "cot", "log", "ln", "exp",
    "sqrt", "mod", "inf", "infty", "deg", "rad", "max", "min", "gcd",
    "lcm", "det", "lim", "arg", "cis", "abs",
})
_LATEX_CMD_RE = re.compile(r"\\[A-Za-z]+")
_LATEX_SYM_TOKENS = ("\\,", "\\!", "\\;", "\\:", "\\%")
_ALPHA_WORD_RE = re.compile(r"[A-Za-z]+")


def _is_valid_fallback_math_expr(
    raw_line: str,
    candidate: str,
    *,
    answer_type: str,
) -> bool:
    """Allow bare single-line LaTeX/symbolic answers while rejecting prose."""
    if answer_type == "numeric":
        return False
    if _extract_matrix_cells(candidate) is not None:
        return True
    if not candidate or len(candidate) > 80 or ". " in candidate:
        return False
    stripped_raw = raw_line.rstrip()
    if stripped_raw.endswith("?"):
        return False
    if stripped_raw.endswith("!") and not (
        len(stripped_raw) >= 2 and (stripped_raw[-2].isdigit() or stripped_raw[-2] == ")")
    ):
        return False
    has_latex = bool(_LATEX_CMD_RE.search(raw_line)) or any(
        tok in raw_line for tok in _LATEX_SYM_TOKENS
    )
    if has_latex:
        stripped = _LATEX_CMD_RE.sub(" ", candidate)
        words = [w.lower() for w in _ALPHA_WORD_RE.findall(stripped)]
        if len(candidate.split()) > 6:
            return False
        return not any(w in _FALLBACK_PROSE_WORDS for w in words)
    has_math_sym = any(ch in candidate for ch in "^_+-*/[]()|<>")
    has_digit = any(ch.isdigit() for ch in candidate)
    if not (has_math_sym and has_digit) or len(candidate) > 64:
        return False
    words = [w.lower() for w in _ALPHA_WORD_RE.findall(candidate)]
    if any(w in _FALLBACK_PROSE_WORDS for w in words):
        return False
    return all(len(w) <= 2 or w in _FALLBACK_MATH_FUNCS for w in words)

def _is_valid_fallback_tuple(expr: str, *, answer_type: str) -> bool:
    parsed = _split_tuple_container(expr)
    if parsed is None:
        return False
    if answer_type == "tuple":
        return True
    _open_ch, parts = parsed
    for part in parts:
        item = part.strip()
        if not item or len(item) > 24 or "=" in item or ":" in item:
            return False
        if len(item.split()) > 2:
            return False
    return True


def extract_final_answer(text: str, *, answer_type: str = "auto") -> str | None:
    """Deterministically extract final answer from model output outside closed <think> tags."""
    if not isinstance(text, str) or not text.strip():
        return None
    tail = text[-MAX_SCAN_CHARS:] if len(text) > MAX_SCAN_CHARS else text
    visible = _strip_think_blocks(tail).strip()
    if not visible:
        return None

    if answer_type == "multiple_choice":
        return _extract_multiple_choice(visible)

    if "\\boxed" in visible:
        boxed = _extract_last_boxed(visible)
        if boxed is not None:
            cleaned = _clean_extracted_candidate(boxed, strip_trailing_punct=False)
            if cleaned is not None:
                return cleaned
        return None

    gsm_matches = list(_GSM8K_RE.finditer(visible))
    if gsm_matches:
        cleaned = _clean_extracted_candidate(gsm_matches[-1].group(1))
        if cleaned is not None:
            return cleaned

    cue_matches = list(_FINAL_CUE_RE.finditer(visible))
    if cue_matches:
        cleaned = _extract_cue_value(cue_matches[-1])
        if cleaned is not None:
            return cleaned

    eq_matches = list(_THEREFORE_EQ_RE.finditer(visible))
    if eq_matches:
        cleaned = _clean_extracted_candidate(eq_matches[-1].group(1))
        if cleaned is not None:
            return cleaned

    for sol_match in reversed(list(_SOLUTION_CUE_RE.finditer(visible))):
        cleaned = _extract_cue_value(sol_match)
        if cleaned is None:
            continue
        var_m = _VAR_ASSIGN_RE.match(cleaned)
        rhs = _clean_extracted_candidate(var_m.group(2)) if var_m else cleaned
        if rhs is not None and (
            _parse_numeric(rhs) is not None or _split_tuple_container(rhs) is not None
        ):
            return cleaned

    # Bare LaTeX matrix output without boxed/prose wrapper.
    if answer_type != "numeric" and _extract_matrix_cells(visible) is not None:
        mat_cand = _clean_extracted_candidate(visible, strip_trailing_punct=False)
        if mat_cand is not None and _extract_matrix_cells(mat_cand) is not None:
            return mat_cand

    # Direct concise final line (when model answered directly without prose wrapper).
    non_empty_lines = [line.strip() for line in visible.splitlines() if line.strip()]
    if len(non_empty_lines) == 1 and len(non_empty_lines[0]) <= 128:
        raw_one = non_empty_lines[0]
        candidate = _clean_extracted_candidate(raw_one)
        if candidate is not None and (
            _parse_numeric(candidate) is not None
            or _is_valid_fallback_tuple(candidate, answer_type=answer_type)
            or _is_valid_fallback_math_expr(
                raw_one, candidate, answer_type=answer_type
            )
        ):
            return candidate
    if non_empty_lines and len(non_empty_lines[-1]) <= 96:
        last_line = _clean_extracted_candidate(non_empty_lines[-1])
        if last_line is not None and (
            _parse_numeric(last_line) is not None
            or _is_valid_fallback_tuple(last_line, answer_type=answer_type)
        ):
            return last_line
    return None


def _reject_nonfinite_json(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant disallowed: {token!r}")


def _json_values_strict_equal(a: Any, b: Any) -> bool:
    """Compare decoded JSON values strictly without Python bool/int coercion (True != 1)."""
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, int | float) and isinstance(b, int | float):
        if not math.isfinite(float(a)) or not math.isfinite(float(b)):
            return False
        return a == b
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        if len(a) != len(b):
            return False
        return all(k in b and _json_values_strict_equal(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return False
        return all(_json_values_strict_equal(x, y) for x, y in zip(a, b, strict=True))
    return type(a) is type(b) and a == b


def _grade_tool_calls(
    *,
    expected_answer: str,
    prediction_text: str,
    predicted_tool_calls: list[dict[str, Any]] | None,
) -> GradeResult:
    try:
        expected_raw = json.loads(expected_answer, parse_constant=_reject_nonfinite_json)
    except (json.JSONDecodeError, ValueError):
        return GradeResult(
            correct=False,
            extracted_prediction=None,
            normalized_expected=expected_answer,
            grade_reason="invalid_expected_tool_call_json",
        )

    expected_list = expected_raw if isinstance(expected_raw, list) else [expected_raw]
    actual_list: list[dict[str, Any]] = []
    if isinstance(predicted_tool_calls, list) and predicted_tool_calls:
        actual_list = [tc for tc in predicted_tool_calls if isinstance(tc, dict)]
    elif prediction_text.strip():
        try:
            parsed_text = json.loads(prediction_text, parse_constant=_reject_nonfinite_json)
            if isinstance(parsed_text, list):
                actual_list = [tc for tc in parsed_text if isinstance(tc, dict)]
            elif isinstance(parsed_text, dict):
                actual_list = [parsed_text]
        except (json.JSONDecodeError, ValueError):
            actual_list = []

    if len(actual_list) != len(expected_list):
        return GradeResult(
            correct=False,
            extracted_prediction=json.dumps(actual_list, ensure_ascii=False)
            if actual_list
            else None,
            normalized_expected=json.dumps(expected_list, ensure_ascii=False),
            grade_reason="tool_call_count_mismatch",
        )

    normalized_actual: list[dict[str, Any]] = []
    for exp_item, act_item in zip(expected_list, actual_list, strict=True):
        if not isinstance(exp_item, Mapping):
            return GradeResult(
                correct=False,
                extracted_prediction=None,
                normalized_expected=expected_answer,
                grade_reason="invalid_expected_tool_call_entry",
            )
        exp_name = str(exp_item.get("name") or "")
        exp_args = exp_item.get("arguments")

        fn_obj = act_item.get("function") if isinstance(act_item.get("function"), Mapping) else {}
        act_name = str(fn_obj.get("name") or act_item.get("name") or "")
        act_args_raw = fn_obj.get("arguments", act_item.get("arguments"))
        if isinstance(act_args_raw, str):
            try:
                act_args = json.loads(act_args_raw, parse_constant=_reject_nonfinite_json)
            except (json.JSONDecodeError, ValueError):
                return GradeResult(
                    correct=False,
                    extracted_prediction=act_args_raw[:MAX_CANDIDATE_CHARS],
                    normalized_expected=json.dumps(expected_list, ensure_ascii=False),
                    grade_reason="malformed_tool_call_arguments_json",
                )
        elif isinstance(act_args_raw, Mapping):
            act_args = dict(act_args_raw)
        else:
            act_args = act_args_raw

        normalized_actual.append({"name": act_name, "arguments": act_args})
        if act_name != exp_name or not _json_values_strict_equal(act_args, exp_args):
            return GradeResult(
                correct=False,
                extracted_prediction=json.dumps(normalized_actual, ensure_ascii=False),
                normalized_expected=json.dumps(expected_list, ensure_ascii=False),
                grade_reason="tool_call_mismatch",
            )

    return GradeResult(
        correct=True,
        extracted_prediction=json.dumps(normalized_actual, ensure_ascii=False),
        normalized_expected=json.dumps(expected_list, ensure_ascii=False),
        grade_reason="tool_call_match",
    )


def _extract_python_code(prediction_text: str) -> str | None:
    visible = _strip_think_blocks(prediction_text).strip()
    if not visible:
        return None
    py_matches = _CODE_FENCE_PY_RE.findall(visible)
    if py_matches:
        return py_matches[-1].strip()
    any_matches = _CODE_FENCE_ANY_RE.findall(visible)
    if any_matches:
        return any_matches[-1].strip()
    return visible


def _minimal_safe_env() -> dict[str, str]:
    """Build a minimal scrubbed subprocess environment containing zero API secrets."""
    safe_env: dict[str, str] = {
        "PYTHONUTF8": "1",
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    for key in ("SYSTEMROOT", "PATH", "TEMP", "TMP", "COMSPEC"):
        val = os.environ.get(key)
        if val:
            safe_env[key] = val
    return safe_env


def _grade_code_subprocess(
    *,
    prediction_text: str,
    code_test_harness: str | None,
    allow_code_exec: bool,
    timeout_s: float = DEFAULT_CODE_TIMEOUT_S,
) -> GradeResult:
    code = _extract_python_code(prediction_text)
    if not code:
        return GradeResult(
            correct=False,
            extracted_prediction=None,
            normalized_expected="code_pass",
            grade_reason="empty_code_output",
        )
    if not allow_code_exec:
        return GradeResult(
            correct=False,
            extracted_prediction=code[:MAX_CANDIDATE_CHARS],
            normalized_expected="code_pass",
            grade_reason="code_exec_disabled",
        )
    if not code_test_harness or not code_test_harness.strip():
        return GradeResult(
            correct=False,
            extracted_prediction=code[:MAX_CANDIDATE_CHARS],
            normalized_expected="code_pass",
            grade_reason="missing_code_test_harness",
        )

    with tempfile.TemporaryDirectory(
        prefix="revlim_code_grade_", ignore_cleanup_errors=True
    ) as tmp_dir_raw:
        tmp_dir = Path(tmp_dir_raw)
        solution_path = tmp_dir / "solution.py"
        runner_path = tmp_dir / "runner.py"
        solution_path.write_text(f"{code}\n", encoding="utf-8")
        runner_source = (
            "import solution as _revlim_solution\n"
            "for _revlim_k, _revlim_v in list(vars(_revlim_solution).items()):\n"
            "    if not (_revlim_k.startswith('__') and _revlim_k.endswith('__')):\n"
            "        globals()[_revlim_k] = _revlim_v\n"
            "del _revlim_solution, _revlim_k, _revlim_v\n\n"
            f"{code_test_harness}\n"
        )
        runner_path.write_text(runner_source, encoding="utf-8")
        run_kwargs: dict[str, Any] = {
            "cwd": tmp_dir,
            "env": _minimal_safe_env(),
            "shell": False,
            "stdin": subprocess.DEVNULL,
            "stdout": subprocess.DEVNULL,
            "stderr": subprocess.DEVNULL,
            "timeout": timeout_s,
        }
        if sys.platform == "win32":
            create_no_window = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            if create_no_window:
                run_kwargs["creationflags"] = create_no_window
        try:
            proc = subprocess.run([sys.executable, str(runner_path)], **run_kwargs)
        except subprocess.TimeoutExpired:
            return GradeResult(
                correct=False,
                extracted_prediction=code[:MAX_CANDIDATE_CHARS],
                normalized_expected="code_pass",
                grade_reason="code_timeout",
            )
        except OSError as exc:
            return GradeResult(
                correct=False,
                extracted_prediction=code[:MAX_CANDIDATE_CHARS],
                normalized_expected="code_pass",
                grade_reason=f"code_exec_os_error:{type(exc).__name__}",
            )

    if proc.returncode == 0:
        return GradeResult(
            correct=True,
            extracted_prediction=code[:MAX_CANDIDATE_CHARS],
            normalized_expected="code_pass",
            grade_reason="code_tests_passed",
        )
    return GradeResult(
        correct=False,
        extracted_prediction=code[:MAX_CANDIDATE_CHARS],
        normalized_expected="code_pass",
        grade_reason=f"code_tests_failed:rc={proc.returncode}",
    )


def grade_answer(
    *,
    prediction_text: str,
    expected_answer: str,
    answer_type: str = "auto",
    predicted_tool_calls: list[dict[str, Any]] | None = None,
    code_test_harness: str | None = None,
    allow_code_exec: bool = False,
    code_timeout_s: float = DEFAULT_CODE_TIMEOUT_S,
) -> GradeResult:
    """Grade model output deterministically against expected answer without eval/exec."""
    if answer_type == "tool_call":
        return _grade_tool_calls(
            expected_answer=expected_answer,
            prediction_text=prediction_text or "",
            predicted_tool_calls=predicted_tool_calls,
        )

    if answer_type == "code":
        return _grade_code_subprocess(
            prediction_text=prediction_text or "",
            code_test_harness=code_test_harness,
            allow_code_exec=allow_code_exec,
            timeout_s=code_timeout_s,
        )

    norm_expected = _clean_extracted_candidate(expected_answer) or ""
    if not norm_expected:
        return GradeResult(
            correct=False,
            extracted_prediction=None,
            normalized_expected="",
            grade_reason="empty_expected_answer",
        )

    extracted = extract_final_answer(prediction_text or "", answer_type=answer_type)
    if extracted is None:
        return GradeResult(
            correct=False,
            extracted_prediction=None,
            normalized_expected=norm_expected,
            grade_reason="no_extractable_answer",
        )

    if answer_type == "multiple_choice":
        m_exp = _MC_BOXED_CHAR_RE.match(norm_expected)
        exp_letter = m_exp.group(1).upper() if m_exp else norm_expected.upper()
        matched = extracted.upper() == exp_letter
        return GradeResult(
            correct=matched,
            extracted_prediction=extracted,
            normalized_expected=exp_letter,
            grade_reason="multiple_choice_match" if matched else "multiple_choice_mismatch",
        )

    matched = _values_equivalent(extracted, norm_expected)
    return GradeResult(
        correct=matched,
        extracted_prediction=extracted,
        normalized_expected=norm_expected,
        grade_reason="match" if matched else "mismatch",
    )

"""Deterministic lexical, RPDI, Jaccard, provisional-answer, and pivot analyzer."""

from __future__ import annotations

import bisect
import re
from collections import deque
from dataclasses import dataclass

DEFAULT_TRAILING_WORDS = 300
DEFAULT_RPDI_SURGE_THRESHOLD = 1.8
DEFAULT_JACCARD_WINDOW = 6

# Four reflection lexicon categories for overthinking detection.
REFLECTION_LEXICON: dict[str, tuple[str, ...]] = {
    "self_check": (
        "let me double-check",
        "let me double check",
        "double-check",
        "double check",
        "let me verify",
        "let's verify",
        "verify this",
        "verify that",
        "let me re-evaluate",
        "sanity check",
        "check again",
        "let me check",
        "let's check",
        "wait a second",
        "wait a minute",
        "hold on",
        "re-check",
        "recheck",
        "make sure",
        "confirm that",
        "wait",
    ),
    "strategy_shift": (
        "let's try another",
        "try another approach",
        "different approach",
        "different method",
        "on the other hand",
        "let me rethink",
        "another way",
        "alternatively",
        "start over",
        "from scratch",
        "switch to",
        "rethink this",
        "instead",
    ),
    "uncertainty": (
        "not entirely sure",
        "i'm not sure",
        "might be wrong",
        "could be wrong",
        "is that right",
        "is this right",
        "did i miss",
        "not sure",
        "uncertain",
        "i doubt",
        "confused",
        "perhaps",
        "maybe",
    ),
    "retrospective_revision": (
        "i made a mistake",
        "let me correct",
        "i miscalculated",
        "that's wrong",
        "previously i",
        "mistake in",
        "mistakenly",
        "earlier i",
        "correction:",
        "wait, no",
        "wait no",
        "forgot to",
        "error in",
        "actually",
    ),
}


def _build_trie_regex() -> tuple[re.Pattern[str], dict[str, tuple[str, str]]]:
    lookup: dict[str, tuple[str, str]] = {}
    root: dict[str, object] = {}

    for category, phrases in REFLECTION_LEXICON.items():
        for phrase in phrases:
            lowered_phrase = phrase.lower()
            lookup[lowered_phrase] = (category, phrase)
            node = root
            for ch in lowered_phrase:
                nxt = node.get(ch)
                if nxt is None:
                    nxt = {}
                    node[ch] = nxt
                node = nxt  # type: ignore[assignment]
            node[""] = True

    def emit(node: dict[str, object], prev_ch: str = "") -> str:
        end = "" in node
        children = sorted(k for k in node if k != "")
        if not children:
            return r"(?!\w)" if prev_ch.isalnum() else ""

        branches: list[str] = []
        for ch in children:
            sub = emit(node[ch], ch)  # type: ignore[arg-type]
            branches.append(re.escape(ch) + sub)

        body = branches[0] if len(branches) == 1 else "(?:" + "|".join(branches) + ")"
        if end:
            end_guard = r"(?!\w)" if prev_ch.isalnum() else ""
            return f"(?:{body}|{end_guard})" if end_guard else f"(?:{body})?"
        return body

    combined = re.compile(r"(?<!\w)" + emit(root), re.IGNORECASE)
    return combined, lookup


_COMBINED_LEXICON_RE, _LEXICON_LOOKUP = _build_trie_regex()
_WORD_RE = re.compile(r"[A-Za-z0-9_']+")

# Provisional-answer cues.
_BOXED_RE = re.compile(r"\\boxed\s*\{")
_CONCLUSION_RE = re.compile(
    r"(?i)\b(?:"
    r"final\s+answer"
    r"|final\s+(?:value|result)\s+is"
    r"|the\s+(?:final\s+)?answer\s+is"
    r"|therefore,?\s+the\s+(?:final\s+)?(?:answer|result|value)\s+is"
    r"|thus,?\s+the\s+(?:final\s+)?(?:answer|result|value)\s+is"
    r"|hence,?\s+the\s+(?:final\s+)?(?:answer|result|value)\s+is"
    r"|so\s+the\s+(?:final\s+)?(?:answer|result|value)\s+is"
    r"|in\s+conclusion[,:]"
    r")\b"
)
_FENCE_OPEN_RE = re.compile(r"^\s{0,3}(`{3,})[^`\r\n]*$")
_FENCE_CLOSE_RE = re.compile(r"^\s{0,3}(`{3,})[ \t]*$")

# Combined entity extraction pattern for Novel-Entity Pivot Protection.
_TOKEN_ENTITY_RE = re.compile(
    r"(?P<num>(?<![A-Za-z0-9_/])-?\d+(?:\s*/\s*\d+|(?:,\d{3})*(?:\.\d+)?%?)(?![A-Za-z0-9_/]))"
    r"|(?P<id>\b(?:[A-Za-z]+_[A-Za-z0-9_]+|[A-Za-z][a-z]+[A-Z][A-Za-z0-9]*|[A-Za-z]+[0-9]+[A-Za-z0-9]*)\b)"
)
_LATEX_FRAC_RE = re.compile(
    r"\\(?:d|t)?frac\s*\{\s*([A-Za-z0-9_.-]+)\s*\}\s*\{\s*([A-Za-z0-9_.-]+)\s*\}"
)
_EQUATION_RE = re.compile(
    r"\b[A-Za-z_][A-Za-z0-9_]*(?:\([^()\n]{1,24}\))?\s*(?:==|!=|<=|>=|=)\s*-?[A-Za-z0-9_./+*-]+"
)

# Candidate answer extraction.
_CONCLUSION_VALUE_RE = re.compile(
    r"(?i)\b(?:final\s+answer|final\s+value|the\s+(?:answer|result|value)|answer)\s*(?:is|=|:)\s*"
    r"([^\n;]{1,96}?)(?=[.;](?:\s|$)|$|\n)"
)
_CONCLUSION_EQ_RE = re.compile(
    r"(?i)\b(?:therefore|thus|hence|so),?\s+(?:[$`*]*)"
    r"([A-Za-z_][A-Za-z0-9_]*\s*=\s*-?[A-Za-z0-9_./+-]+)(?:[$`*]*)"
)
_CONCLUSION_MARKER_RE = re.compile(r"(?i)\b(?:therefore|thus|hence|so)\b")
_CLAUSE_SPLIT_RE = re.compile(
    r"(?i)(?:"
    r",\s+(?:which|where|meaning|confirming|matching|showing|proving|indicating|implying|"
    r"assuming|since|because|while|although|though|so\s+that|thus|hence|therefore|"
    r"and\s+(?:we|it|this|that|thus|so|hence|therefore|[A-Za-z_][A-Za-z0-9_]*\s*=))\b"
    r"|\s+(?:because|since|confirming|matching|so\s+that|"
    r"which\s+(?:is|means|gives|yields|confirms|holds)|"
    r"and\s+(?:we|it|this|that|[A-Za-z_][A-Za-z0-9_]*\s*=))\b"
    r")"
)
_ASSIGNMENT_EQ_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*(?:\([^()]+\))?)\s*=\s*(.+)$")


@dataclass(frozen=True, slots=True)
class LexicalStepMetrics:
    """Deterministic lexical analysis outputs for a single reasoning step."""

    reflection_hit: bool
    rpdi_lex: float
    surge: bool
    jaccard_max: float
    provisional_answer_seen: bool
    identifier_novelty_ratio: float
    answer_changed: bool
    step_hits: int
    distinct_self_check_phrases: int
    matched_categories: tuple[str, ...]
    candidate_answer: str | None


def extract_char_4grams(text: str) -> frozenset[str]:
    """Return normalized character 4-grams for Jaccard overlap checks."""
    normalized = " ".join(text.lower().split())
    if not normalized:
        return frozenset()
    if len(normalized) < 4:
        return frozenset({normalized})
    return frozenset(normalized[idx : idx + 4] for idx in range(len(normalized) - 3))


def _extract_entities_set(text: str) -> set[str]:
    entities: set[str] = set()
    add = entities.add

    for match in _TOKEN_ENTITY_RE.finditer(text):
        kind = match.lastgroup
        raw = match.group(0)
        if kind == "num":
            if "/" in raw:
                add("frac:" + (raw.replace(" ", "") if " " in raw else raw))
            else:
                add("num:" + (raw.replace(",", "") if "," in raw else raw))
        elif kind == "id":
            add("id:" + raw)

    if "\\frac" in text or "\\dfrac" in text or "\\tfrac" in text:
        for match in _LATEX_FRAC_RE.finditer(text):
            entities.add(f"frac:{match.group(1)}/{match.group(2)}")

    if "=" in text:
        for match in _EQUATION_RE.finditer(text):
            cleaned_eq = "".join(match.group(0).lower().split()).rstrip(".,;:!?")
            if cleaned_eq:
                entities.add("eq:" + cleaned_eq)

    return entities


def extract_entities(text: str) -> frozenset[str]:
    """Extract normalized numbers, fractions, equations, and technical identifiers."""
    return frozenset(_extract_entities_set(text))


def _is_escaped(text: str, idx: int) -> bool:
    backslashes = 0
    pos = idx - 1
    while pos >= 0 and text[pos] == "\\":
        backslashes += 1
        pos -= 1
    return (backslashes % 2) == 1


def _extract_last_boxed(text: str) -> str | None:
    if "boxed" not in text.lower() or "}" not in text:
        return None
    last_close = text.rfind("}")
    boxed_starts: dict[int, int] = {}
    for match in _BOXED_RE.finditer(text):
        open_idx = text.rfind("{", match.start(), match.end())
        if open_idx != -1 and open_idx < last_close:
            boxed_starts[open_idx] = match.end()
    if not boxed_starts:
        return None

    first_open = min(boxed_starts)
    bs_run = 0
    k = first_open - 1
    while k >= 0 and text[k] == "\\":
        bs_run += 1
        k -= 1
    escaped = (bs_run % 2) == 1

    stack: list[int] = []
    balanced: list[tuple[int, int, int]] = []
    for idx in range(first_open, last_close + 1):
        ch = text[idx]
        if ch == "\\":
            escaped = not escaped
            continue
        if ch == "{" and not escaped:
            stack.append(idx)
        elif ch == "}" and not escaped and stack:
            open_idx = stack.pop()
            content_start = boxed_starts.get(open_idx)
            if content_start is not None:
                balanced.append((open_idx, content_start, idx))
        escaped = False

    if not balanced:
        return None
    balanced.sort(key=lambda item: item[0], reverse=True)
    for _open_idx, content_start, close_idx in balanced:
        cleaned = " ".join(text[content_start:close_idx].strip().lower().split())
        if cleaned:
            return cleaned
    return None


def _normalize_candidate_answer(raw: str, *, strip_clauses: bool) -> str | None:
    text = raw.split("\n", 1)[0].split(";", 1)[0].strip()
    if strip_clauses:
        clause_match = _CLAUSE_SPLIT_RE.search(text)
        if clause_match is not None:
            text = text[: clause_match.start()].strip()

    text = text.rstrip(".,;:!?").strip()
    for _ in range(4):
        prev = text
        for left, right in (
            ("$$", "$$"),
            ("$", "$"),
            ("\\[", "\\]"),
            ("\\(", "\\)"),
            ("**", "**"),
            ("__", "__"),
            ("`", "`"),
        ):
            if (
                text.startswith(left)
                and text.endswith(right)
                and len(text) > len(left) + len(right)
            ):
                text = text[len(left) : len(text) - len(right)].strip()
        text = text.rstrip(".,;:!?").strip()
        if text == prev:
            break

    text = " ".join(text.lower().split())
    text = _LATEX_FRAC_RE.sub(r"\1/\2", text)
    eq_match = _ASSIGNMENT_EQ_RE.match(text)
    if eq_match is not None:
        text = f"{eq_match.group(1)}={eq_match.group(2).strip()}"
    return text or None


def extract_candidate_answer(text: str) -> str | None:
    """Extract a normalized candidate final answer from a step if present."""
    if "\\boxed" in text:
        boxed = _extract_last_boxed(text)
        if boxed is not None:
            return _normalize_candidate_answer(boxed, strip_clauses=False)

    lowered = text.lower()
    if "answer" in lowered or "value" in lowered or "result" in lowered:
        matches = list(_CONCLUSION_VALUE_RE.finditer(text))
        if matches:
            normalized = _normalize_candidate_answer(matches[-1].group(1), strip_clauses=True)
            if normalized is not None:
                return normalized

    if "=" in text and _CONCLUSION_MARKER_RE.search(text) is not None:
        eq_matches = list(_CONCLUSION_EQ_RE.finditer(text))
        if eq_matches:
            normalized = _normalize_candidate_answer(eq_matches[-1].group(1), strip_clauses=False)
            if normalized is not None:
                return normalized

    return None


def _has_closed_code_fence(text: str) -> bool:
    open_ticks: int | None = None
    has_non_ws_body = False
    for line in text.splitlines():
        if open_ticks is None:
            m_open = _FENCE_OPEN_RE.match(line)
            if m_open is not None:
                open_ticks = len(m_open.group(1))
                has_non_ws_body = False
        else:
            m_close = _FENCE_CLOSE_RE.match(line)
            if m_close is not None and len(m_close.group(1)) >= open_ticks:
                if has_non_ws_body:
                    return True
                open_ticks = None
                has_non_ws_body = False
            elif line.strip():
                has_non_ws_body = True
    return False


def has_provisional_answer_cue(text: str) -> bool:
    """Return True if step text contains a provisional answer cue or closed code fence."""
    if "\\boxed" in text and _extract_last_boxed(text) is not None:
        return True
    if "```" in text and _has_closed_code_fence(text):
        return True
    lowered = text.lower()
    if (
        "answer" in lowered
        or "value" in lowered
        or "result" in lowered
        or "conclusion" in lowered
    ):
        return bool(_CONCLUSION_RE.search(text))
    return False


class LexicalAnalyzer:
    """Stateful per-request analyzer for reflection density, Jaccard, cues, and pivots."""

    def __init__(
        self,
        *,
        trailing_words: int = DEFAULT_TRAILING_WORDS,
        rpdi_surge_threshold: float = DEFAULT_RPDI_SURGE_THRESHOLD,
        jaccard_window: int = DEFAULT_JACCARD_WINDOW,
    ) -> None:
        if trailing_words < 1:
            raise ValueError("trailing_words must be >= 1")
        if jaccard_window < 1:
            raise ValueError("jaccard_window must be >= 1")

        self.trailing_words = trailing_words
        self.rpdi_surge_threshold = rpdi_surge_threshold
        self.jaccard_window = jaccard_window

        self._total_words: int = 0
        self._total_hits: int = 0
        self._hit_events: deque[tuple[int, str, str]] = deque()  # (word_pos, category, phrase)
        self._gram_history: deque[set[str]] = deque(maxlen=jaccard_window)
        self._seen_entities: set[str] = set()
        self._provisional_answer_seen: bool = False
        self._last_candidate_answer: str | None = None

    @property
    def provisional_answer_seen(self) -> bool:
        """Return whether any step so far contained a provisional answer cue."""
        return self._provisional_answer_seen

    def analyze_step(self, step_text: str, *, step_index: int) -> LexicalStepMetrics:
        """Analyze one reasoning step and update rolling lexical state."""
        step_is_ascii = step_text.isascii()
        lowered = step_text.lower()
        base_word_offset = self._total_words

        matches = self._find_non_overlapping_matches(
            lowered if step_is_ascii else step_text,
            lowered=step_is_ascii,
        )
        if matches:
            word_spans = [m.start() for m in _WORD_RE.finditer(step_text)]
            step_word_count = len(word_spans)
        else:
            word_spans = []
            step_word_count = len(_WORD_RE.findall(step_text))

        step_categories: list[str] = []
        step_self_check_phrases: set[str] = set()
        if matches:
            seen_cats: set[str] = set()
            for char_start, category, phrase in matches:
                rel_word_idx = bisect.bisect_right(word_spans, char_start) - 1
                word_pos = base_word_offset + max(0, rel_word_idx)
                self._hit_events.append((word_pos, category, phrase))
                self._total_hits += 1
                if category not in seen_cats:
                    seen_cats.add(category)
                    step_categories.append(category)
                if category == "self_check":
                    step_self_check_phrases.add(phrase)

        self._total_words += step_word_count

        # RPDI_lex = LTF_lex / (GTF_lex + 0.5) over trailing ~300 words vs. global trace.
        window_start_word = max(0, self._total_words - self.trailing_words)
        while self._hit_events and self._hit_events[0][0] < window_start_word:
            self._hit_events.popleft()

        trailing_hits = len(self._hit_events)
        norm_denom = float(max(self._total_words, self.trailing_words))
        ltf_lex = float(trailing_hits)
        gtf_lex = (self._total_hits / norm_denom) * float(self.trailing_words)
        rpdi_lex = max(0.0, ltf_lex / (gtf_lex + 0.5))

        step_hits = len(matches)
        if step_hits == 0:
            distinct_self_checks = (
                len({p for _, c, p in self._hit_events if c == "self_check"})
                if trailing_hits > 0
                else 0
            )
            surge = False
            reflection_hit = False
        else:
            trailing_self_checks = (
                {p for _, c, p in self._hit_events if c == "self_check"}
                if trailing_hits > 0
                else set()
            )
            distinct_self_checks = len(step_self_check_phrases | trailing_self_checks)
            short_trace = self._total_words < self.trailing_words
            surge = rpdi_lex >= self.rpdi_surge_threshold or (
                (not short_trace)
                and (len(step_self_check_phrases) >= 2 or distinct_self_checks >= 2)
            )
            reflection_hit = True

        # Character 4-gram Jaccard over 6-step sliding window.
        if (
            step_is_ascii
            and "  " not in lowered
            and "\t" not in lowered
            and "\n" not in lowered
            and "\r" not in lowered
            and "\v" not in lowered
            and "\f" not in lowered
        ):
            normalized = lowered.strip()
        else:
            normalized = " ".join(lowered.split())
        if not normalized:
            cur_grams: set[object] = set()
        elif len(normalized) < 4:
            cur_grams = {(normalized,)}
        else:
            cur_grams = set(
                zip(
                    normalized,
                    normalized[1:],
                    normalized[2:],
                    normalized[3:],
                    strict=False,
                )
            )
        cur_len = len(cur_grams)
        jaccard_max = 0.0
        if cur_len > 0:
            for prev_grams in self._gram_history:
                inter = len(cur_grams & prev_grams)
                if inter > 0:
                    union_size = cur_len + len(prev_grams) - inter
                    score = inter / union_size
                    if score > jaccard_max:
                        jaccard_max = score
        jaccard_max = min(1.0, max(0.0, jaccard_max))
        self._gram_history.append(cur_grams)

        # Provisional answer cue latch.
        if (
            not self._provisional_answer_seen
            and (
                "\\boxed" in step_text
                or "```" in step_text
                or "answer" in lowered
                or "value" in lowered
                or "result" in lowered
                or "conclusion" in lowered
            )
            and has_provisional_answer_cue(step_text)
        ):
            self._provisional_answer_seen = True

        # Novel-Entity Pivot Protection & candidate answer change detection.
        step_entities = _extract_entities_set(step_text)
        if (
            "\\boxed" in step_text
            or "answer" in lowered
            or "value" in lowered
            or "result" in lowered
            or (
                "=" in step_text
                and _CONCLUSION_MARKER_RE.search(step_text) is not None
            )
        ):
            candidate = extract_candidate_answer(step_text)
        else:
            candidate = None
        if step_index <= 0:
            identifier_novelty_ratio = 0.0
            answer_changed = False
        else:
            if step_entities:
                novel_count = sum(1 for ent in step_entities if ent not in self._seen_entities)
                identifier_novelty_ratio = min(1.0, max(0.0, novel_count / len(step_entities)))
            else:
                identifier_novelty_ratio = 0.0

            answer_changed = (
                candidate is not None
                and self._last_candidate_answer is not None
                and not self._candidates_equivalent(self._last_candidate_answer, candidate)
            )

        self._seen_entities.update(step_entities)
        if candidate is not None:
            self._last_candidate_answer = candidate

        return LexicalStepMetrics(
            reflection_hit=reflection_hit,
            rpdi_lex=rpdi_lex,
            surge=surge,
            jaccard_max=jaccard_max,
            provisional_answer_seen=self._provisional_answer_seen,
            identifier_novelty_ratio=identifier_novelty_ratio,
            answer_changed=answer_changed,
            step_hits=len(matches),
            distinct_self_check_phrases=distinct_self_checks,
            matched_categories=tuple(step_categories),
            candidate_answer=candidate,
        )

    @staticmethod
    def _candidates_equivalent(prev: str, curr: str) -> bool:
        if prev == curr:
            return True
        m_prev = _ASSIGNMENT_EQ_RE.match(prev)
        m_curr = _ASSIGNMENT_EQ_RE.match(curr)
        if m_prev is not None and m_curr is None:
            return m_prev.group(2).strip() == curr
        if m_curr is not None and m_prev is None:
            return m_curr.group(2).strip() == prev
        return False

    @staticmethod
    def _find_non_overlapping_matches(
        text: str,
        *,
        lowered: bool = False,
    ) -> list[tuple[int, str, str]]:
        found: list[tuple[int, str, str]] = []
        lookup = _LEXICON_LOOKUP.get
        append = found.append
        for match in _COMBINED_LEXICON_RE.finditer(text):
            key = match.group(0) if lowered else match.group(0).lower()
            entry = lookup(key)
            if entry is not None:
                append((match.start(), entry[0], entry[1]))
        return found

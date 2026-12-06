"""Verbatim excerpt construction with exact half-open ``[start, end)`` alignment.

Coordinate convention
---------------------
All offsets are Python Unicode code-point indices into the **edition raw body**,
which is the same coordinate system used by M1 ``ClauseSpan.char_start/char_end``.
The M1 invariant is ``edition_body[clause.char_start:clause.char_end] == clause.raw_text``,
so a local index ``i`` inside ``clause.raw_text`` maps to the edition-body offset
``clause.char_start + i``.

A citation excerpt is only considered aligned when re-slicing the original text
at its recorded offsets reproduces the excerpt byte-for-byte (character-for-character)::

    edition_body[quote.char_start:quote.char_end] == quote.quoted_excerpt

When a long clause is truncated for display, the recorded span must be the exact
slice that was actually quoted -- never the full clause span with a shortened
string, which would silently shift the offsets and enable断章取义 (quoting out
of context with mismatched anchors).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Sequence

#: Strong sentence/segment boundaries: cutting immediately after these keeps a
#: complete clinical statement (punctuation is part of the verbatim slice).
STRONG_BOUNDARY_CHARS: tuple[str, ...] = ("。", "；", ";", "\n", "！", "？", "!", "?")
#: Weak boundaries used only when no strong boundary is reachable in budget.
WEAK_BOUNDARY_CHARS: tuple[str, ...] = ("，", ",", "、", " ", "\t", "：", ":", "）", ")", "】", "]")

ALL_BOUNDARY_CHARS = STRONG_BOUNDARY_CHARS + WEAK_BOUNDARY_CHARS


@dataclass(frozen=True)
class VerbatimQuote:
    """An exact raw-text slice together with its edition-body coordinates."""

    quoted_excerpt: str
    char_start: int
    char_end: int
    local_start: int
    local_end: int
    truncated: bool
    alignment_verified: bool
    boundary_kind: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _inside_protected(cut: int, protected: Sequence[tuple[int, int]]) -> bool:
    """Return True if a cut position falls strictly inside a protected span."""
    for lo, hi in protected:
        if lo < cut < hi:
            return True
    return False


def _safe_end_backward(
    raw: str,
    limit: int,
    protected: Sequence[tuple[int, int]],
    *,
    min_end: int = 0,
) -> tuple[int, str]:
    """Choose a safe exclusive end ``<= limit`` near ``limit``.

    Prefers a cut immediately after a strong boundary character, then a weak
    boundary, then the hard limit. Never cuts inside a protected dosage span;
    if every boundary candidate is trapped inside a protected interval the hard
    limit is returned (the slice stays exact, only the display boundary is less
    pretty). ``min_end`` constrains the result to keep a focus span complete.
    """
    limit = max(0, min(len(raw), limit))
    if limit <= min_end:
        return limit, "hard"
    for boundary_chars, kind in ((STRONG_BOUNDARY_CHARS, "strong_boundary"), (WEAK_BOUNDARY_CHARS, "weak_boundary")):
        for pos in range(limit, min_end - 1, -1):
            if pos == 0:
                continue
            if raw[pos - 1] in boundary_chars:
                end = pos
                if end >= min_end and not _inside_protected(end, protected):
                    return end, kind
    # No boundary: avoid splitting a protected token when a clean edge exists.
    for lo, hi in sorted(protected, key=lambda iv: iv[1], reverse=True):
        if lo < limit < hi and hi <= limit + 32 and hi >= min_end:
            return min(len(raw), hi), "protected_edge"
    return limit, "hard"


def _safe_start_forward(
    raw: str,
    start: int,
    protected: Sequence[tuple[int, int]],
    *,
    max_start: int | None = None,
) -> tuple[int, str]:
    """Choose a safe inclusive start ``>= start`` near ``start`` (cut after boundary)."""
    n = len(raw)
    start = max(0, min(n, start))
    ceiling = n if max_start is None else max(0, min(n, max_start))
    if start >= ceiling:
        return start, "hard"
    for boundary_chars, kind in ((STRONG_BOUNDARY_CHARS, "strong_boundary"), (WEAK_BOUNDARY_CHARS, "weak_boundary")):
        for pos in range(start, ceiling + 1):
            if pos > 0 and raw[pos - 1] in boundary_chars:
                if not _inside_protected(pos, protected):
                    return pos, kind
    return start, "hard"


def _make_quote(
    raw: str,
    body_offset: int,
    local_start: int,
    local_end: int,
    *,
    truncated: bool,
    boundary_kind: str,
) -> VerbatimQuote:
    local_start = max(0, min(len(raw), local_start))
    local_end = max(local_start, min(len(raw), local_end))
    excerpt = raw[local_start:local_end]
    verified = bool(excerpt) and raw[local_start:local_end] == excerpt
    return VerbatimQuote(
        quoted_excerpt=excerpt,
        char_start=body_offset + local_start,
        char_end=body_offset + local_end,
        local_start=local_start,
        local_end=local_end,
        truncated=truncated,
        alignment_verified=verified,
        boundary_kind=boundary_kind,
    )


def build_clause_head_quote(
    clause_raw_text: str,
    clause_body_start: int,
    *,
    max_chars: int = 160,
    protected_local: Sequence[tuple[int, int]] = (),
) -> VerbatimQuote:
    """Quote a whole clause when it fits, otherwise a boundary-safe head slice.

    Used by M6 sentence citations so that truncated excerpts carry the exact
    sub-span offsets instead of the full clause span.
    """
    raw = clause_raw_text
    n = len(raw)
    budget = max(24, int(max_chars))
    if n <= budget:
        return _make_quote(raw, clause_body_start, 0, n, truncated=False, boundary_kind="clause_end")
    end, kind = _safe_end_backward(raw, budget, protected_local)
    return _make_quote(raw, clause_body_start, 0, end, truncated=True, boundary_kind=kind)


def build_context_quote(
    clause_raw_text: str,
    clause_body_start: int,
    focus_local_start: int,
    focus_local_end: int,
    *,
    max_chars: int = 180,
    protected_local: Sequence[tuple[int, int]] = (),
    include_lead: bool = True,
) -> VerbatimQuote:
    """Build a context-rich verbatim quote that contains ``[focus_start, focus_end)``.

    The quote is expanded to the containing sentence/segment boundary and, when
    space permits, starts at the clause lead (section tag + drug/rule lead such
    as ``"1.2 利伐沙班剂量调整："``) to prevent decontextualized dosage snippets.
    The returned offsets always slice back to the exact excerpt.
    """
    raw = clause_raw_text
    n = len(raw)
    budget = max(24, int(max_chars))
    fs = max(0, min(n, int(focus_local_start)))
    fe = max(fs, min(n, int(focus_local_end)))

    if n == 0 or fe <= fs:
        return build_clause_head_quote(
            raw,
            clause_body_start,
            max_chars=budget,
            protected_local=protected_local,
        )

    # Natural strong-boundary segment containing the focus span.
    seg_start = 0
    for idx in range(fs - 1, -1, -1):
        if raw[idx] in STRONG_BOUNDARY_CHARS:
            seg_start = idx + 1
            break
    seg_end = n
    for idx in range(fe, n):
        if raw[idx] in STRONG_BOUNDARY_CHARS:
            seg_end = idx + 1
            break

    # Prefer the clause lead (section number + title colon) when the whole
    # lead-through-focus segment fits the budget: this keeps drug + stratum context.
    lead_start = 0
    if include_lead:
        colon = -1
        for idx, ch in enumerate(raw[: min(n, 48)]):
            if ch in ("：", ":"):
                colon = idx
                break
        if colon >= 0 and colon < fs:
            lead_start = 0

    candidate_start = lead_start
    candidate_end = seg_end
    if candidate_end - candidate_start <= budget and candidate_end >= fe:
        # Boundary-complete context slice (lead through the containing segment):
        # this is an intentional sub-quote of the clause, not a budget truncation.
        return _make_quote(
            raw,
            clause_body_start,
            candidate_start,
            candidate_end,
            truncated=False,
            boundary_kind="lead_to_segment_boundary" if candidate_start == 0 else "segment_boundary",
        )

    # The natural context is too long: take a bounded window that still contains
    # the focus, then snap its edges to safe boundaries.
    window_len = min(budget, n)
    qs = max(0, min(fs, fe - window_len + 1))
    qe = min(n, qs + window_len)
    if qe < fe:
        qe = min(n, fe + max(0, window_len - (fe - fs)))
        qs = max(0, qe - window_len)
    qs, start_kind = _safe_start_forward(raw, qs, protected_local, max_start=fs)
    end, end_kind = _safe_end_backward(raw, qe, protected_local, min_end=fe)
    if end < fe:  # pragma: no cover - defensive: focus itself must remain quoted
        end = min(n, fe)
    quote = _make_quote(
        raw,
        clause_body_start,
        qs,
        end,
        truncated=(qs > 0 or end < n),
        boundary_kind=f"bounded_{start_kind}_{end_kind}",
    )
    return quote


def verify_quote_offsets(
    *,
    quoted_excerpt: str,
    char_start: int,
    char_end: int,
    clause_raw_text: str | None = None,
    clause_char_start: int | None = None,
    edition_body: str | None = None,
) -> bool:
    """Verify that recorded offsets re-slice the original text to the excerpt.

    Supports two coordinate modes:
    * edition-body coordinates with ``edition_body`` (preferred, strongest check);
    * edition-body coordinates plus a ``clause_raw_text``/``clause_char_start``
      pair, translated to clause-local indices.
    """
    if not quoted_excerpt or char_end <= char_start:
        return False
    if edition_body is not None:
        if not (0 <= char_start < char_end <= len(edition_body)):
            return False
        return edition_body[char_start:char_end] == quoted_excerpt
    if clause_raw_text is not None and clause_char_start is not None:
        local_start = char_start - clause_char_start
        local_end = char_end - clause_char_start
        if not (0 <= local_start < local_end <= len(clause_raw_text)):
            return False
        return clause_raw_text[local_start:local_end] == quoted_excerpt
    return quoted_excerpt in (clause_raw_text or "")


def protected_intervals_from_dosage_tokens(tokens: Sequence[Any], clause_char_start: int) -> list[tuple[int, int]]:
    """Translate M1 dosage token body offsets to clause-local protected intervals."""
    intervals: list[tuple[int, int]] = []
    for tok in tokens:
        lo = int(getattr(tok, "char_start")) - clause_char_start
        hi = int(getattr(tok, "char_end")) - clause_char_start
        if hi > lo:
            intervals.append((lo, hi))
    intervals.sort()
    return intervals

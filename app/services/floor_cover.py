"""Floor covering the scope asks for without saying which kind.

"Remove the existing flooring" and "install replacement flooring" are plain requests for work, but the model cannot
tell carpet from laminate, so it picks a floor covering work below the confidence at which the draft ticks a row, or
picks only the subfloor boards. Either way the floor drops out of the price. Here one covering work is assumed, ticked
and flagged, for the person to change.
"""

from __future__ import annotations

import re

from app.schemas import (
    CandidateRow,
    LLMPreviewMatchedRow,
    PreviewMatchedRow,
    PreviewUnmatchedItem,
)
from app.services.preview_validator import validate_and_materialize_match
from app.services.unmarked_rooms import _AREA, _value

# The confidence at which the draft ticks a row by itself.
_TICKED_CONFIDENCE = 0.75

_COVERING = r"(?:flooring|floor\s+coverings?|floor\s+finish(?:es)?)"
_OLD = r"(?:existing|old|current)"
# Between the verb and "flooring": these words put the verb's work beside the floor, not on it ("heating beneath the
# new floor finishes", "threshold strips between the flooring types").
_SAME_WORK = (
    r"(?:(?!\b(?:under(?!lay)\w*|beneath|below|after|before|between|once|where|heating|to\s+suit|to\s+match)\b)"
    r"[^,:])"
)
_LAY_REQUEST = re.compile(
    r"\b(?:install(?:ing|ation\s+of)?|lay(?:ing(?:\s+of)?)?|fit(?:ting(?:\s+of)?)?|put\s+down|replace|renew)\b"
    rf"{_SAME_WORK}{{0,45}}?\b{_COVERING}\b"
    rf"|\b{_COVERING}\b[^,:]{{0,30}}?\b(?:to\s+be\s+)?(?:installed|laid|fitted)\b"
    # "New flooring throughout", "Kitchen: replacement flooring".
    rf"|(?:^|:)[\W\d]*(?:supply\s+and\s+)?(?:new|replacement)\s+{_COVERING}\b",
    re.IGNORECASE,
)
_REMOVE_REQUEST = re.compile(
    r"\b(?:remov(?:e|al\s+of)|strip(?:\s+(?:out|up))?|take\s+up|lift|uplift|rip\s+up|pull\s+up|dispose\s+of)\b"
    rf"[^,:]{{0,30}}?\b{_OLD}\s+{_COVERING}\b"
    rf"|\b{_OLD}\s+{_COVERING}\b[^,:]{{0,30}}?\bto\s+be\s+(?:removed|taken\s+up|lifted|uplifted|stripped)\b",
    re.IGNORECASE,
)
_NOT_WANTED = re.compile(
    r"\bexclud|\bomit|\bdo\s+not\b|\bdon't\b|\bnot\s+(?:required|included|needed|part\s+of)\b|\bno\s+new\b"
    r"|\bby\s+others\b",
    re.IGNORECASE,
)
# The client does the work, or the line only says when another work happens.
_NOT_OUR_FLOOR_WORK = re.compile(
    r"\b(?:laid|fitted|installed|done|carried\s+out|arranged)\s+by\s+(?:the\s+)?(?:client|owner|customer)\b"
    r"|\b(?:client|owner|customer)\s+(?:will|to)\s+(?:supply\s+and\s+)?(?:lay|fit|install)\b"
    r"|\b(?:myself|ourselves)\b"
    r"|\b(?:no|without(?:\s+any)?)\s+(?:new\s+)?floor"
    rf"|\b(?:after|before|once|until|when)\s+(?:the\s+)?(?:new\s+)?{_COVERING}\b",
    re.IGNORECASE,
)
_KIND_NAMED = re.compile(
    r"laminate|\bwood|hardwood|softwood|\boak\b|timber|engineered|vinyl|\blvt\b|\bspc\b|karndean|amtico|carpet"
    r"|\btil(?:e|es|ing)\b|porcelain|ceramic|\bslate\b|marble|terrazzo|microcement|epoxy|bamboo|\bcork\b|rubber"
    r"|sisal|seagrass|parquet|herringbone|chevron|resin|screed|chipboard|plywood|\blino|\bstone\b",
    re.IGNORECASE,
)

_LAYING_WORK = re.compile(r"floor\w*\s+(?:install|fitting|laying)", re.IGNORECASE)
_STRIPPING_WORK = re.compile(
    r"(?:carpet|laminate|vinyl|flooring|\blino)\b.*\b(?:stripping|removal)",
    re.IGNORECASE,
)
# Lifting the boards also answers a removal request, if the model is sure of it. It is never ticked from here: with an
# open request the boards are more likely to stay.
_BOARD_REMOVAL = re.compile(r"floor\s*boards?\s+removal", re.IGNORECASE)
# A work of a named kind that already answers one line: "Tiles stripping" for "remove the existing floor finishes".
# Adding an assumed covering beside it would price that line twice.
_OTHER_STRIPPING = re.compile(
    r"\b(?:tiles?|screed)\b.*\b(?:stripping|removal)\b", re.IGNORECASE
)
_OTHER_LAYING = re.compile(r"\bfloor\s+tiling\b", re.IGNORECASE)
# Which covering to assume when the company's works offer several.
_LAYING_PREFERENCE = ("laminate",)
_STRIPPING_PREFERENCE = ("laminate", "carpet")


def _requests(scope_text: str, pattern: re.Pattern) -> list[str]:
    """The sentences that ask for this work and leave the kind of covering open."""
    return [
        sentence.strip()
        for sentence in re.split(r"[\n;!?]+|\.(?!\d)", scope_text or "")
        if pattern.search(sentence)
        and not _NOT_WANTED.search(sentence)
        and not _NOT_OUR_FLOOR_WORK.search(sentence)
        and not _KIND_NAMED.search(sentence)
    ]


def _assumed_work(
    candidates: list[CandidateRow], work: re.Pattern, preference: tuple[str, ...]
) -> CandidateRow | None:
    offered = [
        row
        for row in candidates
        if work.search(row.WorkName) and row.GuardrailCode != "do_not_include"
    ]
    for word in preference:
        for row in offered:
            if word in row.WorkName.lower():
                return row
    return offered[0] if len(offered) == 1 else None


def _is_ticked(row: PreviewMatchedRow) -> bool:
    return not row.NeedsReview or row.Confidence >= _TICKED_CONFIDENCE


def _reason(quantity: float) -> str:
    assumed = "the kind of flooring is not stated, so this one is assumed. Change it if the client wants another"
    if quantity:
        return f"Check the flooring type: {assumed}."
    return f"Needs measurement: {assumed}, and enter the floor area."


# An area that is the size of something in the floor or roof, not of the floor or roof itself.
_SIZE_OF_AN_OPENING = re.compile(
    r"\s*(?:roof[\s-]?light|skylight|window|opening|lantern)", re.IGNORECASE
)


def _stated_area(sentences: list[str]) -> float:
    """The area, when one line asks for this and states exactly one; else 0."""
    found = list(_AREA.finditer(sentences[0])) if len(sentences) == 1 else []
    if len(found) != 1 or _SIZE_OF_AN_OPENING.match(sentences[0], found[0].end()):
        return 0
    return _value(found[0].group(1))


def _core(text: str) -> str:
    """A scope line without its bullet and punctuation, to compare two quotes of it."""
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def _answered(
    sentence: str,
    rows: list[PreviewMatchedRow],
    work: re.Pattern,
    least_confidence: float,
) -> bool:
    """A work of this kind already quotes the line. The model's own doubtful pick is then ticked and flagged, rather
    than a second, assumed work added beside it."""
    quoting = [
        row
        for row in rows
        if work.search(row.WorkName)
        and _core(sentence) in _core(row.SourceSnippet or "")
    ]
    if not quoting:
        return False
    if any(_is_ticked(row) for row in quoting):
        return True
    row = max(quoting, key=lambda item: item.Confidence)
    if row.Confidence < least_confidence:
        return False
    row.Confidence = _TICKED_CONFIDENCE
    row.ReviewReason = _reason(row.QUANTITY)
    return True


def _quotes_one_of(item: str, asked: list[str]) -> bool:
    """The unmatched item is one of these lines: the whole of it, or the line cut short (without its area)."""
    return any(
        line in item or (len(item.split()) >= 4 and item in line) for line in asked
    )


def keep_unnamed_floor_covering(
    rows: list[PreviewMatchedRow],
    unmatched: list[PreviewUnmatchedItem],
    scope_text: str,
    candidates: list[CandidateRow],
) -> list[PreviewMatchedRow]:
    """Tick, or add, one covering work for each open request. Returns the rows that were added.

    Changes `rows` and `unmatched` in place: a line that an added work now covers is no longer unmatched.
    """
    added: list[PreviewMatchedRow] = []
    for pattern, work, other_work, also_answers, preference, least in (
        (
            _REMOVE_REQUEST,
            _STRIPPING_WORK,
            _OTHER_STRIPPING,
            _BOARD_REMOVAL,
            _STRIPPING_PREFERENCE,
            # The model saw tiles or screed to take up: its pick beats an assumed laminate.
            0.6,
        ),
        # For laying, only a sure pick of another kind counts: tiles are not assumed on a doubt.
        (
            _LAY_REQUEST,
            _LAYING_WORK,
            _OTHER_LAYING,
            None,
            _LAYING_PREFERENCE,
            _TICKED_CONFIDENCE,
        ),
    ):
        sentences = [
            sentence
            for sentence in _requests(scope_text, pattern)
            if not _answered(sentence, rows, other_work, least)
        ]
        if not sentences or (
            also_answers
            and any(
                also_answers.search(row.WorkName) and _is_ticked(row) for row in rows
            )
        ):
            continue
        matched = [row for row in rows if work.search(row.WorkName)]
        if matched:
            if any(_is_ticked(row) for row in matched):
                continue
            row = max(matched, key=lambda item: item.Confidence)
            row.Confidence = _TICKED_CONFIDENCE
            row.ReviewReason = _reason(row.QUANTITY)
        else:
            candidate = _assumed_work(candidates, work, preference)
            if candidate is None:
                continue
            area = _stated_area(sentences) if candidate.Unit in {"m²", "m2"} else 0
            row, _ = validate_and_materialize_match(
                llm_row=LLMPreviewMatchedRow(
                    INSIDEQUOTESGUID=candidate.INSIDEQUOTESGUID,
                    QUANTITY=area,
                    Confidence=_TICKED_CONFIDENCE,
                    NeedsReview=True,
                ),
                candidate_lookup={candidate.INSIDEQUOTESGUID: candidate},
                allow_unmeasured=True,
            )
            row.ReviewReason = _reason(area)
            row.SourceSnippet = sentences[0]
            row.AREA = next(
                (
                    other.AREA
                    for other in rows
                    if _core(sentences[0]) in _core(other.SourceSnippet or "")
                ),
                "",
            )
            rows.append(row)
            added.append(row)
        asked = [_core(sentence) for sentence in sentences]
        unmatched[:] = [
            item
            for item in unmatched
            if not _quotes_one_of(_core(item.source_text), asked)
        ]
    return added

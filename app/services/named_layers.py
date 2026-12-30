"""A layer the scope names without saying which kind: screed, floor insulation, flat-roof waterproofing.

The model picks a work for it but, not knowing the kind, scores it below the confidence at which the draft ticks a row,
so a layer the client asked for drops out of the price. As with an unnamed floor covering, that pick is ticked and
flagged for the person to check. Only the model's own pick is ticked, never one whose kind differs from a kind the
line does name.

Flat-roof waterproofing is also added when the model picked nothing for it: run after run of the same text it chose a
membrane in one and left "waterproofing" unmatched in the others, and the roof's weathering dropped out of the price.
"""

from __future__ import annotations

import re

from app.schemas import (
    CandidateRow,
    LLMPreviewMatchedRow,
    PreviewMatchedRow,
    PreviewUnmatchedItem,
)
from app.services.floor_cover import (
    _NOT_WANTED,
    _assumed_work,
    _core,
    _stated_area,
)
from app.services.preview_validator import validate_and_materialize_match

_TICKED_CONFIDENCE = 0.75
# Below this the model doubts the work itself, not only its kind.
_LEAST_CONFIDENCE = 0.6


def _pattern(text: str) -> re.Pattern:
    return re.compile(text, re.IGNORECASE)


def _left_out(thing: str) -> re.Pattern:
    """A line that says the layer is left out, is already there or is priced elsewhere."""
    return _pattern(
        rf"\b(?:no|without)\s+(?:\w+\s+){{0,2}}?(?:{thing})"
        rf"|(?:{thing})\w*\b[^,.;]{{0,30}}?\b(?:already|separate\s+items?|priced\s+separately)\b"
        rf"|\balready\b[^,.;]{{0,30}}?(?:{thing})"
    )


# A new layer named between one of these and the layer is new work again: "remove the finishes and lay new screed".
_UP_TO = r"(?:(?!\b(?:new|lay|install|provide|pour|form|then)\b)[^,.;]){0,40}?"


def _looked_after(thing: str) -> re.Pattern:
    """Work on the layer that is there."""
    return _pattern(
        r"\b(?:retain|make\s+good|repair|patch|seal|test|survey|check|inspect|leak|cut(?:ting)?\s+(?:through|into))"
        rf"\w*\b{_UP_TO}(?:{thing})"
    )


def _taking_out(thing: str) -> re.Pattern:
    """A line that takes the layer out, or speaks of the one that is there."""
    return _pattern(
        rf"\b(?:remov(?:e|al)|strip|break|demolish|take\s+up|existing)\w*\b{_UP_TO}(?:{thing})"
        rf"|(?:{thing})\w*\b[^,.;]{{0,30}}?\bto\s+be\s+(?:removed|broken|taken|stripped|retained|repaired)\b"
    )


_SCREED = r"(?<!under )\bscreed\b"
_ROOF_LAYER = r"water[\s-]?proof|roof\s+covering"
_FLAT_ROOF = _pattern(r"\bflat[\s-]roof")
_WATERPROOFING = _pattern(r"\bwater[\s-]?proof|\broof covering")
_NEW_ROOF = _pattern(
    r"\bnew\s+(?:\w+\s+){0,2}?(?:flat[\s-]roof|waterproofing|roof covering)"
    rf"|\b(?:provide|install|apply|lay|supply)\b[^,.;]{{0,30}}?(?:{_ROOF_LAYER})"
)


def _asks_screed(line: str) -> bool:
    return bool(_pattern(_SCREED).search(line)) and not any(
        rule(_SCREED).search(line) for rule in (_left_out, _looked_after, _taking_out)
    )


# Floors that are not a concrete ground floor, and insulation that belongs to something else than the floor.
_NOT_A_SOLID_FLOOR = _pattern(
    r"\b(?:first|second|third|top|loft|suspended)[\s-]+floors?\b"
    r"|\b(?:beneath|below|underneath)\b[^,.;]{0,40}\bfloors\b"
)
_INSULATES_ELSEWHERE = _pattern(
    r"\binsulat\w*\s+(?:\w+\s+){0,3}?(?:walls?|roof|ceilings?|loft|pipes?|pipework|rafters)\b"
    r"|\b(?:wall|roof|ceiling|loft|pipe|sound|acoustic|cavity)s?[\s-]+insulat"
)
_INSULATES_FLOOR = _pattern(
    r"\bfloor[\s-]+insulat|\binsulat\w*\s+(?:(?:to|under)\s+)?(?:the\s+)?(?:\w+\s+)?floor\b|\band\s+(?:the\s+)?floor\b"
)


def _asks_floor_insulation(line: str) -> bool:
    solid = _NOT_A_SOLID_FLOOR.sub(" ", line)
    return bool(
        _pattern(r"\binsulat").search(line)
        and _pattern(r"\bfloor").search(solid)
        and not (
            _INSULATES_ELSEWHERE.search(line) and not _INSULATES_FLOOR.search(line)
        )
        and not any(
            rule("insulat").search(line)
            for rule in (_left_out, _looked_after, _taking_out)
        )
    )


def _asks_roof_waterproofing(line: str) -> bool:
    """A new flat roof covering. Work on the roof that is there asks for none, unless the line also asks for a new one."""
    thing = rf"{_ROOF_LAYER}|flat[\s-]roof"
    return bool(
        _FLAT_ROOF.search(line)
        and _WATERPROOFING.search(line)
        and not _left_out(_ROOF_LAYER).search(line)
        and not _looked_after(thing).search(line)
        and (not _taking_out(thing).search(line) or _NEW_ROOF.search(line))
    )


# (the work, does the scope line ask for it, lines that name another kind than the work's)
_LAYERS = (
    (
        _pattern(r"^(?:liquid screed|sand\s*(?:&|and)\s*cement screed)"),
        _asks_screed,
        (
            (_pattern(r"liquid"), _pattern(r"\bsand\b|cement")),
            (_pattern(r"sand"), _pattern(r"\bliquid\b|anhydrite|self[\s-]?level")),
            (_pattern(r"screed"), _pattern(r"latex|levell?ing\s+compound")),
        ),
    ),
    (
        _pattern(r"^insulate concrete floor"),
        _asks_floor_insulation,
        (
            (_pattern(r"pir"), _pattern(r"\beps\b|polystyrene|mineral wool|rockwool")),
            (
                _pattern(r"concrete"),
                _pattern(r"\btimber\b|\bjoists?\b|floor\s*boards?"),
            ),
        ),
    ),
    (
        _pattern(r"^single ply membrane"),
        _asks_roof_waterproofing,
        (
            (
                _pattern(r"single ply"),
                _pattern(r"\bgrp\b|fibreglass|\bfelt\b|\bepdm\b|\blead\b|\bzinc\b"),
            ),
        ),
    ),
)


def _reason(quantity: float) -> str:
    assumed = "the scope does not say which kind, so this one is assumed. Change it if another is wanted"
    if quantity:
        return f"Check the type: {assumed}."
    return f"Needs measurement: {assumed}, and enter the area."


def tick_named_layers(rows: list[PreviewMatchedRow]) -> None:
    """Tick the model's doubtful pick for a layer its scope line asks for, once per line."""
    for work, asks, other_kinds in _LAYERS:
        covered = {
            row.SourceSnippet
            for row in rows
            if work.search(row.WorkName) and row.Confidence >= _TICKED_CONFIDENCE
        }
        for row in sorted(rows, key=lambda item: -item.Confidence):
            line = row.SourceSnippet or ""
            if (
                not work.search(row.WorkName)
                or not _LEAST_CONFIDENCE <= row.Confidence < _TICKED_CONFIDENCE
                or line in covered
                or not asks(line)
                or _NOT_WANTED.search(line)
                or any(
                    name.search(row.WorkName) and kind.search(line)
                    for name, kind in other_kinds
                )
            ):
                continue
            row.Confidence = _TICKED_CONFIDENCE
            row.NeedsReview = True
            row.ReviewReason = _reason(row.QUANTITY)
            covered.add(line)


_ROOF_WATERPROOFING_WORK = _pattern(
    r"single ply membrane|\bgrp flat|\bepdm\b|\bfelt covering"
)
# A kind the line names is the model's and the person's to price.
_ROOF_KIND_NAMED = _pattern(
    r"single ply|\bgrp\b|fibreglass|\bfelt\b|\bepdm\b|\blead\b|\bzinc\b|torch"
)


def _assumed_row(
    candidate: CandidateRow,
    quantity: float,
    reason: str,
    sentence: str,
    rows: list[PreviewMatchedRow],
) -> PreviewMatchedRow:
    """Append, ticked and flagged, a work the scope asks for and the model left out."""
    row, _ = validate_and_materialize_match(
        llm_row=LLMPreviewMatchedRow(
            INSIDEQUOTESGUID=candidate.INSIDEQUOTESGUID,
            QUANTITY=quantity,
            Confidence=_TICKED_CONFIDENCE,
            NeedsReview=True,
        ),
        candidate_lookup={candidate.INSIDEQUOTESGUID: candidate},
        allow_unmeasured=True,
    )
    row.ReviewReason = reason
    row.SourceSnippet = sentence
    row.AREA = next(
        (
            other.AREA
            for other in rows
            if _core(sentence) in _core(other.SourceSnippet or "")
        ),
        "",
    )
    rows.append(row)
    return row


def add_flat_roof_waterproofing(
    rows: list[PreviewMatchedRow],
    unmatched: list[PreviewUnmatchedItem],
    scope_text: str,
    candidates: list[CandidateRow],
) -> list[PreviewMatchedRow]:
    """Tick, or add, one waterproofing work for a new flat roof of no stated kind. Returns the rows that were added.

    Changes `rows` and `unmatched` in place.
    """
    sentences = [
        sentence.strip()
        for sentence in re.split(r"[\n;!?]+|\.(?!\d)", scope_text or "")
        if _asks_roof_waterproofing(sentence)
        and not _NOT_WANTED.search(sentence)
        and not _ROOF_KIND_NAMED.search(sentence)
    ]
    if not sentences:
        return []
    added: list[PreviewMatchedRow] = []
    picked = [row for row in rows if _ROOF_WATERPROOFING_WORK.search(row.WorkName)]
    if picked:
        if not any(row.Confidence >= _TICKED_CONFIDENCE for row in picked):
            row = max(picked, key=lambda item: item.Confidence)
            row.Confidence = _TICKED_CONFIDENCE
            row.NeedsReview = True
            row.ReviewReason = _reason(row.QUANTITY)
    else:
        candidate = _assumed_work(
            candidates, _ROOF_WATERPROOFING_WORK, ("single ply", "grp")
        )
        if candidate is None:
            return []
        area = _stated_area(sentences) if candidate.Unit in {"m²", "m2"} else 0
        row = _assumed_row(candidate, area, _reason(area), sentences[0], rows)
        added.append(row)
    asked = [_core(sentence) for sentence in sentences]
    unmatched[:] = [
        item
        for item in unmatched
        if not (
            _WATERPROOFING.search(item.source_text)
            and any(_core(item.source_text) in line for line in asked)
        )
    ]
    return added


_FLASHING_WORK = _pattern(r"\bflashing")
_FLASHING = _pattern(r"\bflashings?\b")
_NEW_ROOF_EDGE = _pattern(
    r"\b(?:new|flat|extension)\b[^,.;]{0,20}?\broof|\broof\s+abutment"
)
# A flashing that comes with something else, or goes round it, is priced with that thing.
_FLASHING_OF_ANOTHER_THING = _pattern(
    r"sun\s*tunnel|velux|roof[\s-]?(?:light|window)|skylight|lantern|chimney|\bflue\b|\bpipe|\bvent\b|aerial|solar"
)
FLASHING_REASON = (
    "Needs measurement: the scope asks for flashings without saying which, so step flashing where the roof meets the "
    "wall is assumed. Change it if another is wanted, and enter the length."
)


def add_roof_flashing(
    rows: list[PreviewMatchedRow],
    unmatched: list[PreviewUnmatchedItem],
    scope_text: str,
    candidates: list[CandidateRow],
) -> list[PreviewMatchedRow]:
    """Add one flashing work, at quantity 0, when the scope asks for flashings to a new roof and the draft has none.

    The model picked fascias and gutters from "fascias, trims, flashings, gutter and downpipes" and no flashing, run
    after run. Changes `rows` and `unmatched` in place.
    """
    sentences = [
        sentence.strip()
        for sentence in re.split(r"[\n;!?]+|\.(?!\d)", scope_text or "")
        if _FLASHING.search(sentence)
        and _NEW_ROOF_EDGE.search(sentence)
        and not _FLASHING_OF_ANOTHER_THING.search(sentence)
        and not _NOT_WANTED.search(sentence)
        and not _left_out(r"flashing").search(sentence)
        and not _looked_after(r"flashing").search(sentence)
        and not _taking_out(r"flashing").search(sentence)
    ]
    # "VELUX Sun Tunnel ... incl. flashing" is not the roof's flashing.
    has_one = any(
        _FLASHING_WORK.search(row.WorkName)
        and not _FLASHING_OF_ANOTHER_THING.search(row.WorkName)
        for row in rows
    )
    if not sentences or has_one:
        return []
    candidate = _assumed_work(
        candidates, _FLASHING_WORK, ("step flashing roof to wall",)
    )
    if candidate is None:
        return []
    row = _assumed_row(candidate, 0, FLASHING_REASON, sentences[0], rows)
    asked = [_core(sentence) for sentence in sentences]
    unmatched[:] = [
        item
        for item in unmatched
        if not (
            _FLASHING.search(item.source_text)
            and any(_core(item.source_text) in line for line in asked)
        )
    ]
    return [row]

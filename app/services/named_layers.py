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


def _taking_out(thing: str) -> re.Pattern:
    """A line that takes the layer out, or keeps the one that is there, asks for no new one."""
    return _pattern(
        rf"\b(?:remove|strip|break|demolish|take up|existing|retain)\w*\b[^,.;]{{0,40}}(?:{thing})"
    )


# (the work, what the scope line must ask for, lines that mean something else for it)
_LAYERS = (
    (
        _pattern(r"^(?:liquid screed|sand\s*(?:&|and)\s*cement screed)"),
        (_pattern(r"(?<!under )\bscreed\b"),),
        (
            (_pattern(r"liquid"), _pattern(r"\bsand\b|cement")),
            (_pattern(r"sand"), _pattern(r"\bliquid\b|anhydrite")),
            (_pattern(r"screed"), _taking_out(r"screed")),
        ),
    ),
    (
        _pattern(r"^insulate concrete floor"),
        (_pattern(r"\binsulat"), _pattern(r"\bfloor")),
        (
            (_pattern(r"pir"), _pattern(r"\beps\b|polystyrene|mineral wool|rockwool")),
            (
                _pattern(r"concrete"),
                _pattern(r"\btimber\b|\bjoists?\b|floor\s*boards?"),
            ),
            (_pattern(r"insulat"), _taking_out(r"insulation")),
        ),
    ),
    (
        _pattern(r"^single ply membrane"),
        (_pattern(r"\bflat roof"), _pattern(r"\bwaterproof|\broof covering")),
        (
            (
                _pattern(r"single ply"),
                _pattern(r"\bgrp\b|fibreglass|\bfelt\b|\bepdm\b|\blead\b|\bzinc\b"),
            ),
            (_pattern(r"membrane"), _taking_out(r"waterproofing|roof covering")),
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
                or not all(ask.search(line) for ask in asks)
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
_FLAT_ROOF = _pattern(r"\bflat roof")
_WATERPROOFING = _pattern(r"\bwaterproof|\broof covering")
# A kind the line names, or work on the roof that is there, is the model's and the person's to price.
_NOT_A_NEW_UNNAMED_ROOF = _pattern(
    r"single ply|\bgrp\b|fibreglass|\bfelt\b|\bepdm\b|\blead\b|\bzinc\b|torch"
    r"|\b(?:repair|patch|inspect|test|check|remove|strip|retain|existing)"
)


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
        if _FLAT_ROOF.search(sentence)
        and _WATERPROOFING.search(sentence)
        and not _NOT_WANTED.search(sentence)
        and not _NOT_A_NEW_UNNAMED_ROOF.search(sentence)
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
        if not (
            _WATERPROOFING.search(item.source_text)
            and any(_core(item.source_text) in line for line in asked)
        )
    ]
    return added
